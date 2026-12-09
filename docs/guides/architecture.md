# Architecture, Chunking & Retrieval Internals

## Source Layout

`src/` is layered; a module may import only from its own layer or the layers listed under it.

| Layer | Contents | May import |
|---|---|---|
| `core/` | Pure logic and contracts: text/CJK helpers, the jieba tokenizer, Markdown and frontmatter parsing, metadata, model presets, the embedding contract (formatters, chunk sizes, fingerprint), result and explain types, `qmd://` paths | `core/` |
| `runtime/` | Models and external processes: LlamaCpp, remote embedding/reranking, collection processors, process identity | `core/` |
| `storage/` | SQLite: schema and migrations, FTS5 index, documents, collections, contexts, vectors, cache, maintenance, health, CLI queries | `core/` (+ config types) |
| `config/` | `index.yml` collections config and trust | `core/`, `runtime/` option types, `storage/db` |
| `indexing/` | Chunking (structured and legacy), AST break points, reindex, embedding, embed lock, processor reindex | the layers above |
| `retrieval/` | FTS query parsing and search, vector search, expansion, rerank, fusion, passage selection, lookup, snippets, hybrid / structured search | the layers above + `indexing/` |
| `store.ts` | Composition root: `createStore()` and the `Store` type | all layers |
| `index.ts`, `cli/`, `mcp/`, `bench/` | SDK, CLI, MCP server, benchmarks | anything below |

`cli/` and `mcp/` run no SQL directly; `cli/commands/*` do not import each other.

## Indexing & Embedding Flows

### Indexing Flow

```text
Collection ──► Glob Pattern ──► Markdown / Code Files ──► Parse Title & Frontmatter
    │                                                               │
    │                                                               ▼
    │                                                     SHA-256 Hash + 6-char docid
    │                                                               │
    └───────────────────────────────────────────────────────► Store in SQLite
                                                                    │
                                                                    ▼
                                                        FTS5 Index + Metadata Tables
```

### Embedding Flow

Documents are split into ~900-token chunks with 15% overlap using natural boundary detection:

```text
Document ──► Smart Chunk (~900 tokens) ──► Format ("title | text") ──► node-llama-cpp embedBatch()
                │                                                               │
                └─► content_vectors (hash, seq, pos)                            ▼
                                                                 vectors_by_collection (vec0,
                                                                  partitioned by collection_id)
```

---

## Smart Chunking & AST-Aware Code Chunking

Instead of cutting at arbitrary token offsets, QMD Enhanced scores candidate break points to keep headings, paragraphs, and code blocks intact.

### Markdown Break Point Scores

| Pattern | Score | Description |
|---|---|---|
| `# Heading` | 100 | H1 — major section |
| `## Heading` | 90 | H2 — subsection |
| `### Heading` | 80 | H3 |
| `#### Heading` | 70 | H4 |
| `##### Heading` | 60 | H5 |
| `###### Heading` | 50 | H6 |
| ` ``` ` | 80 | Code fence boundary |
| `---` / `***` | 60 | Horizontal rule |
| Blank line | 20 | Paragraph boundary |
| `- item` / `1. item` | 5 | List item |
| Line break | 1 | Minimal break |

**Window & Distance Decay:**
1. Scan the document for all candidate break points.
2. When approaching the 900-token target, inspect a 200-token lookback window before the cutoff.
3. Score each candidate as `finalScore = baseScore * (1 - (distance / window)^2 * 0.7)`.
4. Cut at the highest-scoring point.

Code blocks are protected: break points inside fenced code blocks are ignored so code stays together whenever possible.

### AST-Aware Chunking (`--chunk-strategy auto`)

For `.ts`, `.tsx`, `.js`, `.jsx`, `.py`, `.go`, and `.rs` files, enabling `--chunk-strategy auto` parses source with `web-tree-sitter` and merges AST boundaries into the break-point scorer:

| AST Node | Score | Languages |
|---|---|---|
| Class / interface / struct / impl / trait | 100 | All |
| Function / method | 90 | All |
| Type alias / enum | 80 | All |
| Import / use declaration | 60 | All |

Markdown and unsupported extensions always use regex chunking. Run `qmde status` to inspect available grammars.

---

## Hybrid Retrieval Pipeline

```mermaid
flowchart LR
  Q[User Query] --> X["Query Expansion (VH-SFT)"]
  Q --> FTS["BM25 Search (Soft-MSM)"]
  Q --> VS[Vector Search]
  X --> HYDE[HyDE]
  X --> VEC[Vec dense sentences]
  HYDE --> VS
  VEC --> VS
  VS --> RRF[Reciprocal Rank Fusion]
  FTS --> RRF
  RRF --> RR[LLM Reranker]
  RRF --> RF[Rank Fusion]
  RR --> RF
  RF --> OUT[Final ranked results]
```

### 1. Soft-MSM Multi-Term BM25 (`src/retrieval/fts-query.ts`, `src/retrieval/fts-search.ts`)

Upstream FTS5 joined all query terms with strict `AND`, causing 71.1% zero-hit rates on multi-term natural-language benchmarks. QMD Enhanced replaces this in `searchFTS` with zero index schema changes:

- **Stopword & Prefix Hygiene**: Drops 66 high-frequency English stopwords from `AND` constraints and narrows prefix wildcards (`*`) to avoid noisy short-term expansion.
- **`N == 1` (or all-stopword fallback)**: Preserves strict exact / `AND` matching.
- **`N == 2` (short queries)**: Runs strict `AND` first; falls back to `OR` (`0.45×` score penalty, `relaxed = true`, ineligible for strong-signal bypass) only on zero hits.
- **`N >= 3` (medium/long queries)**: Runs a single FTS5 `OR` query retrieving Top-200 candidates and rescores them in TypeScript against `${display_path}\n${title}\n${body}` using `unicode61`-aligned tokenization (with NFD diacritic and CJK parity):
  - Soft minimum-should-match threshold: `m_soft = 2` for `3..5` terms, `m_soft = 3` for `≥ 6` terms.
  - Gate factor: `1.0` when `matchedCount >= m_soft`, else `0.45`.
  - Length coverage weight: `rankScore = |bm25| * gate * (0.4 + 0.6 * L_hit / L_total)`.
  - Marked `relaxed = true` whenever the top hit matches fewer than `N` terms.
- **Strong-Signal Probe**: For `N >= 3`, `hybridQuery` retains a lightweight `AND LIMIT 2` probe (`probeStrongSignalFTS`, without reading document bodies) so unambiguous exact matches can still bypass LLM query expansion.

### 2. VH-SFT Query Expansion (`src/core/expansion/vh.ts`)

The default expansion model (`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`, Q8_0) runs under its sealed **Profile D** training contract:

- **System prompt**: empty (`""`)
- **Decoding**: greedy (`temperature = 0`, `topK = 20`, `topP = 0.8`, `presencePenalty = 0`, `lastTokens = 0`, `maxTokens = 600`)
- **GBNF grammar**: strictly 1 `hyde:` line followed by 1–2 `vec:` lines (no `lex:` expansion)
- **Failure handling**: requires a natural stop and valid VH parse; truncated or malformed output falls back to the original query alone with a stderr warning. Automatically skipped when the store has no vector embeddings.

### 3. Reciprocal Rank Fusion (RRF)

All ranked lists combine via `score = Σ weight_i / (60 + rank_i + 1)`:
- Original BM25: `2.0×` weight when exact/all-term matched, automatically downweighted to **`1.0×`** when `relaxed = true` (`w1` policy)
- Original Vector: `2.0×` weight
- Each `hyde` / `vec` expansion list: `1.0×` weight
- Top-rank bonus: `+0.05` for rank `#1` in any list, `+0.02` for `#2–3`
- Top **40** candidates (`RERANK_CANDIDATE_LIMIT = 40`) advance to reranking.

### 4. Cross-Encoder Reranking & Rank Fusion

`Qwen3-Reranker-0.6B-Q8_0` scores the top 40 candidates via `node-llama-cpp`'s `createRankingContext()` / `rankAndSort()`. Final ordering uses **Rank Fusion**:

```text
score = (1 / (60 + rrf_rank) + 1 / (60 + rerank_rank)) / (2 / 61)
```

Fusing ranks rather than raw scores keeps final scores monotonic in both retrieval and reranker orders and immune to reranker calibration drift.

### Score Interpretation

| Backend / Mode | Raw Score | Normalized Range | Notes |
|---|---|---|---|
| **FTS (BM25)** | SQLite FTS5 BM25 (Soft-MSM rescored) | `0.0` – `1.0` | Higher indicates stronger lexical + coverage match |
| **Vector** | Cosine distance | `1 / (1 + distance)` (`0.0` – `1.0`) | Semantic similarity |
| **Hybrid (Reranked)** | Normalized Rank Fusion | `~0.61` – `1.0` | `1.0` = ranked `#1` by both RRF and reranker; reflects rank agreement across the 40-doc pool |

---

## Model Prompt Formats & Storage Schema

### EmbeddingGemma Prompt Format

```text
// Queries
"task: search result | query: {query}"

// Documents
"title: {title} | text: {content}"
```

When switching to `Qwen3-Embedding` via `QMD_EMBED_MODEL` or `index.yml`, the prompt format adjusts automatically (re-run `qmde embed -f` since vectors are not cross-compatible across embedding models).

### SQLite Tables (`~/.cache/qmd/index.sqlite`)

```sql
collections            -- Indexed directories, names, glob patterns
path_contexts          -- Hierarchical context descriptions by qmd:// virtual path
documents              -- Markdown content, frontmatter metadata, 6-char docid
documents_fts          -- FTS5 full-text index
content_vectors        -- Chunk metadata (hash, seq, pos, ~900 tokens each)
vector_collection_ids  -- Integer partition id per collection name
vector_rows            -- Vector rowid -> (hash, seq, collection_id)
vectors_by_collection  -- Partitioned sqlite-vec vec0 table (scoped KNN scans only the target partition)
llm_cache              -- Cached LLM expansion and rerank outputs
```
