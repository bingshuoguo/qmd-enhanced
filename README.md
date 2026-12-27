# QMD Enhanced (`qmde`)

[![npm version](https://img.shields.io/npm/v/%40bingshuoguo%2Fqmde)](https://www.npmjs.com/package/@bingshuoguo/qmde)
[![node](https://img.shields.io/node/v/%40bingshuoguo%2Fqmde)](https://nodejs.org/)
[![license](https://img.shields.io/github/license/bingshuoguo/qmd-enhanced)](https://github.com/bingshuoguo/qmd-enhanced/blob/main/LICENSE)

English | [简体中文](https://github.com/bingshuoguo/qmd-enhanced/blob/main/README.zh-CN.md)

**On-device hybrid search for markdown notes, docs, and AI agent knowledge bases — rebuilt around measurable retrieval quality.**

> **Independent enhanced distribution evolved from [tobi/qmd](https://github.com/tobi/qmd).**
> Installs as `qmde` (coexists cleanly with upstream `qmd`) while remaining **100% compatible with existing `qmd` SQLite indexes, collections, and configs** — zero schema migration and zero re-indexing required.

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

All inference runs locally via `node-llama-cpp` and GGUF models. The default VH-SFT expansion model generates only `hyde` (1 hypothetical passage) and `vec` (1–2 complementary semantic queries), routed exclusively to vector search — there is no `lex` expansion. The original query runs on both BM25 (with Soft-MSM multi-term reranking) and vector search, then all lists fuse via RRF (Top 40) and combine with the cross-encoder reranker through Rank Fusion. *(Manual structured queries still accept explicit `lex:` sub-queries.)*

---

## What's Enhanced vs Upstream `tobi/qmd`

| Area | Upstream `tobi/qmd` | QMD Enhanced (`qmde`) |
|---|---|---|
| **Query Expansion** | `tobil/qmd-query-expansion-1.7B` emitting `lex`/`vec`/`hyde` | Fine-tuned **v2-VH SFT** ([`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`](https://huggingface.co/BiteCloud/qmd-query-expansion-vh-1.7B-gguf)) under a pinned **Profile D** contract (`hyde` + `vec` only, empty system prompt, greedy decoding, strict grammar & natural-stop fallback) |
| **BM25 / FTS5** | Strict all-term `AND` queries | Stopword filtering + narrowed prefix wildcards + **Soft-MSM** multi-term reranking (`N=1` exact, `N=2` AND→OR fallback, `N≥3` OR Top-200 rescored with soft match threshold & term-length coverage) + adaptive RRF weight (`2.0×` → `1.0×` when relaxed) |
| **Reranker Fusion** | Position-aware score blend | **Rank Fusion**: `1/(60 + rrf_rank) + 1/(60 + rerank_rank)` — monotonic in both orders, insensitive to reranker calibration |
| **Evaluation** | Legacy v1 fixture checks | **Bench v2**: canonical qrels (`nDCG@10`, `R@1..30`, `MRR@10`), frozen index fingerprints, resumable expansion generation, and offline injection seams |
| **Packaging** | `@tobilu/qmd` (`qmd` CLI) | `@bingshuoguo/qmde` package (`qmde` CLI) — coexists side-by-side with `qmd` and reuses existing `~/.config/qmd` & `~/.cache/qmd` |

### Head-to-Head Benchmark: Upstream `tobi/qmd` vs `qmde`

Evaluated side-by-side on the **same read-only SQLite index** (256,673 docs, `embeddinggemma-300M-Q8_0`, `Qwen3-Reranker-0.6B-Q8_0` on `node-llama-cpp 3.20.0`, `per_list_limit=30`, `candidate_limit=40`) across **5 public BEIR / FreshStack benchmarks (2,253 queries: 3 main + 2 out-of-domain)** with dataset-stratified paired bootstrap (20,000 resamples, `seed=42`).

- **Upstream `tobi/qmd` (`v2.8.3` / `v2.9.0` default retrieval)**: strict `AND` BM25 + official `tobil/qmd-query-expansion-1.7B` (`lex`/`vec`/`hyde`) + position-aware rerank blend *(using the fixed `node-llama-cpp 3.20.0` reranker so upstream is not penalized by its earlier double-sigmoid bug)*.
- **`qmde` (current `main` default)**: Soft-MSM BM25 + `BiteCloud/qmd-query-expansion-vh-1.7B-gguf` (Q8_0, Profile D) + adaptive `w1` RRF weight + Rank Fusion.

#### 5-Dataset Overall Macro (FiQA, SciFact, CQADup-Android, CQADup-Webmasters, FreshStack)

| CLI Command | Upstream `tobi/qmd` `nDCG@10` | `qmde` `nDCG@10` | Δ `nDCG@10` (95% CI) | `R@10` (Up → `qmde`) | `R@30` (Up → `qmde`) | Key Impact |
|---|---:|---:|---:|---:|---:|---|
| **`search`** (Pure BM25) | `0.0974` | **`0.3673`** | **`+0.2699*`** `[+0.2532, +0.2871]` | `0.1009 → 0.4249` | `0.1029 → 0.5256` | Zero-hit rate **`73.4% → 0.03%`** |
| **`query --no-rerank`** (Hybrid RRF) | `0.4268` | **`0.4696`** | **`+0.0428*`** `[+0.0326, +0.0530]` | `0.5236 → 0.5656` | `0.6552 → 0.6939` | `MRR@10` `0.4466 → 0.4948` |
| **`query`** (Full Hybrid + Rerank) | `0.4343` | **`0.5051`** | **`+0.0709*`** `[+0.0597, +0.0820]` | `0.5344 → 0.5995` | `0.6677 → 0.7103` | Pool `R@40` **`0.6814 → 0.7281`**, `MRR@10` `0.4563 → 0.5295` |

*\* All gains are statistically significant (`95%` bootstrap CI strictly above `0`), with positive deltas on **every individual dataset** across both main and out-of-domain splits (zero regressions). One 72 KB FreshStack query (`000549`) exceeded the reranker context limit on both arms (`100/101` evaluated). See [docs/guides/benchmark-results.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmark-results.md) for the complete per-dataset, all-metric report (`nDCG@10`, `R@10`, `R@30`, `Pool R@40`, `MRR@10`, zero-hit rate, and component attribution).*

<details>
<summary>Per-Dataset Breakdown (Main-3 &amp; Out-of-Domain OOD-2) and Component Ablation</summary>

#### Full Hybrid (`query`) — Per-Dataset `nDCG@10` &amp; `R@30`

| Dataset (Queries) | Split | Upstream `nDCG@10` | `qmde` `nDCG@10` | Δ `nDCG@10` | `R@30` (Up → `qmde`) | Pure BM25 `nDCG@10` (Up → `qmde`) |
|---|---|---:|---:|---:|---:|---:|
| **FiQA** (648) | Main | `0.3874` | **`0.4718`** | **`+0.0844`** | `0.6385 → 0.6675` | `0.0297 → 0.2310` |
| **SciFact** (300) | Main | `0.7234` | **`0.7849`** | **`+0.0615`** | `0.9456 → 0.9589` | `0.0500 → 0.6554` |
| **CQADup-Android** (699) | Main | `0.4527` | **`0.5336`** | **`+0.0808`** | `0.7499 → 0.7760` | `0.2128 → 0.3777` |
| **Main-3 Macro** (1,647) | **Main** | **`0.5212`** | **`0.5968`** | **`+0.0756*`** `[+0.0641, +0.0871]` | **`0.7780 → 0.8008`** | **`0.0975 → 0.4214`** |
| **CQADup-Webmasters** (506) | OOD | `0.3909` | **`0.4478`** | **`+0.0568`** | `0.6691 → 0.7038` | `0.1943 → 0.3075` |
| **FreshStack** (100) | OOD | `0.2169` | **`0.2877`** | **`+0.0708`** | `0.3355 → 0.4453` | `0.0000 → 0.2648` |
| **OOD-2 Macro** (606) | **OOD** | **`0.3039`** | **`0.3677`** | **`+0.0638*`** `[+0.0420, +0.0860]` | **`0.5023 → 0.5746`** | **`0.0972 → 0.2862`** |

#### Component Attribution on Main-3 (1,647 queries, Full Hybrid `nDCG@10`)

| Configuration | Main-3 Macro `nDCG@10` | Step Δ |
|---|---:|---:|
| Upstream `tobi/qmd` default (`AND` BM25 + official `offprod` + position-aware blend) | `0.5212` | — |
| + **Rank Fusion** (`fuseRerankRanks`, replacing position-aware blend) | `0.5790` | `+0.0578` |
| + **v2-VH SFT expansion** (`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`, Profile D) + stopword/prefix hygiene | `0.5906` | `+0.0116` |
| + **Soft-MSM BM25 + adaptive `w1` RRF weight** (current `qmde` default) | **`0.5968`** | `+0.0062` |

</details>

---

## Quick Start

### Requirements

- **Node.js** `>= 22.0.0` (or **Bun** `>= 1.0.0`)
- **macOS (Bun only)**: `brew install sqlite` for SQLite extension loading

### Install & Index

```sh
# Install globally
npm install -g @bingshuoguo/qmde
# or
bun install -g @bingshuoguo/qmde

# Or run without installing
npx @bingshuoguo/qmde --help
bunx @bingshuoguo/qmde --help

# Upgrade to latest
npm install -g @bingshuoguo/qmde@latest
# or: bun install -g @bingshuoguo/qmde@latest
```

```sh
# 1. Register markdown collections
qmde collection add ~/notes --name notes
qmde collection add ~/work/docs --name docs

# 2. Add tree-scoped context descriptions (returned alongside search results for LLMs)
qmde context add qmd://notes "Personal notes and ideas"
qmde context add qmd://docs "Work documentation"

# 3. Build vector embeddings (auto-downloads local GGUF models on first use)
qmde embed

# 4. Search
qmde search "project timeline"           # Fast Soft-MSM BM25 full-text search
qmde vsearch "how to deploy"             # Vector semantic search
qmde query "quarterly planning process"  # Full hybrid: BM25 + Vector + VH-SFT + Rerank

# 5. Retrieve documents
qmde get "notes/2025-05-10.md"
qmde get "#abc123"                       # By 6-char docid shown in search results
qmde multi-get "journals/2025-05*.md"
```

> **Compatibility & Coexistence with Upstream `qmd`**
> Installing `qmde` will not overwrite an existing `qmd` binary. By default, `qmde` reads and writes the same config (`~/.config/qmd/index.yml`), SQLite index (`~/.cache/qmd/index.sqlite`), model cache (`~/.cache/qmd/models/`), `qmd://` virtual URIs, and `QMD_*` environment variables, so existing `qmd` users get the retrieval upgrades immediately with zero re-indexing. To isolate state, pass `--index <name>` or set `QMD_CONFIG_DIR`.

### Local Development

```sh
git clone https://github.com/bingshuoguo/qmd-enhanced
cd qmd-enhanced
npm install
npm run build
npm link
```

---

## AI Agents, MCP Server & SDK

### Agent-Friendly CLI Output

```sh
qmde search "authentication" --format json -n 10
qmde query "error handling" --all --format files --min-score 0.4
qmde get "docs/api-reference.md" --full
```

### MCP Server

`qmde mcp` exposes a Model Context Protocol server over **stdio** (default) or **HTTP**.

**Tools exposed:**
- `query` — Structured hybrid search (`lex`/`vec`/`hyde` sub-queries, metadata `filter`, `collections`, `intent`, `rerank`)
- `get` — Retrieve a document by path, docid (`#abc123`), or line range (`path:from:count`)
- `multi_get` — Batch retrieve by glob pattern or comma-separated list
- `status` — Index health, collection list, and top metadata keys
- `metadata` — Discover indexed metadata keys, types, and value counts

**Claude Code plugin:**

```sh
claude plugin marketplace add bingshuoguo/qmd-enhanced
claude plugin install qmd-enhanced@qmd-enhanced
```

**Manual MCP config** (`~/.claude/settings.json` or Claude Desktop's `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "qmde": {
      "command": "qmde",
      "args": ["mcp"]
    }
  }
}
```

Or run via `npx` without a global install:

```json
{
  "mcpServers": {
    "qmde": {
      "command": "npx",
      "args": ["-y", "@bingshuoguo/qmde", "mcp"]
    }
  }
}
```

**HTTP transport & background daemon** (keeps GGUF models warm in VRAM across clients):

```sh
qmde mcp --http                 # Foreground on localhost:8181
qmde mcp --http --port 8080     # Custom port
qmde mcp --http --daemon        # Background daemon (PID in ~/.cache/qmd/mcp.pid)
qmde mcp stop                   # Stop daemon
qmde status                     # Shows active MCP daemon status
```

HTTP endpoints: `POST /mcp` (Streamable HTTP), `POST /query` (alias `/search`), `POST /metadata`, and `GET /health`. Requests carrying non-loopback `Origin` or mismatched `Host` headers are rejected with `403` to prevent DNS rebinding; override via `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` when intentionally exposing off-host (add your own auth layer when binding `--host 0.0.0.0`).

<details>
<summary>MCP Tool Parameter Reference</summary>

| Tool | Key Parameters | Notes |
|---|---|---|
| `query` | `searches` (`{type, query}[]`, required, 1–10), `collections` (`string[]`), `filter` (JSON AST), `intent`, `limit` (10), `minScore` (0), `candidateLimit` (40), `rerank` (`true`) | First search gets `2×` weight. Use plural `collections` (array). |
| `get` | `file` (path, `#docid`, or `path:from:count`), `fromLine`, `maxLines`, `lineNumbers` (`true`) | Fuzzy path suggestions on miss. |
| `multi_get` | `pattern`, `maxBytes` (10240), `maxLines`, `lineNumbers` (`true`) | Glob or comma-separated paths/docids. |
| `metadata` | `collections`, `match` (AST on `key`/`value`), `filter` (AST on docs), `keyLimit` (50), `keyOffset`, `valueLimit` (10), `valueOffset`, `sort` (`count`\|`value`), `minCount` (1) | Same AST format as `query.filter`. |

</details>

### SDK / Library Usage

Already own your documents? [Sync a complete snapshot](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md#externally-managed-collections) with `syncDocuments()`, run `embed()` separately, then check `getVectorHealth()` from a `readOnly: true` Store. No source directory is required.

See [docs/guides/sdk.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md) for the complete API, types, and lifecycle reference.

```sh
npm install @bingshuoguo/qmde
```

```typescript
import { createStore } from '@bingshuoguo/qmde'

const store = await createStore({
  dbPath: './my-index.sqlite',
  config: {
    collections: {
      docs: { path: '/path/to/docs', pattern: '**/*.md' },
    },
  },
})

// Hybrid search (BM25 Soft-MSM + Vector + VH-SFT expansion + Rank Fusion rerank)
const results = await store.search({
  query: 'authentication flow',
  limit: 10,
  collections: ['docs'],
})

// Or target individual backends / structured sub-queries:
// store.searchLex(query, opts)
// store.searchVector(query, opts)
// store.search({ queries: [{ type: 'lex', query: '...' }, { type: 'vec', query: '...' }] })

await store.close()
```

---

## How Retrieval & Models Work

For indexing/embedding flows, Smart/AST chunking weights, and full scoring details, see [docs/guides/architecture.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/architecture.md).

### Hybrid Retrieval Pipeline (`qmde query`)

1. **Soft-MSM BM25 (`searchFTS`)**:
   - Removes high-frequency English stopwords and narrows short-term prefix wildcards.
   - `N = 1` (or all-stopword fallback): strict exact / `AND` matching.
   - `N = 2`: strict `AND` first; falls back to `OR` (`0.45×` score penalty, marked `relaxed`) only on zero hits.
   - `N ≥ 3`: single FTS5 `OR` recall of Top-200 candidates, rescored in TypeScript with Soft-MSM (`m_soft = 2` for `3..5` terms, `3` for `≥ 6`; `0.45×` gate below threshold) weighted by term-length coverage `(0.4 + 0.6 * L_hit / L_total) * |bm25|`, aligned with SQLite `unicode61`, NFD diacritics, and CJK tokenization.
   - Preserves a lightweight Tier-1 `AND LIMIT 2` probe so strong exact-match hits can bypass LLM expansion cleanly.
2. **VH-SFT Query Expansion (`src/core/expansion/vh.ts`)**:
   - Runs under the sealed **Profile D** contract (`temperature=0`, empty system prompt, GBNF grammar requiring 1 `hyde:` line + 1–2 `vec:` lines, natural stop required).
   - Malformed or truncated generations safely fall back to the original query alone with a warning on stderr. Skipped automatically on stores without vector embeddings.
3. **Reciprocal Rank Fusion (RRF)**:
   - Combines original BM25 (`2.0×` weight, automatically downweighted to `1.0×` when `relaxed`), original vector (`2.0×`), and `hyde`/`vec` vector lists (`1.0×` each) with `k = 60` and top-rank bonus (`+0.05` for `#1`, `+0.02` for `#2–3`).
   - Selects the top **40** candidates (`RERANK_CANDIDATE_LIMIT = 40`).
4. **Cross-Encoder Reranking & Rank Fusion**:
   - `Qwen3-Reranker-0.6B` scores each candidate via `node-llama-cpp`'s `createRankingContext()`.
   - Final score fuses ranks monotonically: `1 / (60 + rrf_rank) + 1 / (60 + rerank_rank)`, normalized so ranking `#1` in both lists scores `1.0`.

### Default Local GGUF Models

Models auto-download from Hugging Face on first use and cache in `~/.cache/qmd/models/`:

| Role | Default Model | Size |
|---|---|---|
| **Embed** | `hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf` | ~300 MB |
| **Rerank** | `hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf` | ~640 MB |
| **Generate (Expansion)** | `hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf` | ~1.8 GB |

Override models in `~/.config/qmd/index.yml` (under `models:`) or set `QMD_EMBED_MODEL` for multilingual corpora (e.g. `hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf`, then re-run `qmde embed -f`). For Chinese, use the `lang` preset described below. Note that replacing `generate` requires a model trained for the VH `hyde:`/`vec:` contract in [`src/core/expansion/vh.ts`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/src/core/expansion/vh.ts).

Remote models are optional: `models.embed` accepts an OpenAI-compatible API-base URI and `models.rerank` accepts `typesafe:<model>`; see [Remote Models](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md#remote-models-optional). The benchmark numbers above were measured with the local defaults.

### Chinese Markdown Retrieval

For Chinese or bilingual notes, switch the language preset and rebuild vectors:

```sh
qmde config set lang zh      # or `multi` for mixed Chinese/English repos
qmde embed -f                # re-embed with Qwen3-Embedding-0.6B
```

- **BM25**: Han text is segmented with jieba (built-in technical dictionary plus an optional `zh_dict`) into a 4-column FTS5 index (`filepath`, `title`, `headings`, `body`). Han queries are scored by term-coverage-boosted BM25; quoted phrases are verified in order.
- **Chunking**: Markdown is chunked in token space along headings and fences; each chunk carries its heading path.
- **Hybrid**: CJK queries skip the English query-expansion model and fuse vector and BM25 scores (`0.85` / `0.15`, BM25 `0.20` when the query has exact identifiers or quoted phrases).
- **Custom dictionary**: `qmde config set zh-dict ~/dict.txt` (jieba user-dict lines `word [freq] [tag]`, `#` comments, max 4 MiB). The FTS index rebuilds automatically when the dictionary changes. A `zh_dict` in a checked-in `.qmd` config is ignored until `qmde trust`.

---

## CLI Reference

### Collections, Contexts & Embeddings

```sh
# Collections
qmde collection add ~/notes --name notes --mask "**/*.md"   # Brace/comma masks supported
qmde collection list
qmde collection show notes                                  # Path, mask, contexts, top metadata keys
qmde collection rename old-name new-name
qmde collection remove notes
qmde collection exclude scratch                             # Skip in unscoped queries (`include` reverses)
qmde collection update-cmd notes "git pull"                 # Pre-update hook before `qmde update`

# Contexts (hierarchical hints attached to qmd:// virtual paths)
qmde context add qmd://notes "Personal notes"
qmde context add / "Global context for all collections"
qmde context list
qmde context rm qmd://notes

# Indexing & Embeddings
qmde update                                                 # Re-index changed files
qmde embed                                                  # 900 tokens/chunk, 15% overlap
qmde embed -f                                               # Force re-embed all chunks
qmde embed --chunk-strategy auto                            # AST-aware chunking for TS/JS/Py/Go/Rs
```

### Search Modes & Options

| Command | Alias | Behavior |
|---|---|---|
| `qmde search <q>` | — | Soft-MSM BM25 full-text search only |
| `qmde vsearch <q>` | `vector-search` | Vector semantic search only |
| `qmde query <q>` | `deep-search` | Full hybrid: Soft-MSM BM25 + Vector + VH-SFT + Rerank |

Common flags:
- `-n <num>` — Result limit (default `5`, or `20` for `json`/`files`)
- `-c, --collection <name>` — Filter by collection (repeatable for OR)
- `--all`, `--min-score <num>` — Return all matches above threshold
- `--format <kind>` — `cli` (default) | `json` | `csv` | `md` | `xml` | `files`
- `--filter <json>` — Typed frontmatter metadata filter (see below)
- `--intent "<text>"` — Disambiguation hint for reranking/retrieval
- `--no-rerank`, `-C, --candidate-limit <n>` — Skip reranker or override Top-40 pool
- `--explain` — Show per-result RRF + rank-fusion score breakdown
- `--full`, `--full-path`, `--line-numbers`, `--index <name>`

### Metadata Filtering & Discovery

Documents can declare typed metadata under `qmd.metadata` in YAML frontmatter (strings, numbers, booleans, and flat homogeneous arrays):

```markdown
---
qmd:
  metadata:
    topics: [typescript, search]
    status: published
    priority: 3
    reviewed: true
---
```

Discover indexed keys/values first, then pass the same JSON AST to `--filter` on `search`, `vsearch`, or `query`:

```sh
# Discover metadata keys and value distributions
qmde collection metadata notes
qmde collection metadata notes --match '{"field":"key","operator":"eq","value":"topics"}'
qmde collection metadata notes \
  --match '{"field":"key","operator":"eq","value":"topics"}' \
  --filter '{"field":"status","operator":"eq","value":"published"}'

# Search with composed metadata filters
qmde query "dependency injection" -c notes --filter '{
  "operator": "and",
  "operands": [
    { "field": "status", "operator": "eq", "value": "published" },
    { "field": "topics", "operator": "all", "value": ["typescript"] },
    { "field": "priority", "operator": "gte", "value": 3 }
  ]
}'
```

Supported AST operators: `and`, `or`, `not`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `nin`, `all`, `contains`, `prefix`, `suffix`, `type`, `exists` (plus `"caseInsensitive": true` on string conditions). Filters are applied strictly before RRF fusion and reranking. See [docs/guides/metadata.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/metadata.md) for full typing semantics, discovery pagination, and SDK/MCP examples.

### Document Retrieval & Maintenance

```sh
qmde get "notes/plan.md"                  # Full file (line-numbered by default)
qmde get "#abc123:120:40"                 # 40 lines starting at line 120
qmde get "notes/plan.md" --no-line-numbers
qmde multi-get "journals/2025-*.md" -l 80 --max-bytes 20480

qmde status                               # Index health, collections, metadata coverage
qmde doctor                               # Check runtime, sqlite-vec, fingerprints, GPU probe
qmde init [--lang en|zh|multi]            # Create a project-local index in current directory
qmde cleanup                              # Vacuum caches/orphans and repack vector partitions
```

### Language & Dictionary Config

```sh
qmde config show                          # Active lang, models, zh_dict, FTS schema/signature
qmde config set lang zh                   # en | zh | multi (sets the recommended embed model)
qmde config set embed qwen3-0.6b          # Alias (default, gemma-300m, qwen3-0.6b) or model URI
qmde config set zh-dict ~/dict.txt        # Custom jieba dictionary
qmde config unset zh-dict                 # Back to the built-in dictionary
```

### Benchmarking (Canonical Qrels v2)

`qmde bench` supports both legacy JSON fixtures (`v1`) and canonical qrels suites (`v2`, macro `nDCG@10`, `MRR@10`, `Recall@1..30`) with frozen indexes and reproducible expansion artifacts:

```sh
# Index a canonical benchmark corpus (from a git checkout)
qmde collection add "$(pwd)/finetune/benchmarks/qmd-expansion-scifact-v1/corpus" \
  --name qmd-expansion-scifact-v1
qmde embed -c qmd-expansion-scifact-v1

# Verify index fingerprint & run raw baseline
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --check-index
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --run raw

# Generate resumable frozen expansions & evaluate a named run
npm run bench:expand -- \
  --benchmark finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf

qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf
```

Training, distillation, and experiment provenance live in [`finetune/README.md`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/finetune/README.md) and [`finetune/SFT-EXPERIMENT-ARCHIVE.md`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/finetune/SFT-EXPERIMENT-ARCHIVE.md). For legacy v1 fixtures and full v2 failure/validation semantics, see [docs/guides/benchmarking.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmarking.md).

---

## Configuration, Storage & Environment Variables

See [docs/guides/configuration.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md) for the full `index.yml` schema, checked-in `.qmd` trust model, embedding memory controls, terminal OSC 8 editor links, `--explain` output, and MCP HTTP security details.

### `index.yml` (`~/.config/qmd/index.yml`)

```yaml
global_context: "Personal knowledge base"
editor_uri: "vscode://file/{path}:{line}"   # Optional terminal hyperlink template
lang: zh                                     # Optional preset: en | zh | multi
zh_dict: /Users/you/dict.txt                 # Optional custom jieba dictionary

models:                                      # Optional per-role GGUF overrides
  embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
  rerank: "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf"
  generate: "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf"

collections:
  notes:
    path: /Users/you/notes
    pattern: "**/*.md"
    context:
      "/": "Personal notes and ideas"
```

### SQLite Storage (`~/.cache/qmd/index.sqlite`)

Stores `collections`, `path_contexts`, `documents`, `documents_fts` (FTS5), `content_vectors`, partitioned `sqlite-vec` tables (`vector_collection_ids`, `vector_rows`, `vectors_by_collection`), and `llm_cache`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` | `~/.config` / `~/.cache` | Base directories for `index.yml` and `index.sqlite` |
| `QMD_CONFIG_DIR` | unset | Override config directory outright (takes precedence over `XDG_CONFIG_HOME`) |
| `QMD_EMBED_MODEL` | EmbeddingGemma-300M | Override embedding GGUF URI |
| `QMD_ZH_DICT_PATH` | unset | Custom jieba dictionary; overrides `zh_dict` |
| `QMD_HYBRID_ZH_FTS_WEIGHT` | `0.15` / `0.20` | Fixed BM25 weight (0–1) for Chinese vector/BM25 score fusion |
| `QMD_LLAMA_GPU` | `auto` | Force llama.cpp GPU backend (`metal`, `vulkan`, `cuda`) or `false` |
| `QMD_FORCE_CPU` | unset | Set `1`/`true` to force CPU before GPU probing (same as `--no-gpu`) |
| `QMD_EMBED_PARALLELISM` | auto | Context parallelism (`1`–`8`) for embedding/reranking |
| `QMD_EDITOR_URI` | unset | Override clickable terminal editor URI template |
| `QMD_HOST` / `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` | `localhost` / loopback | HTTP MCP bind address and Origin/Host allowlists |

---

### Full Guides

- [SDK & Library Reference](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md) — Complete `createStore()` modes, search/retrieval/collection/context/metadata methods, TypeScript types, and utilities.
- [Metadata Filtering & Discovery](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/metadata.md) — Typed frontmatter schema, AST semantics, discovery pagination, and mixed-type handling.
- [Configuration, Trust & Output](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md) — Full `index.yml` reference, update hooks, local `.qmd` trust model, batch memory tuning, OSC 8 editor links, `--explain`, and MCP HTTP security.
- [Architecture & Retrieval Internals](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/architecture.md) — Smart/AST chunking, Soft-MSM BM25 math, VH-SFT Profile D contract, RRF + Rank Fusion, and SQLite schema.
- [Collection Processors](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/PROCESSORS.md) — Turn non-Markdown source files into Markdown index documents through SDK callbacks or trusted commands.
- [Benchmarking Guide](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmarking.md) — Legacy v1 fixtures and Canonical Qrels v2 reproducible evaluation workflow.
- [Head-to-Head Benchmark Results](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmark-results.md) — Full 5-dataset, all-metric comparison of upstream `tobi/qmd` vs `qmde` (`search`, `query --no-rerank`, `query`, and component attribution).

---

## Upstream Attribution & License

QMD Enhanced is an independent fork evolved from [tobi/qmd](https://github.com/tobi/qmd) by Tobi Lütke. Please report issues and pull requests specific to this distribution at [bingshuoguo/qmd-enhanced](https://github.com/bingshuoguo/qmd-enhanced/issues).

Released under the [MIT License](https://github.com/bingshuoguo/qmd-enhanced/blob/main/LICENSE).
