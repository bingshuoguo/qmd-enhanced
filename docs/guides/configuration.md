# Configuration, Trust Model & Output Formats

## Configuring `index.yml`

All `qmde collection` and `qmde context` commands read and write a single YAML file that you can also edit directly. A fully commented starter template ships as [`example-index.yml`](../../example-index.yml).

**Locations:**
- **Global default**: `~/.config/qmd/index.yml` (honors `XDG_CONFIG_HOME` → `$XDG_CONFIG_HOME/qmd/index.yml`, and `QMD_CONFIG_DIR` takes precedence over both).
- **Named index**: `qmde --index work ...` uses `{config_dir}/work.yml` and `{cache_dir}/work.sqlite`.
- **Project-local index**: `qmde init` creates `.qmd/index.yml` (`.qmd/index.yaml` also supported) paired with a local `.qmd/index.sqlite`.

```yaml
# ~/.config/qmd/index.yml

# Context applied to every collection (system-message style). Optional.
global_context: "Knowledge base for my projects"

# Terminal hyperlink template for clickable search results. Optional.
# Overridden by QMD_EDITOR_URI.
editor_uri: "vscode://file/{path}:{line}:{col}"

# Optional per-role GGUF overrides. Omit to use built-in defaults.
models:
  embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
  rerank: "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf"
  generate: "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf"

collections:
  notes:
    path: /Users/me/notes        # absolute directory to index (required)
    pattern: "**/*.md"           # glob mask (default: **/*.md; comma/brace unions supported)
    ignore:                      # YAML-only glob exclusions (additive with built-in ignores)
      - "Archive/**"
      - "**/drafts/**"
    update: "git pull --rebase"  # bash command run before `qmde update`
    includeByDefault: true       # include in unscoped queries (default: true)
    context:                     # path prefix -> description; longest match wins
      "/": "Personal notes and ideas"
      "/work": "Work-related notes"
```

### Schema Reference

| Key | Scope | Purpose |
|---|---|---|
| `global_context` | top-level | Context prepended for every collection (`qmde context add /`). |
| `editor_uri` (alias `editor_uri_template`) | top-level | Clickable terminal hyperlink template (`QMD_EDITOR_URI` overrides). |
| `models.embed` / `.rerank` / `.generate` | top-level | Hugging Face GGUF URIs (`hf:<user>/<repo>/<file>`) or local GGUF paths overriding defaults. |
| `models.embedOptions` | top-level | Remote-embedding-only `dimensions`, `revision`, and `apiKeyEnv` (an environment variable name, never a key). See [Remote Embeddings](#remote-embeddings). |
| `models.rerankOptions` | top-level | TypeSafe-only `revision` and `apiKeyEnv` (default variable name `TYPESAFE_API_KEY`). See [Remote reranking](#remote-reranking-with-typesafe-system-one). |
| `collections.<name>.processor` | per-collection | Optional document processor command. See [Collection processors](../PROCESSORS.md). |
| `collections.<name>.path` | per-collection | Absolute directory to index. |
| `collections.<name>.pattern` | per-collection | Glob mask (`qmde collection add --mask`). Comma-separated lists and brace groups (`{a,b}`) form a union. |
| `collections.<name>.ignore` | per-collection | **YAML-only** glob exclusions. Additive with built-in exclusions (`node_modules`, `.git`, `.cache`, `vendor`, `dist`, `build`). |
| `collections.<name>.update` | per-collection | Bash command executed before `qmde update` re-indexes this collection (`qmde collection update-cmd`). |
| `collections.<name>.includeByDefault` | per-collection | Whether unscoped queries include this collection (`qmde collection include`/`exclude`). |
| `collections.<name>.context` | per-collection | Path-prefix → description map; most specific (longest) prefix wins. |

> Keep generated `*.lock.sqlite` and `*.pending-rename.json` sidecars out of version control. If a collection rename is interrupted, leave its pending marker in place and repeat the same rename to finish index recovery.

> Editing `index.yml` does not trigger re-indexing automatically. Run `qmde update` after changing `path`, `pattern`, or `ignore`, and `qmde embed -f` after changing `models.embed`.

---

## Automatic Update Commands & Local Config Trust

A collection's `update` field runs via `bash -c` inside the collection's own `path` **before** `qmde update` scans files:

```sh
qmde collection update-cmd wiki 'git pull --ff-only'   # set hook
qmde collection update-cmd wiki                         # clear hook
```

If an update hook exits non-zero, `qmde update` prints the error and **aborts the entire run** so downstream collections are not re-indexed in a half-synced state.

### Checked-In `.qmd/index.yml` Trust Gate

Because a project-local `.qmd/index.yml` can travel inside a `git clone`, three fields that can reach outside the project are **never executed unattended**:

1. `update` shell commands
2. `collections.*.path` pointing **outside** the project root
3. Custom `models.embed` / `models.rerank` / `models.generate` URIs differing from the built-in defaults

In-project paths (e.g. `./docs`) still index normally. In an interactive terminal, `qmde` lists the gated fields and prompts for approval, recording the exact approved set in `~/.config/qmd/trusted.json`. In non-interactive environments (agents, CI, MCP), gated fields are **skipped** while in-project indexing continues. Editing any gated field re-triggers approval.

```sh
qmde trust          # review and approve gated fields for the current project
qmde trust list     # list all approved project configs
qmde trust revoke   # revoke approval for the current project
```

Set `QMD_TRUST_LOCAL_CONFIG=1` (or `QMD_TRUST_UPDATE_HOOKS=1`) in trusted CI environments to allow gated fields unattended. Your personal `~/.config/qmd/*.yml` is never gated.

---

## Embedding Memory & Batch Control

For large corpora or memory-constrained machines:

```sh
qmde embed --max-docs-per-batch 50   # cap documents per embedding batch
qmde embed --max-batch-mb 64         # cap batch payload size in MB
```

You can also cap concurrent embedding/reranking contexts via `QMD_EMBED_PARALLELISM` (`1`–`8`; defaults to `1` on Windows CUDA for stability).

---

## Output Formats, Editor Links & `--explain`

### Terminal Output & Clickable Editor Links (OSC 8)

Default output is colorized CLI format (honors `NO_COLOR`). When stdout is a TTY, result paths emit clickable OSC 8 terminal hyperlinks; when piped or redirected, plain paths are emitted with no escape codes.

```sh
# VS Code (default)
export QMD_EDITOR_URI="vscode://file/{path}:{line}:{col}"

# Cursor
export QMD_EDITOR_URI="cursor://file/{path}:{line}:{col}"

# Zed
export QMD_EDITOR_URI="zed://file/{path}:{line}:{col}"

# Sublime Text
export QMD_EDITOR_URI="subl://open?url=file://{path}&line={line}"
```

Placeholders: `{path}` (URI-encoded absolute path), `{line}` (1-based line), `{col}` / `{column}` (1-based column).

### Structured Formats

Use `--format <kind>` (`cli`, `json`, `csv`, `md`, `xml`, `files`; legacy flags `--json`, `--csv`, `--md`, `--xml`, `--files` remain supported):

```sh
qmde query -n 10 --min-score 0.3 "API design patterns"
qmde search --format md --full "error handling"
qmde query --format json --explain "quarterly reports"
```

### Inspecting Scores with `--explain`

`--explain` attaches backend scores, RRF ranks/weights, top-rank bonus, and per-subquery contributions to each result (JSON and CLI):

```json
{
  "docid": "#6c90f0",
  "score": 0.89,
  "file": "qmd://docs/README.md",
  "explain": {
    "ftsScores": [0.892],
    "vectorScores": [0.540, 0.484],
    "rrf": {
      "rank": 1,
      "weight": 2,
      "baseScore": 0.123,
      "topRankBonus": 0.05,
      "totalScore": 0.173,
      "contributions": [
        {
          "source": "fts",
          "queryType": "original",
          "query": "reranking",
          "rank": 1,
          "weight": 2,
          "backendScore": 0.892,
          "rrfContribution": 0.0328
        }
      ]
    }
  }
}
```

---

## MCP HTTP Security (Origin & Host Validation)

When running `qmde mcp --http`, every request is screened before routing:
- Requests carrying a non-loopback `Origin` header are rejected with `403`.
- Requests carrying a `Host` header that does not match the bind address are rejected with `403`.
- Requests without an `Origin` header (curl, native MCP clients, editors) pass normally.

This protects against browser-based DNS rebinding reading your local index.

| Variable | Effect |
|---|---|
| `QMD_HOST` | Bind host for `qmde mcp --http` (default `localhost`). |
| `QMD_ALLOWED_ORIGINS` | Comma-separated extra origins to accept (e.g. `https://notes.internal`), or `*` to disable origin checks. |
| `QMD_ALLOWED_HOSTS` | Comma-separated extra `Host` headers to accept. |

Binding `--host 0.0.0.0` skips the automatic host check and prints a warning at startup. Endpoints are unauthenticated — place your own authentication proxy in front of any off-host server.

---

## Remote Models (Optional)

Local GGUF models are the default and the configuration the `qmde` benchmarks were measured on. Remote embeddings and remote reranking are opt-in and come from upstream `tobi/qmd` 2.9.0.

### Remote Embeddings

Local GGUF defaults are unchanged. To explicitly use an OpenAI-compatible
embedding server instead, set one API-base URI with a `#model-id` fragment:

```yaml
models:
  embed: "http://localhost:1234/v1#my-embedding-model"
  embedOptions:
    dimensions: 768             # optional, integer 1..4096
    revision: "deployment-v1"   # optional, nonempty string, at most 256 characters
    apiKeyEnv: EMBEDDING_KEY    # optional environment variable NAME, not a key
```

QMD sends `POST /v1/embeddings` with `model`, `input`, `encoding_format: "float"`,
and `dimensions` when configured. The base may have a different path; QMD appends
`/embeddings`. HTTP and HTTPS are intentional choices; use HTTPS for credentials
outside a trusted local connection. URL credentials, query strings, control
characters, endpoint lists, plaintext-key options, and unknown options are rejected.
`apiKeyEnv` accepts `[A-Za-z_][A-Za-z0-9_]{0,127}`. Its value is read at each
request, never saved in the index or shown in errors. Without it, requests are
keyless: there is **no** `OPENAI_API_KEY` or other ambient auth fallback. A declared
but missing/invalid credential fails before HTTP. Changing these options, including
the credential variable name, re-arms a project-local config's `qmde trust` approval.

```sh
qmde update
qmde embed
# Embedding-only retrieval: no local expansion or reranking model needed.
qmde query 'vec: your semantic query' --no-rerank
```

`qmde search` remains lexical. Ordinary free-text `query` and `vsearch` still use
local query expansion. Reranking uses its separately selected model (local by
default; see [TypeSafe System One](#remote-reranking-with-typesafe-system-one)).
Remote embeddings do not replace those models. `qmde pull` skips the remote embedding role but still pulls
local generation/reranking models. `status` and `doctor` describe remote embedding
as configured, **not verified**; they do not probe the server or download/load an
embedding model. Doctor also skips its native device probe in this mode.

The SDK uses the same config, captured per store (later input mutation does not
change that store's embedding selection):

```typescript
import { createStore, RemoteEmbedder } from '@bingshuoguo/qmde'

const controller = new AbortController()
const store = await createStore({
  dbPath: './index.sqlite',
  config: {
    collections: { docs: { path: '/path/to/docs', pattern: '**/*.md' } },
    models: {
      embed: 'http://localhost:1234/v1#my-embedding-model',
      embedOptions: { dimensions: 768, revision: 'deployment-v1', apiKeyEnv: 'EMBEDDING_KEY' }
    }
  }
})
await store.update()
await store.embed({ signal: controller.signal })
const results = await store.searchVector('your semantic query', { signal: controller.signal })
await store.close()

// Standalone embedding client; pass already-formatted text.
const client = new RemoteEmbedder('http://localhost:1234/v1#my-embedding-model')
const vectors = await client.embedBatch(['document text'], controller.signal)
```

Remote input formatting is pinned: raw queries, and `title + "\n" + document`
when a title exists. Documents use the existing surrogate-safe character chunker
(3600 UTF-16 units, 540 overlap), never a local tokenizer or token truncation pass.
The opaque `remote-openai:<sha256>` space identity includes the canonical endpoint,
model ID, requested dimensions (or server-default marker), revision, and format/
chunk version. Two hosts advertising the same model ID are **different spaces**.
Credentials are excluded: change `revision` when an account or deployment changes
embedding semantics. Re-embed after changing spaces; use `qmde embed --force` when
switching chunk formats or dimensions. Dimensions never automatically clear a table.
QMD has one vector table and content-scoped chunk metadata, not independent model
indexes per collection; a shared content hash is embedded for all its collections.

Vector searches enforce a remote embedding boundary in their selected collection/
metadata scope before requesting a query embedding: a remote query requires exact
model/fingerprint matches on every selected vector row; a local query refuses
selected remote vector rows before loading a local model. Existing local-to-local
behavior, including legacy empty fingerprints and differing local model labels,
is unchanged. After HTTP, QMD rechecks the same boundary and reads KNN matches,
documents, metadata and bodies in one SQLite read snapshot. No read transaction
is held over the network.

Each HTTP call is one attempt (no redirects, retries, fallback or normalization),
with a 30-second timeout combined with the caller/session signal. Limits: 64 inputs,
64 KiB UTF-8 per input, 2 MiB encoded request, 8 MiB streamed response, 4096 dimensions.
Oversized input is refused, never truncated. Responses must be valid UTF-8 JSON,
echo the exact model
and contain exactly one uniquely indexed, uniformly dimensioned, finite nonzero
Float32-representable vector per input. An invalid/partial batch returns no vectors;
indexing does not rescue it with individual remote calls. Errors never include
response bodies, credentials, headers or provider error messages.

### Remote reranking with TypeSafe System One

Select `typesafe:<model>` to score each candidate chunk independently through
TypeSafe's fixed `https://api.typesafe.ai/v1/systemone` endpoint instead of loading
a local reranker. There is no configurable endpoint, model discovery, local
fallback or retry. Embeddings and query expansion keep their own selections.

```yaml
models:
  rerank: "typesafe:jev-latest"
  rerankOptions:
    revision: "deployment-v1"      # optional, nonempty string, at most 256 characters
    apiKeyEnv: TYPESAFE_API_KEY     # optional variable NAME; this is also the default
```

Set the named credential in the process environment, never in YAML. Explicit
TypeSafe selection requires a credential: a missing/invalid named variable fails
before HTTP, with no fallback to another environment variable. `apiKeyEnv` accepts
`[A-Za-z_][A-Za-z0-9_]{0,127}`. Unknown options are rejected. Model/revision strings
must be well-formed, bounded and free of control characters. Options are copied
and frozen per store; changing their revision or credential variable name re-arms
project-local `qmde trust` approval. Credential values never enter cache identities,
status, diagnostics or errors.

The SDK accepts the same model config. For retrieval without local query expansion,
use pre-expanded queries (also available as `qmde query 'vec: your query'`):

```typescript
import { createStore } from '@bingshuoguo/qmde'

const store = await createStore({
  dbPath: './index.sqlite',
  config: {
    collections: { docs: { path: '/path/to/docs', pattern: '**/*.md' } },
    models: {
      embed: 'http://localhost:1234/v1#my-embedding-model',
      rerank: 'typesafe:jev-latest',
      rerankOptions: { revision: 'deployment-v1' }
    }
  }
})
await store.update()
await store.embed()
const controller = new AbortController()
const results = await store.search({
  queries: [{ type: 'vec', query: 'your semantic query' }],
  signal: controller.signal
})
await store.close()
```

`SearchOptions.signal` cancels remote embedding and rerank stages, including queued
requests and fully cached reranks. Existing local inference may finish before
cancellation is observed. The standalone `JevReranker` export also accepts these
model/options and a caller signal on `rerank(query, documents, signal)`.

Each document produces its own request: `model`, `state: { query, document }`
(with `document_title` if supplied), and one `questions.relevant` noul question:
"Does the document contain information that answers or directly addresses the
search query?" File identifiers are not sent. Responses must be valid UTF-8 JSON
with a finite `answers.relevant.noul` score in 0..1, including zero; an optional
returned model must match the requested model. No normalization or score-zero
rescue is applied. Results preserve original indexes and sort stably by score.

The opaque `remote-typesafe:<sha256>` rerank identity pins the fixed endpoint,
model, revision and prompt format. Scores stay independently cached by query and
chunk text, even for different chunks sharing a file name. Other models/revisions
cannot reuse them. Credentials are excluded; change `revision` when changing an
account or deployment's scoring semantics. Local model cache keys are unchanged.

A call has at most two in-flight requests, 64 documents and 2 MiB of aggregate
encoded request JSON. Queries are limited to 64 KiB UTF-8, titles to 8 KiB and
logical file identifiers to 4 KiB; input is refused, never silently truncated.
The whole call, including its queue, has a 30-second deadline combined with
caller/session cancellation. Each HTTP request also uses the shared byte/stream
bounds (2 MiB request, 8 MiB response). Failure stops dispatch, aborts and drains
in-flight work, and returns no partial scores or new score-cache rows.

**These are resource bounds, not a spending cap.** The service can bill per sent
document; cancellation cannot retract requests already sent. `status` and `doctor`
report configured remote reranking, not a verified working service, without probes
or local reranker downloads. `pull` skips this role but still downloads selected
local models. Remote rerank selection alone does not skip local embedding device
checks. Free-text query expansion remains local unless bypassed with typed queries.

---

## Environment Variables Summary

| Variable | Default | Description |
|---|---|---|
| `XDG_CONFIG_HOME` | `~/.config` | Base directory for `qmd/index.yml` |
| `XDG_CACHE_HOME` | `~/.cache` | Base directory for `qmd/index.sqlite` and `qmd/models/` |
| `QMD_CONFIG_DIR` | unset | Override config directory outright (beats `XDG_CONFIG_HOME`) |
| `QMD_EMBED_MODEL` | EmbeddingGemma-300M | Override default embedding GGUF URI |
| `QMD_LLAMA_GPU` | `auto` | Force llama.cpp GPU backend (`metal`, `vulkan`, `cuda`) or `false` |
| `QMD_FORCE_CPU` | unset | `1`/`true` forces CPU before GPU probing (same as `--no-gpu`) |
| `QMD_EMBED_PARALLELISM` | auto | Embedding/reranking context concurrency (`1`–`8`) |
| `QMD_EDITOR_URI` | VS Code template | Terminal OSC 8 clickable hyperlink template |
| `QMD_TRUST_LOCAL_CONFIG` | unset | `1` allows gated fields in project-local `.qmd/index.yml` unattended |
| `QMD_HOST` | `localhost` | Bind address for HTTP MCP server |
| `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` | loopback | Allowlists for HTTP MCP Origin/Host validation |
| `QMD_METAL_KEEP_RESIDENCY` | unset | `1` opts back into Metal residency sets on macOS |
