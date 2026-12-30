# SDK / Library Usage

Use QMD Enhanced (`qmde`) programmatically in Node.js (`>= 22`) or Bun (`>= 1.0`) applications.

## Installation

```sh
npm install @bingshuoguo/qmde
```

## Quick Start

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

const results = await store.search({ query: 'authentication flow' })
console.log(results.map(r => `${r.title} (${Math.round(r.score * 100)}%)`))

await store.close()
```

## Store Creation

`createStore()` requires an explicit `dbPath`. By default it opens or creates a writable database and runs migrations. Three configuration modes are supported:

```typescript
import { createStore } from '@bingshuoguo/qmde'

// 1. Inline config — no external config file needed besides the SQLite DB
const store = await createStore({
  dbPath: './index.sqlite',
  config: {
    collections: {
      docs: { path: '/path/to/docs', pattern: '**/*.md' },
      notes: { path: '/path/to/notes' },
    },
  },
})

// 2. YAML config file — collections defined in an index.yml-compatible file
const store2 = await createStore({
  dbPath: './index.sqlite',
  configPath: './qmd.yml',
})

// 3. DB-only — reopen a previously configured store
const store3 = await createStore({ dbPath: './index.sqlite' })
```

## Externally managed collections

Pass the **complete** authorized snapshot of one collection, not just changes. The host owns access control and writer ordering. No source directory, glob, file processor or frontmatter extractor is involved. `syncDocuments()` publishes searchable text, not embeddings.

```typescript
import { createStore } from '@bingshuoguo/qmde'
import type { IndexDocument, MetadataFilter } from '@bingshuoguo/qmde'
import { createHash } from 'node:crypto'

const dbPath = './retrieval.sqlite'
const collection = 'notes'
const content = 'A veterinarian treats injured puppies and sick dogs.'
const contentHash = createHash('sha256').update(content).digest('hex')
const documents: IndexDocument[] = [{
  path: 'build/care.md', title: 'Animal care', content,
  metadata: { topic: 'pets', contentHash },
}]
const writer = await createStore({ dbPath })
try {
  console.log(await writer.syncDocuments({
    collection, documents, indexMetadata: { generation: 'v1' },
  }))
  const result = await writer.embed({ collection })
  if (result.errors) console.warn(result.failures)
} finally {
  await writer.close()
}

const reader = await createStore({ dbPath, readOnly: true })
try {
  const query = 'canine medical care'
  const filter: MetadataFilter = { operator: 'and', operands: [
    { field: 'topic', operator: 'eq', value: 'pets' },
    { field: 'contentHash', operator: 'eq', value: contentHash },
  ] }
  console.log(await reader.getIndexMetadata({ collection }))
  const health = await reader.getVectorHealth({ collection })
  const hits = !health.activeDocuments ? [] : health.ready
    ? await reader.search({ query, collection, filter })
    : await reader.searchLex(query, { collection, filter })
  for (const hit of hits) {
    const path = 'file' in hit ? hit.file : hit.filepath
    console.log(path, hit.metadata?.contentHash, hit.score, await reader.get(path))
  }
} finally {
  await reader.close()
}
```

### Publication and identity

- `documents` accepts an iterable or async iterable. `[]` deactivates every path in this collection. To abandon an incomplete enumeration, **throw or abort** rather than returning early. Input is staged in a SQLite TEMP table before taking the index embed lock. One write transaction publishes document changes, FTS, metadata and the optional `indexMetadata` object. A failed iteration, validation, cancellation before commit or failed transaction leaves the previous snapshot intact. Retry `EmbedLockBusyError` after the other writer finishes. No transaction spans model calls.
- `indexMetadata` is an opaque JSON object, replaced in full when supplied and retained when omitted. Object key order is ignored recursively; array order matters. `getIndexMetadata({ collection })` returns `null` if unset. An empty collection retains its registration and metadata. A new generation does **not** certify vector readiness.
- Paths are unique, case-sensitive POSIX relative paths, not filesystem names to resolve. Hidden paths and `build`, `dist`, `vendor` are accepted. Empty segments, `.`/`..`, drive prefixes, backslashes, `?`, line breaks, NUL, trailing whitespace and `:line` numeric suffixes are rejected. Supply nonblank text; `title` defaults to the extracted title. Omitted document metadata means `{}`. [Metadata types and limits](./metadata.md) apply. An invalid document rejects the entire snapshot; no scanner size cutoff is applied.
- `total = added + updated + unchanged` counts active logical paths after commit. `removed` counts previously active paths now absent. Changing just display title or metadata counts as `updated` but reuses embeddings. Identical bodies share a hash; use `qmd://collection/path` (`file` on Hybrid, `filepath` on lexical/vector results), **not** `docid`, as identity. Any host digest is ordinary metadata.
- `listCollections()` includes these collections with empty filesystem path and pattern. `update()` only scans file collections. Explicit scans, file registration or renames conflicting with external ownership fail. Use `renameCollection` or `removeCollection` for explicit lifecycle changes.

### Read-only connections

`readOnly: true` uses native read-only SQLite on Node and Bun. It never creates, migrates, repairs or synchronizes the index from config. Existing inference cache entries can be read; misses run inference without persisting or evicting results. Writable SDK operations reject before consuming input. Opening, reading status and BM25 do not load models. Model files are separate: pre-stage all models for offline use, or inject `llm` and dispose it yourself after closing every store.

Keep the live database and its WAL together. SQLite can manage `-wal` and `-shm` in a writable directory. In a read-only directory, provide existing readable sidecars for a WAL database. There is no immutable or writable fallback. Separate SDK calls can observe different commits. Hybrid checks a database-wide index revision before and after retrieval. If a qmde writer commits an index change during the query, retry `INDEX_CHANGED` with a fresh health check. Cache writes, rolled-back transactions and unchanged snapshots do not advance this revision.

Upgrade all writers together. Older writers do not advance the revision. Each committed embedding batch can require a retry, so check health after long rebuilds finish.

`IndexError.code`: `INVALID_DOCUMENTS`, `COLLECTION_CONFLICT`, `INDEX_MISSING`, `INDEX_INCOMPATIBLE` (schema or vector space), `READ_ONLY_UNAVAILABLE`, `READ_ONLY`, `INDEX_CHANGED`. Iterator, abort and driver failures may also propagate directly.

### Vector readiness and upgrades

`getVectorHealth({ collection?, model?, chunkStrategy? })` checks a single read snapshot. Omit `collection` for the whole index. Defaults are the Store's embedding model and the recorded strategy; overrides inspect compatibility without changing the database. `search()`'s `chunkStrategy` controls passage selection, not the stored embedding configuration.

- `activeDocuments = indexedDocuments + pendingDocuments + incompleteDocuments`. All counts, including `indexedChunks` and `expectedChunks`, are **per path**. Pending means zero valid chunks, incomplete means some valid chunks but no proof of completeness. `expectedChunks` is `null` if any expected count is unverified.
- `readable` requires an actual sqlite-vec probe. `ready` requires a nonempty, readable, fully covered scope. Reasons: `empty`, `unreadable`, `unknown_coverage`, `missing_chunks`, `incompatible`, `inconsistent_rows` (extra rows; rebuild with `embed({ force: true })` across the whole database). This checks chunk sequences, model/format compatibility, partition mappings and physical vector presence and dimensions, not model availability or numeric equivalence to a fresh embedding. It reads index records per chunk, without model inference, source reads or re-chunking. For large indexes check at publication boundaries, not necessarily on every request.
- The `modelFingerprint` is the target configuration digest (or `null` without known dimensions/configuration). It covers the model ID, available local file size/mtime or configured remote identity/revision, vector dimension, query/document formats and chunking contract. Cold checks resolve cached model URIs with downloads disabled. Pin immutable models: metadata is not a checksum of GGUF bytes. Changing expansion or reranking alone does not invalidate embeddings.
- Shared content uses the smallest active path across collections to derive embedding title and syntax. Moves with the same extension and extracted title reuse vectors without re-reading document bodies. A change to the extension or filename-derived title makes that hash pending. Its old vectors are skipped, not the rest of the search. Lexical matches remain eligible. Run `embed()` to restore vector coverage.
- `embed()` and `getVectorHealth()` treat only an omitted or `undefined` collection as the whole database. Empty or blank names are rejected even with `force`. Embedding inherits the stored chunk strategy (initially `regex`). A scoped run cannot change the database configuration while other collections have indexed content. Switch models or strategies with a whole-index run, using `force: true` for a dimension change. The new configuration commits with the first stored vector, not the dimension probe. A failed rebuild can still leave incomplete coverage; check health again.
- Open older indexes **writable first**, then run `await writer.embed()` or `qmde embed` to replace unverified vectors. Both use the same coverage checks. Select the model on `createLlm` or `config.models.embed`, not by relabeling vectors in `embed`. SDK vector and Hybrid searches reject incompatible spaces with `INDEX_INCOMPATIBLE` (HTTP 409 for REST `/query` and `/search`). BM25 remains available. `getStatus().hasVectorIndex` and `getIndexHealth()` retain their older, weaker meanings. Even if `needsEmbedding` is zero, check `getVectorHealth()` before assuming readiness.

## Search

The unified `search()` method handles both natural-language queries (with automatic VH-SFT expansion + Soft-MSM BM25 + Vector + Rank Fusion reranking) and pre-expanded structured queries:

```typescript
// Simple query — full hybrid pipeline
const results = await store.search({ query: 'authentication flow' })

// With options
const results2 = await store.search({
  query: 'rate limiting',
  intent: 'API throttling and abuse prevention',
  collection: 'docs',
  limit: 5,
  minScore: 0.3,
  explain: true,
})

// Pre-expanded structured queries — skip auto-expansion, control each sub-query
const results3 = await store.search({
  queries: [
    { type: 'lex', query: '"connection pool" timeout -redis' },
    { type: 'vec', query: 'why do database connections time out under load' },
  ],
  collections: ['docs', 'notes'],
})

// Skip LLM reranking for faster RRF-only results
const fast = await store.search({ query: 'auth', rerank: false })

// Metadata filter — every returned result satisfies it (also available on
// searchLex() and searchVector()); results expose indexed metadata via r.metadata.
// See docs/guides/metadata.md for the full predicate AST.
const published = await store.search({
  query: 'authentication flow',
  filter: {
    operator: 'and',
    operands: [
      { field: 'topics', operator: 'all', value: ['typescript'] },
      { field: 'status', operator: 'ne', value: 'draft' },
    ],
  },
})
```

### Detecting a missing vector branch

For structured `queries` with at least one `vec` or `hyde` clause, set
`requireVectors: true` to reject instead of silently returning a lexical-only
fusion. `NO_VECTORS` means the requested collection, filter and path scope
has no active indexed vector rows; this check runs before query inference.
`EMBEDDING_FAILED` means a requested query embedding was missing or empty.
Other failures (including `INDEX_INCOMPATIBLE` and cancellation) still reject.
Partial coverage is allowed. This is not a full `getVectorHealth()` check or
a guarantee that a vector hit survives the final ranking and score cutoff.
Omitting the option preserves best-effort search.

If exact lexical fallback is required, call `searchLex()` with the original
scope and limit after a recoverable failure. A single fused lexical list has
different scores and a different candidate cap. Handle `searchLex()` errors
separately from empty results.

Use `createLlm({ models: { embed: localPath }, logErrors: false })` and pass
the instance to `createStore({ dbPath, llm })` to suppress caught LLM exception
details and the native llama logger for that instance. The default is `true`.
This does not sanitize errors returned to the caller, progress warnings or
independent output from third-party code.

### Direct Backend Access

```typescript
// Soft-MSM BM25 keyword search (fast, no LLM)
const lexResults = await store.searchLex('auth middleware', { limit: 10 })

// Vector similarity search (embedding model only, no reranking)
const vecResults = await store.searchVector('how users log in', { limit: 10 })

// Manual VH-SFT query expansion for full control
const expanded = await store.expandQuery('auth flow', { intent: 'user login' })
const results4 = await store.search({ queries: expanded })
```

## Retrieval

```typescript
// Get a document by path or 6-char docid
const doc = await store.get('docs/readme.md')
const byId = await store.get('#abc123')

if (!('error' in doc)) {
  console.log(doc.title, doc.displayPath, doc.context)
}

// Get a line slice of a document body
const body = await store.getDocumentBody('docs/readme.md', {
  fromLine: 50,
  maxLines: 100,
})

// Batch retrieve by glob or comma-separated list
const { docs, errors } = await store.multiGet('docs/**/*.md', {
  maxBytes: 20480,
})
```

## Collections

```typescript
// Add a collection
await store.addCollection('myapp', {
  path: '/src/myapp',
  pattern: '**/*.ts',
  ignore: ['node_modules/**', '*.test.ts'],
})

// List collections with document stats
const collections = await store.listCollections()
// => [{ name, pwd, glob_pattern, doc_count, active_count, last_modified, includeByDefault }]

// Names of collections searched when no collection filter is passed
const defaults = await store.getDefaultCollectionNames()

// Remove or rename
await store.removeCollection('myapp')
await store.renameCollection('old-name', 'new-name')
```

## Context

Context attaches descriptive metadata to virtual paths, improving retrieval relevance and giving downstream LLMs tree-scoped context alongside every hit:

```typescript
// Add context for a path prefix within a collection
await store.addContext('docs', '/api', 'REST API reference documentation')

// Set global context (applies to all collections)
await store.setGlobalContext('Internal engineering documentation')

// List all contexts
const contexts = await store.listContexts()
// => [{ collection, path, context }]

// Remove context
await store.removeContext('docs', '/api')
await store.setGlobalContext(undefined) // clear global context
```

## Metadata Discovery

Inspect indexed frontmatter metadata keys, types, and value distributions without re-indexing (see [Metadata Filtering & Discovery](metadata.md) for the full schema):

```typescript
const discovery = await store.listMetadata({
  collection: 'notes',
  match: { field: 'key', operator: 'eq', value: 'topics' },
  valueLimit: 5,
})
// discovery.documents, discovery.totalKeys, discovery.remainingKeys
// discovery.keys[0].types[0] => { type, multiValued, documents, distinctValues, values, remainingValues, range?, collections }

// Narrow counts to documents matching a metadata filter
const published = await store.listMetadata({
  collection: 'notes',
  filter: { field: 'status', operator: 'eq', value: 'published' },
})
```

## Indexing & Embedding

```typescript
// Re-index collections by scanning the filesystem
const result = await store.update({
  collections: ['docs'], // optional — defaults to all
  onProgress: ({ collection, file, current, total }) => {
    console.log(`[${collection}] ${current}/${total} ${file}`)
  },
})
// => { collections, indexed, updated, unchanged, removed, needsEmbedding }

// Generate vector embeddings
const embedResult = await store.embed({
  force: false,          // true to re-embed all chunks
  chunkStrategy: 'auto', // Omit to reuse the stored strategy (initially 'regex')
  onProgress: ({ current, total, collection }) => {
    console.log(`[${collection}] Embedding ${current}/${total}`)
  },
})
```

## Types & Utility Exports

```typescript
import type {
  QMDStore,            // Store interface
  SearchOptions,       // Options for search()
  LexSearchOptions,    // Options for searchLex()
  VectorSearchOptions, // Options for searchVector()
  HybridQueryResult,   // Hybrid search result (score, snippet, context, metadata)
  SearchResult,        // Result from searchLex() / searchVector()
  ExpandedQuery,       // Typed sub-query { type: 'lex' | 'vec' | 'hyde', query }
  DocumentResult,      // Document metadata + body
  DocumentNotFound,    // Error with similarFiles suggestions
  MultiGetResult,      // Batch retrieval result
  UpdateProgress,      // Progress callback info for update()
  UpdateResult,        // Aggregated update result
  EmbedProgress,       // Progress callback info for embed()
  EmbedResult,         // Embedding result
  StoreOptions,        // createStore() options
  CollectionConfig,    // Inline collection config shape
  IndexStatus,         // From getStatus()
  IndexHealthInfo,     // From getIndexHealth()
  IndexDocument, SyncDocumentsOptions, SyncDocumentsResult,
  VectorHealthOptions, VectorHealth, IndexErrorCode,
} from '@bingshuoguo/qmde'
```

```typescript
import {
  extractSnippet,              // Extract a relevant snippet from text
  addLineNumbers,              // Prefix lines with 1-based line numbers
  DEFAULT_MULTI_GET_MAX_BYTES, // Default max file size for multiGet (64KB)
  Maintenance,                 // Database maintenance operations
} from '@bingshuoguo/qmde'
```

## Lifecycle

```typescript
// Dispose loaded LLM contexts/models and close the SQLite connection
await store.close()
```

Each store owns its configuration source. `close()` rejects new SDK operations
and waits for admitted operations before closing the database, so a stuck
operation can delay shutdown indefinitely. Access through `store.internal`
bypasses this lifecycle.

`store.embed()` and the CLI share an exclusive per-index lock. A concurrent SDK
call rejects with `EmbedLockBusyError`; the CLI reports that embedding is busy.

Search calls accept an `AbortSignal` (`signal`) that cancels remote embedding
and rerank stages; local inference already running may finish first.
