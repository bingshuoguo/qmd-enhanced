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

`createStore()` requires an explicit `dbPath` — no global defaults are assumed, so it is safe to embed in any application without side effects. Three configuration modes are supported:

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
  chunkStrategy: 'auto', // 'regex' (default) or 'auto' (AST for TS/JS/Py/Go/Rs)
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
