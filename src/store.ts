/**
 * QMD Store - Core data access and retrieval functions
 *
 * This module provides all database operations, search functions, and document
 * retrieval for QMD. It returns raw data structures that can be formatted by
 * CLI or MCP consumers.
 *
 * Usage:
 *   const store = createStore("/path/to/db.sqlite");
 *   // or use default path:
 *   const store = createStore();
 */

import { openDatabase } from "./storage/db.js";
// The embed lock is the one crash-safe cross-process domain for embedding this
// index; store.ts is where every embed entry point (SDK, CLI, direct calls)
// funnels through, so it joins that domain here rather than in each caller.
import {
  inspectDocumentsFtsSchema,
  rebuildDocumentFTS,
  supportsContentlessDelete,
  _setFtsRebuildBeforePublishHookForTesting,
  type FtsSchemaInfo,
} from "./storage/fts-index.js";
import {
  FTS_BM25_WEIGHTS_SQL,
  buildFTS5Query,
  normalizeBm25Score,
  parseFTS5Query,
  sanitizeFTS5Term,
} from "./retrieval/fts-query.js";
import {
  type TokenChunk,
} from "./indexing/chunker.js";
import type { Database } from "./storage/db.js";
// Note: node:path resolve is not imported — we export our own cross-platform resolve()
import { parseVirtualPath, buildVirtualPath, isVirtualPath } from "./core/paths.js";
import {
  LlamaCpp,
  type ILLMSession,
} from "./runtime/llm.js";
import { type MetadataFilter } from "./core/metadata-filter.js";
import { DEFAULT_EMBED_MODEL_URI, DEFAULT_RERANK_MODEL_URI, DEFAULT_GENERATE_MODEL_URI } from "./core/model-presets.js";
import {
  estimateCharsPerToken,
} from "./core/text.js";
import {
  type SearchResult,
  type ExpandedQuery,
  type DocumentResult,
  type DocumentLookupError,
  type MultiGetResult,
} from "./core/results.js";
import {
  formatQueryForEmbedding,
  formatDocForEmbedding,
  CHUNKER_VERSION,
  CHUNK_HEADER_VERSION,
} from "./core/embedding-contract.js";
import { type CreateStoreOptions, getDefaultDbPath, initializeDatabase, ensureVecTableInternal } from "./storage/schema.js";
import {
  type IndexHealthInfo,
  type IndexStatus,
  type IndexStatusSummary,
  getHashesNeedingEmbedding,
  getIndexHealth,
  getStatus,
  getStatusSummary,
} from "./storage/health.js";
import {
  getCacheKey,
  getCachedResult,
  setCachedResult,
  clearCache,
} from "./storage/cache.js";
import {
  findOrMigrateLegacyDocument,
  deactivateDocument,
  updateDocumentTitle,
  insertContent,
  updateDocument,
  insertDocument,
  getActiveDocumentPaths,
  findActiveDocument,
} from "./storage/documents.js";
import {
  getCollectionByName,
  resolveVirtualPath,
  toVirtualPath,
} from "./storage/collections.js";
import {
  cleanupOrphanedContent,
  deleteLLMCache,
  deleteInactiveDocuments,
  cleanupOrphanedVectors,
  vacuumDatabase,
} from "./storage/maintenance.js";
import {
  insertEmbedding,
  getHashesForEmbedding,
} from "./storage/vectors.js";
import {
  getContextForFile,
  getContextForPath,
  getCollectionsWithoutContext,
  getTopLevelPathsWithoutContext,
} from "./storage/contexts.js";
import {
  getLlm,
} from "./runtime/llm-holder.js";
import { clearAllEmbeddings } from "./indexing/embed.js";
import { searchFTS } from "./retrieval/fts-search.js";
import { searchVec } from "./retrieval/vector-search.js";
import { expandQuery, deleteExpansionCacheEntry } from "./retrieval/expansion.js";
import { rerank } from "./retrieval/rerank.js";
import {
  findDocument,
  getDocumentBody,
  findDocuments,
  findSimilarFiles,
  matchFilesByGlob,
  findDocumentByDocid,
} from "./retrieval/lookup.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { STRONG_SIGNAL_MIN_SCORE, STRONG_SIGNAL_MIN_GAP, RERANK_CANDIDATE_LIMIT, executeHybridRetrieval, hybridQuery, retrieveForBenchmark, vectorSearchQuery, structuredSearch, type SearchHooks, type HybridQueryOptions, type HybridQueryResult, type ExecuteHybridRetrievalOptions, type BenchmarkRetrievalOptions, type VectorSearchOptions, type VectorSearchResult, type StructuredSearchOptions } from "./retrieval/hybrid.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { INTENT_WEIGHT_SNIPPET, INTENT_WEIGHT_CHUNK, extractIntentTerms, extractSnippet, addLineNumbers, type SnippetResult } from "./retrieval/snippet.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { DEFAULT_MULTI_GET_MAX_BYTES, normalizeDocid, isDocid, findDocumentByDocid, findSimilarFiles, matchFilesByGlob, findDocument, getDocumentBody, resolveCommaListName, findDocuments, type CommaListMatch, type CommaListResolve } from "./retrieval/lookup.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { reciprocalRankFusion, buildRrfTrace, getHybridRrfWeights, type RankedListMeta } from "./retrieval/fusion.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { rerank } from "./retrieval/rerank.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { expandQuery, deleteExpansionCacheEntry } from "./retrieval/expansion.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { searchVec } from "./retrieval/vector-search.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { validateSemanticQuery, validateLexQuery, searchFTS, type CollectionScope } from "./retrieval/fts-search.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { DEFAULT_EMBED_MAX_DOCS_PER_BATCH, DEFAULT_EMBED_MAX_BATCH_BYTES, DEFAULT_EMBED_MAX_DURATION_MS, EmbedLockBusyError, generateEmbeddings, maybeAdoptLegacyEmbeddingFingerprint, clearAllEmbeddings, type EmbedFailure, type EmbedProgress, type EmbedResult, type EmbedOptions, type LegacyFingerprintAdoptionResult } from "./indexing/embed.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { REINDEX_MAX_FILE_SIZE, reindexCollection } from "./indexing/reindex.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { chunkDocumentByTokens } from "./indexing/chunker.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { BREAK_PATTERNS, scanBreakPoints, findCodeFences, isInsideCodeFence, findBestCutoff, mergeBreakPoints, chunkDocumentWithBreakPoints, chunkDocument, chunkDocumentAsync, type BreakPoint, type CodeFenceRegion, type ChunkStrategy } from "./indexing/chunker-legacy.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { scanWriteBatch, type ReindexProgress, type ReindexSkippedFile, type ReindexResult } from "./indexing/write-batch.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { splitGlobMask } from "./core/paths.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { STATUS_METADATA_KEY_LIMIT, getEmbeddingVectorSamples, getHashesNeedingEmbedding, getIndexHealth, getStatus, getStatusSummary, type CollectionInfo, type IndexStatus, type IndexStatusSummary, type EmbeddingVectorSample, type IndexHealthInfo } from "./storage/health.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { countActiveDocuments, countContentVectors, getLatestDocumentModifiedAt, getDocumentHash, getDocumentContent, countDocumentsInCollection, listDocumentsWithMeta, getSqliteVersion, getVecVersion, getEmbeddingFingerprintGroups, escapeLikePattern } from "./storage/queries.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { getContextForPath, getContextForFile, insertContext, deleteContext, deleteGlobalContexts, listPathContexts, getCollectionsWithoutContext, getTopLevelPathsWithoutContext } from "./storage/contexts.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { deleteLLMCache, deleteInactiveDocuments, cleanupOrphanedContent, countOrphanedContent, countOrphanedVectors, cleanupOrphanedVectors, vectorTableLayout, repackVectors, vacuumDatabase, optimizeDocumentsFts, previewCleanup, runCleanup, type VectorTableLayout, type CleanupStats, type CleanupHooks } from "./storage/maintenance.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { getCacheKey, getCachedResult, setCachedResult, clearCache, type CacheKeyBody } from "./storage/cache.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { hashContentSync, hashContent, extractTitle, insertContent, insertDocument, findActiveDocument, findOrMigrateLegacyDocument, updateDocumentTitle, updateDocument, deactivateDocument, getActiveDocumentPaths } from "./storage/documents.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { resolveVirtualPath, toVirtualPath, getStoreCollections, getStoreCollection, getStoreGlobalContext, getStoreContexts, upsertStoreCollection, deleteStoreCollection, renameStoreCollection, updateStoreContext, removeStoreContext, setStoreGlobalContext, invalidateConfigHash, syncConfigToDb, getCollectionByName, listCollections, hasCollectionIndexState, assertRenameTargetAvailable, removeCollection, renameCollection, reconcilePublishedRename, getAllCollections } from "./storage/collections.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { getHashesForEmbedding, VECTOR_COPY_BATCH_ROWS, copyVectorsToNewCollections, insertEmbedding } from "./storage/vectors.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { enableProductionMode, _resetProductionModeForTesting, getDefaultDbPath, verifySqliteVecLoaded, normalizeCjkForFTS, rebuildFTSForCjkNormalization, isSqliteVecAvailable, type CreateStoreOptions } from "./storage/schema.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS, CHUNK_WINDOW_TOKENS, CHUNK_WINDOW_CHARS, getEmbeddingFingerprint } from "./core/embedding-contract.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { handelize } from "./core/paths.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { type RRFContributionTrace, type RRFScoreTrace, type HybridQueryExplain } from "./core/explain.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { getDocid, type ExpandedQuery, type DocumentResult, type SearchResult, type RankedResult, type DocumentNotFound, type DocumentExcludedByIgnore, type DocumentLookupError, type MultiGetResult } from "./core/results.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { homedir, isAbsolutePath, normalizePathSeparators, getRelativePathFromPrefix, resolve, getPwd, getRealPath, isPathInsideDir, normalizeVirtualPath, parseVirtualPath, buildVirtualPath, isVirtualPath, type VirtualPath } from "./core/paths.js";

// =============================================================================
// Configuration
// =============================================================================

export const DEFAULT_EMBED_MODEL = DEFAULT_EMBED_MODEL_URI;
export const DEFAULT_RERANK_MODEL = DEFAULT_RERANK_MODEL_URI;
export const DEFAULT_QUERY_MODEL = DEFAULT_GENERATE_MODEL_URI;
export const DEFAULT_GLOB = "**/*.md";


 // 64KB



 // 64MB
 // 30 minutes; see EmbedOptions.maxDurationMs


  // 135 tokens (15% overlap)
  // 3600 chars
  // 540 chars

  // 800 chars

export { CHUNKER_VERSION, CHUNK_HEADER_VERSION, estimateCharsPerToken, type TokenChunk };



// =============================================================================
// Smart Chunking - Break Point Detection
// =============================================================================


// =============================================================================
// Chunk Strategy
// =============================================================================



// =============================================================================
// Production mode & default database path
// =============================================================================


// =============================================================================
// Virtual Path Utilities (qmd://)
// =============================================================================


// =============================================================================
// Database initialization
// =============================================================================



export {
  _setFtsRebuildBeforePublishHookForTesting,
  rebuildDocumentFTS,
  inspectDocumentsFtsSchema,
  supportsContentlessDelete,
  type FtsSchemaInfo,
};


// =============================================================================
// Store Collections — DB accessor functions
// =============================================================================


// =============================================================================
// Store Factory
// =============================================================================

export type Store = {
  db: Database;
  dbPath: string;
  /** Optional LlamaCpp instance for this store (overrides the global singleton) */
  llm?: LlamaCpp;
  close: () => void;
  ensureVecTable: (dimensions: number) => void;

  // Index health
  getHashesNeedingEmbedding: (model?: string) => number;
  getIndexHealth: (model?: string) => IndexHealthInfo;
  getStatus: (model?: string) => IndexStatus;
  getStatusSummary: (model?: string) => IndexStatusSummary;

  // Caching
  getCacheKey: typeof getCacheKey;
  getCachedResult: (cacheKey: string) => string | null;
  setCachedResult: (cacheKey: string, result: string) => void;
  clearCache: () => void;

  // Cleanup and maintenance
  deleteLLMCache: () => number;
  deleteInactiveDocuments: () => number;
  cleanupOrphanedContent: () => number;
  cleanupOrphanedVectors: () => number;
  vacuumDatabase: () => void;

  // Context
  getContextForFile: (filepath: string) => string | null;
  getContextForPath: (collectionName: string, path: string) => string | null;
  getCollectionByName: (name: string) => { name: string; pwd: string; glob_pattern: string } | null;
  getCollectionsWithoutContext: () => { name: string; pwd: string; doc_count: number }[];
  getTopLevelPathsWithoutContext: (collectionName: string) => string[];

  // Virtual paths
  parseVirtualPath: typeof parseVirtualPath;
  buildVirtualPath: typeof buildVirtualPath;
  isVirtualPath: typeof isVirtualPath;
  resolveVirtualPath: (virtualPath: string) => string | null;
  toVirtualPath: (absolutePath: string) => string | null;

  // Search
  searchFTS: (query: string, limit?: number, collectionName?: string | readonly string[], filter?: MetadataFilter) => SearchResult[];
  searchVec: (query: string, model: string, limit?: number, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], filter?: MetadataFilter) => Promise<SearchResult[]>;

  // Query expansion & reranking
  expandQuery: (query: string, model?: string) => Promise<ExpandedQuery[]>;
  /** Drop the cached expansion for a query so the next call regenerates. */
  invalidateExpansionCache: (query: string) => void;
  rerank: (query: string, documents: { file: string; text: string }[], model?: string, intent?: string, signal?: AbortSignal) => Promise<{ file: string; score: number }[]>;

  // Document retrieval
  findDocument: (filename: string, options?: { includeBody?: boolean }) => DocumentResult | DocumentLookupError;
  getDocumentBody: (doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number) => string | null;
  findDocuments: (pattern: string, options?: { includeBody?: boolean; maxBytes?: number }) => { docs: MultiGetResult[]; errors: string[] };

  // Fuzzy matching and docid lookup
  findSimilarFiles: (query: string, maxDistance?: number, limit?: number) => string[];
  matchFilesByGlob: (pattern: string) => { filepath: string; displayPath: string; bodyLength: number }[];
  findDocumentByDocid: (docid: string) => { filepath: string; hash: string } | null;

  // Document indexing operations
  insertContent: (hash: string, content: string, createdAt: string) => void;
  insertDocument: (collectionName: string, path: string, title: string, hash: string, createdAt: string, modifiedAt: string) => number;
  findActiveDocument: (collectionName: string, path: string) => { id: number; hash: string; title: string } | null;
  findOrMigrateLegacyDocument: (collectionName: string, path: string) => { id: number; hash: string; title: string } | null;
  updateDocumentTitle: (documentId: number, title: string, modifiedAt: string) => void;
  updateDocument: (documentId: number, title: string, hash: string, modifiedAt: string) => void;
  deactivateDocument: (collectionName: string, path: string) => void;
  getActiveDocumentPaths: (collectionName: string) => string[];

  // Vector/embedding operations
  getHashesForEmbedding: () => { hash: string; body: string; path: string }[];
  clearAllEmbeddings: () => void;
  insertEmbedding: (hash: string, seq: number, pos: number, embedding: Float32Array, model: string, embeddedAt: string, totalChunks?: number, fingerprint?: string) => void;
};

// =============================================================================
// Reindex & Embed — pure-logic functions for SDK and CLI
// =============================================================================


 // 10MB



/**
 * Create a new store instance with the given database path.
 * If no path is provided, uses the default path (~/.cache/qmd/index.sqlite).
 *
 * @param dbPath - Path to the SQLite database file
 * @returns Store instance with all methods bound to the database
 */
export function createStore(dbPath?: string, options?: CreateStoreOptions): Store {
  const resolvedPath = dbPath || getDefaultDbPath();
  const db = openDatabase(resolvedPath);
  initializeDatabase(db, options);

  const store: Store = {
    db,
    dbPath: resolvedPath,
    close: () => db.close(),
    ensureVecTable: (dimensions: number) => ensureVecTableInternal(db, dimensions),

    // Index health
    getHashesNeedingEmbedding: (model?: string) => getHashesNeedingEmbedding(db, undefined, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),
    getIndexHealth: (model?: string) => getIndexHealth(db, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),
    getStatus: (model?: string) => getStatus(db, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),
    getStatusSummary: (model?: string) => getStatusSummary(db, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),

    // Caching
    getCacheKey,
    getCachedResult: (cacheKey: string) => getCachedResult(db, cacheKey),
    setCachedResult: (cacheKey: string, result: string) => setCachedResult(db, cacheKey, result),
    clearCache: () => clearCache(db),

    // Cleanup and maintenance
    deleteLLMCache: () => deleteLLMCache(db),
    deleteInactiveDocuments: () => deleteInactiveDocuments(db),
    cleanupOrphanedContent: () => cleanupOrphanedContent(db),
    cleanupOrphanedVectors: () => cleanupOrphanedVectors(db),
    vacuumDatabase: () => vacuumDatabase(db),

    // Context
    getContextForFile: (filepath: string) => getContextForFile(db, filepath),
    getContextForPath: (collectionName: string, path: string) => getContextForPath(db, collectionName, path),
    getCollectionByName: (name: string) => getCollectionByName(db, name),
    getCollectionsWithoutContext: () => getCollectionsWithoutContext(db),
    getTopLevelPathsWithoutContext: (collectionName: string) => getTopLevelPathsWithoutContext(db, collectionName),

    // Virtual paths
    parseVirtualPath,
    buildVirtualPath,
    isVirtualPath,
    resolveVirtualPath: (virtualPath: string) => resolveVirtualPath(db, virtualPath),
    toVirtualPath: (absolutePath: string) => toVirtualPath(db, absolutePath),

    // Search
    searchFTS: (query: string, limit?: number, collectionName?: string | readonly string[], filter?: MetadataFilter) => searchFTS(db, query, limit, collectionName, filter),
    searchVec: (query: string, model: string, limit?: number, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], filter?: MetadataFilter) => searchVec(db, query, model, limit, collectionName, session, precomputedEmbedding, getLlm(store), filter),

    // Query expansion & reranking
    expandQuery: (query: string, model?: string) => expandQuery(query, model ?? store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL, db, store.llm),
    invalidateExpansionCache: (query: string) => deleteExpansionCacheEntry(db, query, store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL),
    rerank: (query: string, documents: { file: string; text: string }[], model?: string, intent?: string, signal?: AbortSignal) => {
      // Cache keys must use the resolved rerank model (store.llm or the global
      // singleton from models.rerank). Falling back to DEFAULT_RERANK_MODEL when
      // store.llm is unset made keys stable across config swaps (#764).
      const llm = getLlm(store);
      return rerank(query, documents, model ?? llm.rerankModelName ?? DEFAULT_RERANK_MODEL, db, intent, llm, signal);
    },

    // Document retrieval
    findDocument: (filename: string, options?: { includeBody?: boolean }) => findDocument(db, filename, options),
    getDocumentBody: (doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number) => getDocumentBody(db, doc, fromLine, maxLines),
    findDocuments: (pattern: string, options?: { includeBody?: boolean; maxBytes?: number }) => findDocuments(db, pattern, options),

    // Fuzzy matching and docid lookup
    findSimilarFiles: (query: string, maxDistance?: number, limit?: number) => findSimilarFiles(db, query, maxDistance, limit),
    matchFilesByGlob: (pattern: string) => matchFilesByGlob(db, pattern),
    findDocumentByDocid: (docid: string) => findDocumentByDocid(db, docid),

    // Document indexing operations
    insertContent: (hash: string, content: string, createdAt: string) => insertContent(db, hash, content, createdAt),
    insertDocument: (collectionName: string, path: string, title: string, hash: string, createdAt: string, modifiedAt: string) => insertDocument(db, collectionName, path, title, hash, createdAt, modifiedAt),
    findActiveDocument: (collectionName: string, path: string) => findActiveDocument(db, collectionName, path),
    findOrMigrateLegacyDocument: (collectionName: string, path: string) => findOrMigrateLegacyDocument(db, collectionName, path),
    updateDocumentTitle: (documentId: number, title: string, modifiedAt: string) => updateDocumentTitle(db, documentId, title, modifiedAt),
    updateDocument: (documentId: number, title: string, hash: string, modifiedAt: string) => updateDocument(db, documentId, title, hash, modifiedAt),
    deactivateDocument: (collectionName: string, path: string) => deactivateDocument(db, collectionName, path),
    getActiveDocumentPaths: (collectionName: string) => getActiveDocumentPaths(db, collectionName),

    // Vector/embedding operations
    getHashesForEmbedding: () => getHashesForEmbedding(db),
    clearAllEmbeddings: () => clearAllEmbeddings(db),
    insertEmbedding: (hash: string, seq: number, pos: number, embedding: Float32Array, model: string, embeddedAt: string, totalChunks?: number, fingerprint?: string) => insertEmbedding(db, hash, seq, pos, embedding, model, embeddedAt, totalChunks, fingerprint),
  };

  return store;
}


// =============================================================================
// Index health
// =============================================================================



// =============================================================================
// Caching
// =============================================================================


// =============================================================================
// Cleanup and maintenance operations
// =============================================================================


// =============================================================================
// Document helpers
// =============================================================================


// =============================================================================
// Document indexing operations
// =============================================================================


export { formatQueryForEmbedding, formatDocForEmbedding };



// =============================================================================
// Fuzzy matching
// =============================================================================


// =============================================================================
// Narrow query helpers (sunk verbatim from src/cli/qmd.ts)
// =============================================================================
// One function per SQL statement (spec docs/specs/qmd-cli-sql-ownership.md D4).
// Internal store helpers — NOT re-exported from src/index.ts, NOT on the store
// object's public interface (D6). Do not consolidate; each mirrors exactly the
// SQL the CLI used to run inline so the relocation is behavior-preserving.


// =============================================================================
// Context
// =============================================================================


// =============================================================================
// Context Management Operations
// =============================================================================


// =============================================================================
// FTS Search
// =============================================================================

export { sanitizeFTS5Term, buildFTS5Query };


// =============================================================================
// Vector Search
// =============================================================================


// =============================================================================
// Embeddings
// =============================================================================


// =============================================================================
// Query expansion
// =============================================================================


// =============================================================================
// Reranking
// =============================================================================


// =============================================================================
// Reciprocal Rank Fusion
// =============================================================================


// =============================================================================
// Document retrieval
// =============================================================================


// =============================================================================
// Status
// =============================================================================


// =============================================================================
// Snippet extraction
// =============================================================================


// =============================================================================
// Shared helpers (used by both CLI and MCP)
// =============================================================================


// =============================================================================
// Shared search orchestration
//
// hybridQuery() and vectorSearchQuery() are standalone functions (not Store
// methods) because they are orchestration over primitives — same rationale as
// reciprocalRankFusion(). They take a Store as first argument so both CLI
// and MCP can share the identical pipeline.
// =============================================================================


// =============================================================================
// Structured search — pre-expanded queries from LLM
// =============================================================================


