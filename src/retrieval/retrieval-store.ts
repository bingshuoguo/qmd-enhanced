/**
 * The parts of a Store that hybrid / structured / vector-only retrieval use.
 * Any Store satisfies it; retrieval/ depends on this shape instead of
 * importing store.ts.
 */

import type { Database } from "../storage/db.js";
import type { LlamaCpp, ILLMSession } from "../runtime/llm.js";
import type { MetadataFilter } from "../core/metadata-filter.js";
import type { ExpandedQuery, SearchResult } from "../core/results.js";

export type RetrievalStore = {
  db: Database;
  llm?: LlamaCpp;
  getContextForFile: (filepath: string) => string | null;
  searchFTS: (query: string, limit?: number, collectionName?: string | readonly string[], filter?: MetadataFilter, pathPrefix?: string) => SearchResult[];
  searchVec: (query: string, model: string, limit?: number, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], filter?: MetadataFilter, pathPrefix?: string) => Promise<SearchResult[]>;
  expandQuery: (query: string, model?: string) => Promise<ExpandedQuery[]>;
  invalidateExpansionCache: (query: string) => void;
  rerank: (query: string, documents: { file: string; text: string }[], model?: string, intent?: string, signal?: AbortSignal) => Promise<{ file: string; score: number }[]>;
};
