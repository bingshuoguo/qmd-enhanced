/**
 * Rerank types shared by the local LlamaCpp reranker (llm.ts) and the remote
 * JEV reranker (jev.ts). Kept separate so neither module imports the other
 * for types.
 */

/**
 * Rerank result for a single document
 */
export type RerankDocumentResult = {
  file: string;
  score: number;
  index: number;
};

/**
 * Batch rerank result
 */
export type RerankResult = {
  results: RerankDocumentResult[];
  model: string;
};

/**
 * Document to rerank
 */
export type RerankDocument = {
  file: string;
  text: string;
  title?: string;
};
