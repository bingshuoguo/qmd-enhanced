/**
 * The parts of a Store that reindexing and embedding use. Any Store satisfies
 * it; indexing/ depends on this shape instead of importing store.ts.
 */

import type { Database } from "../storage/db.js";
import type { LlamaCpp } from "../runtime/llm.js";

export type IndexingStore = {
  db: Database;
  llm?: LlamaCpp;
  ensureVecTable: (dimensions: number) => void;
};
