/**
 * Maintenance - Database cleanup operations for QMD.
 *
 * Wraps low-level store operations that the CLI needs for housekeeping.
 * Takes an internal Store in the constructor — allowed to access DB directly.
 */

import type { Store } from "./store.js";
import { assertWritable } from './storage/db.js';
import {
  vacuumDatabase,
  cleanupOrphanedContent,
  cleanupOrphanedVectors,
  deleteLLMCache,
  deleteInactiveDocuments,
  optimizeDocumentsFts,
  previewCleanup,
  repackVectors,
  runCleanup,
  vectorTableLayout,
  type CleanupStats,
  type VectorTableLayout,
} from "./storage/maintenance.js";
import {
  clearAllEmbeddings,
} from "./indexing/embed.js";

export class Maintenance {
  private store: Store;

  constructor(store: Store) {
    this.store = store;
  }

  /** Run VACUUM on the SQLite database to reclaim space */
  vacuum(): void {
    assertWritable(this.store.db);
    vacuumDatabase(this.store.db);
  }

  /** Remove content rows that are no longer referenced by any document */
  cleanupOrphanedContent(): number {
    assertWritable(this.store.db);
    return cleanupOrphanedContent(this.store.db);
  }

  /** Remove vector embeddings for content that no longer exists */
  cleanupOrphanedVectors(): number {
    assertWritable(this.store.db);
    return cleanupOrphanedVectors(this.store.db);
  }

  /** Clear the LLM response cache (query expansion, reranking) */
  clearLLMCache(): number {
    assertWritable(this.store.db);
    return deleteLLMCache(this.store.db);
  }

  /** Delete documents marked as inactive (removed from filesystem) */
  deleteInactiveDocs(): number {
    assertWritable(this.store.db);
    return deleteInactiveDocuments(this.store.db);
  }

  /** Clear all vector embeddings; throws EmbedLockBusyError while an embed runs. */
  clearEmbeddings(): void {
    assertWritable(this.store.db);
    clearAllEmbeddings(this.store.db);
  }

  /** Compact FTS5 so deleted rows leave documents_fts_data (#550). */
  optimizeFts(): void {
    assertWritable(this.store.db);
    optimizeDocumentsFts(this.store.db);
  }

  /** Chunk layout of the vector table, or null without one. */
  vectorLayout(): VectorTableLayout | null {
    return vectorTableLayout(this.store.db);
  }

  /** Move the live rows of mostly-empty vector chunks to the tail; see {@link repackVectors}. */
  repackVectors(): VectorTableLayout | null {
    assertWritable(this.store.db);
    return repackVectors(this.store.db);
  }

  /** Preview what {@link run} would remove, without writing. */
  preview(): CleanupStats {
    return previewCleanup(this.store.db);
  }

  /**
   * Full cleanup: cache, orphaned vectors, vector repack when the table is
   * mostly holes, inactive docs, orphaned content, FTS optimize, vacuum. Same
   * sequence as `qmd cleanup`.
   */
  run(): CleanupStats {
    assertWritable(this.store.db);
    return runCleanup(this.store.db);
  }
}
