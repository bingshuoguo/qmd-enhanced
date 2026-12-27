/**
 * Index housekeeping: LLM cache and inactive-document deletion, orphaned
 * content/vector cleanup, vec0 partition repack, VACUUM, FTS optimize, and the
 * combined cleanup run with its preview.
 */

import { directChanges, type Database } from "./db.js";
import { withLazyContentVectorMigration, isSqliteVecAvailable } from "./schema.js";
import {
  vecLayout,
  vecTableReadable,
  VEC_ROWS_TABLE,
  VEC_COLLECTION_IDS_TABLE,
  deletePartitionRows,
  type VecLayout,
  vecInteger,
} from "./vec-layout.js";

/**
 * Delete cached LLM API responses.
 * Returns the number of cached responses deleted.
 */
export function deleteLLMCache(db: Database): number {
  const result = db.prepare(`DELETE FROM llm_cache`).run();
  return result.changes;
}

/**
 * Remove inactive document records (active = 0).
 * Returns the number of inactive documents deleted.
 */
export function deleteInactiveDocuments(db: Database): number {
  db.prepare(`DELETE FROM documents WHERE active = 0`).run();
  return directChanges(db);
}

/**
 * Remove orphaned content hashes that are not referenced by any document.
 * Inactive documents are soft-deleted tombstones, so their content rows must
 * remain referenced until deleteInactiveDocuments() hard-deletes them.
 * Returns the number of orphaned content hashes deleted.
 */
export function cleanupOrphanedContent(db: Database): number {
  const result = db.prepare(`
    DELETE FROM content
    WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)
  `).run();
  return result.changes;
}

/**
 * Count content hashes that would be unreferenced after inactive documents
 * are hard-deleted. Shared hashes still used by an active document are kept.
 */
export function countOrphanedContent(db: Database): number {
  const row = db.prepare(`
    SELECT COUNT(*) as c FROM content
    WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
  `).get() as { c: number };
  return row.c;
}

const ORPHANED_VECTOR_COUNT_SQL = `
  SELECT COUNT(*) as c FROM content_vectors cv
  WHERE NOT EXISTS (
    SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1
  )
`;

/**
 * Count embedding chunks whose hash is not referenced by any active document.
 * Reads `content_vectors` only, so this works even when sqlite-vec is unavailable (#768).
 */
export function countOrphanedVectors(db: Database): number {
  try {
    return withLazyContentVectorMigration(db, () => {
      const row = db.prepare(ORPHANED_VECTOR_COUNT_SQL).get() as { c: number };
      return row.c;
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/no such table/i.test(message)) return 0;
    throw error;
  }
}

/**
 * Remove vector rows whose (hash, collection) no active document references,
 * and the content_vectors rows of hashes no active document references at
 * all. Returns the number of orphaned chunks deleted.
 */
export function cleanupOrphanedVectors(db: Database): number {
  // sqlite-vec may not be loaded (e.g. Bun's bun:sqlite lacks loadExtension).
  // The vec0 table can appear in sqlite_master from a prior session, but
  // querying it without the module loaded would crash (#380).
  if (!isSqliteVecAvailable()) {
    return 0;
  }
  const layout = vecLayout(db);
  if (layout.kind !== "partitioned" || !vecTableReadable(db, layout)) {
    return 0;
  }

  return withLazyContentVectorMigration(db, () => {
    // The count and both DELETEs share one transaction: an interruption
    // between them (crash, SQLITE_BUSY) would leave content_vectors claiming
    // chunks the index no longer holds, and a revived hash would then be
    // skipped by getHashesNeedingEmbedding and stay unsearchable. Run it
    // BEGIN IMMEDIATE: upgrading a deferred read snapshot under a concurrent
    // WAL writer fails with SQLITE_BUSY_SNAPSHOT instead of honoring the busy
    // timeout. Nested callers still get a savepoint.
    const cleanup = db.transaction(() => {
      const orphanRows = db.prepare(`
        SELECT vr.id FROM ${VEC_ROWS_TABLE} vr
        JOIN ${VEC_COLLECTION_IDS_TABLE} ci ON ci.id = vr.collection_id
        WHERE NOT EXISTS (
          SELECT 1 FROM documents d WHERE d.hash = vr.hash AND d.collection = ci.name AND d.active = 1
        )
      `).all() as { id: number }[];
      const orphanedChunks = (db.prepare(ORPHANED_VECTOR_COUNT_SQL).get() as { c: number }).c;
      if (orphanRows.length === 0 && orphanedChunks === 0) {
        return 0;
      }

      deletePartitionRows(db, orphanRows.map((row) => row.id));
      db.exec(`
        DELETE FROM content_vectors WHERE hash NOT IN (
          SELECT hash FROM documents WHERE active = 1
        )
      `);

      return Math.max(orphanRows.length, orphanedChunks);
    });

    return cleanup.immediate();
  });
}

/**
 * Repack the vector table when fewer than this share of its chunk reads hold
 * live rows. vec0 places an insert in the first free slot of its newest chunk
 * and reclaims a chunk only once it is empty, so a delete in any older chunk
 * leaves a hole that every brute-force scan still reads; at 36% occupancy a
 * scan took twice as long as on a packed copy of the same rows.
 */
const VEC_REPACK_BELOW_OCCUPANCY = 0.9;

/** Chunks filled below this share have their live rows moved to the tail. */
const VEC_REPACK_CHUNK_FILL = 0.9;

export type VectorTableLayout = {
  rows: number;
  chunks: number;
  /** Chunks a freshly packed table needs for the same rows. */
  neededChunks: number;
  /** neededChunks over chunks: the share of a scan's chunk reads that hold live rows. */
  occupancy: number;
};

interface VecChunkRow {
  chunkId: number;
  size: number;
  partition: number;
  validity: Uint8Array;
  rowids: Uint8Array;
}

/** A plan for repackVectors: the table's chunk layout and the chunks it would move. */
type VecRepackPlan = { layout: VectorTableLayout; sparse: number[] };

/** The partitioned vec0 table when sqlite-vec is loaded and the table answers; null otherwise. */
function readableVectorLayout(db: Database): Extract<VecLayout, { kind: "partitioned" }> | null {
  if (!isSqliteVecAvailable()) return null;
  const layout = vecLayout(db);
  return layout.kind === "partitioned" && vecTableReadable(db, layout) ? layout : null;
}

/**
 * Chunk layout of the vector table from vec0's shadow tables, and the chunks
 * a repack would move: those filled below VEC_REPACK_CHUNK_FILL, except each
 * partition's newest. Rows of different partitions never share a chunk, so a
 * packed table needs ceil(rows / chunk size) chunks in each partition. With
 * `dropOrphans` the plan is for the table as cleanupOrphanedVectors will
 * leave it; vec0 drops a chunk with its last row, so a chunk holding only
 * orphans is gone from that layout.
 */
function vectorRepackPlan(db: Database, dropOrphans: boolean = false): VecRepackPlan | null {
  const layout = readableVectorLayout(db);
  if (!layout) return null;
  const orphansByChunk = new Map<number, number>();
  if (dropOrphans) {
    const rows = db.prepare(`
      SELECT r.chunk_id AS chunkId, COUNT(*) AS n
      FROM ${VEC_ROWS_TABLE} vr
      JOIN ${VEC_COLLECTION_IDS_TABLE} ci ON ci.id = vr.collection_id
      JOIN ${layout.shadow.rowids} r ON r.rowid = vr.id
      WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.hash = vr.hash AND d.collection = ci.name AND d.active = 1)
      GROUP BY r.chunk_id
    `).all() as { chunkId: number; n: number }[];
    for (const row of rows) orphansByChunk.set(row.chunkId, row.n);
  }
  const chunks = (db.prepare(`SELECT chunk_id AS chunkId, size, partition00 AS partition, validity FROM ${layout.shadow.chunks} ORDER BY chunk_id`).all() as Omit<VecChunkRow, "rowids">[])
    .map((chunk) => ({ ...chunk, live: liveSlots(chunk).length - (orphansByChunk.get(chunk.chunkId) ?? 0) }))
    .filter((chunk) => chunk.live > 0);
  const rowsByPartition = new Map<number, number>();
  const newestByPartition = new Map<number, number>();
  for (const chunk of chunks) {
    rowsByPartition.set(chunk.partition, (rowsByPartition.get(chunk.partition) ?? 0) + chunk.live);
    newestByPartition.set(chunk.partition, chunk.chunkId);
  }
  let rows = 0;
  let neededChunks = 0;
  for (const chunk of chunks) {
    if (newestByPartition.get(chunk.partition) !== chunk.chunkId) continue;
    const partitionRows = rowsByPartition.get(chunk.partition)!;
    rows += partitionRows;
    neededChunks += Math.ceil(partitionRows / chunk.size);
  }
  const occupancy = chunks.length > 0 ? neededChunks / chunks.length : 1;
  const sparse = chunks
    .filter((chunk) => newestByPartition.get(chunk.partition) !== chunk.chunkId && chunk.live < chunk.size * VEC_REPACK_CHUNK_FILL)
    .map((chunk) => chunk.chunkId);
  return { layout: { rows, chunks: chunks.length, neededChunks, occupancy }, sparse };
}

/** Whether a plan is worth running: the table's scans read mostly holes and some chunk would move. */
function repackWanted(plan: VecRepackPlan | null): plan is VecRepackPlan {
  return plan !== null && plan.layout.occupancy < VEC_REPACK_BELOW_OCCUPANCY && plan.sparse.length > 0;
}

/** Chunk layout of the vector table from vec0's shadow tables, or null without a readable table. */
export function vectorTableLayout(db: Database): VectorTableLayout | null {
  return vectorRepackPlan(db)?.layout ?? null;
}

function liveSlots(chunk: { size: number; validity: Uint8Array }): number[] {
  const slots: number[] = [];
  for (let i = 0; i < chunk.size; i++) {
    if ((chunk.validity[i >> 3]! >> (i & 7)) & 1) slots.push(i);
  }
  return slots;
}

/**
 * Compact the vector table in place: the live rows of every chunk that is
 * mostly holes are deleted and re-inserted under their rowid and partition,
 * one chunk per IMMEDIATE transaction. vec0 puts each insert in the first
 * free slot of its partition's newest chunk and drops a chunk once it is
 * empty, so the moved rows fill that partition's tail and the emptied chunks
 * vanish; each partition's newest chunk is left alone because that is where
 * its rows land. A transaction holds the write lock for at most one chunk of
 * rows, so concurrent embed and update runs interleave with it, and an
 * interrupted run leaves a consistent table that the next cleanup finishes.
 */
export function repackVectors(db: Database, onChunk?: (moved: number, total: number) => void): VectorTableLayout | null {
  const layout = readableVectorLayout(db);
  const plan = vectorRepackPlan(db);
  if (!layout || !plan) return null;
  const chunkOf = db.prepare(`SELECT chunk_id AS chunkId, size, partition00 AS partition, validity, rowids FROM ${layout.shadow.chunks} WHERE chunk_id = ?`);
  const newestOf = db.prepare(`SELECT MAX(chunk_id) AS chunkId FROM ${layout.shadow.chunks} WHERE partition00 = ?`);
  const vectorOf = db.prepare(`SELECT embedding FROM ${layout.table} WHERE rowid = ?`);
  const remove = db.prepare(`DELETE FROM ${layout.table} WHERE rowid = ?`);
  const insert = db.prepare(`INSERT INTO ${layout.table} (rowid, collection_id, embedding) VALUES (?, ?, ?)`);
  plan.sparse.forEach((chunkId, i) => {
    db.transaction(() => {
      // Read the chunk again under the write lock: since the plan was made, a
      // concurrent embed or update may have emptied it, made it its
      // partition's newest, or deleted a row whose rowid now belongs to
      // another partition.
      const chunk = chunkOf.get(chunkId) as VecChunkRow | undefined;
      if (!chunk) return;
      if ((newestOf.get(chunk.partition) as { chunkId: number }).chunkId === chunkId) return;
      const rowids = new DataView(chunk.rowids.buffer, chunk.rowids.byteOffset, chunk.rowids.byteLength);
      for (const slot of liveSlots(chunk)) {
        const rowid = rowids.getBigInt64(slot * 8, true);
        const row = vectorOf.get(rowid) as { embedding: Uint8Array } | undefined;
        if (row === undefined) continue;
        remove.run(rowid);
        insert.run(rowid, vecInteger(chunk.partition), row.embedding);
      }
    }).immediate();
    onChunk?.(i + 1, plan.sparse.length);
  });
  return vectorTableLayout(db);
}

/**
 * Run VACUUM to reclaim unused space in the database.
 * This operation rebuilds the database file to eliminate fragmentation.
 */
export function vacuumDatabase(db: Database): void {
  db.exec(`VACUUM`);
}

/**
 * Merge FTS5 b-trees so deleted rows (deactivated / hard-deleted documents)
 * leave `documents_fts_data`. VACUUM alone does not compact FTS5 (#550).
 */
export function optimizeDocumentsFts(db: Database): void {
  try {
    db.exec(`INSERT INTO documents_fts(documents_fts) VALUES('optimize')`);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/no such table/i.test(message)) return;
    throw error;
  }
}

export type CleanupStats = {
  cacheCount: number;
  orphanedVectors: number;
  inactiveDocs: number;
  orphanedContent: number;
  /** Chunk layout of the vector table before any repack, null without a vector table. */
  vectorLayout: VectorTableLayout | null;
  /** True when the vector table was repacked (or, in a preview, would be). */
  vectorsRepacked: boolean;
};

/** Counts what `runCleanup` would remove, including content only held by inactive docs. */
export function previewCleanup(db: Database): CleanupStats {
  const cacheCount = (db.prepare(`SELECT COUNT(*) as c FROM llm_cache`).get() as { c: number }).c;
  const orphanedVectors = countOrphanedVectors(db);
  const inactiveDocs = (db.prepare(`SELECT COUNT(*) as c FROM documents WHERE active = 0`).get() as { c: number }).c;
  const orphanedContent = countOrphanedContent(db);
  const plan = vectorRepackPlan(db, true);
  return { cacheCount, orphanedVectors, inactiveDocs, orphanedContent, vectorLayout: plan?.layout ?? null, vectorsRepacked: repackWanted(plan) };
}

export type CleanupHooks = {
  /** Called with the layout right before a vector repack starts. */
  onVectorRepack?: (layout: VectorTableLayout) => void;
};

/**
 * Full `qmd cleanup` sequence: drop cache, orphaned vectors, repack the vector
 * table when its chunks are mostly holes, inactive document rows, then the
 * content those rows were pinning, compact FTS5, vacuum.
 */
export function runCleanup(db: Database, hooks: CleanupHooks = {}): CleanupStats {
  const cacheCount = deleteLLMCache(db);
  const orphanedVectors = cleanupOrphanedVectors(db);
  const plan = vectorRepackPlan(db);
  const vectorsRepacked = repackWanted(plan);
  if (vectorsRepacked) {
    hooks.onVectorRepack?.(plan.layout);
    repackVectors(db);
  }
  const inactiveDocs = deleteInactiveDocuments(db);
  const orphanedContent = cleanupOrphanedContent(db);
  optimizeDocumentsFts(db);
  vacuumDatabase(db);
  return { cacheCount, orphanedVectors, inactiveDocs, orphanedContent, vectorLayout: plan?.layout ?? null, vectorsRepacked };
}
