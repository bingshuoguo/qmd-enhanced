/**
 * content_vectors rows and the partitioned vec0 index: pending-embedding
 * lookup, insert, copy to new collections, clearing, and incomplete-row cleanup.
 * Also BODY_CAP_CHARS / cappedBodySql, the capped body read shared by search.
 */

import { type Database } from "./db.js";
import { DEFAULT_EMBED_MODEL_URI } from "../core/model-presets.js";
import { getEmbeddingFingerprint } from "../core/embedding-contract.js";
import { withLazyContentVectorMigration, dropVectorIndex, isSqliteVecAvailable } from "./schema.js";
import {
  resolveCollectionId,
  VEC_ROWS_TABLE,
  deletePartitionRows,
  vecLayout,
  missingPartitionRows,
  PartitionWriter,
  storedEmbeddingLookup,
  type MissingPartitionRow,
  deletePartitionRowsOfHash,
  activeCollectionsOfHash,
  upsertPartitionVector,
  allocateCollectionId,
} from "./vec-layout.js";

/**
 * Characters of a document body that search results, the vector body lookup
 * and getHashesForEmbedding return (SQLite's substr counts characters), so one
 * very large document cannot put its whole text on the heap per result.
 */
export const BODY_CAP_CHARS = 262_144;

/**
 * SQL for the first BODY_CAP_CHARS characters of a body column. substr()
 * stops at an embedded NUL, so a body whose UTF-8 encoding fits the cap is
 * returned whole and only a longer one goes through substr().
 */
export function cappedBodySql(column: string): string {
  return `CASE WHEN length(CAST(${column} AS BLOB)) <= ${BODY_CAP_CHARS} THEN ${column} ELSE substr(${column}, 1, ${BODY_CAP_CHARS}) END`;
}

/**
 * Get all unique content hashes that need embeddings (from active documents).
 * Returns hash, document body, and a sample path for display purposes.
 */
export function getHashesForEmbedding(db: Database, model: string = DEFAULT_EMBED_MODEL_URI): { hash: string; body: string; path: string }[] {
  const fingerprint = getEmbeddingFingerprint(model);
  return withLazyContentVectorMigration(db, () => {
    const stmt = db.prepare(`
    SELECT d.hash, ${cappedBodySql("c.doc")} as body, MIN(d.path) as path
    FROM documents d
    JOIN content c ON d.hash = c.hash
    LEFT JOIN (
      SELECT hash, model, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
      FROM content_vectors
      WHERE model = ? AND embed_fingerprint = ?
      GROUP BY hash, model, embed_fingerprint
    ) v ON d.hash = v.hash
    WHERE d.active = 1
      AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks)
    GROUP BY d.hash
  `);
    // Large-result query (up to 9k): use iterate() to stream, bound heap
    const results: { hash: string; body: string; path: string }[] = [];
    for (const row of stmt.iterate(model, fingerprint) as IterableIterator<{ hash: string; body: string; path: string }>) {
      results.push(row);
    }
    return results;
  });
}

/** The clear itself; clearAllEmbeddings() owns the index lock. */
export function clearEmbeddingsWithIndexLockHeld(db: Database, collection?: string): void {
  if (collection === undefined) {
    db.transaction(() => {
      db.exec(`DELETE FROM content_vectors`);
      dropVectorIndex(db);
    }).immediate();
    return;
  }

  const exclusiveHashesQuery = `
    SELECT DISTINCT d.hash
    FROM documents d
    WHERE d.collection = ? AND d.active = 1
      AND NOT EXISTS (
        SELECT 1 FROM documents d2
        WHERE d2.hash = d.hash
          AND d2.active = 1
          AND d2.collection != d.collection
      )
  `;
  const collectionId = resolveCollectionId(db, collection);

  withLazyContentVectorMigration(db, () => db.transaction(() => {
    if (collectionId !== undefined) {
      const rows = db.prepare(`
        SELECT id FROM ${VEC_ROWS_TABLE}
        WHERE collection_id = ? AND hash IN (${exclusiveHashesQuery})
      `).all(collectionId, collection) as { id: number }[];
      deletePartitionRows(db, rows.map((row) => row.id));
    }

    db.prepare(`
      DELETE FROM content_vectors
      WHERE hash IN (${exclusiveHashesQuery})
    `).run(collection);

    const remaining = db
      .prepare(`SELECT COUNT(*) AS n FROM content_vectors`)
      .get() as { n: number };
    if (remaining.n === 0) dropVectorIndex(db);
  }).immediate());
}

/** Partition rows written per commit by copyVectorsToNewCollections. */
export const VECTOR_COPY_BATCH_ROWS = 1000;

/**
 * Give every active (hash, collection) pair whose chunks are embedded a row
 * in that collection's partition, copied from any partition that holds the
 * chunk, so a hash that gains a collection is searchable there without
 * another model call. A chunk no partition holds is queued for embedding by
 * deleting its hash's rows, which the pending detector then picks up.
 *
 * Rows commit in batches of VECTOR_COPY_BATCH_ROWS so a collection that gains
 * thousands of embedded hashes does not hold the write lock for the whole
 * copy; an interrupted run resumes from whatever missingPartitionRows still
 * reports.
 */
export function copyVectorsToNewCollections(db: Database, collection?: string): { copied: number; queued: number } {
  const layout = vecLayout(db);
  if (layout.kind === "legacy" || !isSqliteVecAvailable()) return { copied: 0, queued: 0 };
  return withLazyContentVectorMigration(db, () => {
    const missing = missingPartitionRows(db, collection);
    if (missing.length === 0) return { copied: 0, queued: 0 };
    const writer = layout.kind === "partitioned" ? new PartitionWriter(db) : null;
    const storedVector = writer ? storedEmbeddingLookup(db) : null;
    const deleteChunks = db.prepare(`DELETE FROM content_vectors WHERE hash = ?`);
    const queued = new Set<string>();
    let copied = 0;
    const copyBatch = (rows: MissingPartitionRow[]) => {
      const queuedNow: string[] = [];
      for (const row of rows) {
        if (queued.has(row.hash)) continue;
        const vector = storedVector?.(row.hash, row.seq);
        if (!vector || !writer) {
          queued.add(row.hash);
          queuedNow.push(row.hash);
          continue;
        }
        if (writer.writeToCollection(row.hash, row.seq, row.collection, vector)) copied++;
      }
      // Deleting by hash also removes rows an earlier batch already committed
      // for it; the run-level set keeps a later batch from copying it again.
      for (const hash of queuedNow) {
        deletePartitionRowsOfHash(db, hash);
        deleteChunks.run(hash);
      }
    };
    for (let start = 0; start < missing.length; start += VECTOR_COPY_BATCH_ROWS) {
      const batch = missing.slice(start, start + VECTOR_COPY_BATCH_ROWS);
      db.transaction(() => copyBatch(batch)).immediate();
    }
    return { copied, queued: queued.size };
  });
}

/**
 * Insert a single embedding: the content_vectors row plus one row in the
 * partition of every active collection that holds the hash, in one
 * transaction so a crash cannot leave the tables out of step. A hash with no
 * active document gets its content_vectors row only.
 */
export function insertEmbedding(
  db: Database,
  hash: string,
  seq: number,
  pos: number,
  embedding: Float32Array,
  model: string,
  embeddedAt: string,
  totalChunks: number = 1,
  fingerprint: string = getEmbeddingFingerprint(model),
  input: string | null = null,
): void {
  withLazyContentVectorMigration(db, () => {
    db.transaction(() => {
      db.prepare(`INSERT OR REPLACE INTO content_vectors (hash, seq, pos, model, embed_fingerprint, total_chunks, embedded_at, vector_input) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`)
        .run(hash, seq, pos, model, fingerprint, totalChunks, embeddedAt, input);
      for (const collection of activeCollectionsOfHash(db, hash)) {
        upsertPartitionVector(db, hash, seq, allocateCollectionId(db, collection), embedding);
      }
    })();
  });
}

export function removeIncompleteEmbeddings(db: Database, expectedChunksByHash: Map<string, number>, model: string): number {
  return withLazyContentVectorMigration(db, () => {
    let removed = 0;
    const rowsStmt = db.prepare(`SELECT seq FROM content_vectors WHERE hash = ? AND model = ?`);
    const deleteContentStmt = db.prepare(`DELETE FROM content_vectors WHERE hash = ? AND model = ?`);

    for (const [hash, expectedChunks] of expectedChunksByHash) {
      const rows = rowsStmt.all(hash, model) as { seq: number }[];
      if (rows.length === 0 || rows.length === expectedChunks) continue;

      deletePartitionRowsOfHash(db, hash);
      deleteContentStmt.run(hash, model);
      removed += rows.length;
    }

    return removed;
  });
}
