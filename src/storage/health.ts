/**
 * Index health and status: embedding coverage, vector samples, per-collection
 * status, and the status summary.
 */

import { type MetadataKeyOverview, listMetadataCollectionSummaries, countDocumentsPendingMetadata } from "./metadata-store.js";
import { type Database } from "./db.js";
import { DEFAULT_EMBED_MODEL_URI } from "../core/model-presets.js";
import { getEmbeddingFingerprint } from "../core/embedding-contract.js";
import { withLazyContentVectorMigration } from "./schema.js";
import { getStoreCollections } from "./collections.js";
import { hasVectorIndex } from "./vec-layout.js";

export type CollectionInfo = {
  name: string;
  path: string | null;
  pattern: string | null;
  documents: number;
  lastUpdated: string;
  /** Distinct metadata keys declared in this collection. */
  metadataKeyCount: number;
  /**
   * The most covered metadata keys in this collection, with coverage and
   * types, by coverage. Windowed to STATUS_METADATA_KEY_LIMIT; `listMetadata`
   * pages through the rest.
   */
  metadataKeys: MetadataKeyOverview[];
};

/** Keys a status view names per collection before pointing at discovery. */
export const STATUS_METADATA_KEY_LIMIT = 10;

export type IndexStatus = {
  totalDocuments: number;
  needsEmbedding: number;
  hasVectorIndex: boolean;
  /** Active documents without current, error-free metadata extraction. */
  pendingMetadata: number;
  collections: CollectionInfo[];
};

/** Index facts for initialization, without computing unused metadata overviews. */
export type IndexStatusSummary = Omit<IndexStatus, "collections"> & {
  collections: Omit<CollectionInfo, "metadataKeyCount" | "metadataKeys">[];
};

export type EmbeddingVectorSample = {
  hash: string;
  seq: number;
  pos: number;
  body: string;
  path: string;
};

export function getEmbeddingVectorSamples(db: Database, model: string, fingerprint: string, sampleSize: number = 3): EmbeddingVectorSample[] {
  // Limit chunk identities before reading bodies. Joining bodies to every chunk
  // and duplicate path can make a three-row sample sort gigabytes of text.
  return db.prepare(`
    WITH sampled AS MATERIALIZED (
      SELECT cv.hash, cv.seq, cv.pos
      FROM content_vectors cv
      JOIN content c ON c.hash = cv.hash
      WHERE cv.model = ? AND cv.embed_fingerprint = ?
        AND EXISTS (
          SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1
        )
      ORDER BY random()
      LIMIT ?
    )
    SELECT sampled.hash, sampled.seq, sampled.pos, c.doc AS body,
      (SELECT MIN(d.path) FROM documents d
       WHERE d.hash = sampled.hash AND d.active = 1) AS path
    FROM sampled
    JOIN content c ON c.hash = sampled.hash
  `).all<EmbeddingVectorSample>(model, fingerprint, sampleSize);
}

export function hasUnverifiedVectors(db: Database): boolean {
  return !!db.prepare(`SELECT 1 FROM content_vectors cv WHERE cv.vector_input IS NULL
    AND EXISTS (SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1) LIMIT 1`).get();
}

export function getHashesNeedingEmbedding(db: Database, collection?: string, model: string = DEFAULT_EMBED_MODEL_URI): number {
  const collectionFilter = collection ? `AND d.collection = ?` : ``;
  const fingerprint = getEmbeddingFingerprint(model);
  return withLazyContentVectorMigration(db, () => {
    const stmt = db.prepare(`
      SELECT COUNT(DISTINCT d.hash) as count
      FROM documents d
      LEFT JOIN (
        SELECT hash, model, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
        FROM content_vectors
        WHERE model = ? AND embed_fingerprint = ?
        GROUP BY hash, model, embed_fingerprint
      ) v ON d.hash = v.hash
      WHERE d.active = 1
        AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks)
        ${collectionFilter}
    `);
    const result = (collection ? stmt.get(model, fingerprint, collection) : stmt.get(model, fingerprint)) as { count: number };
    return result.count;
  });
}

export type IndexHealthInfo = {
  needsEmbedding: number;
  totalDocs: number;
  daysStale: number | null;
};

export function getIndexHealth(db: Database, model: string = DEFAULT_EMBED_MODEL_URI): IndexHealthInfo {
  const needsEmbedding = getHashesNeedingEmbedding(db, undefined, model);
  const totalDocs = (db.prepare(`SELECT COUNT(*) as count FROM documents WHERE active = 1`).get() as { count: number }).count;

  const mostRecent = db.prepare(`SELECT MAX(modified_at) as latest FROM documents WHERE active = 1`).get() as { latest: string | null };
  let daysStale: number | null = null;
  if (mostRecent?.latest) {
    const lastUpdate = new Date(mostRecent.latest);
    daysStale = Math.floor((Date.now() - lastUpdate.getTime()) / (24 * 60 * 60 * 1000));
  }

  return { needsEmbedding, totalDocs, daysStale };
}

export function getStatus(db: Database, model: string = DEFAULT_EMBED_MODEL_URI): IndexStatus {
  const statusSummary = getStatusSummary(db, model);
  const metadataOverviews = listMetadataCollectionSummaries(db, STATUS_METADATA_KEY_LIMIT);
  return {
    ...statusSummary,
    collections: statusSummary.collections.map(collection => {
      const metadataOverview = metadataOverviews.get(collection.name);
      return { ...collection, metadataKeyCount: metadataOverview?.totalKeys ?? 0, metadataKeys: metadataOverview?.keys ?? [] };
    }),
  };
}

export function getStatusSummary(db: Database, model: string = DEFAULT_EMBED_MODEL_URI): IndexStatusSummary {
  // DB is source of truth for collections — config provides supplementary metadata
  const dbCollections = db.prepare(`
    SELECT
      collection as name,
      COUNT(*) as active_count,
      MAX(modified_at) as last_doc_update
    FROM documents
    WHERE active = 1
    GROUP BY collection
  `).all() as { name: string; active_count: number; last_doc_update: string | null }[];

  // Build a lookup from store_collections for path/pattern metadata
  const storeCollections = getStoreCollections(db);
  const configLookup = new Map(storeCollections.map(c => [c.name, { path: c.path, pattern: c.pattern }]));

  const collections: IndexStatusSummary["collections"] = dbCollections.map(row => {
    const config = configLookup.get(row.name);
    return {
      name: row.name,
      path: config?.path ?? null,
      pattern: config?.pattern ?? null,
      documents: row.active_count,
      lastUpdated: row.last_doc_update || new Date().toISOString(),
    };
  });

  // Sort by last update time (most recent first)
  collections.sort((a, b) => {
    if (!a.lastUpdated) return 1;
    if (!b.lastUpdated) return -1;
    return new Date(b.lastUpdated).getTime() - new Date(a.lastUpdated).getTime();
  });

  const totalDocs = (db.prepare(`SELECT COUNT(*) as c FROM documents WHERE active = 1`).get() as { c: number }).c;
  const needsEmbedding = getHashesNeedingEmbedding(db, undefined, model);
  const hasVectors = hasVectorIndex(db);

  return {
    totalDocuments: totalDocs,
    needsEmbedding,
    hasVectorIndex: hasVectors,
    pendingMetadata: countDocumentsPendingMetadata(db),
    collections,
  };
}
