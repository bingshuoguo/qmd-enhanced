/**
 * Vector search: query embedding, sqlite-vec KNN over the partitioned vec0
 * index, metadata-eligible scoping, document resolution, and the guard that
 * stops a remote-embedding index from being queried with a local model.
 */

import { type MetadataFilter, compileMetadataFilter } from "../core/metadata-filter.js";
import { type SQLiteValue, type Database } from "../storage/db.js";
import { METADATA_EXTRACTION_VERSION } from "../core/metadata.js";
import {
  VEC_TABLE,
  vecInteger,
  VEC_COLLECTION_IDS_TABLE,
  VEC_ROWS_TABLE,
  rowidList,
  hasVectorIndex,
  resolveCollectionIds,
} from "../storage/vec-layout.js";
import { withLazyContentVectorMigration } from "../storage/schema.js";
import { scopedCollectionNames, compilePathPrefixFilter } from "./fts-search.js";
import { getEmbeddingFingerprint, formatQueryForEmbedding, formatDocForEmbedding } from "../core/embedding-contract.js";
import { type ILLMSession, LlamaCpp, getDefaultLlamaCpp } from "../runtime/llm.js";
import { type SearchResult, getDocid } from "../core/results.js";
import { cappedBodySql } from "../storage/vectors.js";
import { compareFilepaths } from "./fts-query.js";
import { getContextForFile } from "../storage/contexts.js";
import { parseMetadataJson } from "../storage/metadata-store.js";
import { matchesVectorPath, vectorTarget } from '../storage/vector-health.js';
import { IndexError } from '../core/index-error.js';

/** sqlite-vec rejects k above this in MATCH queries (v0.1.9). */
const SQLITE_VEC_MAX_K = 4096;

interface VecMatch {
  rowid: number;
  distance: number;
}

/** One KNN scan target: a collection's partition, or the whole table when no scope is given. */
interface VecScanTarget {
  collectionId?: number;
}

/** The document behind a vector match, at its nearest chunk. */
interface VecDocumentMatch {
  rowid: number;
  hash: string;
  pos: number;
  filepath: string;
  display_path: string;
  title: string;
  metadata_json: string | null;
  distance: number;
}

interface DocumentScopeSql {
  sql: string;
  params: SQLiteValue[];
  needsMetadataJoin: boolean;
}

/**
 * Compile optional metadata filter and/or pathPrefix into a single SQL clause
 * over `documents d` (plus `document_metadata dm` when metadata filtering is
 * active).
 */
function compileDocumentScopeFilter(
  filter?: MetadataFilter,
  pathPrefix?: string,
): DocumentScopeSql | undefined {
  const parts: string[] = [];
  const params: SQLiteValue[] = [];
  let needsMetadataJoin = false;

  const compiledPath = compilePathPrefixFilter(pathPrefix, "d");
  if (compiledPath) {
    parts.push(compiledPath.sql);
    params.push(...compiledPath.params);
  }

  if (filter) {
    const compiled = compileMetadataFilter(filter, "d");
    parts.push(`dm.extraction_version = ${METADATA_EXTRACTION_VERSION} AND dm.extraction_error IS NULL AND ${compiled.sql}`);
    params.push(...compiled.params);
    needsMetadataJoin = true;
  }

  if (parts.length === 0) return undefined;
  return {
    sql: parts.join(" AND "),
    params,
    needsMetadataJoin,
  };
}

/**
 * Prepares an exact top-k cosine scan of the vector table, run once per
 * target with k in 1..SQLITE_VEC_MAX_K. vec0 evaluates the partition equality
 * inside the scan, so a small collection costs its own rows rather than the
 * whole index and is never crowded out by a larger one (#775, #791, #803). A
 * `rowid IN` restriction is applied inside the scan the same way, so a
 * selective metadata filter or pathPrefix gets an exact top-k of its own rows
 * instead of whatever survives a post-filter of a larger top-k. The restriction
 * is the eligibility subquery itself rather than a bound list of rowids, so
 * however many rows a scope admits, none of them is read onto the heap.
 */
function knnVecScanner(db: Database, partitioned: boolean, filter?: MetadataFilter, pathPrefix?: string): (embedding: Float32Array, k: number, target: VecScanTarget) => VecMatch[] {
  const conditions = ["embedding MATCH ?", "k = ?"];
  if (partitioned) conditions.push("collection_id = ?");
  const eligible = scopedEligibleRowsSql(filter, pathPrefix);
  if (eligible) conditions.push(`rowid IN (SELECT vr.id ${eligible.sql}${partitioned ? " AND vr.collection_id = ?" : ""})`);
  const statement = db.prepare(`
    SELECT rowid, distance
    FROM ${VEC_TABLE}
    WHERE ${conditions.join(" AND ")}
  `);
  return (embedding, k, target) => {
    const params: SQLiteValue[] = [embedding, k];
    const partition = vecInteger(target.collectionId ?? 0);
    if (partitioned) params.push(partition);
    if (eligible) {
      params.push(...eligible.params);
      if (partitioned) params.push(partition);
    }
    return statement.all(...params) as VecMatch[];
  };
}

/**
 * FROM and WHERE clauses selecting, as `vr`, the vector rows of active
 * documents a metadata filter and/or pathPrefix admits. A row is eligible when
 * any document of its collection that holds the row's content passes the scope.
 */
function scopedEligibleRowsSql(filter?: MetadataFilter, pathPrefix?: string): { sql: string; params: SQLiteValue[] } | undefined {
  const scope = compileDocumentScopeFilter(filter, pathPrefix);
  return scope && activeVectorRowsSql(scope);
}

function activeVectorRowsSql(scope?: DocumentScopeSql, collections?: string[]) {
  return {
    sql: `
      FROM documents d
      ${scope?.needsMetadataJoin ? "JOIN document_metadata dm ON dm.document_id = d.id" : ""}
      JOIN ${VEC_COLLECTION_IDS_TABLE} ci ON ci.name = d.collection
      JOIN ${VEC_ROWS_TABLE} vr ON vr.hash = d.hash AND vr.collection_id = ci.id
      WHERE d.active = 1${scope ? ` AND ${scope.sql}` : ''}
      ${collections?.length ? `AND d.collection IN (${collections.map(() => '?').join(',')})` : ''}`,
    params: [...(scope?.params ?? []), ...(collections ?? [])],
  };
}

export function hasScopedVectors(db: Database, collections?: string[], filter?: MetadataFilter, pathPrefix?: string): boolean {
  const eligible = activeVectorRowsSql(compileDocumentScopeFilter(filter, pathPrefix), scopedCollectionNames(collections));
  return !!db.prepare(`SELECT 1 ${eligible.sql}
    AND EXISTS (SELECT 1 FROM ${VEC_TABLE} v WHERE v.rowid = vr.id AND v.collection_id = vr.collection_id)
    LIMIT 1`).get(...eligible.params);
}

/**
 * Ids of the collections holding at least one vector row a metadata filter
 * and/or pathPrefix admits. The filter runs once per document and EXISTS probes
 * for a row, so the cost follows the documents in scope rather than their chunk count.
 */
function scopedEligibleCollections(db: Database, filter?: MetadataFilter, pathPrefix?: string): Set<number> | undefined {
  const scope = compileDocumentScopeFilter(filter, pathPrefix);
  if (!scope) return undefined;
  const rows = db.prepare(`
    SELECT DISTINCT ci.id AS collectionId
    FROM documents d
    ${scope.needsMetadataJoin ? "JOIN document_metadata dm ON dm.document_id = d.id" : ""}
    JOIN ${VEC_COLLECTION_IDS_TABLE} ci ON ci.name = d.collection
    WHERE d.active = 1 AND ${scope.sql}
      AND EXISTS (SELECT 1 FROM ${VEC_ROWS_TABLE} vr WHERE vr.hash = d.hash AND vr.collection_id = ci.id)
  `).all(...scope.params) as { collectionId: number }[];
  return new Set(rows.map(row => row.collectionId));
}

/**
 * Prepares step 2 of a vector search: the documents behind a set of vector
 * rows, one per file at its nearest chunk, nearest first. The rowids are bound
 * as one JSON parameter, so the statement text stays fixed and a match set up
 * to the 4096 k cap never meets SQLite's bound-parameter limit. Bodies are
 * left out: one long document can hold every match, and only the final results
 * load theirs.
 */
function vecDocumentResolver(db: Database, filter?: MetadataFilter, pathPrefix?: string): (matches: readonly VecMatch[]) => VecDocumentMatch[] {
  // Re-apply the scope on the document join: vectors are content-scoped,
  // so one hash can belong to both matching and non-matching documents.
  const scope = compileDocumentScopeFilter(filter, pathPrefix);
  const statement = withLazyContentVectorMigration(db, () => db.prepare(`
    SELECT
      vr.id AS rowid,
      cv.hash,
      cv.pos,
      substr(cv.vector_input, instr(cv.vector_input, ':') + length(cv.total_chunks) + 2) AS pathKey,
      (SELECT MIN(path) FROM documents WHERE hash = vr.hash AND active = 1) AS representative,
      'qmd://' || d.collection || '/' || d.path as filepath,
      d.collection || '/' || d.path as display_path,
      d.title,
      dm.metadata_json
    FROM json_each(?) j
    JOIN ${VEC_ROWS_TABLE} vr ON vr.id = j.value
    JOIN ${VEC_COLLECTION_IDS_TABLE} ci ON ci.id = vr.collection_id
    JOIN content_vectors cv ON cv.hash = vr.hash AND cv.seq = vr.seq
    JOIN documents d ON d.hash = vr.hash AND d.collection = ci.name
    JOIN content ON content.hash = d.hash
    LEFT JOIN document_metadata dm ON dm.document_id = d.id
    WHERE d.active = 1${scope ? ` AND ${scope.sql}` : ""}
  `));
  return (matches) => {
    if (matches.length === 0) return [];
    const distanceByRowid = new Map(matches.map(r => [r.rowid, r.distance]));
    const rows = statement.all(rowidList(matches.map(r => r.rowid)), ...(scope?.params ?? [])) as
      (Omit<VecDocumentMatch, "distance"> & { pathKey: string | null; representative: string })[];
    const best = new Map<string, VecDocumentMatch>();
    for (const row of rows) {
      if (row.pathKey !== null && !matchesVectorPath(row.representative, row.pathKey)) continue;
      const distance = distanceByRowid.get(row.rowid) ?? 1;
      const existing = best.get(row.filepath);
      if (!existing || distance < existing.distance) best.set(row.filepath, { ...row, distance });
    }
    return Array.from(best.values()).sort((a, b) => a.distance - b.distance);
  };
}

/**
 * Nearest documents of one scan target. The first KNN asks for three chunks
 * per requested document. Chunks of one long document can still fill every
 * slot, so while the matches collapse into fewer than `limit` documents and
 * the target holds rows beyond them, k doubles, up to sqlite-vec's cap.
 */
function nearestVecDocuments(
  scan: ReturnType<typeof knnVecScanner>,
  resolve: ReturnType<typeof vecDocumentResolver>,
  queryVec: Float32Array,
  limit: number,
  target: VecScanTarget,
): VecDocumentMatch[] {
  for (let k = limit * 3; ; k *= 2) {
    const vecK = Math.max(1, Math.min(SQLITE_VEC_MAX_K, k));
    const matches = scan(queryVec, vecK, target);
    const documents = resolve(matches);
    if (documents.length >= limit || matches.length < vecK || vecK === SQLITE_VEC_MAX_K) return documents;
  }
}

/** Enforce remote spaces in KNN scope without changing local-to-local compatibility. */
export function assertRemoteEmbeddingBoundary(db: Database, model: string, collectionName?: string | readonly string[], filter?: MetadataFilter, pathPrefix?: string, verifyWith?: LlamaCpp): void {
  if (!hasVectorIndex(db)) return;
  const names = scopedCollectionNames(collectionName);
  const ids = names ? Array.from(resolveCollectionIds(db, names).values()) : undefined;
  if (ids?.length === 0) return;
  const eligible = scopedEligibleRowsSql(filter, pathPrefix);
  const conditions: string[] = [];
  const params: SQLiteValue[] = [];
  if (ids) {
    conditions.push(`vr.collection_id IN (${ids.map(() => "?").join(",")})`);
    params.push(...ids);
  }
  if (eligible) {
    conditions.push(`vr.id IN (SELECT vr.id ${eligible.sql})`);
    params.push(...eligible.params);
  }
  const target = verifyWith && vectorTarget(db, verifyWith, { model });
  if (target) {
    conditions.push(`(cv.model IS NOT ? OR cv.embed_fingerprint IS NOT ? OR cv.total_chunks < 1
      OR cv.seq < 0 OR cv.seq >= cv.total_chunks OR (cv.vector_input GLOB
        (? || ':' || cv.total_chunks || ':[cp]:*')) IS NOT 1)`);
    params.push(model, target.legacy, target.compatible ? target.fingerprint : null);
  } else if (model.startsWith("remote-openai:")) {
    conditions.push("(cv.model IS NULL OR cv.model != ? OR cv.embed_fingerprint != ?)");
    params.push(model, getEmbeddingFingerprint(model));
  } else {
    // Local labels and legacy fingerprints keep their existing semantics, but
    // a local query must never rank a remote embedding space (or load ML first).
    conditions.push("cv.model GLOB 'remote-openai:*'");
  }
  conditions.push(`EXISTS (SELECT 1 FROM ${VEC_TABLE} v WHERE v.rowid = vr.id)`);
  const from = `FROM ${VEC_ROWS_TABLE} vr
    LEFT JOIN content_vectors cv ON cv.hash = vr.hash AND cv.seq = vr.seq
    WHERE ${conditions.join(" AND ")}`;
  const foreign = withLazyContentVectorMigration(db, () => db.prepare(`SELECT 1 ${from} LIMIT 1`).get(...params));
  if (foreign) throw new IndexError('INDEX_INCOMPATIBLE', "Vector space mismatch; run 'qmde embed' with the configured model to rebuild unverified or incompatible vectors");
}

export async function searchVec(db: Database, query: string, model: string, limit: number = 20, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], llm?: LlamaCpp, filter?: MetadataFilter, pathPrefix?: string, verify = false): Promise<SearchResult[]> {
  if (!hasVectorIndex(db)) return [];
  // No read transaction spans HTTP. Fail before paying for a query, then
  // recheck after the await in the SAME snapshot as KNN and document resolution.
  assertRemoteEmbeddingBoundary(db, model, collectionName, filter, pathPrefix, verify ? llm : undefined);
  const embedding = precomputedEmbedding ?? await getEmbedding(query, model, true, session, llm);
  if (!embedding) return [];
  session?.signal.throwIfAborted();

  return db.transaction(() => {
    if (!hasVectorIndex(db)) return [];
    assertRemoteEmbeddingBoundary(db, model, collectionName, filter, pathPrefix, verify ? llm : undefined);
    return searchVecSnapshot(db, embedding, limit, collectionName, filter, pathPrefix);
  })();
}

/** Synchronous reads only; called inside the post-embedding read transaction. */
function searchVecSnapshot(db: Database, embedding: number[], limit: number, collectionName?: string | readonly string[], filter?: MetadataFilter, pathPrefix?: string): SearchResult[] {
  const names = scopedCollectionNames(collectionName);
  let collectionIds: number[] | undefined;
  if (names) {
    collectionIds = Array.from(resolveCollectionIds(db, names).values());
    if (collectionIds.length === 0) return [];
  }
  const eligible = scopedEligibleCollections(db, filter, pathPrefix);

  // IMPORTANT: We use a two-step query approach here because sqlite-vec virtual tables
  // hang indefinitely when combined with JOINs in the same query. Do NOT try to
  // "optimize" this by combining into a single query with JOINs - it will break.
  // See: https://github.com/tobi/qmd/pull/23

  // Step 1 gets vector matches from sqlite-vec (no JOINs allowed), one KNN per
  // collection in scope; step 2 resolves them to documents. One statement per
  // member rather than `collection_id IN (...)`: the IN form yields k rows per
  // value only because SQLite runs vec0's filter once per value, which is a
  // planner detail rather than a vec0 contract.
  const scanned = collectionIds && eligible ? collectionIds.filter(id => eligible.has(id)) : collectionIds;
  const scanTargets: VecScanTarget[] = scanned ? scanned.map(collectionId => ({ collectionId })) : eligible?.size === 0 ? [] : [{}];
  if (scanTargets.length === 0) return [];
  const scan = knnVecScanner(db, collectionIds !== undefined, filter, pathPrefix);
  const resolve = vecDocumentResolver(db, filter, pathPrefix);
  const queryVec = new Float32Array(embedding);
  // Bodies are capped at BODY_CAP_CHARS, as in searchFTS, so a large document cannot
  // put its whole text on the heap for each result.
  const bodyOf = db.prepare(`SELECT ${cappedBodySql("doc")} AS doc FROM content WHERE hash = ?`);

  // Each target yields its own nearest `limit` documents (or all it holds), so
  // merging them by distance gives the scope's exact nearest `limit`. Ties go
  // to the smaller filepath, as in searchFTS.
  return scanTargets
    .flatMap(target => nearestVecDocuments(scan, resolve, queryVec, limit, target))
    .sort((a, b) => a.distance - b.distance || compareFilepaths(a, b))
    .slice(0, limit)
    .flatMap((row): SearchResult[] => {
      // Body, vector, metadata and context reads share the search snapshot.
      const content = bodyOf.get(row.hash) as { doc: string } | null | undefined;
      if (content == null) return [];
      const body = content.doc;
      const collectionName = row.filepath.split('//')[1]?.split('/')[0] || "";
      return [{
        filepath: row.filepath,
        displayPath: row.display_path,
        title: row.title,
        hash: row.hash,
        docid: getDocid(row.hash),
        collectionName,
        modifiedAt: "",  // Not available in vec query
        bodyLength: body.length,
        body,
        context: getContextForFile(db, row.filepath),
        metadata: parseMetadataJson(row.metadata_json),
        score: 1 - row.distance,  // Cosine similarity = 1 - cosine distance
        source: "vec" as const,
        chunkPos: row.pos,
      }];
    });
}

async function getEmbedding(text: string, model: string, isQuery: boolean, session?: ILLMSession, llmOverride?: LlamaCpp): Promise<number[] | null> {
  // Format text using the appropriate prompt template
  const formattedText = isQuery ? formatQueryForEmbedding(text, model) : formatDocForEmbedding(text, undefined, model);
  const result = session
    ? await session.embed(formattedText, { model, isQuery })
    : await (llmOverride ?? getDefaultLlamaCpp()).embed(formattedText, { model, isQuery });
  return result?.embedding || null;
}
