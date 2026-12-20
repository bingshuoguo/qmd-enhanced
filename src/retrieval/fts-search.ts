/**
 * BM25 full-text search over documents_fts: raw FTS5 execution with collection
 * scope and metadata filter, the strong-signal probe, result materialization,
 * and lex/semantic query validation. Scoring strategies live in fts-query.ts.
 */

import {
  type FtsSearchMeta,
  FTS_BM25_WEIGHTS_SQL,
  parseFTS5Query,
  attachFtsNegatives,
  normalizeBm25Score,
  executeFtsScoring,
} from "./fts-query.js";
import { type SearchResult, getDocid } from "../core/results.js";
import { type Database } from "../storage/db.js";
import { type MetadataFilter, compileMetadataFilter } from "../core/metadata-filter.js";
import { cappedBodySql, BODY_CAP_CHARS } from "../storage/vectors.js";
import { METADATA_EXTRACTION_VERSION } from "../core/metadata.js";
import { getPublishedDbZhDictSnapshot } from "../storage/fts-index.js";
import { getContextForFile } from "../storage/contexts.js";
import { parseMetadataJson } from "../storage/metadata-store.js";

const STRONG_SIGNAL_INNER_LIMIT = 10;

interface StoredFtsResultMeta extends FtsSearchMeta {
  /** Raw `cov_boost` / BM25 rank scores keyed by `filepath` for Convex hybrid fusion. */
  rankScores?: Map<string, number>;
}

// Carries FTS relaxation & raw rankScore metadata from searchFTS to executeHybridRetrieval
// without mutating the public SearchResult[] shape or breaking call spies.
// Callers that pass `originalFts` into `executeHybridRetrieval` should pass the
// array returned by `searchFTS` directly (without shallow-copying) to retain metadata.
export const ftsResultMeta = new WeakMap<SearchResult[], StoredFtsResultMeta>();

/**
 * Validate that a vec/hyde query doesn't use lex-only syntax.
 * Returns error message if invalid, null if valid.
 */
export function validateSemanticQuery(query: string): string | null {
  // Check for negation syntax — only at token boundaries (start of string or after whitespace).
  // Hyphenated words like "real-time" or "write-ahead" must not trigger this.
  if (/(^|\s)-[\w"]/.test(query)) {
    return 'Negation (-term) is not supported in vec/hyde queries. Use lex for exclusions.';
  }
  return null;
}

export function validateLexQuery(query: string): string | null {
  if (/[\r\n]/.test(query)) {
    return 'Lex queries must be a single line. Remove newline characters or split into separate lex: lines.';
  }
  const quoteCount = (query.match(/"/g) ?? []).length;
  if (quoteCount % 2 === 1) {
    return 'Lex query has an unmatched double quote ("). Add the closing quote or remove it.';
  }
  return null;
}

/** One collection, several (OR), or all (undefined). */
export type CollectionScope = string | readonly string[] | undefined;

export function scopedCollectionNames(scope: CollectionScope): string[] | undefined {
  if (scope == null) return undefined;
  const names = (typeof scope === "string" ? [scope] : Array.from(scope))
    .map(n => n.trim())
    .filter(n => n.length > 0);
  return names.length > 0 ? names : undefined;
}

/**
 * Compile an optional collection-relative path prefix into a case-sensitive,
 * index-friendly SQL predicate over `<alias>.path`.
 *
 * Uses half-open byte range `path >= prefix + '/' AND path < prefix + '0'`
 * (`'/'` is 0x2F, `'0'` is 0x30) rather than `LIKE`, so matching is exact and
 * case-sensitive with no wildcard escaping pitfalls (`%`, `_`, `\`, `*`).
 *
 * - `"projA"` matches `"projA"` and `"projA/..."`, never `"projAB/..."` or `"projA-2/..."`.
 * - `"projA/"` (trailing slash) matches only descendants `"projA/..."`.
 * - `""` / `"/"` / whitespace-only returns `undefined` (unscoped).
 */
export function compilePathPrefixFilter(
  pathPrefix: string | undefined,
  alias: string = "d",
): { sql: string; params: string[] } | undefined {
  if (pathPrefix === undefined) return undefined;
  if (typeof pathPrefix !== "string") {
    throw new Error("pathPrefix must be a string");
  }
  const slashNormalized = pathPrefix.replace(/\\/g, "/").replace(/\/+/g, "/");
  // Empty, whitespace-only, or whitespace-around-slashes-only (e.g. " / ") is unscoped.
  if (slashNormalized.trim().replace(/^\/+$/, "").length === 0) return undefined;

  const withoutLeading = slashNormalized.replace(/^\/+/, "");
  const rawSegments = withoutLeading.split("/");
  const segments: string[] = [];
  for (const seg of rawSegments) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") {
      throw new Error("pathPrefix must not contain '..' segments");
    }
    segments.push(seg);
  }
  if (segments.length === 0) return undefined;

  const directoryOnly = withoutLeading.endsWith("/") || withoutLeading.endsWith("/.");
  const clean = segments.join("/");
  const lower = `${clean}/`;
  const upper = `${clean}0`;
  if (directoryOnly) {
    return {
      sql: `(${alias}.path >= ? AND ${alias}.path < ?)`,
      params: [lower, upper],
    };
  }
  return {
    sql: `(${alias}.path = ? OR (${alias}.path >= ? AND ${alias}.path < ?))`,
    params: [clean, lower, upper],
  };
}

type RawFtsRow = {
  filepath: string;
  display_path: string;
  title: string;
  body: string;
  hash: string;
  bm25_score: number;
  metadata_json: string | null;
};

function runRawFTSQuery(
  db: Database,
  ftsQuery: string,
  limit: number,
  names: string[] | undefined,
  filter: MetadataFilter | undefined,
  pathPrefix: string | undefined,
): RawFtsRow[] {
  // Use a CTE to force FTS5 to run first, then filter by collection.
  // Without the CTE, SQLite's query planner combines FTS5 MATCH with the
  // collection filter in a single WHERE clause, which can cause it to
  // abandon the FTS5 index and fall back to a full scan — turning an 8ms
  // query into a 17-second query on large collections.
  const params: (string | number)[] = [ftsQuery];
  const compiledPathPrefix = compilePathPrefixFilter(pathPrefix, "d");

  // Unscoped, the MATCH is the whole answer: LIMIT inside the CTE lets FTS5
  // stop at the requested count. Scoped by collection, metadata, or pathPrefix,
  // the filter must see the COMPLETE match set — any inner LIMIT (the old
  // `limit * 10`) returns false-empty results whenever stronger out-of-scope
  // matches fill the window (#922). MATERIALIZED keeps the planner from
  // flattening the CTE and folding the filter back into the MATCH. The set is
  // corpus-bounded: at most one row per matching document.
  // Because the scope sees every match, one query over the whole collection
  // list returns what a query per collection merged by score would (#775):
  // a large collection can no longer crowd the others out of a window.
  const scoped = Boolean(names || filter || compiledPathPrefix);

  let sql = `
    WITH fts_matches AS ${scoped ? "MATERIALIZED " : ""}(
      SELECT rowid, ${FTS_BM25_WEIGHTS_SQL} as bm25_score
      FROM documents_fts
      WHERE documents_fts MATCH ?
      ${scoped ? "" : `ORDER BY bm25_score ASC LIMIT ${limit}`}
    )
    SELECT
      'qmd://' || d.collection || '/' || d.path as filepath,
      d.collection || '/' || d.path as display_path,
      d.title,
      ${cappedBodySql("content.doc")} as body,
      d.hash,
      fm.bm25_score,
      dm.metadata_json
    FROM fts_matches fm
    JOIN documents d ON d.id = fm.rowid
    JOIN content ON content.hash = d.hash
    LEFT JOIN document_metadata dm ON dm.document_id = d.id
    WHERE d.active = 1
  `;

  if (names) {
    sql += ` AND d.collection IN (SELECT value FROM json_each(?))`;
    params.push(JSON.stringify(names));
  }

  if (compiledPathPrefix) {
    sql += ` AND ${compiledPathPrefix.sql}`;
    params.push(...compiledPathPrefix.params);
  }

  if (filter) {
    // Only documents with current, error-free extraction can match — an
    // unprocessed document must not accidentally satisfy `exists: false`.
    const compiledFilter = compileMetadataFilter(filter, "d");
    sql += ` AND dm.extraction_version = ${METADATA_EXTRACTION_VERSION} AND dm.extraction_error IS NULL AND ${compiledFilter.sql}`;
    params.push(...compiledFilter.params);
  }

  // bm25 lower is better; sort ascending. Ties go to the smaller filepath, so
  // the order the collections were named never decides which equal hit survives.
  sql += ` ORDER BY fm.bm25_score ASC, filepath ASC LIMIT ?`;
  params.push(limit);

  return db.prepare(sql).all(...params) as RawFtsRow[];
}

export function probeStrongSignalFTS(
  db: Database,
  query: string,
  names: string[] | undefined,
  filter: MetadataFilter | undefined,
  pathPrefix?: string,
): { topScore: number; secondScore: number } | null {
  // Use deduplicated positive terms (matching searchFTS) against the published
  // FTS dictionary generation so repeated terms or uncommitted dict edits
  // cannot falsely trigger strong-signal bypass.
  const dictSnapshot = getPublishedDbZhDictSnapshot(db);
  const parsed = parseFTS5Query(query, dictSnapshot);
  if (parsed.positive.length === 0) return null;
  // Multi-word quoted/negated CJK phrases need post-verification; skip fast bypass.
  if (parsed.negativePhrasePatterns.length > 0 || parsed.positive.some(t => Boolean(t.exactPhrasePattern))) {
    return null;
  }
  const andQuery = attachFtsNegatives(parsed.positive.map(t => t.ftsTerm).join(" AND "), parsed.negative);

  const params: (string | number)[] = [andQuery];
  const compiledPathPrefix = compilePathPrefixFilter(pathPrefix, "d");
  const scoped = Boolean(names || filter || compiledPathPrefix);

  let sql = `
    WITH fts_matches AS ${scoped ? "MATERIALIZED " : ""}(
      SELECT rowid, ${FTS_BM25_WEIGHTS_SQL} as bm25_score
      FROM documents_fts
      WHERE documents_fts MATCH ?
      ${scoped ? "" : `ORDER BY bm25_score ASC LIMIT ${STRONG_SIGNAL_INNER_LIMIT}`}
    )
    SELECT fm.bm25_score
    FROM fts_matches fm
    JOIN documents d ON d.id = fm.rowid
    ${filter ? "LEFT JOIN document_metadata dm ON dm.document_id = d.id" : ""}
    WHERE d.active = 1
  `;

  if (names) {
    sql += ` AND d.collection IN (SELECT value FROM json_each(?))`;
    params.push(JSON.stringify(names));
  }

  if (compiledPathPrefix) {
    sql += ` AND ${compiledPathPrefix.sql}`;
    params.push(...compiledPathPrefix.params);
  }

  if (filter) {
    const compiledFilter = compileMetadataFilter(filter, "d");
    sql += ` AND dm.extraction_version = ${METADATA_EXTRACTION_VERSION} AND dm.extraction_error IS NULL AND ${compiledFilter.sql}`;
    params.push(...compiledFilter.params);
  }

  sql += ` ORDER BY fm.bm25_score ASC LIMIT 2`;

  const rows = db.prepare(sql).all(...params) as { bm25_score: number }[];
  if (rows.length === 0) return null;

  return {
    topScore: normalizeBm25Score(rows[0]!.bm25_score),
    secondScore: rows[1] ? normalizeBm25Score(rows[1].bm25_score) : 0,
  };
}

function materializeFtsResults(db: Database, rows: readonly { row: RawFtsRow; score: number }[]): SearchResult[] {
  return rows.map(({ row, score }) => {
    const collectionName = row.filepath.split('//')[1]?.split('/')[0] || "";
    return {
      filepath: row.filepath,
      displayPath: row.display_path,
      title: row.title,
      hash: row.hash,
      docid: getDocid(row.hash),
      collectionName,
      modifiedAt: "",  // Not available in FTS query
      bodyLength: row.body.length,
      body: row.body,
      context: getContextForFile(db, row.filepath),
      metadata: parseMetadataJson(row.metadata_json),
      score,
      source: "fts" as const,
    };
  });
}

export function searchFTS(
  db: Database,
  query: string,
  limit: number = 20,
  collectionName?: string | readonly string[],
  filter?: MetadataFilter,
  pathPrefix?: string,
): SearchResult[] {
  if (limit <= 0) return [];
  const names = scopedCollectionNames(collectionName);
  const dictSnapshot = getPublishedDbZhDictSnapshot(db);
  const parsed = parseFTS5Query(query, dictSnapshot);
  if (parsed.positive.length === 0) return [];

  let fullBodyStmt: ReturnType<Database["prepare"]> | null = null;
  const fullBodyCache = new Map<string, string>();
  const getFullBody = (row: RawFtsRow): string => {
    if (row.body.length < BODY_CAP_CHARS) return row.body;
    const cached = fullBodyCache.get(row.hash);
    if (cached !== undefined) return cached;
    if (!fullBodyStmt) {
      fullBodyStmt = db.prepare(`SELECT doc FROM content WHERE hash = ?`);
    }
    const full = (fullBodyStmt.get(row.hash) as { doc?: string } | undefined | null)?.doc ?? row.body;
    fullBodyCache.set(row.hash, full);
    return full;
  };

  const scored = executeFtsScoring(parsed, limit, {
    runRaw: (ftsQuery, rowLimit) => runRawFTSQuery(db, ftsQuery, rowLimit, names, filter, pathPrefix),
    getFullBody,
  });

  const results = materializeFtsResults(db, scored.rows);
  const rankScores = new Map<string, number>();
  for (const item of scored.rows) {
    rankScores.set(item.row.filepath, item.rankScore);
  }
  ftsResultMeta.set(results, { ...scored.meta, rankScores });
  return results;
}
