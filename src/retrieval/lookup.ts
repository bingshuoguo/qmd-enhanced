/**
 * Document lookup for get / multi-get: docid parsing, fuzzy and glob
 * matching, ignore rules, comma-separated lists, and body reads.
 */

import picomatch from "picomatch";
import { type Database } from "../storage/db.js";
import { homedir, isVirtualPath, parseVirtualPath } from "../core/paths.js";
import {
  type DocumentExcludedByIgnore,
  type DocumentResult,
  type DocumentLookupError,
  getDocid,
  type MultiGetResult,
} from "../core/results.js";
import { getStoreCollections } from "../storage/collections.js";
import { escapeLikePattern } from "../storage/queries.js";
import { getContextForFile } from "../storage/contexts.js";

export const DEFAULT_MULTI_GET_MAX_BYTES = 64 * 1024; // 64KB

function levenshtein(a: string, b: string): number {
  const m = a.length, n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const dp: number[][] = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i]![0] = i;
  for (let j = 0; j <= n; j++) dp[0]![j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i]![j] = Math.min(
        dp[i - 1]![j]! + 1,
        dp[i]![j - 1]! + 1,
        dp[i - 1]![j - 1]! + cost
      );
    }
  }
  return dp[m]![n]!;
}

/**
 * Normalize a docid input by stripping surrounding quotes and leading #.
 * Handles: "#abc123", 'abc123', "abc123", #abc123, abc123
 * Returns the bare hex string.
 */
export function normalizeDocid(docid: string): string {
  let normalized = docid.trim();

  // Strip surrounding quotes (single or double)
  if ((normalized.startsWith('"') && normalized.endsWith('"')) ||
      (normalized.startsWith("'") && normalized.endsWith("'"))) {
    normalized = normalized.slice(1, -1);
  }

  // Strip leading # if present
  if (normalized.startsWith('#')) {
    normalized = normalized.slice(1);
  }

  return normalized;
}

/**
 * Check if a string looks like a docid reference.
 * Accepts: #abc123, abc123, "#abc123", "abc123", '#abc123', 'abc123'
 * Returns true if the normalized form is a valid hex string of 6+ chars.
 */
export function isDocid(input: string): boolean {
  const normalized = normalizeDocid(input);
  // Must be at least 6 hex characters
  return normalized.length >= 6 && /^[a-f0-9]+$/i.test(normalized);
}

/**
 * Find a document by its short docid (first 6 characters of hash).
 * Returns the document's virtual path if found, null otherwise.
 * If multiple documents match the same short hash (collision), returns the first one.
 *
 * Accepts lenient input: #abc123, abc123, "#abc123", "abc123"
 */
export function findDocumentByDocid(db: Database, docid: string): { filepath: string; hash: string } | null {
  const shortHash = normalizeDocid(docid);

  if (shortHash.length < 1) return null;

  // Look up documents where hash starts with the short hash
  const doc = db.prepare(`
    SELECT 'qmd://' || d.collection || '/' || d.path as filepath, d.hash
    FROM documents d
    WHERE d.hash LIKE ? AND d.active = 1
    LIMIT 1
  `).get(`${shortHash}%`) as { filepath: string; hash: string } | null;

  return doc;
}

export function findSimilarFiles(db: Database, query: string, maxDistance: number = 3, limit: number = 5): string[] {
  const stmt = db.prepare(`
    SELECT d.path
    FROM documents d
    WHERE d.active = 1
  `);
  // Large-result query (all active docs, up to 9k): iterate to bound heap
  const queryLower = query.toLowerCase();
  const scored: { path: string; dist: number }[] = [];
  for (const f of stmt.iterate() as IterableIterator<{ path: string }>) {
    const dist = levenshtein(f.path.toLowerCase(), queryLower);
    if (dist <= maxDistance) scored.push({ path: f.path, dist });
  }
  return scored
    .sort((a, b) => a.dist - b.dist)
    .slice(0, limit)
    .map(f => f.path);
}

export function matchFilesByGlob(db: Database, pattern: string): { filepath: string; displayPath: string; bodyLength: number }[] {
  const stmt = db.prepare(`
    SELECT
      'qmd://' || d.collection || '/' || d.path as virtual_path,
      LENGTH(content.doc) as body_length,
      d.path,
      d.collection
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.active = 1
    ORDER BY d.collection, d.path
  `);
  // Large-result query: iterate to bound heap (all active docs). The order is
  // explicit because scan order follows insertion, which follows the
  // filesystem's readdir order and differs between macOS and Linux.
  const isMatch = picomatch(pattern);
  const results: { filepath: string; displayPath: string; bodyLength: number }[] = [];
  for (const f of stmt.iterate() as IterableIterator<{ virtual_path: string; body_length: number; path: string; collection: string }>) {
    if (isMatch(f.virtual_path) || isMatch(f.path) || isMatch(f.collection + '/' + f.path)) {
      results.push({
        filepath: f.virtual_path,
        displayPath: f.path,
        bodyLength: f.body_length,
      });
    }
  }
  return results;
}

type DbDocRow = {
  virtual_path: string;
  display_path: string;
  title: string;
  hash: string;
  collection: string;
  path: string;
  modified_at: string;
  body_length: number;
  body?: string;
};

function normalizeLookupPathForIgnore(path: string): string {
  let normalized = path.replace(/\\/g, '/').trim();
  if (normalized.startsWith('~/')) {
    normalized = homedir() + normalized.slice(1);
  }
  return normalized;
}

function matchesIgnoreRule(relativePath: string, rule: string): boolean {
  const normalizedPath = relativePath.replace(/\\/g, '/').replace(/^\/+/, '');
  const normalizedRule = rule.replace(/\\/g, '/').replace(/^\/+/, '');
  const isMatch = picomatch(normalizedRule, { dot: true });
  return isMatch(normalizedPath);
}

function getIgnoredLookupMatch(db: Database, query: string): DocumentExcludedByIgnore | null {
  const normalizedQuery = normalizeLookupPathForIgnore(query);
  const parsedVirtual = isVirtualPath(normalizedQuery) ? parseVirtualPath(normalizedQuery) : null;
  const collections = getStoreCollections(db);

  for (const coll of collections) {
    if (!coll.ignore || coll.ignore.length === 0) continue;

    const candidates: string[] = [];

    if (parsedVirtual) {
      if (parsedVirtual.collectionName !== coll.name) continue;
      candidates.push(parsedVirtual.path);
    } else if (normalizedQuery.startsWith(coll.path + '/')) {
      candidates.push(normalizedQuery.slice(coll.path.length + 1));
    } else if (!normalizedQuery.startsWith('/')) {
      const collectionPrefix = `${coll.name}/`;
      if (normalizedQuery.startsWith(collectionPrefix)) {
        candidates.push(normalizedQuery.slice(collectionPrefix.length));
      } else {
        candidates.push(normalizedQuery);
      }
    }

    for (const candidate of candidates) {
      for (const rule of coll.ignore) {
        if (matchesIgnoreRule(candidate, rule)) {
          return {
            error: "excluded_by_ignore",
            query,
            collection: coll.name,
            path: candidate,
            rule,
          };
        }
      }
    }
  }

  return null;
}

/**
 * Find a document by filename/path, docid (#hash), or with fuzzy matching.
 * Returns document metadata without body by default.
 *
 * Supports:
 * - Virtual paths: qmd://collection/path/to/file.md
 * - Absolute paths: /path/to/file.md
 * - Relative paths: path/to/file.md
 * - Short docid: #abc123 (first 6 chars of hash)
 */
export function findDocument(db: Database, filename: string, options: { includeBody?: boolean } = {}): DocumentResult | DocumentLookupError {
  let filepath = filename;
  const colonMatch = filepath.match(/:(\d+)$/);
  if (colonMatch) {
    filepath = filepath.slice(0, -colonMatch[0].length);
  }

  // Check if this is a docid lookup (#abc123, abc123, "#abc123", "abc123", etc.)
  if (isDocid(filepath)) {
    const docidMatch = findDocumentByDocid(db, filepath);
    if (docidMatch) {
      filepath = docidMatch.filepath;
    } else {
      return { error: "not_found", query: filename, similarFiles: [] };
    }
  }

  if (filepath.startsWith('~/')) {
    filepath = homedir() + filepath.slice(1);
  }

  const bodyCol = options.includeBody ? `, content.doc as body` : ``;

  // Build computed columns
  // Note: absoluteFilepath is computed from YAML collections after query
  const selectCols = `
    'qmd://' || d.collection || '/' || d.path as virtual_path,
    d.collection || '/' || d.path as display_path,
    d.title,
    d.hash,
    d.collection,
    d.modified_at,
    LENGTH(content.doc) as body_length
    ${bodyCol}
  `;

  // Try to match by virtual path first
  let doc = db.prepare(`
    SELECT ${selectCols}
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE 'qmd://' || d.collection || '/' || d.path = ? AND d.active = 1
  `).get(filepath) as DbDocRow | null;

  // Try fuzzy match by virtual path
  if (!doc) {
    doc = db.prepare(`
      SELECT ${selectCols}
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE 'qmd://' || d.collection || '/' || d.path LIKE ? ESCAPE '#' AND d.active = 1
      LIMIT 1
    `).get(`%${escapeLikePattern(filepath)}`) as DbDocRow | null;
  }

  // Try to match by absolute path (requires looking up collection paths from DB)
  if (!doc && !filepath.startsWith('qmd://')) {
    const collections = getStoreCollections(db);
    for (const coll of collections) {
      let relativePath: string | null = null;

      // If filepath is absolute and starts with collection path, extract relative part
      if (filepath.startsWith(coll.path + '/')) {
        relativePath = filepath.slice(coll.path.length + 1);
      }
      // Otherwise treat filepath as relative to collection
      else if (!filepath.startsWith('/')) {
        relativePath = filepath;
      }

      if (relativePath) {
        doc = db.prepare(`
          SELECT ${selectCols}
          FROM documents d
          JOIN content ON content.hash = d.hash
          WHERE d.collection = ? AND d.path = ? AND d.active = 1
        `).get(coll.name, relativePath) as DbDocRow | null;
        if (doc) break;
      }
    }
  }

  if (!doc) {
    const ignored = getIgnoredLookupMatch(db, filepath);
    if (ignored) return ignored;

    const similar = findSimilarFiles(db, filepath, 5, 5);
    return { error: "not_found", query: filename, similarFiles: similar };
  }

  // Get context using virtual path
  const virtualPath = doc.virtual_path || `qmd://${doc.collection}/${doc.display_path}`;
  const context = getContextForFile(db, virtualPath);

  return {
    filepath: virtualPath,
    displayPath: doc.display_path,
    title: doc.title,
    context,
    hash: doc.hash,
    docid: getDocid(doc.hash),
    collectionName: doc.collection,
    modifiedAt: doc.modified_at,
    bodyLength: doc.body_length,
    ...(options.includeBody && doc.body !== undefined && { body: doc.body }),
  };
}

/**
 * Get the body content for a document
 * Optionally slice by line range
 */
export function getDocumentBody(db: Database, doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number): string | null {
  const filepath = doc.filepath;

  // Try to resolve document by filepath (absolute or virtual)
  let row: { body: string } | null = null;

  // Try virtual path first
  if (filepath.startsWith('qmd://')) {
    row = db.prepare(`
      SELECT content.doc as body
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE 'qmd://' || d.collection || '/' || d.path = ? AND d.active = 1
    `).get(filepath) as { body: string } | null;
  }

  // Try absolute path by looking up in DB store_collections
  if (!row) {
    const collections = getStoreCollections(db);
    for (const coll of collections) {
      if (filepath.startsWith(coll.path + '/')) {
        const relativePath = filepath.slice(coll.path.length + 1);
        row = db.prepare(`
          SELECT content.doc as body
          FROM documents d
          JOIN content ON content.hash = d.hash
          WHERE d.collection = ? AND d.path = ? AND d.active = 1
        `).get(coll.name, relativePath) as { body: string } | null;
        if (row) break;
      }
    }
  }

  if (!row) return null;

  let body = row.body;
  if (fromLine !== undefined || maxLines !== undefined) {
    const lines = body.split('\n');
    const start = Math.max(0, (fromLine || 1) - 1);
    const end = maxLines !== undefined ? start + maxLines : lines.length;
    body = lines.slice(start, end).join('\n');
  }

  return body;
}



export type CommaListMatch = {
  collection: string;
  path: string;
  virtualPath: string;
  bodyLength: number;
};

export type CommaListResolve =
  | { ok: true; match: CommaListMatch }
  | { ok: false; error: string };

type CommaListRow = {
  collection: string;
  path: string;
  virtual_path: string;
  body_length: number;
};

function commaListSelect(db: Database, whereSql: string, params: string[]): CommaListRow[] {
  return db.prepare(`
    SELECT
      d.collection,
      d.path,
      'qmd://' || d.collection || '/' || d.path as virtual_path,
      LENGTH(content.doc) as body_length
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.active = 1 AND (${whereSql})
    ORDER BY d.collection, d.path
  `).all(...params) as CommaListRow[];
}

function finishCommaListResolve(db: Database, name: string, rows: CommaListRow[]): CommaListResolve {
  if (rows.length === 1) {
    const row = rows[0]!;
    return {
      ok: true,
      match: {
        collection: row.collection,
        path: row.path,
        virtualPath: row.virtual_path,
        bodyLength: row.body_length,
      },
    };
  }
  if (rows.length > 1) {
    return {
      ok: false,
      error: `Ambiguous path ${name}: ${rows.map(r => r.virtual_path).join(", ")}`,
    };
  }
  const similar = findSimilarFiles(db, name, 5, 3);
  let msg = `File not found: ${name}`;
  if (similar.length > 0) {
    msg += ` (did you mean: ${similar.join(", ")}?)`;
  }
  return { ok: false, error: msg };
}

/**
 * Resolve one comma-list name for multi-get (shared by CLI and SDK/MCP).
 *
 * Match order: docid / qmd:// URI (exact only), then exact collection-prefixed
 * path, then exact document path, then a path-boundary suffix (`.../name`).
 * Unanchored LIKE is never used, so a fragment like `NTAX.md` cannot silently
 * fetch `SYNTAX.md`. Multiple hits at the same tier error with the candidate
 * list instead of `LIMIT 1` (#759).
 */
export function resolveCommaListName(db: Database, name: string): CommaListResolve {
  const trimmed = name.trim();
  if (!trimmed) {
    return { ok: false, error: `File not found: ${name}` };
  }

  if (isDocid(trimmed)) {
    const docidMatch = findDocumentByDocid(db, trimmed);
    if (!docidMatch) return finishCommaListResolve(db, trimmed, []);
    const rows = commaListSelect(
      db,
      `'qmd://' || d.collection || '/' || d.path = ?`,
      [docidMatch.filepath],
    );
    return finishCommaListResolve(db, trimmed, rows);
  }

  if (isVirtualPath(trimmed)) {
    const parsed = parseVirtualPath(trimmed);
    if (!parsed) return finishCommaListResolve(db, trimmed, []);
    const rows = commaListSelect(
      db,
      `d.collection = ? AND d.path = ?`,
      [parsed.collectionName, parsed.path],
    );
    return finishCommaListResolve(db, trimmed, rows);
  }

  // 1. Exact collection-prefixed path (collection/relpath)
  let rows = commaListSelect(db, `d.collection || '/' || d.path = ?`, [trimmed]);
  if (rows.length > 0) return finishCommaListResolve(db, trimmed, rows);

  // 2. Exact document path
  rows = commaListSelect(db, `d.path = ?`, [trimmed]);
  if (rows.length > 0) return finishCommaListResolve(db, trimmed, rows);

  // 3. Path-boundary suffix: matches `dir/name`, not mid-filename fragments
  rows = commaListSelect(
    db,
    `d.path LIKE ? ESCAPE '#'`,
    [`%/${escapeLikePattern(trimmed)}`],
  );
  return finishCommaListResolve(db, trimmed, rows);
}

/**
 * Find multiple documents by glob pattern or comma-separated list
 * Returns documents without body by default (use getDocumentBody to load)
 */
export function findDocuments(
  db: Database,
  pattern: string,
  options: { includeBody?: boolean; maxBytes?: number } = {}
): { docs: MultiGetResult[]; errors: string[] } {
  const isCommaSeparated = pattern.includes(',') && !pattern.includes('*') && !pattern.includes('?') && !pattern.includes('{');
  const isSingleDocid = isDocid(pattern);
  const errors: string[] = [];
  const maxBytes = options.maxBytes ?? DEFAULT_MULTI_GET_MAX_BYTES;

  const bodyCol = options.includeBody ? `, content.doc as body` : ``;
  const selectCols = `
    'qmd://' || d.collection || '/' || d.path as virtual_path,
    d.collection || '/' || d.path as display_path,
    d.title,
    d.hash,
    d.collection,
    d.modified_at,
    LENGTH(content.doc) as body_length
    ${bodyCol}
  `;

  let fileRows: DbDocRow[];

  if (isCommaSeparated || isSingleDocid) {
    const names = isCommaSeparated
      ? pattern.split(',').map(s => s.trim()).filter(Boolean)
      : [pattern.trim()].filter(Boolean);
    fileRows = [];
    for (const name of names) {
      const resolved = resolveCommaListName(db, name);
      if (!resolved.ok) {
        errors.push(resolved.error);
        continue;
      }
      const doc = db.prepare(`
        SELECT ${selectCols}
        FROM documents d
        JOIN content ON content.hash = d.hash
        WHERE d.collection = ? AND d.path = ? AND d.active = 1
      `).get(resolved.match.collection, resolved.match.path) as DbDocRow | null;
      if (doc) {
        fileRows.push(doc);
      } else {
        errors.push(`File not found: ${name}`);
      }
    }
  } else {
    // Glob pattern match
    const matched = matchFilesByGlob(db, pattern);
    if (matched.length === 0) {
      errors.push(`No files matched pattern: ${pattern}`);
      return { docs: [], errors };
    }
    const virtualPaths = matched.map(m => m.filepath);
    const placeholders = virtualPaths.map(() => '?').join(',');
    fileRows = db.prepare(`
      SELECT ${selectCols}
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE 'qmd://' || d.collection || '/' || d.path IN (${placeholders}) AND d.active = 1
    `).all(...virtualPaths) as DbDocRow[];
  }

  const results: MultiGetResult[] = [];

  for (const row of fileRows) {
    // Get context using virtual path
    const virtualPath = row.virtual_path || `qmd://${row.collection}/${row.display_path}`;
    const context = getContextForFile(db, virtualPath);

    if (row.body_length > maxBytes) {
      results.push({
        doc: { filepath: virtualPath, displayPath: row.display_path },
        skipped: true,
        skipReason: `File too large (${Math.round(row.body_length / 1024)}KB > ${Math.round(maxBytes / 1024)}KB)`,
      });
      continue;
    }

    results.push({
      doc: {
        filepath: virtualPath,
        displayPath: row.display_path,
        title: row.title || row.display_path.split('/').pop() || row.display_path,
        context,
        hash: row.hash,
        docid: getDocid(row.hash),
        collectionName: row.collection,
        modifiedAt: row.modified_at,
        bodyLength: row.body_length,
        ...(options.includeBody && row.body !== undefined && { body: row.body }),
      },
      skipped: false,
    });
  }

  return { docs: results, errors };
}
