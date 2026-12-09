/**
 * Narrow single-statement queries used by the CLI (spec
 * docs/specs/qmd-cli-sql-ownership.md D4): counts, latest modification,
 * document hash/content, listing with metadata, SQLite/sqlite-vec versions,
 * embedding fingerprint groups, and LIKE-pattern escaping.
 *
 * One function per SQL statement. These are internal helpers: not re-exported
 * from src/index.ts and not on the Store object's public interface (D6). Do not
 * consolidate; each mirrors exactly the SQL the CLI used to run inline so the
 * relocation stays behavior-preserving.
 */

import { type Database } from "./db.js";

/** SELECT COUNT(*) FROM documents WHERE active = 1 */
export function countActiveDocuments(db: Database): number {
  return (db.prepare(`SELECT COUNT(*) as count FROM documents WHERE active = 1`).get() as { count: number }).count;
}

/** SELECT COUNT(*) FROM content_vectors */
export function countContentVectors(db: Database): number {
  return (db.prepare(`SELECT COUNT(*) as count FROM content_vectors`).get() as { count: number }).count;
}

/** SELECT MAX(modified_at) FROM documents WHERE active = 1 */
export function getLatestDocumentModifiedAt(db: Database): string | null {
  return (db.prepare(`SELECT MAX(modified_at) as latest FROM documents WHERE active = 1`).get() as { latest: string | null }).latest;
}

/**
 * SELECT d.hash FROM documents WHERE collection+path AND active=1.
 * Source of a document's docid (first 6 hash chars). Distinct from
 * findDocuments(): returns only the hash, no body. See spec §8.3.
 */
export function getDocumentHash(db: Database, collection: string, path: string): string | null {
  const row = db.prepare(`
    SELECT d.hash as hash
    FROM documents d
    WHERE d.collection = ? AND d.path = ? AND d.active = 1
  `).get(collection, path) as { hash: string } | null;
  return row?.hash ?? null;
}

/** SELECT content.doc AS body, d.title WHERE collection+path AND active=1. */
export function getDocumentContent(db: Database, collection: string, path: string): { body: string; title: string } | null {
  return (db.prepare(`
    SELECT content.doc as body, d.title
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.collection = ? AND d.path = ? AND d.active = 1
  `).get(collection, path) as { body: string; title: string } | undefined) ?? null;
}

/** SELECT COUNT(*) FROM documents WHERE collection=? AND active=1. */
export function countDocumentsInCollection(db: Database, collection: string): number {
  return (db.prepare(`
    SELECT COUNT(*) as file_count
    FROM documents d
    WHERE d.collection = ? AND d.active = 1
  `).get(collection) as { file_count: number }).file_count;
}

/**
 * List active documents in a collection with title/mtime/size, ordered by path.
 * Optional pathPrefix restricts to paths under it, matched literally (LIKE
 * wildcards in the prefix are escaped). Verbatim relocation of qmd.ts's
 * listFiles query (both variants).
 */
export function listDocumentsWithMeta(
  db: Database,
  collection: string,
  pathPrefix?: string
): { path: string; title: string; modified_at: string; size: number }[] {
  type Row = { path: string; title: string; modified_at: string; size: number };
  if (pathPrefix) {
    return db.prepare(`
      SELECT d.path, d.title, d.modified_at, LENGTH(ct.doc) as size
      FROM documents d
      JOIN content ct ON d.hash = ct.hash
      WHERE d.collection = ? AND d.path LIKE ? ESCAPE '#' AND d.active = 1
      ORDER BY d.path
    `).all(collection, `${escapeLikePattern(pathPrefix)}%`) as Row[];
  }
  return db.prepare(`
    SELECT d.path, d.title, d.modified_at, LENGTH(ct.doc) as size
    FROM documents d
    JOIN content ct ON d.hash = ct.hash
    WHERE d.collection = ? AND d.active = 1
    ORDER BY d.path
  `).all(collection) as Row[];
}

/** SELECT sqlite_version() — kept separate from getVecVersion so a failure in
 * one doctor probe does not swallow the other (spec §8.2). */
export function getSqliteVersion(db: Database): string {
  return (db.prepare(`SELECT sqlite_version() AS version`).get() as { version: string }).version;
}

/** SELECT vec_version() (requires the sqlite-vec extension). Separate from
 * getSqliteVersion for independent doctor failure semantics (spec §8.2). */
export function getVecVersion(db: Database): string {
  return (db.prepare(`SELECT vec_version() AS version`).get() as { version: string }).version;
}

/** GROUP BY model+embed_fingerprint over content_vectors (doctor fingerprint report). */
export function getEmbeddingFingerprintGroups(
  db: Database
): { model: string; fingerprint: string; docs: number; chunks: number }[] {
  return db.prepare(`
    SELECT model, embed_fingerprint AS fingerprint, COUNT(DISTINCT hash) AS docs, COUNT(*) AS chunks
    FROM content_vectors
    GROUP BY model, embed_fingerprint
    ORDER BY chunks DESC, model, embed_fingerprint
  `).all() as { model: string; fingerprint: string; docs: number; chunks: number }[];
}

/**
 * Escape a user-supplied string so it is matched literally by SQLite LIKE.
 * Uses '#' as the ESCAPE character (avoids quote-escaping pitfalls with '\\').
 */
export function escapeLikePattern(value: string): string {
  return value.replace(/#/g, "##").replace(/%/g, "#%").replace(/_/g, "#_");
}

/**
 * Title and first 512 characters of the first 50 active documents (by id).
 * Used by the CLI to suggest the Chinese language preset.
 */
export function sampleActiveDocumentText(db: Database): { title: string; sample: string }[] {
  return db.prepare(`
      SELECT d.title AS title, SUBSTR(content.doc, 1, 512) AS sample
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.active = 1
      ORDER BY d.id
      LIMIT 50
    `).all() as { title: string; sample: string }[];
}
