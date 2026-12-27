/**
 * content and documents rows: content hashing, title extraction, insert,
 * update, deactivate, and active-path listing.
 */

import { createHash } from "node:crypto";
import { type Database } from "./db.js";
import { rebuildDocumentFTS } from "./fts-index.js";
import { handelize } from "../core/paths.js";

/**
 * Synchronous core of {@link hashContent}. Callers that hash while their write
 * batch holds the connection's transaction (collection scans, the CLI index
 * loop) must use this: awaiting a hash hands that transaction to whatever else
 * runs during the suspension.
 */
export function hashContentSync(content: string): string {
  return createHash("sha256").update(content).digest("hex");
}

export async function hashContent(content: string): Promise<string> {
  return hashContentSync(content);
}

const titleExtractors: Record<string, (content: string) => string | null> = {
  '.md': (content) => {
    const match = content.match(/^##?[ \t]+([^\r\n]+)$/m);
    if (match) {
      const title = (match[1] ?? "").trim();
      if (title === "📝 Notes" || title === "Notes") {
        const nextMatch = content.match(/^##[ \t]+([^\r\n]+)$/m);
        if (nextMatch?.[1]) return nextMatch[1].trim();
      }
      return title;
    }
    return null;
  },
  '.org': (content) => {
    const titleProp = content.match(/^#\+TITLE:\s*(.+)$/im);
    if (titleProp?.[1]) return titleProp[1].trim();
    const heading = content.match(/^\*+\s+(.+)$/m);
    if (heading?.[1]) return heading[1].trim();
    return null;
  },
};

export function contentTitle(content: string, filename: string): string | null {
  const ext = filename.slice(filename.lastIndexOf('.')).toLowerCase();
  return titleExtractors[ext]?.(content) || null;
}

export function filenameTitle(filename: string): string {
  return filename.replace(/\.[^.]+$/, "").split("/").pop() || filename;
}

export function extractTitle(content: string, filename: string): string {
  return contentTitle(content, filename) ?? filenameTitle(filename);
}

/**
 * Insert content into the content table (content-addressable storage).
 * Uses INSERT OR IGNORE so duplicate hashes are skipped.
 */
export function insertContent(db: Database, hash: string, content: string, createdAt: string): void {
  db.prepare(`INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)`)
    .run(hash, content, createdAt);
}

/**
 * Insert a new document into the documents table.
 * Returns the document's id so callers can attach document-scoped state.
 */
export function insertDocument(
  db: Database,
  collectionName: string,
  path: string,
  title: string,
  hash: string,
  createdAt: string,
  modifiedAt: string
): number {
  db.prepare(`
    INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
    VALUES (?, ?, ?, ?, ?, ?, 1)
    ON CONFLICT(collection, path) DO UPDATE SET
      title = excluded.title,
      hash = excluded.hash,
      modified_at = excluded.modified_at,
      active = 1
  `).run(collectionName, path, title, hash, createdAt, modifiedAt);

  const row = db.prepare(`SELECT id FROM documents WHERE collection = ? AND path = ?`).get(collectionName, path) as { id: number } | undefined;
  if (!row) throw new Error(`Document row missing after insert: ${collectionName}/${path}`);

  rebuildDocumentFTS(db, row.id);
  return row.id;
}

/**
 * Find an active document by collection name and path.
 */
export function findActiveDocument(
  db: Database,
  collectionName: string,
  path: string
): { id: number; hash: string; title: string } | null {
  const row = db.prepare(`
    SELECT id, hash, title FROM documents
    WHERE collection = ? AND path = ? AND active = 1
  `).get(collectionName, path) as { id: number; hash: string; title: string } | undefined;
  return row ?? null;
}

/**
 * Find an active document, falling back to a legacy handalized-path match.
 * If found under the pre-2.6 slug, renames it in-place and rebuilds the
 * FTS entry. Embeddings are keyed by content hash, so the rename is
 * safe — no re-embedding required.
 *
 * `livePaths`, when given, is the set of literal paths of every file in the
 * current scan of this collection. A legacy row whose path is in that set
 * belongs to a *different* file that still exists on disk, so it must never be
 * adopted — renaming it would evict that file from the index (#717).
 *
 * @internal Used by reindexCollection and indexFiles during qmd update.
 * Returns null if the document does not exist under either path.
 */
export function findOrMigrateLegacyDocument(
  db: Database,
  collectionName: string,
  path: string,
  livePaths?: ReadonlySet<string>
): { id: number; hash: string; title: string } | null {
  const existing = findActiveDocument(db, collectionName, path);
  if (existing) return existing;

  // Do not use a case-insensitive fallback here. Case-sensitive filesystems can
  // contain distinct paths such as `README.md` and `readme.md`; collapsing them
  // makes one document disappear on every update. Legacy case-only migrations
  // require an explicit, operator-reviewed migration instead of implicit lookup.

  // Handalized-path match: existing DBs indexed with handelize() stored slugged paths
  // like "Budget-Revenue-Q4-2024.md" for a raw path like "Budget & Revenue (Q4) [2024].md".
  // Try matching the handalized form of the incoming raw path against the DB so that
  // qmd update on an old index can rename the row to the literal path.
  //
  // Many literal paths map onto the same slug ("a b.md", "a_b.md", "a-b.md"), so
  // a match is only evidence of a stale row when no live file already owns that
  // path. Without this guard, indexing "2026_06_16.md" next to an existing
  // "2026-06-16.md" renames the latter's row and the hyphenated file silently
  // disappears from the index (#717).
  type LegacyRow = { id: number; hash: string; title: string; path: string };
  let legacyHandalized: LegacyRow | undefined;
  try {
    const handleized = handelize(path);
    if (handleized !== path) {
      const row = db.prepare(`
        SELECT id, hash, title, path FROM documents
        WHERE collection = ? AND path = ? AND active = 1
        ORDER BY id
        LIMIT 1
      `).get(collectionName, handleized) as LegacyRow | undefined;
      if (row && !livePaths?.has(row.path)) legacyHandalized = row;
    }
  } catch {
    // handelize throws on invalid paths; just skip
  }

  const legacy = legacyHandalized;
  if (!legacy) return null;

  // Wrap rename + FTS rebuild in a transaction for atomicity.
  const migrate = db.transaction(() => {
    // Use OR IGNORE so a UNIQUE conflict (e.g. both "readme.md" and
    // "README.md" already exist) is a no-op rather than crashing.
    const result = db.prepare(
      `UPDATE OR IGNORE documents SET path = ? WHERE id = ? AND active = 1`
    ).run(path, legacy.id);

    if (result.changes === 0) return false;

    rebuildDocumentFTS(db, legacy.id);

    return true;
  });

  if (!migrate()) return null;

  return findActiveDocument(db, collectionName, path);
}

/**
 * Update the title and modified_at timestamp for a document.
 */
export function updateDocumentTitle(
  db: Database,
  documentId: number,
  title: string,
  modifiedAt: string
): void {
  db.prepare(`UPDATE documents SET title = ?, modified_at = ? WHERE id = ?`)
    .run(title, modifiedAt, documentId);
  rebuildDocumentFTS(db, documentId);
}

/**
 * Update an existing document's hash, title, and modified_at timestamp.
 * Used when content changes but the file path stays the same.
 */
export function updateDocument(
  db: Database,
  documentId: number,
  title: string,
  hash: string,
  modifiedAt: string
): void {
  db.prepare(`UPDATE documents SET title = ?, hash = ?, modified_at = ? WHERE id = ?`)
    .run(title, hash, modifiedAt, documentId);
  rebuildDocumentFTS(db, documentId);
}

/**
 * Deactivate a document (mark as inactive but don't delete).
 */
export function deactivateDocument(db: Database, collectionName: string, path: string): void {
  db.prepare(`UPDATE documents SET active = 0 WHERE collection = ? AND path = ? AND active = 1`)
    .run(collectionName, path);
}

/**
 * Get all active document paths for a collection.
 */
export function getActiveDocumentPaths(db: Database, collectionName: string): string[] {
  const stmt = db.prepare(`
    SELECT path FROM documents WHERE collection = ? AND active = 1
  `);
  // Large-result query (up to 5k per collection): use iterate() to bound heap
  const paths: string[] = [];
  for (const r of stmt.iterate(collectionName) as IterableIterator<{ path: string }>) {
    paths.push(r.path);
  }
  return paths;
}
