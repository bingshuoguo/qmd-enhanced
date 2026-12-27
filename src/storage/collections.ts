/**
 * store_collections rows, global/path contexts stored on them, YAML config
 * sync (syncConfigToDb), and collection lifecycle in the index: lookup,
 * listing, remove, rename, published-rename reconciliation, and qmd:// path
 * resolution against collection roots.
 */

import { createHash } from "node:crypto";
import { IndexError } from "../core/index-error.js";
import { directChanges, type Database } from "./db.js";
import {
  parseVirtualPath,
  resolve,
  isPathInsideDir,
  buildVirtualPath,
} from "../core/paths.js";
import { initializeProcessorSchema, renameProcessorState, removeProcessorState } from "./processor-state.js";
import {
  documentsFtsExists,
  rebuildFTSForTokenizerSignature,
  type FtsRefreshId,
  refreshFtsRowsFromDocuments,
} from "./fts-index.js";
import { getUserVersion, FTS_SYNC_TRIGGERS_VERSION } from "./migrations.js";
import {
  resolveCollectionId,
  vecLayout,
  VEC_TABLE,
  vecInteger,
  VEC_ROWS_TABLE,
  deleteCollectionId,
  renameCollectionId,
} from "./vec-layout.js";
import { isSqliteVecAvailable } from "./schema.js";
import {
  type NamedCollection,
  type ContextMap,
  type Collection,
  type CollectionConfig,
} from "../config/collections.js";
import { copyCommandProcessorSpec } from "../core/processor-spec.js";

/**
 * Resolve a virtual path to absolute filesystem path.
 */
export function resolveVirtualPath(db: Database, virtualPath: string): string | null {
  const parsed = parseVirtualPath(virtualPath);
  if (!parsed) return null;

  const coll = getCollectionByName(db, parsed.collectionName);
  if (!coll) return null;

  const resolved = resolve(coll.pwd, parsed.path);
  if (!isPathInsideDir(coll.pwd, resolved)) return null;
  return resolved;
}

/**
 * Convert an absolute filesystem path to a virtual path.
 * Returns null if the file is not in any indexed collection.
 */
export function toVirtualPath(db: Database, absolutePath: string): string | null {
  // Get all collections from DB
  const collections = getStoreCollections(db);

  // Find which collection this absolute path belongs to
  for (const coll of collections) {
    if (absolutePath.startsWith(coll.path + '/') || absolutePath === coll.path) {
      // Extract relative path
      const relativePath = absolutePath.startsWith(coll.path + '/')
        ? absolutePath.slice(coll.path.length + 1)
        : '';

      // Verify this document exists in the database
      const doc = db.prepare(`
        SELECT d.path
        FROM documents d
        WHERE d.collection = ? AND d.path = ? AND d.active = 1
        LIMIT 1
      `).get(coll.name, relativePath) as { path: string } | null;

      if (doc) {
        return buildVirtualPath(coll.name, relativePath);
      }
    }
  }

  return null;
}

type StoreCollectionRow = {
  name: string;
  path: string;
  pattern: string;
  ignore_patterns: string | null;
  include_by_default: number;
  update_command: string | null;
  context: string | null;
};

function rowToNamedCollection(row: StoreCollectionRow, db: Database): NamedCollection {
  const spec = db.prepare("SELECT spec FROM processor_specs WHERE collection = ?").get(row.name) as { spec: string } | undefined;
  return {
    name: row.name,
    ...(spec ? { processor: copyCommandProcessorSpec(JSON.parse(spec.spec)) } : {}),
    path: row.path,
    pattern: row.pattern,
    ...(row.ignore_patterns ? { ignore: JSON.parse(row.ignore_patterns) as string[] } : {}),
    ...(row.include_by_default === 0 ? { includeByDefault: false } : {}),
    ...(row.update_command ? { update: row.update_command } : {}),
    ...(row.context ? { context: JSON.parse(row.context) as ContextMap } : {}),
  };
}

export function getStoreCollections(db: Database): NamedCollection[] {
  const rows = db.prepare(`SELECT * FROM store_collections`).all() as StoreCollectionRow[];
  return rows.map(row => rowToNamedCollection(row, db));
}

export function getStoreCollection(db: Database, name: string): NamedCollection | null {
  const row = db.prepare(`SELECT * FROM store_collections WHERE name = ?`).get(name) as StoreCollectionRow | null | undefined;
  if (row == null) return null;
  return rowToNamedCollection(row, db);
}

export function getStoreGlobalContext(db: Database): string | undefined {
  const row = db.prepare(`SELECT value FROM store_config WHERE key = 'global_context'`).get() as { value: string } | null | undefined;
  if (row == null) return undefined;
  return row.value || undefined;
}

export function getStoreContexts(db: Database): Array<{ collection: string; path: string; context: string }> {
  const results: Array<{ collection: string; path: string; context: string }> = [];

  // Global context
  const globalCtx = getStoreGlobalContext(db);
  if (globalCtx) {
    results.push({ collection: "*", path: "/", context: globalCtx });
  }

  // Collection contexts
  const rows = db.prepare(`SELECT name, context FROM store_collections WHERE context IS NOT NULL`).all() as { name: string; context: string }[];
  for (const row of rows) {
    const ctxMap = JSON.parse(row.context) as ContextMap;
    for (const [path, context] of Object.entries(ctxMap)) {
      results.push({ collection: row.name, path, context });
    }
  }

  return results;
}

export function isExternalCollection(db: Database, name: string): boolean {
  return !!db.prepare('SELECT 1 FROM external_collections WHERE name = ?').get(name);
}

export function assertFileCollection(db: Database, name: string): void {
  if (isExternalCollection(db, name)) throw new IndexError('COLLECTION_CONFLICT', `Collection '${name}' is externally managed`);
}

export function assertExternalName(name: string): void {
  if (typeof name !== 'string' || !name.trim() || /[\\/?\u0000\r\n\p{Cs}]/u.test(name) || name === '.' || name === '..') {
    throw new IndexError('INVALID_DOCUMENTS', 'Invalid external collection name');
  }
}

export function getIndexMetadata(db: Database, name: string): Record<string, unknown> | null {
  const row = db.prepare('SELECT index_metadata FROM external_collections WHERE name = ?').get<{ index_metadata: string | null }>(name);
  return row?.index_metadata ? JSON.parse(row.index_metadata) : null;
}

export function upsertStoreCollection(db: Database, name: string, collection: Omit<Collection, 'pattern'> & { pattern?: string }): void {
  assertFileCollection(db, name);
  const spec = collection.processor === undefined ? undefined : copyCommandProcessorSpec(collection.processor);
  if (spec) {
    db.prepare(`INSERT INTO processor_specs(collection, spec) VALUES (?, ?)
      ON CONFLICT(collection) DO UPDATE SET spec = excluded.spec`).run(name, JSON.stringify(spec));
  } else db.prepare("DELETE FROM processor_specs WHERE collection = ?").run(name);
  db.prepare(`
    INSERT INTO store_collections (name, path, pattern, ignore_patterns, include_by_default, update_command, context)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(name) DO UPDATE SET
      path = excluded.path,
      pattern = excluded.pattern,
      ignore_patterns = excluded.ignore_patterns,
      include_by_default = excluded.include_by_default,
      update_command = excluded.update_command,
      context = excluded.context
  `).run(
    name,
    collection.path,
    collection.pattern || '**/*.md',
    collection.ignore ? JSON.stringify(collection.ignore) : null,
    collection.includeByDefault === false ? 0 : 1,
    collection.update || null,
    collection.context ? JSON.stringify(collection.context) : null,
  );
}

export function deleteStoreCollection(db: Database, name: string): boolean {
  db.prepare(`DELETE FROM store_config WHERE key = ?`).run(`metadata_extractor_sig:${name}`);
  const result = db.prepare(`DELETE FROM store_collections WHERE name = ?`).run(name);
  return result.changes > 0;
}

export function renameStoreCollection(db: Database, oldName: string, newName: string): boolean {
  assertFileCollection(db, newName);
  // Check target doesn't exist
  const existing = db.prepare(`SELECT name FROM store_collections WHERE name = ?`).get(newName) as { name: string } | null | undefined;
  if (existing != null) {
    throw new Error(`Collection '${newName}' already exists`);
  }

  db.prepare(`DELETE FROM store_config WHERE key IN (?, ?)`).run(
    `metadata_extractor_sig:${oldName}`,
    `metadata_extractor_sig:${newName}`,
  );
  const result = db.prepare(`UPDATE store_collections SET name = ? WHERE name = ?`).run(newName, oldName);
  return result.changes > 0;
}

export function updateStoreContext(db: Database, collectionName: string, path: string, text: string): boolean {
  const row = db.prepare(`SELECT context FROM store_collections WHERE name = ?`).get(collectionName) as { context: string | null } | null | undefined;
  if (row == null) return false;

  const ctxMap: ContextMap = row.context ? JSON.parse(row.context) : {};
  ctxMap[path] = text;
  db.prepare(`UPDATE store_collections SET context = ? WHERE name = ?`).run(JSON.stringify(ctxMap), collectionName);
  return true;
}

export function removeStoreContext(db: Database, collectionName: string, path: string): boolean {
  const row = db.prepare(`SELECT context FROM store_collections WHERE name = ?`).get(collectionName) as { context: string | null } | null | undefined;
  if (row == null) return false;
  if (!row.context) return false;

  const ctxMap: ContextMap = JSON.parse(row.context);
  if (!(path in ctxMap)) return false;

  delete ctxMap[path];
  const newCtx = Object.keys(ctxMap).length > 0 ? JSON.stringify(ctxMap) : null;
  db.prepare(`UPDATE store_collections SET context = ? WHERE name = ?`).run(newCtx, collectionName);
  return true;
}

export function setStoreGlobalContext(db: Database, value: string | undefined): void {
  if (value === undefined) {
    db.prepare(`DELETE FROM store_config WHERE key = 'global_context'`).run();
  } else {
    db.prepare(`INSERT INTO store_config (key, value) VALUES ('global_context', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`).run(value);
  }
}

/**
 * Clear the stored config hash so the next sync re-derives `store_collections`
 * from the configuration instead of trusting a hash that was stamped before a
 * direct database write. Every mirror of a configuration mutation uses it: the
 * rows and the hash must not certify different documents.
 */
export function invalidateConfigHash(db: Database): void {
  db.prepare(`DELETE FROM store_config WHERE key = 'config_hash'`).run();
}

/**
 * Sync external config (YAML/inline) into SQLite store_collections.
 * External config always wins. Skips sync if config hash hasn't changed.
 *
 * The whole mirror is one immediate transaction, so a reader never observes a
 * half-applied config and the hash commits with the rows it certifies. Callers
 * that read the config from a file must read it under the file's lock and call
 * this while still holding it — see `CollectionConfigScope.withLockedConfig` —
 * otherwise a mutation another process published between the read and this
 * call is deleted from `store_collections` and the stale hash is stamped over
 * it. Cross-resource atomicity is not claimed: a crash between the file
 * publish and this commit leaves the database behind the file, and the
 * `config_hash` mismatch makes the next sync repair it.
 */
export function syncConfigToDb(db: Database, config: CollectionConfig): void {
  db.exec(`CREATE TABLE IF NOT EXISTS external_collections (name TEXT PRIMARY KEY, index_metadata TEXT)`);
  // Config sync is also used on externally seeded databases before Store opens.
  initializeProcessorSchema(db);
  const configJson = JSON.stringify(config);
  const hash = createHash('sha256').update(configJson).digest('hex');

  const apply = (): void => {
    // Check config hash AND persisted zh_dict — never skip sync if a stale or
    // untrusted `store_config.zh_dict` disagrees with the sanitized config.
    const zhDict = config.zh_dict?.trim() || undefined;
    const existingZhDict = (db.prepare(`SELECT value FROM store_config WHERE key = 'zh_dict'`).get() as { value?: string } | null | undefined)?.value?.trim() || undefined;
    const existingHash = db.prepare(`SELECT value FROM store_config WHERE key = 'config_hash'`).get() as { value: string } | null | undefined;
    if (existingHash != null && existingHash.value === hash && existingZhDict === zhDict) {
      return; // Config unchanged, skip sync
    }

    // Sync collections
    const configNames = new Set(Object.keys(config.collections));

    for (const [name, coll] of Object.entries(config.collections)) {
      upsertStoreCollection(db, name, coll);
    }

    // Delete collections not in config
    const dbCollections = db.prepare(`SELECT name FROM store_collections`).all() as { name: string }[];
    for (const row of dbCollections) {
      if (!configNames.has(row.name)) {
        db.prepare(`DELETE FROM store_collections WHERE name = ?`).run(row.name);
      }
    }

    // Sync global context
    if (config.global_context !== undefined) {
      setStoreGlobalContext(db, config.global_context);
    } else {
      setStoreGlobalContext(db, undefined);
    }

    // Sync custom Chinese dictionary path (if configured)
    if (zhDict) {
      db.prepare(`INSERT INTO store_config (key, value) VALUES ('zh_dict', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`).run(zhDict);
    } else {
      db.prepare(`DELETE FROM store_config WHERE key = 'zh_dict'`).run();
    }

    // Save config hash last: a crash before it leaves the rows uncertified.
    db.prepare(`INSERT INTO store_config (key, value) VALUES ('config_hash', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`).run(hash);
  };

  // Already inside a caller's transaction: join it instead of opening one.
  if (db.inTransaction) apply();
  else {
    db.transaction(apply).immediate();
    if (documentsFtsExists(db)) {
      rebuildFTSForTokenizerSignature(db, {
        hasInstalledTriggers: getUserVersion(db) >= FTS_SYNC_TRIGGERS_VERSION,
        zhDictPath: config.zh_dict ?? "",
      });
    }
  }
}

/**
 * Get collection by name from DB store_collections table.
 */
export function getCollectionByName(db: Database, name: string): { name: string; pwd: string; glob_pattern: string } | null {
  const collection = getStoreCollection(db, name);
  if (!collection) return null;

  return {
    name: collection.name,
    pwd: collection.path,
    glob_pattern: collection.pattern,
  };
}

/**
 * List all collections with document counts from database.
 * Merges store_collections config with database statistics.
 */
export function listCollections(db: Database, includeExternal = false): { name: string; pwd: string; glob_pattern: string; doc_count: number; active_count: number; last_modified: string | null; includeByDefault: boolean }[] {
  const collections = getStoreCollections(db);
  if (includeExternal) {
    for (const { name } of db.prepare('SELECT name FROM external_collections ORDER BY name').all<{ name: string }>()) {
      collections.push({ name, path: '', pattern: '' });
    }
  }

  // Get document counts from database for each collection
  const result = collections.map(coll => {
    const stats = db.prepare(`
      SELECT
        COUNT(d.id) as doc_count,
        SUM(CASE WHEN d.active = 1 THEN 1 ELSE 0 END) as active_count,
        MAX(d.modified_at) as last_modified
      FROM documents d
      WHERE d.collection = ?
    `).get(coll.name) as { doc_count: number; active_count: number; last_modified: string | null } | null;

    return {
      name: coll.name,
      pwd: coll.path,
      glob_pattern: coll.pattern,
      doc_count: stats?.doc_count || 0,
      active_count: stats?.active_count || 0,
      last_modified: stats?.last_modified || null,
      includeByDefault: coll.includeByDefault !== false,
    };
  });

  return result;
}

/**
 * Drop a collection's vector partition and its id. With the vec0 table
 * present but sqlite-vec not loaded, the rows stay for cleanupOrphanedVectors
 * to remove once the extension loads, so the mapping never runs ahead of the
 * index.
 */
function deleteVectorPartition(db: Database, collectionName: string): void {
  const collectionId = resolveCollectionId(db, collectionName);
  if (collectionId === undefined) return;
  const layout = vecLayout(db);
  if (layout.kind === "legacy") return;
  if (layout.kind === "partitioned") {
    if (!isSqliteVecAvailable()) return;
    db.prepare(`DELETE FROM ${VEC_TABLE} WHERE collection_id = ?`).run(vecInteger(collectionId));
  }
  db.prepare(`DELETE FROM ${VEC_ROWS_TABLE} WHERE collection_id = ?`).run(collectionId);
  deleteCollectionId(db, collectionName);
}

/**
 * Whether the index holds documents under this collection name.
 *
 * A rename target that owns documents is a real collection, not a name a config
 * sync reserved from an already published file. See
 * {@link assertRenameTargetAvailable}.
 */
function hasCollectionDocuments(db: Database, name: string): boolean {
  // Loose comparison: bun:sqlite returns null for "no row" and better-sqlite3
  // returns undefined, so `!== undefined` reported every name as populated.
  return db.prepare(`SELECT 1 FROM documents WHERE collection = ? LIMIT 1`).get(name) != null;
}

/**
 * Whether the index still holds anything keyed by this collection name:
 * documents, sync rows, processor state or a vector partition.
 *
 * The store_collections row is deliberately excluded. A config sync writes that
 * row straight from the configuration, so a removal or rename whose index half
 * failed — or that crashed between publishing the file and moving the index —
 * leaves the state below under the old name while the row already reflects the
 * published file. Re-running the command finishes that state; see
 * {@link reconcilePublishedRename}.
 */
export function hasCollectionIndexState(db: Database, name: string): boolean {
  // Loose comparison again: null from bun:sqlite, undefined from
  // better-sqlite3 for "no row".
  const hasRow = (sql: string): boolean => db.prepare(sql).get(name) != null;
  return (
    hasCollectionDocuments(db, name)
    || hasRow(`SELECT 1 FROM file_sync_state WHERE collection = ? LIMIT 1`)
    || hasRow(`SELECT 1 FROM processor_specs WHERE collection = ? LIMIT 1`)
    || hasRow(`SELECT 1 FROM processor_modes WHERE collection = ? LIMIT 1`)
    || hasRow(`SELECT 1 FROM processor_outputs WHERE collection = ? LIMIT 1`)
    || hasRow(`SELECT 1 FROM processor_sources WHERE collection = ? LIMIT 1`)
    || resolveCollectionId(db, name) !== undefined
  );
}

/**
 * Refuse a rename whose target the index cannot take: a populated collection of
 * that name, or a removed collection of that name whose vector partition only a
 * sqlite-vec loaded build can drop.
 *
 * A caller that publishes the configuration before renaming the index calls
 * this first, so an ordinary refusal happens before the file changes. A target
 * row with no documents is not a refusal: a config sync writes rows from the
 * already published file, and {@link reconcilePublishedRename} finishes that
 * rename instead.
 */
export function assertRenameTargetAvailable(db: Database, newName: string): void {
  assertFileCollection(db, newName);
  if (hasCollectionDocuments(db, newName)) {
    throw new Error(`Collection '${newName}' already exists`);
  }
  if (resolveCollectionId(db, newName) !== undefined && !isSqliteVecAvailable()) {
    throw new Error(
      `Cannot rename to '${newName}': a removed collection of that name still has a vector partition, which only qmd with sqlite-vec loaded can drop. ` +
      `Open qmd with sqlite-vec loaded and retry the rename.`
    );
  }
}

/**
 * Move every name-keyed index structure from `oldName` to `newName`:
 * documents, sync rows, the vector partition id and processor state.
 *
 * A removed collection keeps its id while sqlite-vec is not loaded to drop its
 * partition; the renamed collection's id cannot take that name.
 */
function moveCollectionNameInIndex(db: Database, oldName: string, newName: string): void {
  if (resolveCollectionId(db, newName) !== undefined) {
    deleteVectorPartition(db, newName);
    if (resolveCollectionId(db, newName) !== undefined) {
      throw new Error(
        `Cannot rename to '${newName}': a removed collection of that name still has a vector partition, which only qmd with sqlite-vec loaded can drop. ` +
        `Open qmd with sqlite-vec loaded and retry the rename.`
      );
    }
  }

  db.prepare(`UPDATE documents SET collection = ? WHERE collection = ?`).run(newName, oldName);
  // Refresh 4-column FTS rows (updated filepath) inside the same transaction
  // since active updates are maintained in TypeScript rather than triggers.
  const movedDocIds = db.prepare(
    `SELECT id FROM documents WHERE collection = ? AND active = 1`
  ).all(newName) as FtsRefreshId[];
  if (movedDocIds.length > 0 && documentsFtsExists(db)) {
    refreshFtsRowsFromDocuments(db, [movedDocIds]);
  }
  // The documents keep their ids and paths, so their sync rows stay valid
  // under the new name. Rows already under it belong to no collection.
  db.prepare(`DELETE FROM file_sync_state WHERE collection = ?`).run(newName);
  db.prepare(`UPDATE file_sync_state SET collection = ? WHERE collection = ?`).run(newName, oldName);
  renameCollectionId(db, oldName, newName);
  renameProcessorState(db, oldName, newName);
  // Drop cached custom-extractor signatures so the next update() re-evaluates
  // documents under the renamed collection name.
  db.prepare(`DELETE FROM store_config WHERE key IN (?, ?)`).run(
    `metadata_extractor_sig:${oldName}`,
    `metadata_extractor_sig:${newName}`,
  );
}

/**
 * Remove a collection: its vector partition, its documents, the content no
 * active document references any more, and its store_collections row. Safe to
 * repeat: every step is keyed by the name, so finishing a removal that a
 * later config sync already dropped the row for still deletes what is left.
 */
export function removeCollection(db: Database, collectionName: string): { deletedDocs: number; cleanedHashes: number } {
  // One commit: a partition delete that lands without the documents delete
  // leaves the mapping and id row out of step with the vec0 table, and the
  // update-time orphan cleanup skips rows whose documents are still active.
  return db.transaction(() => {
    deleteVectorPartition(db, collectionName);

    db.prepare(`DELETE FROM documents WHERE collection = ?`).run(collectionName);
    const deletedDocs = directChanges(db);
    db.prepare(`DELETE FROM file_sync_state WHERE collection = ?`).run(collectionName);
    db.prepare(`DELETE FROM store_config WHERE key = ?`).run(`metadata_extractor_sig:${collectionName}`);
    removeProcessorState(db, collectionName);

    const cleanupResult = db.prepare(`
      DELETE FROM content
      WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
    `).run();

    db.prepare('DELETE FROM external_collections WHERE name = ?').run(collectionName);
    deleteStoreCollection(db, collectionName);

    return {
      deletedDocs,
      cleanedHashes: cleanupResult.changes,
    };
  }).immediate();
}

/**
 * Rename a collection: its documents, its vector partition id, and its
 * store_collections row. Throws when the target row already exists.
 */
export function renameCollection(db: Database, oldName: string, newName: string): void {
  // One commit: the vector id name is UNIQUE, so a rename that fails after
  // the documents moved would leave them under a name whose partition id
  // still belongs to the old one, and vector search would miss them.
  db.transaction(() => {
    if (isExternalCollection(db, oldName)) {
      assertExternalName(newName);
      if (getStoreCollection(db, newName) || isExternalCollection(db, newName)) {
        throw new IndexError('COLLECTION_CONFLICT', `Collection '${newName}' already exists`);
      }
      assertRenameTargetAvailable(db, newName);
      db.prepare('UPDATE external_collections SET name = ? WHERE name = ?').run(newName, oldName);
    } else {
      renameStoreCollection(db, oldName, newName);
    }
    moveCollectionNameInIndex(db, oldName, newName);
  }).immediate();
}

/**
 * Finish a rename whose configuration was already published: move whatever the
 * index still holds under `oldName` to `newName`.
 *
 * This is the recovery path for a rename interrupted after its file publish —
 * by a failed index commit or by a crash — and it is idempotent. The caller
 * must only invoke it with evidence of that specific rename (the configuration
 * scope's pending-rename marker, or the publication it just made): "the file no
 * longer lists the old name and lists another name" is not evidence, because
 * that other name may be an unrelated collection and moving documents into it
 * would corrupt its ownership.
 *
 * A config sync may already have written the target row from the published file
 * while the documents were still under the old name, so an existing target row
 * is not a conflict here; a target that owns documents is, and is refused
 * rather than merged. Returns whether the index held anything under either name.
 *
 * The configuration stays authoritative: if this throws, the file already
 * reflects the rename and re-running the same rename finishes it.
 */
export function reconcilePublishedRename(db: Database, oldName: string, newName: string): boolean {
  return db.transaction(() => {
    const target = getStoreCollection(db, newName);
    const touched =
      hasCollectionIndexState(db, oldName)
      || getStoreCollection(db, oldName) !== null
      || target !== null;

    if (target !== null) {
      // The target row is what the published file says; the old row is stale.
      if (hasCollectionDocuments(db, newName)) {
        throw new Error(`Collection '${newName}' already exists`);
      }
      deleteStoreCollection(db, oldName);
    } else {
      renameStoreCollection(db, oldName, newName);
    }

    moveCollectionNameInIndex(db, oldName, newName);
    return touched;
  }).immediate();
}

/**
 * Get all collections (name only - from YAML config).
 */
export function getAllCollections(db: Database): { name: string }[] {
  const collections = getStoreCollections(db);
  return collections.map(c => ({ name: c.name }));
}
