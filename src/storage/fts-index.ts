/**
 * fts-index.ts — FTS5 schema management, delete-only sync triggers, and
 * concurrent-safe atomic rebuild for `documents_fts`.
 *
 * Schema v2:
 *   4 columns: (filepath, title, headings, body)
 *   tokenize='porter unicode61'
 *   content='', contentless_delete=1 (when SQLite >= 3.43.0; automatic fallback
 *   to standalone 4-column FTS5 on older SQLite builds).
 *
 * Live-index preservation on upgrade:
 *   - Upgrading a live 3-column `(filepath, title, body)` index NEVER drops or
 *     empties `documents_fts` before the shadow build completes. The old 3-col
 *     table remains searchable throughout the shadow build (and intact if the
 *     build fails or rolls back); the swap happens atomically inside the final
 *     `BEGIN IMMEDIATE` transaction.
 *   - Only a missing table or a broken legacy `content='documents'` (`name/body`,
 *     #792) table is repaired eagerly before rebuild.
 *
 * Store-scoped dictionary & snapshot consistency:
 *   - Every rebuild captures ONE immutable `ZhDictSnapshot` up front and stamps
 *     its exact `fts_tokenizer_signature` on commit.
 *   - Incremental writes (`rebuildDocumentFTS`, `refreshFtsRowsFromDocuments`)
 *     resolve the database's own `zh_dict` (`store_config.zh_dict` or
 *     `QMD_ZH_DICT_PATH`) and validate that `documents_fts` matches the current
 *     schema/signature before inserting, so long-lived writers never mix
 *     tokenizer versions across stores or dictionary updates.
 */

import { openDatabase, type Database } from "./db.js";
import {
  captureZhDictSnapshot,
  deserializeZhDictSnapshot,
  formatFtsTokenizerSignature,
  getBuiltinZhDictSnapshot,
  serializeZhDictSnapshot,
  tokenizeForIndex,
  type TokenizeDictInput,
  type ZhDictSnapshot,
} from "../core/zh-tokenizer.js";
import { parseMarkdownStructure } from "../core/markdown.js";

// =============================================================================
// Constants & Feature Detection
// =============================================================================

export const FTS_TOKENIZER_SIGNATURE_KEY = "fts_tokenizer_signature";
export const FTS_PUBLISHED_ZH_DICT_KEY = "fts_published_zh_dict";
export const FTS_LEGACY_CJK_VERSION_KEY = "fts_cjk_normalized_version";
export const FTS_LEGACY_CJK_VERSION_VALUE = "2";
export const STORE_ZH_DICT_KEY = "zh_dict";

export const FTS_COLUMNS = ["filepath", "title", "headings", "body"] as const;

let _supportsContentlessDeleteCache: boolean | null = null;

/**
 * Probe whether the active SQLite runtime supports FTS5 `content='', contentless_delete=1`
 * (introduced in SQLite 3.43.0) along with DELETE and `optimize`.
 * Result is cached for the lifetime of the process.
 */
export function supportsContentlessDelete(): boolean {
  if (_supportsContentlessDeleteCache !== null) {
    return _supportsContentlessDeleteCache;
  }
  let probe: Database | null = null;
  try {
    probe = openDatabase(":memory:");
    probe.exec(`
      CREATE VIRTUAL TABLE _fts_probe USING fts5(
        filepath, title, headings, body,
        tokenize='porter unicode61',
        content='',
        contentless_delete=1
      )
    `);
    probe.exec(`INSERT INTO _fts_probe(rowid, filepath, title, headings, body) VALUES (1, 'a/b.md', 't', 'h', 'hello')`);
    probe.exec(`DELETE FROM _fts_probe WHERE rowid = 1`);
    probe.exec(`INSERT INTO _fts_probe(_fts_probe) VALUES('optimize')`);
    _supportsContentlessDeleteCache = true;
  } catch {
    _supportsContentlessDeleteCache = false;
  } finally {
    try {
      probe?.close();
    } catch {
      // ignore
    }
  }
  return _supportsContentlessDeleteCache;
}

/** @internal Allow tests to verify fallback behavior when contentless_delete is unavailable. */
export function _setSupportsContentlessDeleteForTesting(value: boolean | null): void {
  _supportsContentlessDeleteCache = value;
}

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isAlreadyExistsError(err: unknown): boolean {
  return /already exists/i.test(getErrorMessage(err));
}

export function quoteSqlIdentifier(identifier: string): string {
  return `"${identifier.replace(/"/g, '""')}"`;
}

export function dropTableIfExists(db: Database, tableName: string): void {
  db.exec(`DROP TABLE IF EXISTS ${quoteSqlIdentifier(tableName)}`);
}

// =============================================================================
// Per-Database Dictionary Resolution
// =============================================================================

/**
 * Resolve the effective `zh_dict` path for a specific SQLite store.
 * Precedence: `QMD_ZH_DICT_PATH` env var > `store_config.zh_dict` in `db`.
 * Never reads process-global mutable store state, so two stores in one process
 * cannot contaminate each other.
 */
export function resolveDbZhDictPath(db: Database, explicitZhDictPath?: string): string | undefined {
  const envPath = process.env.QMD_ZH_DICT_PATH?.trim();
  if (envPath) return envPath;
  if (explicitZhDictPath !== undefined) {
    return explicitZhDictPath.trim() || undefined;
  }
  try {
    const row = db.prepare(`SELECT value FROM store_config WHERE key = ?`).get(STORE_ZH_DICT_KEY) as { value?: string } | undefined | null;
    return row?.value?.trim() || undefined;
  } catch {
    return undefined;
  }
}

export function captureDbZhDictSnapshot(db: Database, explicitZhDictPath?: string): ZhDictSnapshot {
  return captureZhDictSnapshot(resolveDbZhDictPath(db, explicitZhDictPath) ?? "");
}

/**
 * Return the dictionary snapshot that corresponds to the currently **published**
 * `documents_fts` table (stored atomically alongside `fts_tokenizer_signature`).
 *
 * Queries and transactional writes MUST use this generation rather than reading
 * an uncommitted disk edit, so search visibility never drops mid-edit and
 * transactional writes never mix tokenizer generations under one signature.
 */
export function getPublishedDbZhDictSnapshot(db: Database): ZhDictSnapshot {
  try {
    const row = db.prepare(`SELECT value FROM store_config WHERE key = ?`).get(FTS_PUBLISHED_ZH_DICT_KEY) as { value?: string } | undefined | null;
    const parsed = deserializeZhDictSnapshot(row?.value);
    if (parsed) return parsed;
  } catch {
    // store_config may not exist on bare legacy DBs
  }
  return getBuiltinZhDictSnapshot();
}

function persistPublishedZhDictSnapshot(db: Database, snapshot: ZhDictSnapshot): void {
  if (snapshot.entries.length > 0) {
    db.prepare(`INSERT OR REPLACE INTO store_config(key, value) VALUES (?, ?)`)
      .run(FTS_PUBLISHED_ZH_DICT_KEY, serializeZhDictSnapshot(snapshot));
  } else {
    db.prepare(`DELETE FROM store_config WHERE key = ?`).run(FTS_PUBLISHED_ZH_DICT_KEY);
  }
}

// =============================================================================
// Schema & DDL Helpers
// =============================================================================

export function buildDocumentsFtsDdl(tableName: string, contentlessDelete: boolean, ifNotExists: boolean): string {
  const quoted = tableName === "documents_fts" ? "documents_fts" : quoteSqlIdentifier(tableName);
  const ine = ifNotExists ? "IF NOT EXISTS " : "";
  const extraOpts = contentlessDelete
    ? `,\n    content='',\n    contentless_delete=1`
    : "";
  return `
  CREATE VIRTUAL TABLE ${ine}${quoted} USING fts5(
    filepath, title, headings, body,
    tokenize='porter unicode61'${extraOpts}
  )`;
}

function documentsFtsColumnNames(db: Database): string[] {
  try {
    const cols = db.prepare(`PRAGMA table_info(documents_fts)`).all() as { name?: string }[];
    return cols.map(c => (c.name ?? "").toLowerCase()).filter(Boolean);
  } catch {
    return [];
  }
}

export function documentsFtsExists(db: Database): boolean {
  const row = db.prepare(
    `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { name?: string } | undefined | null;
  return Boolean(row?.name);
}

/**
 * True when `documents_fts` is the broken pre-#792 external-content schema
 * (`content='documents'` or legacy `name` column), where even `DELETE FROM
 * documents_fts` throws `no such column: T.name`.
 */
export function isLegacyExternalContentFts(db: Database): boolean {
  const row = db.prepare(
    `SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { sql?: string } | undefined | null;
  if (!row?.sql) return false;
  const compactSql = row.sql.toLowerCase().replace(/\s+/g, "");
  if (compactSql.includes("content='documents'") || compactSql.includes('content="documents"')) {
    return true;
  }
  const names = new Set(documentsFtsColumnNames(db));
  return names.has("name") || !names.has("filepath");
}

export interface FtsSchemaInfo {
  exists: boolean;
  columns: string[];
  contentlessDelete: boolean;
  signature: string | undefined;
  expectedSignature: string;
  isCurrent: boolean;
}

export function inspectDocumentsFtsSchema(db: Database, explicitZhDictPath?: string): FtsSchemaInfo {
  const wantContentless = supportsContentlessDelete();
  const snapshot = captureDbZhDictSnapshot(db, explicitZhDictPath);
  const expectedSignature = formatFtsTokenizerSignature(wantContentless, snapshot.dictHash);
  const row = db.prepare(
    `SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { sql?: string } | undefined | null;
  const exists = Boolean(row?.sql);
  const columns = exists ? documentsFtsColumnNames(db) : [];
  const compactSql = (row?.sql ?? "").toLowerCase().replace(/\s+/g, "");
  const hasContentless = compactSql.includes("content=''") && compactSql.includes("contentless_delete=1");
  const signature = getStoredFtsTokenizerSignature(db);
  const isCurrent = documentsFtsSchemaIsCurrent(db);

  return {
    exists,
    columns,
    contentlessDelete: hasContentless,
    signature,
    expectedSignature,
    isCurrent,
  };
}

/**
 * True when `documents_fts` matches the current 4-column schema
 * `(filepath, title, headings, body)` and active `contentless_delete` mode,
 * and is NOT a legacy external-content (`content='documents'`) table (#792).
 */
export function documentsFtsSchemaIsCurrent(db: Database): boolean {
  const row = db.prepare(
    `SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { sql?: string } | undefined | null;
  if (!row?.sql) return false;

  const compactSql = row.sql.toLowerCase().replace(/\s+/g, "");
  if (compactSql.includes("content='documents'") || compactSql.includes('content="documents"')) {
    return false;
  }

  const wantContentless = supportsContentlessDelete();
  const hasContentless = compactSql.includes("content=''") && compactSql.includes("contentless_delete=1");
  if (wantContentless !== hasContentless) {
    return false;
  }
  if (!wantContentless && compactSql.includes("content=")) {
    return false;
  }

  const names = new Set(documentsFtsColumnNames(db));
  return (
    names.has("filepath")
    && names.has("title")
    && names.has("headings")
    && names.has("body")
    && !names.has("name")
  );
}

/**
 * Install delete-only FTS sync triggers.
 *
 * Active inserts/updates are written exclusively in TypeScript via
 * `rebuildDocumentFTS()` / `refreshFtsRowsFromDocuments()` so every row goes
 * through Markdown heading extraction + jieba tokenization (and avoids double
 * FTS writes + tombstone bloat).
 */
export function installFtsSyncTriggers(db: Database): void {
  db.exec(`DROP TRIGGER IF EXISTS documents_ai`);
  db.exec(`DROP TRIGGER IF EXISTS documents_ad`);
  db.exec(`DROP TRIGGER IF EXISTS documents_au`);

  db.exec(`
    CREATE TRIGGER documents_ad AFTER DELETE ON documents BEGIN
      DELETE FROM documents_fts WHERE rowid = old.id;
    END
  `);

  db.exec(`
    CREATE TRIGGER documents_au AFTER UPDATE ON documents
    WHEN new.active = 0
    BEGIN
      DELETE FROM documents_fts WHERE rowid = old.id;
    END
  `);
}

function createDocumentsFtsTable(db: Database): void {
  const ddl = buildDocumentsFtsDdl("documents_fts", supportsContentlessDelete(), true);
  try {
    db.exec(ddl);
  } catch (err) {
    if (!isAlreadyExistsError(err) || !documentsFtsExists(db)) throw err;
  }
}

function recreateDocumentsFts(db: Database): void {
  db.exec(`DROP TRIGGER IF EXISTS documents_ai`);
  db.exec(`DROP TRIGGER IF EXISTS documents_ad`);
  db.exec(`DROP TRIGGER IF EXISTS documents_au`);
  db.exec(`DROP TABLE IF EXISTS documents_fts`);
  createDocumentsFtsTable(db);
  db.exec(`DELETE FROM store_config WHERE key IN ('${FTS_TOKENIZER_SIGNATURE_KEY}', '${FTS_LEGACY_CJK_VERSION_KEY}')`);
}

/**
 * Ensure `documents_fts` exists and is not a broken legacy `content='documents'`
 * (#792) table.
 *
 * IMPORTANT: A live, searchable standalone 3-column `(filepath, title, body)`
 * table is deliberately LEFT INTACT here so concurrent readers and failed
 * upgrades never lose the live FTS index before the final atomic `RENAME` swap
 * in `rebuildFTSForTokenizerSignature()`.
 */
export function ensureDocumentsFtsSchema(db: Database, hasInstalledTriggers: boolean): void {
  const exists = documentsFtsExists(db);
  if (exists && !isLegacyExternalContentFts(db)) return;

  db.exec(`BEGIN IMMEDIATE`);
  try {
    const existsNow = documentsFtsExists(db);
    if (!existsNow) {
      createDocumentsFtsTable(db);
    } else if (isLegacyExternalContentFts(db)) {
      recreateDocumentsFts(db);
      if (hasInstalledTriggers) {
        installFtsSyncTriggers(db);
      }
    }
    db.exec(`COMMIT`);
  } catch (err) {
    db.exec(`ROLLBACK`);
    throw err;
  }
}

export function getStoredFtsTokenizerSignature(db: Database): string | undefined {
  try {
    const row = db.prepare(
      `SELECT value FROM store_config WHERE key = ?`
    ).get(FTS_TOKENIZER_SIGNATURE_KEY) as { value?: string } | undefined | null;
    return row?.value;
  } catch {
    return undefined;
  }
}

// =============================================================================
// Document Field Preparation & Incremental Writes
// =============================================================================

export interface PreparedFtsFields {
  filepath: string;
  title: string;
  headings: string;
  body: string;
}

/**
 * Single source of truth converting a document's raw fields into the 4 tokenized
 * FTS5 columns `(filepath, title, headings, body)`.
 */
export function prepareDocumentFtsFields(
  collection: string,
  path: string,
  title: string,
  body: string,
  dictInput?: TokenizeDictInput,
): PreparedFtsFields {
  const structure = parseMarkdownStructure(body, path);
  return {
    filepath: tokenizeForIndex(`${collection}/${path}`, dictInput),
    title: tokenizeForIndex(title, dictInput),
    headings: tokenizeForIndex(structure.headingsText, dictInput),
    body: tokenizeForIndex(structure.bodyForFts, dictInput),
  };
}

/** A document id the publish or rename step must re-read from `documents`. */
export type FtsRefreshId = { id: number };

/**
 * Validate that a long-lived writer's live `documents_fts` signature matches
 * the active dictionary snapshot before performing an incremental write.
 * If another process changed the signature/dictionary and we are not inside an
 * outer transaction, trigger an atomic rebuild first so tokenizer versions are
 * never mixed in the same index.
 */
function ensureSignatureReadyForIncrementalWrite(
  db: Database,
  snapshot: ZhDictSnapshot,
): void {
  if (db.inTransaction) return;
  const expected = formatFtsTokenizerSignature(supportsContentlessDelete(), snapshot.dictHash);
  if (documentsFtsSchemaIsCurrent(db) && getStoredFtsTokenizerSignature(db) === expected) {
    return;
  }
  rebuildFTSForTokenizerSignature(db, {
    hasInstalledTriggers: true,
    zhDictSnapshot: snapshot,
  });
}

/**
 * Rewrite the FTS row for a single document (deletes the row if inactive/missing).
 */
export function rebuildDocumentFTS(db: Database, documentId: number, dictInput?: TokenizeDictInput): void {
  let snapshot: ZhDictSnapshot;
  if (dictInput && typeof dictInput === "object") {
    snapshot = dictInput;
  } else if (typeof dictInput === "string") {
    snapshot = captureDbZhDictSnapshot(db, dictInput);
  } else if (db.inTransaction) {
    // Inside an outer transaction we cannot run a shadow rebuild; pin to the
    // currently published FTS dictionary generation so rows never mix versions.
    snapshot = getPublishedDbZhDictSnapshot(db);
  } else {
    snapshot = captureDbZhDictSnapshot(db);
    ensureSignatureReadyForIncrementalWrite(db, snapshot);
  }

  const row = db.prepare(`
    SELECT d.id, d.collection, d.path, d.title, content.doc as body
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.id = ? AND d.active = 1
  `).get(documentId) as { id: number; collection: string; path: string; title: string; body: string } | undefined;

  db.prepare(`DELETE FROM documents_fts WHERE rowid = ?`).run(documentId);
  if (!row) return;

  const fields = prepareDocumentFtsFields(row.collection, row.path, row.title, row.body, snapshot);
  db.prepare(`
    INSERT INTO documents_fts(rowid, filepath, title, headings, body)
    VALUES (?, ?, ?, ?, ?)
  `).run(row.id, fields.filepath, fields.title, fields.headings, fields.body);
}

/**
 * Rewrite FTS rows for a set of document ids from live `documents`/`content`.
 * Reads one document at a time to keep heap bounded even for large corpora.
 */
export function refreshFtsRowsFromDocuments(
  db: Database,
  idSets: readonly (readonly FtsRefreshId[])[],
  dictInput?: TokenizeDictInput,
): void {
  const snapshot = dictInput && typeof dictInput === "object"
    ? dictInput
    : (typeof dictInput === "string"
      ? captureDbZhDictSnapshot(db, dictInput)
      : getPublishedDbZhDictSnapshot(db));

  const selectDoc = db.prepare(`
    SELECT d.collection AS collection, d.path AS path, d.title AS title, content.doc AS body
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.id = ? AND d.active = 1
  `);
  const deleteRow = db.prepare(`DELETE FROM documents_fts WHERE rowid = ?`);
  const insertRow = db.prepare(
    `INSERT INTO documents_fts(rowid, filepath, title, headings, body) VALUES (?, ?, ?, ?, ?)`
  );

  const seen = new Set<number>();
  for (const ids of idSets) {
    for (const { id } of ids) {
      if (seen.has(id)) continue;
      seen.add(id);
      deleteRow.run(id);
      const doc = selectDoc.get(id) as { collection: string; path: string; title: string; body: string } | undefined;
      if (!doc) continue;
      const fields = prepareDocumentFtsFields(doc.collection, doc.path, doc.title, doc.body, snapshot);
      insertRow.run(id, fields.filepath, fields.title, fields.headings, fields.body);
    }
  }
}

// =============================================================================
// Concurrent-Safe Atomic Shadow Rebuild (RENAME + Trigger Reinstall + Diff)
// =============================================================================

let _ftsRebuildBeforePublishHook: ((db: Database) => void) | null = null;

/** @internal Install the rebuild publish-race seam; pass null to clear it. */
export function _setFtsRebuildBeforePublishHookForTesting(
  hook: ((db: Database) => void) | null,
): void {
  _ftsRebuildBeforePublishHook = hook;
}

export function rebuildFTSForTokenizerSignature(
  db: Database,
  options: { hasInstalledTriggers: boolean; zhDictPath?: string; zhDictSnapshot?: ZhDictSnapshot },
): void {
  const contentlessDelete = supportsContentlessDelete();
  // Pin ONE immutable dictionary snapshot for the entire shadow build + publish diff + stamp.
  const snapshot = options.zhDictSnapshot ?? captureDbZhDictSnapshot(db, options.zhDictPath);
  const targetSignature = formatFtsTokenizerSignature(contentlessDelete, snapshot.dictHash);

  // Create missing table or repair broken legacy external-content FTS (#792),
  // WITHOUT dropping a live standalone 3-col table before the shadow build.
  ensureDocumentsFtsSchema(db, options.hasInstalledTriggers);

  // Skip rebuild only when BOTH the 4-col schema AND tokenizer signature are current.
  if (documentsFtsSchemaIsCurrent(db) && getStoredFtsTokenizerSignature(db) === targetSignature) {
    if (snapshot.entries.length > 0 && getPublishedDbZhDictSnapshot(db).dictHash !== snapshot.dictHash) {
      persistPublishedZhDictSnapshot(db, snapshot);
    }
    return;
  }

  // Clean up any legacy fixed-name shadow table from older builds.
  dropTableIfExists(db, "documents_fts_rebuild");

  const BATCH_SIZE = 500;
  const rebuildSuffix = `${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const rebuildTable = `documents_fts_rebuild_${rebuildSuffix}`;
  const snapshotTable = `documents_fts_snapshot_${rebuildSuffix}`;
  const quotedRebuildTable = quoteSqlIdentifier(rebuildTable);
  const quotedSnapshotTable = quoteSqlIdentifier(snapshotTable);

  let swapped = false;

  try {
    db.exec(buildDocumentsFtsDdl(rebuildTable, contentlessDelete, false));

    db.exec(`
      CREATE TABLE ${quotedSnapshotTable} (
        id INTEGER PRIMARY KEY,
        hash TEXT NOT NULL,
        filepath TEXT NOT NULL,
        title TEXT NOT NULL
      )
    `);

    type FtsRow = { id: number; collection: string; path: string; title: string; body: string; hash: string };

    const insertShadow = db.prepare(
      `INSERT INTO ${quotedRebuildTable}(rowid, filepath, title, headings, body) VALUES (?, ?, ?, ?, ?)`
    );
    const insertSnapshot = db.prepare(
      `INSERT INTO ${quotedSnapshotTable}(id, hash, filepath, title) VALUES (?, ?, ?, ?)`
    );

    let batch: FtsRow[] = [];
    const flushBatch = db.transaction(() => {
      for (const row of batch) {
        const rawFilepath = `${row.collection}/${row.path}`;
        const fields = prepareDocumentFtsFields(
          row.collection,
          row.path,
          row.title,
          row.body,
          snapshot,
        );
        insertShadow.run(row.id, fields.filepath, fields.title, fields.headings, fields.body);
        insertSnapshot.run(row.id, row.hash, rawFilepath, row.title);
      }
    });

    // Bounded keyset-paginated scan so each SELECT finalizes before the write
    // transaction opens and heap stays O(BATCH_SIZE).
    const selectBatch = db.prepare(`
      SELECT d.id, d.hash, d.collection, d.path, d.title, content.doc as body
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.active = 1
        AND d.id > ?
      ORDER BY d.id
      LIMIT ?
    `);

    let lastId = 0;
    for (;;) {
      batch = selectBatch.all(lastId, BATCH_SIZE) as FtsRow[];
      if (batch.length === 0) break;
      flushBatch();
      lastId = batch[batch.length - 1]!.id;
    }

    // Both shadow and identity snapshot are complete while the previous live
    // `documents_fts` remains intact and searchable; publish-race hook runs here.
    _ftsRebuildBeforePublishHook?.(db);

    db.exec(`BEGIN IMMEDIATE`);
    try {
      const alreadyCurrent = documentsFtsSchemaIsCurrent(db)
        && getStoredFtsTokenizerSignature(db) === targetSignature;
      if (!alreadyCurrent) {
        // Compute set diff between the identity snapshot and live `documents`
        // BEFORE swapping the table so concurrent writers are never lost.
        const changedRows = db.prepare(`
          SELECT s.id AS id
          FROM ${quotedSnapshotTable} s
          LEFT JOIN documents d ON d.id = s.id
          WHERE d.id IS NULL
            OR d.active = 0
            OR d.hash <> s.hash
            OR s.filepath <> d.collection || '/' || d.path
            OR s.title <> d.title
        `).all() as FtsRefreshId[];

        const unseenRows = db.prepare(`
          SELECT d.id AS id
          FROM documents d
          LEFT JOIN ${quotedSnapshotTable} s ON s.id = d.id
          WHERE d.active = 1 AND s.id IS NULL
        `).all() as FtsRefreshId[];

        // SQLite validates all triggers referencing `documents_fts` during
        // ALTER TABLE RENAME, so triggers MUST be dropped before DROP/RENAME
        // and immediately reinstalled inside the same BEGIN IMMEDIATE transaction.
        db.exec(`DROP TRIGGER IF EXISTS documents_ai`);
        db.exec(`DROP TRIGGER IF EXISTS documents_ad`);
        db.exec(`DROP TRIGGER IF EXISTS documents_au`);
        db.exec(`DROP TABLE IF EXISTS documents_fts`);
        db.exec(`ALTER TABLE ${quotedRebuildTable} RENAME TO documents_fts`);
        installFtsSyncTriggers(db);
        swapped = true;

        if (changedRows.length > 0 || unseenRows.length > 0) {
          refreshFtsRowsFromDocuments(db, [changedRows, unseenRows], snapshot);
        }

        const stamp = db.prepare(`INSERT OR REPLACE INTO store_config(key, value) VALUES (?, ?)`);
        stamp.run(FTS_TOKENIZER_SIGNATURE_KEY, targetSignature);
        stamp.run(FTS_LEGACY_CJK_VERSION_KEY, FTS_LEGACY_CJK_VERSION_VALUE);
        persistPublishedZhDictSnapshot(db, snapshot);
      }
      db.exec(`COMMIT`);
    } catch (err) {
      swapped = false;
      db.exec(`ROLLBACK`);
      throw err;
    }
  } finally {
    if (!swapped) {
      dropTableIfExists(db, rebuildTable);
    }
    dropTableIfExists(db, snapshotTable);
  }
}
