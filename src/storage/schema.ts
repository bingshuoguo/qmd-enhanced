/**
 * Database bootstrap: sqlite-vec loading, base table DDL, migrations, FTS
 * schema, vec0 table management, lazy content_vectors column repair, and
 * the default database path / production-mode switch.
 */

import { mkdirSync } from "node:fs";
import { resolve, homedir } from "../core/paths.js";
import { type Database, isReadOnly, loadSqliteVec } from "./db.js";
import { IndexError } from '../core/index-error.js';
import { formatFtsTokenizerSignature, tokenizeForIndex } from "../core/zh-tokenizer.js";
import {
  type VectorMigrationProgress,
  getUserVersion,
  FTS_SYNC_TRIGGERS_VERSION,
  runStoreMigrations,
  migrateVectorLayout,
} from "./migrations.js";
import { rebuildFTSForTokenizerSignature, ensureDocumentsFtsSchema, installFtsSyncTriggers, documentsFtsSchemaIsCurrent,
  getPublishedDbZhDictSnapshot, getStoredFtsTokenizerSignature, supportsContentlessDelete } from "./fts-index.js";
import {
  createVectorMetadataTables,
  VEC_TABLE,
  VEC_ROWS_TABLE,
  vecLayout,
  createPartitionedVecTable,
} from "./vec-layout.js";
import { initializeMetadataSchema } from "./metadata-store.js";
import { initializeProcessorSchema } from "./processor-state.js";

// Flag to indicate production mode (set by qmd.ts at startup)
let _productionMode = false;

export function enableProductionMode(): void {
  _productionMode = true;
}

/** Reset production mode flag — only for testing. */
export function _resetProductionModeForTesting(): void {
  _productionMode = false;
}

export function getDefaultDbPath(indexName: string = "index"): string {
  // Always allow override via INDEX_PATH (for testing)
  if (process.env.INDEX_PATH) {
    return process.env.INDEX_PATH;
  }

  // In non-production mode (tests), require explicit path
  if (!_productionMode) {
    throw new Error(
      "Database path not set. Tests must set INDEX_PATH env var or use createStore() with explicit path. " +
      "This prevents tests from accidentally writing to the global index."
    );
  }

  const cacheDir = process.env.XDG_CACHE_HOME || resolve(homedir(), ".cache");
  const qmdCacheDir = resolve(cacheDir, "qmd");
  try { mkdirSync(qmdCacheDir, { recursive: true }); } catch { }
  return resolve(qmdCacheDir, `${indexName}.sqlite`);
}

function createSqliteVecUnavailableError(reason: string): Error {
  return new Error(
    "sqlite-vec extension is unavailable. " +
    `${reason}. ` +
    "Install Homebrew SQLite so the sqlite-vec extension can be loaded, " +
    "and set BREW_PREFIX if Homebrew is installed in a non-standard location."
  );
}

let _sqliteVecUnavailableReason: string | null = null;

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function verifySqliteVecLoaded(db: Database): void {
  try {
    const row = db.prepare(`SELECT vec_version() AS version`).get() as { version?: string } | null;
    if (!row?.version || typeof row.version !== "string") {
      throw new Error("vec_version() returned no version");
    }
  } catch (err) {
    const message = getErrorMessage(err);
    throw createSqliteVecUnavailableError(`sqlite-vec probe failed (${message})`);
  }
}

let _sqliteVecAvailable: boolean | null = null;

/**
 * Segment CJK text for FTS5 indexing (delegates to `src/core/zh-tokenizer.ts:tokenizeForIndex`).
 * Pure Latin/code text passes through untouched so `porter unicode61` keeps
 * exact identifier and stemming semantics.
 */
export function normalizeCjkForFTS(text: string): string {
  return tokenizeForIndex(text);
}

/** Progress of the one-time vector layout upgrade, on stderr. */
function vectorMigrationReporter(): (progress: VectorMigrationProgress) => void {
  let startedAt: number | null = null;
  const tty = Boolean(process.stderr.isTTY);
  return ({ phase, copied, total }) => {
    if (startedAt === null) {
      startedAt = Date.now();
      process.stderr.write(`Moving ${total} vectors to the per-collection index layout (one-time upgrade)...\n`);
    }
    if (phase === "copy") {
      if (tty) process.stderr.write(`\r  copied ${copied}/${total}`);
      return;
    }
    if (tty) process.stderr.write("\r");
    if (phase === "verify") process.stderr.write(`  copied ${copied}/${total}; verifying...\n`);
    else if (phase === "flip") process.stderr.write(`  dropping the old vector table...\n`);
    else if (phase === "vacuum") process.stderr.write(`  vacuuming the index (minutes on a large index)...\n`);
    else process.stderr.write(`  vector index upgraded in ${Math.round((Date.now() - startedAt) / 1000)}s\n`);
  };
}

export function rebuildFTSForCjkNormalization(db: Database): void {
  rebuildFTSForTokenizerSignature(db, {
    hasInstalledTriggers: getUserVersion(db) >= FTS_SYNC_TRIGGERS_VERSION,
  });
}

export interface CreateStoreOptions {
  readOnly?: boolean;
  /**
   * Skip eager FTS rebuild during `initializeDatabase()` so callers that enforce
   * project-local trust rules can strip an untrusted `store_config.zh_dict`
   * before any dictionary file is read on reopen.
   */
  deferFtsRebuild?: boolean;
}

function validateReader(db: Database): void {
  try {
    db.transaction(() => {
      for (const fields of [
        'id, collection, path, title, hash, active, modified_at FROM documents', 'hash, doc FROM content',
        'name, index_metadata FROM external_collections', 'name, path, pattern, context FROM store_collections',
        'key, value FROM store_config', 'collection, spec FROM processor_specs', 'hash, result FROM llm_cache',
        'document_id, metadata_json, extraction_version, extraction_error FROM document_metadata',
        'document_id, key, value_type, text_value, number_value, boolean_value FROM document_metadata_values',
        'hash, seq, pos, total_chunks, model, embed_fingerprint, vector_input FROM content_vectors',
        'id, hash, seq, collection_id FROM vector_rows', 'id, name FROM vector_collection_ids',
      ]) db.prepare(`SELECT ${fields} LIMIT 0`).get();
      const signature = formatFtsTokenizerSignature(supportsContentlessDelete(), getPublishedDbZhDictSnapshot(db).dictHash);
      if (getUserVersion(db) < FTS_SYNC_TRIGGERS_VERSION || !documentsFtsSchemaIsCurrent(db) || getStoredFtsTokenizerSignature(db) !== signature) {
        throw new Error('FTS schema or tokenizer mismatch');
      }
    })();
  } catch (cause) {
    throw new IndexError('INDEX_INCOMPATIBLE', 'Incompatible index; reopen with a writable store first', { cause });
  }
}

function trackIndexChanges(db: Database): void {
  for (const table of ['documents', 'document_metadata', 'content_vectors', 'vector_rows', 'external_collections', 'store_collections', 'store_config']) {
    for (const event of ['INSERT', 'UPDATE', 'DELETE']) {
      const row = event === 'DELETE' ? 'OLD' : 'NEW';
      const guard = table === 'store_config'
        ? `WHEN ${row}.key IN ('global_context', 'vector_config', 'fts_tokenizer_signature')` : '';
      db.exec(`CREATE TEMP TRIGGER IF NOT EXISTS revision_${table}_${event} AFTER ${event} ON main.${table} ${guard} BEGIN
        INSERT INTO store_config(key, value) VALUES ('index_revision', 1)
        ON CONFLICT(key) DO UPDATE SET value = value + 1;
      END`);
    }
  }
}

export function initializeDatabase(db: Database, options?: CreateStoreOptions): void {
  try {
    loadSqliteVec(db);
    verifySqliteVecLoaded(db);
    if (!isReadOnly(db)) {
      _sqliteVecAvailable = true;
      _sqliteVecUnavailableReason = null;
    }
  } catch (err) {
    // sqlite-vec is optional — vector search won't work but FTS is fine
    if (!isReadOnly(db)) {
      _sqliteVecAvailable = false;
      _sqliteVecUnavailableReason = getErrorMessage(err);
      console.warn(_sqliteVecUnavailableReason);
    }
  }
  if (isReadOnly(db)) return validateReader(db);
  db.exec("PRAGMA foreign_keys = ON");

  // Drop legacy tables that are now managed in YAML
  db.exec(`DROP TABLE IF EXISTS path_contexts`);
  db.exec(`DROP TABLE IF EXISTS collections`);

  // Content-addressable storage - the source of truth for document content
  db.exec(`
    CREATE TABLE IF NOT EXISTS content (
      hash TEXT PRIMARY KEY,
      doc TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
  `);

  // Documents table - file system layer mapping virtual paths to content hashes
  // Collections are now managed in ~/.config/qmd/index.yml
  db.exec(`
    CREATE TABLE IF NOT EXISTS documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      title TEXT NOT NULL,
      hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      modified_at TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1,
      FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE CASCADE,
      UNIQUE(collection, path)
    )
  `);

  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection, active)`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(hash)`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path, active)`);

  // Cache table for LLM API calls
  db.exec(`
    CREATE TABLE IF NOT EXISTS llm_cache (
      hash TEXT PRIMARY KEY,
      result TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
  `);

  // Content vectors. Avoid PRAGMA schema probes during startup; legacy vector
  // columns are repaired lazily when a vector/embedding query first needs them.
  db.exec(`
    CREATE TABLE IF NOT EXISTS content_vectors (
      hash TEXT NOT NULL,
      seq INTEGER NOT NULL DEFAULT 0,
      pos INTEGER NOT NULL DEFAULT 0,
      model TEXT NOT NULL,
      embed_fingerprint TEXT NOT NULL DEFAULT '',
      vector_input TEXT,
      total_chunks INTEGER NOT NULL DEFAULT 1,
      embedded_at TEXT NOT NULL,
      PRIMARY KEY (hash, seq)
    )
  `);

  const hasVectorInput = db.prepare("SELECT 1 FROM pragma_table_info('content_vectors') WHERE name = 'vector_input'");
  if (!hasVectorInput.get()) {
    db.transaction(() => {
      if (!hasVectorInput.get()) {
        db.exec('ALTER TABLE content_vectors ADD COLUMN vector_input TEXT');
      }
    }).immediate();
  }
  ensureContentVectorsStatusIndex(db);
  createVectorMetadataTables(db);

  // Document metadata — extraction state plus normalized value rows for
  // metadata filtering. Keyed by document identity, not content hash.
  initializeMetadataSchema(db);
  initializeProcessorSchema(db);

  db.exec(`CREATE TABLE IF NOT EXISTS external_collections (name TEXT PRIMARY KEY, index_metadata TEXT)`);

  // Store collections — makes the DB self-contained (no external config needed)
  db.exec(`
    CREATE TABLE IF NOT EXISTS store_collections (
      name TEXT PRIMARY KEY,
      path TEXT NOT NULL,
      pattern TEXT NOT NULL DEFAULT '**/*.md',
      ignore_patterns TEXT,
      include_by_default INTEGER DEFAULT 1,
      update_command TEXT,
      context TEXT
    )
  `);

  // Store config — key-value metadata (e.g. config_hash for sync optimization)
  db.exec(`
    CREATE TABLE IF NOT EXISTS store_config (
      key TEXT PRIMARY KEY,
      value TEXT
    )
  `);

  // File sync state — mtime+size fast-path.
  // Inspired by qmd-py incremental sync.
  db.exec(`
    CREATE TABLE IF NOT EXISTS file_sync_state (
      collection    TEXT NOT NULL,
      relative_path TEXT NOT NULL,
      mtime_ms      INTEGER NOT NULL,
      size          INTEGER NOT NULL,
      content_hash  TEXT NOT NULL,
      document_id   INTEGER NOT NULL,
      PRIMARY KEY (collection, relative_path)
    )
  `);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_file_sync_state_collection ON file_sync_state(collection)`);

  // FTS - index filepath (collection/path), title, headings, and content.
  // Do not CREATE VIRTUAL TABLE here as an autocommit statement: FTS5
  // IF NOT EXISTS races under WAL (see src/storage/fts-index.ts).
  ensureDocumentsFtsSchema(db, getUserVersion(db) >= FTS_SYNC_TRIGGERS_VERSION);
  runStoreMigrations(db, {
    installFtsSyncTriggers,
    sqliteVecAvailable: _sqliteVecAvailable === true,
    onProgress: vectorMigrationReporter(),
  });
  trackIndexChanges(db);

  if (!options?.deferFtsRebuild) {
    rebuildFTSForCjkNormalization(db);
  }
}

export function isSqliteVecAvailable(): boolean {
  return _sqliteVecAvailable === true;
}

/**
 * Drop the vec0 table and empty its rowid map in one commit. vector_rows ids
 * are reused once the map is empty, so a map emptied without the drop hands
 * new rows rowids that surviving vec0 rows still hold, and every later insert
 * fails on the vec0 primary key.
 */
export function dropVectorIndex(db: Database): void {
  db.transaction(() => {
    db.exec(`DROP TABLE IF EXISTS ${VEC_TABLE}`);
    db.exec(`DELETE FROM ${VEC_ROWS_TABLE}`);
  }).immediate();
}

export function ensureVecTableInternal(db: Database, dimensions: number): void {
  if (!_sqliteVecAvailable) {
    throw createSqliteVecUnavailableError(
      _sqliteVecUnavailableReason ?? "vector operations require a SQLite build with extension loading support"
    );
  }
  let layout = vecLayout(db);
  if (layout.kind === "legacy") {
    migrateVectorLayout(db, { sqliteVecAvailable: true, onProgress: vectorMigrationReporter() });
    layout = vecLayout(db);
  }
  if (layout.kind === "partitioned") {
    if (layout.dimensions === dimensions) return;
    if (layout.dimensions !== null) {
      throw new Error(
        `Embedding dimension mismatch: existing vectors are ${layout.dimensions}d but the current model produces ${dimensions}d. ` +
        `Run 'qmde embed -f' to re-embed with the new model.`
      );
    }
    dropVectorIndex(db);
  }
  createPartitionedVecTable(db, dimensions);
}

const CONTENT_VECTOR_DESIRED_COLUMNS: { name: string; definition: string }[] = [
  { name: "seq", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "pos", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "model", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "embed_fingerprint", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "total_chunks", definition: "INTEGER NOT NULL DEFAULT 1" },
  { name: "embedded_at", definition: "TEXT NOT NULL DEFAULT ''" },
];

function isContentVectorColumnError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  if (!/(no such column|has no column named)/i.test(message)) {
    return false;
  }
  return CONTENT_VECTOR_DESIRED_COLUMNS.some(col => message.includes(col.name));
}

/**
 * Covering index for the embedding-status aggregations over content_vectors
 * (getHashesNeedingEmbedding and the legacy-fingerprint scans). Without it,
 * SQLite materializes a transient "automatic covering index" over the whole
 * table on every execution — measured at ~3.3s per call on an 81k-row index,
 * and the MCP server runs that query synchronously inside every `initialize`.
 * Legacy databases can predate the (model, embed_fingerprint, total_chunks)
 * columns: skip creation there so startup stays probe-free, and let
 * runContentVectorColumnRepairs() add the index right after it adds the
 * missing columns.
 */
function ensureContentVectorsStatusIndex(db: Database): void {
  try {
    db.exec(`
      CREATE INDEX IF NOT EXISTS idx_content_vectors_model_fingerprint
      ON content_vectors(model, embed_fingerprint, hash, total_chunks)
    `);
  } catch (error) {
    if (!isContentVectorColumnError(error)) {
      throw error;
    }
  }
}

function runContentVectorColumnRepairs(db: Database): void {
  for (const column of CONTENT_VECTOR_DESIRED_COLUMNS) {
    try {
      db.exec(`ALTER TABLE content_vectors ADD COLUMN ${column.name} ${column.definition}`);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      // The repair series is intentionally idempotent: most columns should
      // already exist, and another caller may have repaired a missing column
      // between the failed query and this ALTER series.
      if (!message.includes("duplicate column name")) {
        throw error;
      }
    }
  }
  ensureContentVectorsStatusIndex(db);
}

export function withLazyContentVectorMigration<T>(db: Database, operation: () => T): T {
  let repaired = false;
  while (true) {
    try {
      return operation();
    } catch (error) {
      if (isReadOnly(db) || repaired || !isContentVectorColumnError(error)) {
        throw error;
      }
      runContentVectorColumnRepairs(db);
      repaired = true;
    }
  }
}
