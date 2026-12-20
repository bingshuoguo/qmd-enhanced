/**
 * Collection reindexing: scan the collection root (fast-glob), compare
 * against file_sync_state (mtime + size fast path), and write content,
 * documents, metadata and FTS rows through scanWriteBatch.
 * Reindexes of one database are serialized through reindexQueues.
 */

import { readFileSync, statSync } from "node:fs";
import { AsyncLocalStorage } from "node:async_hooks";
import fastGlob from "fast-glob";
import { type Database } from "../storage/db.js";
import {
  METADATA_EXTRACTION_VERSION,
  resolveDocumentMetadata,
  snapshotMetadataExtractor,
  type MetadataExtractor,
  type SnapshotMetadataExtractor,
} from "../core/metadata.js";
import {
  findOrMigrateLegacyDocument,
  deactivateDocument,
  hashContentSync,
  extractTitle,
  updateDocumentTitle,
  insertContent,
  updateDocument,
  insertDocument,
  getActiveDocumentPaths,
} from "../storage/documents.js";
import { type IndexingStore } from "./indexing-store.js";
import { type DocumentProcessor, snapshotProcessor } from "../runtime/processors.js";
import {
  type ReindexProgress,
  type ReindexResult,
  scanWriteBatch,
  type ReindexSkippedFile,
} from "./write-batch.js";
import { requireProcessor, reindexProcessedFiles } from "./processor-store.js";
import { getStoreCollection } from "../storage/collections.js";
import {
  splitGlobMask,
  normalizePathSeparators,
  getRealPath,
  resolve,
  isPathInsideDir,
} from "../core/paths.js";
import { syncDocumentMetadata } from "../storage/metadata-store.js";
import { cleanupOrphanedContent } from "../storage/maintenance.js";

function fsErrorCode(err: unknown): string {
  if (err && typeof err === "object" && "code" in err) {
    const code = (err as { code: unknown }).code;
    if (typeof code === "string" && code.length > 0) return code;
  }
  return "ERROR";
}


/**
 * File sync state row — mtime+size fast-path cache.
 * Inspired by qmd-py incremental sync.
 */
type FileSyncStateRow = {
  relative_path: string;
  mtime_ms: number;
  size: number;
  content_hash: string;
  document_id: number;
  /** 1 when the document has a metadata extraction at the current version. */
  metadata_current: number;
};

function getFileSyncStateMap(db: Database, collectionName: string): Map<string, FileSyncStateRow> {
  try {
    // A row is trusted only while its document is still the active row for
    // this collection, path and content. Removing a collection, or renaming it
    // away, leaves rows behind; trusting those would count a file that has no
    // active document as unchanged. A distrusted row is rewritten on reindex.
    const stmt = db.prepare(`
      SELECT s.relative_path, s.mtime_ms, s.size, s.content_hash, s.document_id,
        COALESCE(dm.extraction_version = ?, 0) AS metadata_current
      FROM file_sync_state s
      JOIN documents d ON d.id = s.document_id
      LEFT JOIN document_metadata dm ON dm.document_id = s.document_id
      WHERE s.collection = ?
        AND d.active = 1
        AND d.collection = s.collection
        AND d.path = s.relative_path
        AND d.hash = s.content_hash
    `);
    const map = new Map<string, FileSyncStateRow>();
    // Large-result query: use iterate() to stream rows instead of .all() materializing at once
    for (const r of stmt.iterate(METADATA_EXTRACTION_VERSION, collectionName) as IterableIterator<FileSyncStateRow>) {
      map.set(r.relative_path, r);
    }
    return map;
  } catch {
    // Table may not exist yet on legacy DBs — initializeDatabase creates it on next open,
    // but guard here for safety.
    return new Map();
  }
}

function upsertFileSyncState(db: Database, collectionName: string, relPath: string, mtimeMs: number, size: number, contentHash: string, documentId: number): void {
  try {
    db.prepare(`
      INSERT INTO file_sync_state(collection, relative_path, mtime_ms, size, content_hash, document_id)
      VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT(collection, relative_path) DO UPDATE SET
        mtime_ms = excluded.mtime_ms,
        size = excluded.size,
        content_hash = excluded.content_hash,
        document_id = excluded.document_id
    `).run(collectionName, relPath, Math.floor(mtimeMs), size, contentHash, documentId);
  } catch {
    // Legacy DB without table — will be created on next open; skip caching this run
  }
}

function deleteFileSyncStateForCollection(db: Database, collectionName: string, relPath: string): void {
  try {
    db.prepare(`DELETE FROM file_sync_state WHERE collection = ? AND relative_path = ?`).run(collectionName, relPath);
  } catch {}
}

/**
 * A file modified within this long of the stat that read it gets its sync row
 * stored with UNTRUSTED_SYNC_MTIME, which the fast path never matches. On a
 * filesystem whose mtime granule is 1-2 s (HFS+, FAT, some network mounts), a
 * same-size rewrite in that window would keep both mtime and size, and the
 * fast path would skip it for good. The next update reads such a file once
 * more and trusts it once its mtime is older: git's "racily clean" rule.
 */
const RACY_SYNC_WINDOW_MS = 2000;
const UNTRUSTED_SYNC_MTIME = -1;

/**
 * Maximum file size to index — prevents OOM on accidental binary inclusion.
 */
export const REINDEX_MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB

function getMetadataExtractorSignature(db: Database, key: string): string | undefined {
  try {
    const row = db.prepare(`SELECT value FROM store_config WHERE key = ?`).get(key) as { value?: string } | null | undefined;
    return typeof row?.value === "string" ? row.value : undefined;
  } catch {
    return undefined;
  }
}

function setMetadataExtractorSignature(db: Database, key: string, value: string): void {
  try {
    db.prepare(`
      INSERT INTO store_config (key, value) VALUES (?, ?)
      ON CONFLICT(key) DO UPDATE SET value = excluded.value
    `).run(key, value);
  } catch {
    // Legacy DB without store_config — skip persisting signature
  }
}

/**
 * Deactivate a previously indexed file that can no longer be indexed (it
 * became empty, grew past REINDEX_MAX_FILE_SIZE, or was excluded by a custom
 * metadataExtractor) and drop its sync row, so its old content stops being
 * searchable. Returns true when an active document was retired.
 */
function retireIndexedFile(
  db: Database,
  collectionName: string,
  path: string,
  livePaths: ReadonlySet<string>,
  syncStateMap: Map<string, FileSyncStateRow>,
): boolean {
  if (!findOrMigrateLegacyDocument(db, collectionName, path, livePaths)) return false;
  deactivateDocument(db, collectionName, path);
  deleteFileSyncStateForCollection(db, collectionName, path);
  syncStateMap.delete(path);
  return true;
}


/**
 * `reindexCollection` is async (globbing, processors) while a store owns a
 * single connection whose scan batch cannot be shared: two overlapping calls
 * would nest `BEGIN` (which throws) and either call's `ROLLBACK` could discard
 * files the other had already written. Reindexes on one connection are queued
 * FIFO instead, so each one still commits only its own batch.
 */
const reindexQueues = new WeakMap<Database, Promise<void>>();

/**
 * The connection whose scan is currently driving an in-process processor.
 * `AsyncLocalStorage` confines it to that processor's own promise chain, so an
 * independent caller - another collection's update, an MCP request - does not
 * inherit it and is queued by `withExclusiveReindex` instead of being mistaken
 * for a nested call. Only a scan started from inside the processor is rejected,
 * because it would wait on the slot its own caller holds.
 */
const processorCallContext = new AsyncLocalStorage<Database>();

async function withExclusiveReindex<T>(db: Database, run: () => Promise<T>): Promise<T> {
  if (processorCallContext.getStore() === db) {
    throw new Error(
      "reindexCollection: cannot start a scan from inside a processor of the scan that is running on this store"
    );
  }
  const predecessor = reindexQueues.get(db) ?? Promise.resolve();
  // Resolve-only: a failing reindex must not reject the wait of its successor.
  const released = Promise.withResolvers<void>();
  const tail = predecessor.then(() => released.promise);
  reindexQueues.set(db, tail);
  try {
    await predecessor;
    return await run();
  } finally {
    released.resolve();
    if (reindexQueues.get(db) === tail) reindexQueues.delete(db);
  }
}

/**
 * Re-index a single collection by scanning the filesystem and updating the database.
 * Uses mtime+size fast-path (file_sync_state) to avoid re-reading unchanged files.
 * Pure function — no console output, no db lifecycle management.
 *
 * Fast-path: stat mtime_ms+size against cached row to skip file read.
 * If mtime changed but content hash identical, only mtime cache is updated.
 * Skips >10MB and empty files, cleans sync table entry on orphan removal.
 */
export async function reindexCollection(
  store: IndexingStore,
  collectionPath: string,
  globPattern: string,
  collectionName: string,
  options?: {
    ignorePatterns?: string[];
    processor?: DocumentProcessor;
    metadataExtractor?: MetadataExtractor;
    signal?: AbortSignal;
    /**
     * Called synchronously from inside the scan's write-batch transaction.
     * Statements it runs join that transaction by design (they commit or roll
     * back with the scan), so it must not commit or roll it back, and it must
     * not start another scan of this store. It must return synchronously: work
     * it defers can land in a later batch's transaction.
     */
    onProgress?: (info: ReindexProgress) => void;
  }
): Promise<ReindexResult> {
  const processor = options?.processor ? snapshotProcessor(options.processor) : undefined;
  const metadataExtractor = options?.metadataExtractor !== undefined
    ? snapshotMetadataExtractor(options.metadataExtractor)
    : undefined;
  requireProcessor(store.db, collectionName, !!getStoreCollection(store.db, collectionName)?.processor, processor);
  return withExclusiveReindex(store.db, async () => {
    const batch = scanWriteBatch(store.db);
    try {
      const result = await reindexCollectionIn(batch, store, collectionPath, globPattern, collectionName, {
        ignorePatterns: options?.ignorePatterns,
        signal: options?.signal,
        onProgress: options?.onProgress,
        processor,
        metadataExtractor,
      });
      batch.commit();
      return result;
    } catch (err) {
      try {
        batch.rollback();
      } catch (rollbackError) {
        // A batch that no longer owns the transaction cannot undo its own
        // writes; report both failures instead of hiding the original one.
        throw new AggregateError([err, rollbackError], "reindexCollection failed and its write batch could not be rolled back");
      }
      throw err;
    }
  });
}

async function reindexCollectionIn(
  batch: ReturnType<typeof scanWriteBatch>,
  store: IndexingStore,
  collectionPath: string,
  globPattern: string,
  collectionName: string,
  options?: {
    ignorePatterns?: string[];
    processor?: DocumentProcessor;
    metadataExtractor?: SnapshotMetadataExtractor;
    signal?: AbortSignal;
    onProgress?: (info: ReindexProgress) => void;
  }
): Promise<ReindexResult> {
  const db = store.db;
  const now = new Date().toISOString();
  const excludeDirs = ["node_modules", ".git", ".cache", "vendor", "dist", "build"];

  const allIgnore = [
    ...excludeDirs.map(d => `**/${d}/**`),
    ...(options?.ignorePatterns || []),
  ];

  // A missing root (unmounted drive, offline share, deleted folder) globs to
  // an empty list, which the deactivation pass below would read as "every
  // file was deleted". Leave the index alone and report the root instead.
  let rootIsDirectory = false;
  try {
    rootIsDirectory = statSync(collectionPath).isDirectory();
  } catch (error) {
    const code = fsErrorCode(error);
    if (code !== "ENOENT" && code !== "ENOTDIR") throw error;
  }
  if (!rootIsDirectory) {
    return {
      indexed: 0, updated: 0, unchanged: 0, removed: 0, orphanedCleaned: 0,
      skipped: 1,
      skippedFiles: [{ file: collectionPath, code: "ROOT_MISSING" }],
      metadataErrors: 0,
    };
  }

  const allFiles: string[] = await fastGlob(splitGlobMask(globPattern), {
    cwd: collectionPath,
    onlyFiles: true,
    followSymbolicLinks: false,
    dot: false,
    ignore: allIgnore,
  });
  // Filter hidden files/folders
  const files = allFiles.filter(file => {
    const parts = file.split("/");
    return !parts.some(part => part.startsWith("."));
  });

  if (options?.processor) {
    // A processor is arbitrary in-process code. A scan it starts on this store
    // would wait for the slot this one holds, so it is rejected - but only that
    // processor's own call chain carries the context; independent callers queue.
    const processor = options.processor;
    return await processorCallContext.run(db, () =>
      reindexProcessedFiles(db, batch, collectionPath, collectionName, files.map(normalizePathSeparators), processor, options)
    );
  }

  const total = files.length;
  let indexed = 0, updated = 0, unchanged = 0, removed = 0, processed = 0, metadataErrors = 0;
  let hadReadError = false;
  const skippedFiles: ReindexSkippedFile[] = [];
  const seenPaths = new Set<string>();
  const livePaths = new Set(files.map(f => normalizePathSeparators(f)));

  const metadataExtractor = options?.metadataExtractor;
  const extractorSigKey = `metadata_extractor_sig:${collectionName}`;
  const currentExtractorSig = metadataExtractor ? `custom:${metadataExtractor.fingerprint}` : "builtin";
  const storedExtractorSig = getMetadataExtractorSignature(db, extractorSigKey);
  const forceMetadataRefresh = storedExtractorSig !== undefined
    ? storedExtractorSig !== currentExtractorSig
    : Boolean(metadataExtractor);

  // Load file_sync_state for this collection (mtime+size fast-path)
  const syncStateMap = getFileSyncStateMap(db, collectionName);

  for (const relativeFile of files) {
    batch.next();
    const path = normalizePathSeparators(relativeFile);
    const filepath = getRealPath(resolve(collectionPath, relativeFile));
    if (!isPathInsideDir(collectionPath, filepath)) {
      processed++;
      skippedFiles.push({ file: relativeFile, code: "OUTSIDE_COLLECTION" });
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }
    seenPaths.add(path);

    // Stat first — mtime+size fast-path (no read)
    let stat: ReturnType<typeof statSync> | null = null;
    const statTimeMs = Date.now();
    try {
      stat = statSync(filepath);
    } catch (err) {
      hadReadError = true;
      processed++;
      skippedFiles.push({ file: relativeFile, code: fsErrorCode(err) });
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    if (!stat) {
      hadReadError = true;
      processed++;
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    const mtimeMs = stat.mtimeMs;
    const size = stat.size;
    const syncMtimeMs = statTimeMs - mtimeMs < RACY_SYNC_WINDOW_MS ? UNTRUSTED_SYNC_MTIME : mtimeMs;

    // Skip large files (>10MB) — prevents OOM
    if (size > REINDEX_MAX_FILE_SIZE) {
      retireIndexedFile(db, collectionName, path, livePaths, syncStateMap);
      processed++;
      skippedFiles.push({ file: relativeFile, code: "FILE_TOO_LARGE" });
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    // Fast-path: stat matches cached sync state — skip read entirely
    const cached = syncStateMap.get(path);
    // Missing or stale metadata (an index from before the metadata schema, an
    // extraction-version bump, or a changed custom metadataExtractor signature)
    // needs the content, so such a file is read and re-evaluated below.
    if (!forceMetadataRefresh && cached && cached.mtime_ms === Math.floor(mtimeMs) && cached.size === size && cached.metadata_current) {
      unchanged++;
      processed++;
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      // Still need to ensure document exists (might have been deactivated externally)
      // But we count as unchanged and avoid expensive read+hash+metadata sync.
      // Note: metadata sync for unchanged is skipped in fast-path; if needed, disable fast-path or force re-read.
      continue;
    }

    // Need to read file
    let content: string;
    try {
      content = readFileSync(filepath, "utf-8");
    } catch (err) {
      hadReadError = true;
      processed++;
      skippedFiles.push({ file: relativeFile, code: fsErrorCode(err) });
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    if (!content.trim()) {
      // Empty file — if previously indexed, deactivate it (treat as removed)
      retireIndexedFile(db, collectionName, path, livePaths, syncStateMap);
      processed++;
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    // Evaluate custom metadataExtractor before indexing so skipped documents
    // (e.g., superseded/deprecated pages) are excluded or retired cleanly.
    const resolvedMeta = metadataExtractor
      ? resolveDocumentMetadata(content, path, collectionName, metadataExtractor)
      : undefined;
    if (resolvedMeta?.kind === "skip") {
      if (retireIndexedFile(db, collectionName, path, livePaths, syncStateMap)) {
        removed++;
      }
      processed++;
      skippedFiles.push({ file: relativeFile, code: "EXCLUDED_BY_EXTRACTOR" });
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }
    const precomputedExtraction = resolvedMeta?.kind === "index" ? resolvedMeta.extraction : undefined;

    // Synchronous on purpose: hashing is CPU work, and awaiting it here would
    // suspend the scan with this batch's transaction open, letting a concurrent
    // writer (a second scan, an embedding batch) collide with or join it.
    const hash = hashContentSync(content);

    // Hash matches cached sync state but mtime differed (clock skew, backup restore) — only update mtime cache
    if (cached && cached.content_hash === hash) {
      // Update sync state mtime/size only
      upsertFileSyncState(db, collectionName, path, syncMtimeMs, size, hash, cached.document_id);
      unchanged++;
      processed++;
      // Keep content in memory for metadata sync if needed? For speed, skip metadata sync on hash-match fast-path.
      // Existing behavior for hash-same was to still do metadata backfill; we preserve it by loading documentId from cache.
      // However we already have content here, so do metadata backfill/refresh for hash-match case.
      const existingForMeta = findOrMigrateLegacyDocument(db, collectionName, path, livePaths);
      if (existingForMeta) {
        const extraction = syncDocumentMetadata(db, existingForMeta.id, content, path, {
          onlyIfStale: !forceMetadataRefresh,
          extraction: precomputedExtraction,
        });
        if (extraction?.error) metadataErrors++;
      }
      options?.onProgress?.({ file: relativeFile, current: processed, total });
      continue;
    }

    const title = extractTitle(content, relativeFile);
    const existing = findOrMigrateLegacyDocument(db, collectionName, path, livePaths);

    let documentId: number;
    let contentChanged = true;

    if (existing) {
      documentId = existing.id;
      if (existing.hash === hash) {
        contentChanged = false;
        if (existing.title !== title) {
          updateDocumentTitle(db, existing.id, title, now);
          updated++;
        } else {
          unchanged++;
        }
      } else {
        insertContent(db, hash, content, now);
        updateDocument(db, existing.id, title, hash, new Date(stat.mtime).toISOString());
        updated++;
      }
    } else {
      indexed++;
      insertContent(db, hash, content, now);
      documentId = insertDocument(db, collectionName, path, title, hash,
        stat ? new Date(stat.birthtime).toISOString() : now,
        new Date(stat.mtime).toISOString());
    }

    // Upsert sync state after successful indexing
    upsertFileSyncState(db, collectionName, path, syncMtimeMs, size, hash, documentId);

    // Metadata extraction
    const extraction = syncDocumentMetadata(db, documentId, content, path, {
      onlyIfStale: !contentChanged && !forceMetadataRefresh,
      extraction: precomputedExtraction,
    });
    if (extraction?.error) metadataErrors++;

    processed++;
    options?.onProgress?.({ file: relativeFile, current: processed, total });
  }

  // Deactivate documents that no longer exist + cleanup sync_state
  const allActive = getActiveDocumentPaths(db, collectionName);
  for (const path of allActive) {
    if (!seenPaths.has(path)) {
      batch.next();
      deactivateDocument(db, collectionName, path);
      deleteFileSyncStateForCollection(db, collectionName, path);
      removed++;
    }
  }

  // Only advance the stored extractor signature when every enumerated file was
  // readable; otherwise a transient stat/read failure during forceMetadataRefresh
  // would strand stale metadata behind the mtime+size fast path on future runs.
  if (!hadReadError && (metadataExtractor || storedExtractorSig !== undefined) && storedExtractorSig !== currentExtractorSig) {
    batch.next();
    setMetadataExtractorSignature(db, extractorSigKey, currentExtractorSig);
  }

  batch.commit();

  const orphanedCleaned = cleanupOrphanedContent(db);

  return { indexed, updated, unchanged, removed, orphanedCleaned, skipped: skippedFiles.length, skippedFiles, metadataErrors };
}
