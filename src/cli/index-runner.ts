/**
 * indexFiles: index one collection with progress output, skipped-read and
 * metadata-error reporting. Used by `qmde collection add`; kept outside
 * cli/commands/ so commands do not import each other.
 */

import fastGlob from "fast-glob";
import { readFileSync, statSync } from "fs";
import { getCollection as getCollectionFromYaml } from "../config/collections.js";
import {
  DEFAULT_GLOB,
  getPwd,
  splitGlobMask,
  getRealPath,
  resolve,
  isPathInsideDir,
} from "../core/paths.js";
import { getDb, closeDb, getStore } from "./context.js";
import { clearCache } from "../storage/cache.js";
import { hasProcessorMode } from "../storage/processor-state.js";
import { resolveLocalConfigTrust } from "./config-trust.js";
import { createCommandProcessor } from "../runtime/processors.js";
import { reindexCollection, REINDEX_MAX_FILE_SIZE } from "../indexing/reindex.js";
import { copyVectorsToNewCollections } from "../storage/vectors.js";
import { progress, formatETA, isTTY } from "./term.js";
import { scanWriteBatch } from "../indexing/write-batch.js";
import {
  hashContentSync,
  extractTitle,
  findOrMigrateLegacyDocument,
  updateDocumentTitle,
  insertContent,
  updateDocument,
  insertDocument,
  getActiveDocumentPaths,
  deactivateDocument,
} from "../storage/documents.js";
import { syncDocumentMetadata } from "../storage/metadata-store.js";
import { cleanupOrphanedContent } from "../storage/maintenance.js";
import { getHashesNeedingEmbedding } from "../storage/health.js";

export async function indexFiles(pwd?: string, globPattern: string = DEFAULT_GLOB, collectionName?: string, suppressEmbedNotice: boolean = false, ignorePatterns?: string[]): Promise<void> {
  const db = getDb();
  const resolvedPwd = pwd || getPwd();
  const now = new Date().toISOString();
  const excludeDirs = ["node_modules", ".git", ".cache", "vendor", "dist", "build"];

  // Clear Ollama cache on index
  clearCache(db);

  // Collection name must be provided (from YAML)
  if (!collectionName) {
    throw new Error("Collection name is required. Collections must be defined in ~/.config/qmd/index.yml");
  }

  const processorSpec = getCollectionFromYaml(collectionName)?.processor;
  if (processorSpec || hasProcessorMode(db, collectionName)) {
    if (processorSpec && !await resolveLocalConfigTrust()) {
      console.log("Skipping processor collection — config is not trusted. Approve with 'qmde trust'.");
      closeDb();
      return;
    }
    const processor = processorSpec ? createCommandProcessor(processorSpec, { cwd: resolvedPwd }) : undefined;
    const result = await reindexCollection(getStore(), resolvedPwd, globPattern, collectionName, { ignorePatterns, processor });
    console.log(`Indexed: ${result.indexed} new, ${result.updated} updated, ${result.unchanged} unchanged, ${result.removed} removed`);
    reportSkippedReads(result.skippedFiles);
    reportMetadataErrors(result.metadataErrors);
    copyVectorsToNewCollections(db, collectionName);
    closeDb();
    return;
  }

  console.log(`Collection: ${resolvedPwd} (${globPattern})`);

  progress.indeterminate();
  const allIgnore = [
    ...excludeDirs.map(d => `**/${d}/**`),
    ...(ignorePatterns || []),
  ];
  const allFiles: string[] = await fastGlob(splitGlobMask(globPattern), {
    cwd: resolvedPwd,
    onlyFiles: true,
    followSymbolicLinks: false,
    dot: false,
    ignore: allIgnore,
  });
  // Filter hidden files/folders (dot: false handles top-level but not nested)
  const files = allFiles.filter(file => {
    const parts = file.split("/");
    return !parts.some(part => part.startsWith("."));
  });

  const total = files.length;
  const hasNoFiles = total === 0;
  if (hasNoFiles) {
    progress.clear();
    console.log("No files found matching pattern.");
    // Continue so the deactivation pass can mark previously indexed docs as inactive.
  }

  let indexed = 0, updated = 0, unchanged = 0, processed = 0, metadataErrors = 0;
  const skippedFiles: { file: string; code: string }[] = [];
  const seenPaths = new Set<string>();
  // Literal paths of every file in this scan. Passed to the legacy-path
  // migration so it never adopts a row that still belongs to a live file.
  const livePaths = new Set(files.map(f => f.replace(/\\/g, '/')));
  const startTime = Date.now();

  const batch = scanWriteBatch(db);
  for (const relativeFile of files) {
    batch.next();
    const filepath = getRealPath(resolve(resolvedPwd, relativeFile));
    // Store the literal relative path — handelize() is NOT applied at index time.
    const path = relativeFile.replace(/\\/g, '/');
    if (!isPathInsideDir(resolvedPwd, filepath)) {
      processed++;
      skippedFiles.push({ file: relativeFile, code: "OUTSIDE_COLLECTION" });
      progress.set((processed / total) * 100);
      continue;
    }
    let tooLarge = false;
    try { tooLarge = statSync(filepath).size > REINDEX_MAX_FILE_SIZE; } catch { /* the read below reports it */ }
    if (tooLarge) {
      processed++;
      skippedFiles.push({ file: relativeFile, code: "FILE_TOO_LARGE" });
      progress.set((processed / total) * 100);
      continue;
    }
    seenPaths.add(path);

    let content: string;
    try {
      content = readFileSync(filepath, "utf-8");
    } catch (err) {
      // Skip files that can't be read (ETIMEDOUT, EAGAIN, EACCES, …) (#460)
      processed++;
      skippedFiles.push({ file: relativeFile, code: fsErrorCode(err) });
      progress.set((processed / total) * 100);
      continue;
    }

    // Skip empty files - nothing useful to index
    if (!content.trim()) {
      processed++;
      continue;
    }

    // Synchronous on purpose: this scan holds its write batch transaction, so
    // awaiting anything here would let another writer's statements run inside it.
    const hash = hashContentSync(content);
    const title = extractTitle(content, relativeFile);

    // Check if document exists (also migrates legacy lowercase paths)
    const existing = findOrMigrateLegacyDocument(db, collectionName, path, livePaths);

    let documentId: number;
    let contentChanged = true;

    if (existing) {
      documentId = existing.id;
      if (existing.hash === hash) {
        contentChanged = false;
        // Hash unchanged, but check if title needs updating
        if (existing.title !== title) {
          updateDocumentTitle(db, existing.id, title, now);
          updated++;
        } else {
          unchanged++;
        }
      } else {
        // Content changed - insert new content hash and update document
        insertContent(db, hash, content, now);
        const stat = statSync(filepath);
        updateDocument(db, existing.id, title, hash,
          stat ? new Date(stat.mtime).toISOString() : now);
        updated++;
      }
    } else {
      // New document - insert content and document
      indexed++;
      insertContent(db, hash, content, now);
      const stat = statSync(filepath);
      documentId = insertDocument(db, collectionName, path, title, hash,
        stat ? new Date(stat.birthtime).toISOString() : now,
        stat ? new Date(stat.mtime).toISOString() : now);
    }

    // Unchanged content still backfills missing or stale extraction state.
    const extraction = syncDocumentMetadata(db, documentId, content, path,
      contentChanged ? undefined : { onlyIfStale: true });
    if (extraction?.error) metadataErrors++;

    processed++;
    progress.set((processed / total) * 100);
    const elapsed = (Date.now() - startTime) / 1000;
    const rate = processed / elapsed;
    const remaining = (total - processed) / rate;
    const eta = processed > 2 ? ` ETA: ${formatETA(remaining)}` : "";
    if (isTTY) process.stderr.write(`\rIndexing: ${processed}/${total}${eta}        `);
  }

  // Deactivate documents in this collection that no longer exist
  const allActive = getActiveDocumentPaths(db, collectionName);
  let removed = 0;
  for (const path of allActive) {
    if (!seenPaths.has(path)) {
      batch.next();
      deactivateDocument(db, collectionName, path);
      removed++;
    }
  }

  batch.commit();

  // Clean up orphaned content hashes (content not referenced by any document)
  const orphanedContent = cleanupOrphanedContent(db);
  const copiedVectors = copyVectorsToNewCollections(db, collectionName).copied;

  // Check if vector index needs updating
  const needsEmbedding = getHashesNeedingEmbedding(db);

  progress.clear();
  console.log(`\nIndexed: ${indexed} new, ${updated} updated, ${unchanged} unchanged, ${removed} removed`);
  reportSkippedReads(skippedFiles);
  reportMetadataErrors(metadataErrors);
  if (orphanedContent > 0) {
    console.log(`Cleaned up ${orphanedContent} orphaned content hash(es)`);
  }
  if (copiedVectors > 0) {
    console.log(`Copied ${copiedVectors} vector(s) into collections that gained already-embedded documents`);
  }

  if (needsEmbedding > 0 && !suppressEmbedNotice) {
    console.log(`\nRun 'qmde embed' to update embeddings (${needsEmbedding} unique hashes need vectors)`);
  }

  closeDb();
}

function fsErrorCode(err: unknown): string {
  if (err && typeof err === "object" && "code" in err) {
    const code = (err as { code: unknown }).code;
    if (typeof code === "string" && code.length > 0) return code;
  }
  return "ERROR";
}

export function reportMetadataErrors(metadataErrors: number): void {
  if (metadataErrors === 0) return;
  console.warn(`⚠ ${metadataErrors} file(s) have invalid qmd.metadata frontmatter and are excluded from filtered search`);
}

export function reportSkippedReads(skippedFiles: { file: string; code: string }[]): void {
  if (skippedFiles.length === 0) return;
  const sizeLimitMb = Math.round(REINDEX_MAX_FILE_SIZE / (1024 * 1024));
  for (const skipped of skippedFiles) {
    if (skipped.code === "ROOT_MISSING") {
      console.warn(`⚠ Collection root not found, index left unchanged: ${skipped.file}`);
    } else if (skipped.code === "OUTSIDE_COLLECTION") {
      console.warn(`⚠ Skipped file outside collection: ${skipped.file}`);
    } else if (skipped.code === "FILE_TOO_LARGE") {
      console.warn(`⚠ Skipped file over ${sizeLimitMb} MB: ${skipped.file}`);
    } else {
      console.warn(`⚠ Skipped unreadable file: ${skipped.file} (${skipped.code})`);
    }
  }
  const escaped = skippedFiles.filter(f => f.code === "OUTSIDE_COLLECTION").length;
  const tooLarge = skippedFiles.filter(f => f.code === "FILE_TOO_LARGE").length;
  const rootMissing = skippedFiles.filter(f => f.code === "ROOT_MISSING").length;
  const unreadable = skippedFiles.length - escaped - tooLarge - rootMissing;
  if (escaped) console.warn(`Skipped ${escaped} file(s) outside the collection root`);
  if (tooLarge) console.warn(`Skipped ${tooLarge} file(s) over ${sizeLimitMb} MB`);
  if (unreadable) console.warn(`Skipped ${unreadable} unreadable file(s)`);
}
