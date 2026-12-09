// `qmd update`, `qmd embed`, and file indexing.

import fastGlob from "fast-glob";
import { createCommandProcessor } from "../../runtime/processors.js";
import { requireProcessor } from "../../indexing/processor-store.js";
import { spawn as nodeSpawn } from "child_process";
import { EMBED_LOCK_BUSY_MESSAGE } from "../../indexing/embed-lock.js";
import { readFileSync, statSync } from "fs";
import { syncDocumentMetadata } from "../../storage/metadata-store.js";
import { getCollection as getCollectionFromYaml, getConfigPath, loadConfig } from "../../config/collections.js";
import { isCollectionPathInsideProject, isLocalConfigPath } from "../../config/trust.js";
import { c, cursor, isTTY, progress, formatETA, formatBytes, renderProgressBar } from "../term.js";
import { resolveLocalConfigTrust } from "../config-trust.js";
import { getStore, getDb, closeDb, resolveEmbedModelForCli } from "../context.js";
import { formatCount, shortModelName } from "./doctor.js";
import { formatChinesePresetHint, shouldSuggestChinesePreset } from "./config.js";
import {
  getPwd,
  getRealPath,
  isPathInsideDir,
  resolve,
  splitGlobMask,
} from "../../core/paths.js";
import { hasProcessorMode } from "../../storage/processor-state.js";
import { isRemoteEmbedModel } from "../../core/model-presets.js";
import {
  copyVectorsToNewCollections,
} from "../../storage/vectors.js";
import {
  listCollections,
} from "../../storage/collections.js";
import {
  hashContentSync,
  extractTitle,
  insertContent,
  insertDocument,
  findOrMigrateLegacyDocument,
  updateDocumentTitle,
  updateDocument,
  deactivateDocument,
  getActiveDocumentPaths,
} from "../../storage/documents.js";
import {
  clearCache,
} from "../../storage/cache.js";
import {
  cleanupOrphanedContent,
  cleanupOrphanedVectors,
} from "../../storage/maintenance.js";
import {
  getHashesNeedingEmbedding,
} from "../../storage/health.js";
import {
  scanWriteBatch,
} from "../../indexing/write-batch.js";
import {
  type ChunkStrategy,
} from "../../indexing/chunker-legacy.js";
import {
  reindexCollection,
  REINDEX_MAX_FILE_SIZE,
} from "../../indexing/reindex.js";
import {
  DEFAULT_EMBED_MAX_BATCH_BYTES,
  DEFAULT_EMBED_MAX_DOCS_PER_BATCH,
  generateEmbeddings,
  EmbedLockBusyError,
} from "../../indexing/embed.js";
import { DEFAULT_GLOB } from "../../core/paths.js";

export async function updateCollections(): Promise<void> {
  // Prompt before opening the store so an approval is visible to getStore (#889).
  const allowed = await resolveLocalConfigTrust();

  const db = getDb();
  const storeInstance = getStore();
  // Collections are defined in YAML; no duplicate cleanup needed.

  // Clear Ollama cache on update
  clearCache(db);

  const collections = listCollections(db);

  if (collections.length === 0) {
    console.log(`${c.dim}No collections found. Run 'qmde collection add .' to index markdown files.${c.reset}`);
    closeDb();
    return;
  }

  // A project-local .qmd/index.yml travels with a `git clone`, so its `update:`
  // hooks, out-of-project collection paths, and custom model URIs are somebody
  // else's choices until the user says otherwise (#886, #889).
  const hooksAllowed = allowed;
  const configPath = getConfigPath();

  // Validate every selected collection before hooks or document writes. Keep the
  // same config and authorized adapter throughout this update, without rereads.
  const prepared = collections.map(col => {
    const yamlCol = getCollectionFromYaml(col.name);
    const rawPath = yamlCol?.path ?? col.pwd;
    const skip = !hooksAllowed && isLocalConfigPath(configPath) && !isCollectionPathInsideProject(configPath, rawPath)
      ? "path" : yamlCol?.processor && !hooksAllowed ? "processor" : undefined;
    const processor = !skip && yamlCol?.processor ? createCommandProcessor(yamlCol.processor, { cwd: col.pwd }) : undefined;
    if (!skip) requireProcessor(db, col.name, !!yamlCol?.processor, processor);
    return { col, yamlCol, rawPath, processor, skip };
  });

  console.log(`${c.bold}Updating ${collections.length} collection(s)...${c.reset}\n`);

  for (let i = 0; i < prepared.length; i++) {
    const entry = prepared[i];
    if (!entry) continue;
    const { col, yamlCol, rawPath, processor, skip } = entry;
    console.log(`${c.cyan}[${i + 1}/${collections.length}]${c.reset} ${c.bold}${col.name}${c.reset} ${c.dim}(${col.glob_pattern})${c.reset}`);

    if (skip === "path") {
      console.log(`${c.yellow}Skipping collection '${col.name}' — path ${rawPath} is outside this project and this .qmd config is not trusted.${c.reset}`);
      console.log(`${c.dim}Approve with 'qmde trust'.${c.reset}\n`);
      continue;
    }
    if (skip === "processor") {
      console.log(`${c.yellow}Skipping processor collection '${col.name}' — config is not trusted. Approve with 'qmde trust'.${c.reset}`);
      continue;
    }
    if (yamlCol?.update && hooksAllowed) {
      console.log(`${c.dim}    Running update command: ${yamlCol.update}${c.reset}`);
      try {
        const proc = nodeSpawn("bash", ["-c", yamlCol.update], {
          cwd: col.pwd,
          stdio: ["ignore", "pipe", "pipe"],
        });

        const [output, errorOutput, exitCode] = await new Promise<[string, string, number]>((resolve, reject) => {
          let out = "";
          let err = "";
          proc.stdout?.on("data", (d: Buffer) => { out += d.toString(); });
          proc.stderr?.on("data", (d: Buffer) => { err += d.toString(); });
          proc.on("error", reject);
          proc.on("close", (code) => resolve([out, err, code ?? 1]));
        });

        if (output.trim()) {
          console.log(output.trim().split('\n').map(l => `    ${l}`).join('\n'));
        }
        if (errorOutput.trim()) {
          console.log(errorOutput.trim().split('\n').map(l => `    ${l}`).join('\n'));
        }

        if (exitCode !== 0) {
          console.log(`${c.yellow}✗ Update command failed with exit code ${exitCode}${c.reset}`);
          process.exit(exitCode);
        }
      } catch (err) {
        console.log(`${c.yellow}✗ Update command failed: ${err}${c.reset}`);
        process.exit(1);
      }
    }

    const startTime = Date.now();
    console.log(`Collection: ${col.pwd} (${col.glob_pattern})`);
    progress.indeterminate();

    const result = await reindexCollection(storeInstance, col.pwd, col.glob_pattern, col.name, {
      ignorePatterns: yamlCol?.ignore,
      processor,
      onProgress: (info) => {
        progress.set((info.current / info.total) * 100);
        const elapsed = (Date.now() - startTime) / 1000;
        const rate = info.current / elapsed;
        const remaining = (info.total - info.current) / rate;
        const eta = info.current > 2 ? ` ETA: ${formatETA(remaining)}` : "";
        if (isTTY) process.stderr.write(`\rIndexing: ${info.current}/${info.total}${eta}        `);
      },
    });

    progress.clear();
    console.log(`\nIndexed: ${result.indexed} new, ${result.updated} updated, ${result.unchanged} unchanged, ${result.removed} removed`);
    reportSkippedReads(result.skippedFiles);
    reportMetadataErrors(result.metadataErrors);
    if (result.orphanedCleaned > 0) {
      console.log(`Cleaned up ${result.orphanedCleaned} orphaned content hash(es)`);
    }
    console.log("");
  }

  // The pending count below only sees content_vectors, so a hash that joined
  // a collection while already embedded elsewhere would be neither counted
  // nor searchable there; copying its rows closes that gap without a model.
  // The copy runs before the cleanup, which deletes the partition rows the
  // copy reads from, so a document moved between collections keeps its vectors.
  const copiedVectors = copyVectorsToNewCollections(db).copied;
  // A changed file rewrites its document's hash in place, which strands the
  // old hash's rows in the collection's vector partition; the partition
  // filter cannot see documents.active, so those rows would take k slots
  // from a scoped search until they are removed.
  const staleVectors = cleanupOrphanedVectors(db);

  // Check if any documents need embedding (show once at end)
  const needsEmbedding = getHashesNeedingEmbedding(db);
  closeDb();

  console.log(`${c.green}✓ All collections updated.${c.reset}`);
  if (staleVectors > 0) {
    console.log(`Removed ${staleVectors} stale vector row(s)`);
  }
  if (copiedVectors > 0) {
    console.log(`Copied ${copiedVectors} vector(s) into collections that gained already-embedded documents`);
  }
  if (needsEmbedding > 0) {
    console.log(`\nRun 'qmde embed' to update embeddings (${needsEmbedding} unique hashes need vectors)`);
  }
}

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

function reportMetadataErrors(metadataErrors: number): void {
  if (metadataErrors === 0) return;
  console.warn(`⚠ ${metadataErrors} file(s) have invalid qmd.metadata frontmatter and are excluded from filtered search`);
}

function reportSkippedReads(skippedFiles: { file: string; code: string }[]): void {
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

export function parseEmbedBatchOption(name: string, value: unknown): number | undefined {
  if (value === undefined) return undefined;
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 1) {
    throw new Error(`${name} must be a positive integer`);
  }
  return parsed;
}

export function parseChunkStrategy(value: unknown): ChunkStrategy | undefined {
  if (value === undefined) return undefined;
  const s = String(value);
  if (s === "auto" || s === "regex") return s;
  throw new Error(`--chunk-strategy must be "auto" or "regex" (got "${s}")`);
}

// --timeout for `qmd embed`: a cap on the whole embed session, in minutes. Returns
// the value in milliseconds, or undefined to use the default. 0 disables the cap.
export function parseEmbedTimeoutOption(value: unknown): number | undefined {
  if (value === undefined) return undefined;
  const minutes = Number(value);
  if (!Number.isFinite(minutes) || minutes < 0) {
    throw new Error(`--timeout must be a non-negative number of minutes (0 = no limit)`);
  }
  return minutes * 60 * 1000;
}

export async function vectorIndex(
  model: string = resolveEmbedModelForCli(),
  force: boolean = false,
  batchOptions?: { maxDocsPerBatch?: number; maxBatchBytes?: number; chunkStrategy?: ChunkStrategy; collection?: string; maxDurationMs?: number },
): Promise<void> {
  const storeInstance = getStore();
  if (isRemoteEmbedModel(model)) model = storeInstance.llm!.embedModelName;


  try {
    if (force) {
      console.log(`${c.yellow}Force re-indexing: clearing all vectors...${c.reset}`);
    }


    console.log(`${c.dim}Model: ${shortModelName(model)}${c.reset}\n`);
    if (batchOptions?.maxDocsPerBatch !== undefined || batchOptions?.maxBatchBytes !== undefined) {
      const maxDocsPerBatch = batchOptions.maxDocsPerBatch ?? DEFAULT_EMBED_MAX_DOCS_PER_BATCH;
      const maxBatchBytes = batchOptions.maxBatchBytes ?? DEFAULT_EMBED_MAX_BATCH_BYTES;
      console.log(`${c.dim}Batch: ${maxDocsPerBatch} docs / ${formatBytes(maxBatchBytes)}${c.reset}\n`);
    }
    cursor.hide();
    progress.indeterminate();

    const startTime = Date.now();

    const result = await generateEmbeddings(storeInstance, {
      force,
      model,
      collection: batchOptions?.collection,
      maxDocsPerBatch: batchOptions?.maxDocsPerBatch,
      maxBatchBytes: batchOptions?.maxBatchBytes,
      chunkStrategy: batchOptions?.chunkStrategy,
      maxDurationMs: batchOptions?.maxDurationMs,
      onProgress: (info) => {
        if (info.totalBytes === 0) return;
        // Progress is measured by input bytes, not by chunks. The final chunk
        // count is discovered lazily batch-by-batch, so displaying
        // chunksEmbedded/totalChunks makes the percent look wrong when a few
        // large documents remain. Show chunks as a count and label the byte
        // percentage explicitly as input progress.
        const percent = Math.min(100, (info.bytesProcessed / info.totalBytes) * 100);
        progress.set(percent);

        const elapsed = (Date.now() - startTime) / 1000;
        const bytesPerSec = elapsed > 0 ? info.bytesProcessed / elapsed : 0;
        const remainingBytes = Math.max(0, info.totalBytes - info.bytesProcessed);
        const etaSec = bytesPerSec > 0 ? remainingBytes / bytesPerSec : Number.POSITIVE_INFINITY;

        const bar = renderProgressBar(percent);
        const percentStr = percent.toFixed(0).padStart(3);
        const throughput = bytesPerSec > 0 ? `${formatBytes(bytesPerSec)}/s` : ".../s";
        const eta = elapsed > 2 && Number.isFinite(etaSec) ? formatETA(etaSec) : "...";
        const inputStr = `${formatBytes(info.bytesProcessed)}/${formatBytes(info.totalBytes)} input`;
        const chunkStr = `${formatCount(info.chunksEmbedded)} chunks`;
        const errStr = info.errors > 0 ? ` ${c.yellow}${formatCount(info.errors)} err${c.reset}` : "";

        if (isTTY) process.stderr.write(`\r${c.cyan}${bar}${c.reset} ${c.bold}${percentStr}% input${c.reset} ${c.dim}${chunkStr}${errStr} · ${inputStr} · ${throughput} · ETA ${eta}${c.reset}   `);
      },
    });

    progress.clear();
    cursor.show();

    const totalTimeSec = result.durationMs / 1000;

    if (result.chunksCopied > 0) {
      console.log(`${c.green}✓${c.reset} Copied ${formatCount(result.chunksCopied)} vectors into collections that gained already-embedded documents`);
    }
    if (result.nothingToDo) {
      console.log(`${c.green}✓ All content hashes already have embeddings.${c.reset}`);
    } else if (result.chunksEmbedded === 0 && result.docsProcessed === 0) {
      console.log(`${c.green}✓ No non-empty documents to embed.${c.reset}`);
    } else {
      console.log(`\r${c.green}${renderProgressBar(100)}${c.reset} ${c.bold}100%${c.reset}                                    `);
      console.log(`\n${c.green}✓ Done!${c.reset} Embedded ${c.bold}${result.chunksEmbedded}${c.reset} chunks from ${c.bold}${result.docsProcessed}${c.reset} documents in ${c.bold}${formatETA(totalTimeSec)}${c.reset}`);
      if (result.errors > 0) {
        console.log(`${c.yellow}⚠ ${formatCount(result.errors)} chunks still failed after retries${c.reset}`);
        for (const failure of (result.failures ?? []).slice(0, 8)) {
          console.log(`  ${c.dim}${failure.path}#${failure.seq} (${failure.attempts} attempts): ${failure.reason}${c.reset}`);
        }
        if ((result.failures?.length ?? 0) > 8) {
          console.log(`  ${c.dim}...and ${formatCount((result.failures?.length ?? 0) - 8)} more${c.reset}`);
        }
      }
    }

    let embedConfig;
    try {
      embedConfig = loadConfig();
    } catch {
      embedConfig = undefined;
    }
    if (shouldSuggestChinesePreset(storeInstance.db, embedConfig, model)) {
      console.log(`${c.dim}Tip: ${formatChinesePresetHint()}${c.reset}`);
    }

    closeDb();
  } catch (error) {
    if (!(error instanceof EmbedLockBusyError)) throw error;
    progress.clear();
    cursor.show();
    console.log(EMBED_LOCK_BUSY_MESSAGE);
    closeDb();
  }
}
