/**
 * Embedding generation: pending-document discovery, batch building, chunking
 * per the embedding contract, vector inserts under the cross-process embed
 * lock, and legacy fingerprint adoption.
 */

import { realpathSync } from "node:fs";
// The embed lock is the one crash-safe cross-process domain for embedding this
// index. Every embed entry point (SDK, CLI, direct calls) funnels through this
// module, so it joins that domain here rather than in each caller.
import {
  type EmbedLockBusyReason,
  type EmbedLockHandle,
  embedLockPathForDb,
  acquireEmbedLock,
} from "./embed-lock.js";
import { type ChunkStrategy } from "./chunker-legacy.js";
import { assertWritable, directChanges, type Database } from "../storage/db.js";
import { DEFAULT_EMBED_MODEL_URI } from "../core/model-presets.js";
import { getEmbeddingFingerprint, formatDocForEmbedding, vectorFingerprint } from "../core/embedding-contract.js";
import { getPendingEmbeddingDocs, vectorPathKey, vectorTarget } from '../storage/vector-health.js';
import { IndexError } from '../core/index-error.js';
import { withLazyContentVectorMigration } from "../storage/schema.js";
import { type IndexingStore } from "./indexing-store.js";
import { getLlm } from "../runtime/llm-holder.js";
import {
  clearEmbeddingsWithIndexLockHeld,
  copyVectorsToNewCollections,
  insertEmbedding,
  removeIncompleteEmbeddings,
} from "../storage/vectors.js";
import { withLLMSessionForLlm } from "../runtime/llm.js";
import { contentTitle, extractTitle, filenameTitle } from "../storage/documents.js";
import { chunkDocumentByTokensWithLlm } from "./chunker.js";
import { deletePartitionRowsOfHash, hasVectorIndex, VEC_TABLE, partitionRowKey } from "../storage/vec-layout.js";

export const DEFAULT_EMBED_MAX_DOCS_PER_BATCH = 64;
export const DEFAULT_EMBED_MAX_BATCH_BYTES = 64 * 1024 * 1024; // 64MB

export const DEFAULT_EMBED_MAX_DURATION_MS = 30 * 60 * 1000; // 30 minutes; see EmbedOptions.maxDurationMs

export type EmbedFailure = {
  path: string;
  hash: string;
  seq: number;
  attempts: number;
  reason: string;
};

export type EmbedProgress = {
  chunksEmbedded: number;
  totalChunks: number;
  bytesProcessed: number;
  totalBytes: number;
  /** Active failed chunks still awaiting a successful retry. */
  errors: number;
  failures?: EmbedFailure[];
};

export type EmbedResult = {
  docsProcessed: number;
  chunksEmbedded: number;
  /** Chunks copied into the partition of a collection that gained an already-embedded hash. */
  chunksCopied: number;
  /** Active failed chunks that did not recover after retries. */
  errors: number;
  failures?: EmbedFailure[];
  durationMs: number;
  /**
   * True when this run found no documents waiting for embeddings, so a caller
   * can report "everything is already embedded" instead of a zero-chunk run.
   *
   * This is answered inside the embed lock on purpose: probing for pending work
   * before taking the lock can see another run's in-flight state, and taking
   * the lock to probe and then taking it again would reintroduce the very
   * double acquisition the lock exists to prevent. Callers that want their
   * "no work" message to be authoritative must use this flag — a zero
   * docsProcessed alone also covers runs whose documents were all empty.
   */
  nothingToDo: boolean;
};

/**
 * Thrown when an embed run cannot start because another run already owns this
 * index's embed lock — another process (CLI, SDK, or a direct
 * generateEmbeddings call), or a run this process already has in flight.
 *
 * Embedding is exclusive per index. Two runs embedding the same hashes
 * interleave their partial-chunk cleanup and their vector publication, so each
 * can delete what the other just completed and the index can be left with
 * chunks no run believes it wrote (#825). Ownership is a sidecar SQLite write
 * transaction next to the index (`indexing/embed-lock.ts`), so a crashed holder can
 * never leave the lock stuck.
 *
 * The CLI reports this as "Another embed process is already running.
 * Skipping."; library callers can catch it to back off or ask the user to wait
 * for the running embed to finish.
 */
export class EmbedLockBusyError extends Error {
  /** Sidecar lock path that another run owns. */
  readonly lockPath: string;
  /** Which artifact made this attempt lose (current sidecar or legacy pidfile). */
  readonly reason: EmbedLockBusyReason;

  constructor(lockPath: string, reason: EmbedLockBusyReason) {
    super(
      reason.kind === "legacy"
        ? `Another qmd process (pid ${reason.pid}) is already embedding this index: ${lockPath}`
        : `Another embed run already owns this index: ${lockPath}`
    );
    this.name = "EmbedLockBusyError";
    this.lockPath = lockPath;
    this.reason = reason;
  }
}

export type EmbedOptions = {
  signal?: AbortSignal;
  force?: boolean;
  model?: string;
  /**
   * Restrict embedding to documents in a single collection.
   * When omitted, all pending documents across every collection are embedded.
   */
  collection?: string;
  maxDocsPerBatch?: number;
  maxBatchBytes?: number;
  chunkStrategy?: ChunkStrategy;
  /**
   * Max wall-clock duration for the whole embed session, in milliseconds. When the
   * cap is reached, remaining document batches are skipped (re-run `qmd embed` to
   * continue). A value <= 0 disables the cap. Defaults to
   * {@link DEFAULT_EMBED_MAX_DURATION_MS} (30 minutes).
   */
  maxDurationMs?: number;
  onProgress?: (info: EmbedProgress) => void;
};

type PendingEmbeddingDoc = {
  hash: string;
  path: string;
  bytes: number;
};

type EmbeddingDoc = PendingEmbeddingDoc & {
  body: string;
};

type ChunkItem = {
  hash: string;
  path: string;
  pathKey: string;
  title: string;
  text: string;
  seq: number;
  pos: number;
  tokens: number;
  bytes: number;
  expectedTotalChunks: number;
};

function validatePositiveIntegerOption(name: string, value: number | undefined, fallback: number): number {
  if (value === undefined) return fallback;
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer`);
  }
  return value;
}

/** Batch sizing validated from EmbedOptions, shared by the embed run. */
type ResolvedEmbedBatchOptions = Required<Pick<EmbedOptions, "maxDocsPerBatch" | "maxBatchBytes">>;

function resolveEmbedOptions(options?: EmbedOptions): ResolvedEmbedBatchOptions {
  return {
    maxDocsPerBatch: validatePositiveIntegerOption("maxDocsPerBatch", options?.maxDocsPerBatch, DEFAULT_EMBED_MAX_DOCS_PER_BATCH),
    maxBatchBytes: validatePositiveIntegerOption("maxBatchBytes", options?.maxBatchBytes, DEFAULT_EMBED_MAX_BATCH_BYTES),
  };
}


function buildEmbeddingBatches(
  docs: PendingEmbeddingDoc[],
  maxDocsPerBatch: number,
  maxBatchBytes: number,
): PendingEmbeddingDoc[][] {
  const batches: PendingEmbeddingDoc[][] = [];
  let currentBatch: PendingEmbeddingDoc[] = [];
  let currentBytes = 0;

  for (const doc of docs) {
    const docBytes = Math.max(0, doc.bytes);
    const wouldExceedDocs = currentBatch.length >= maxDocsPerBatch;
    const wouldExceedBytes = currentBatch.length > 0 && (currentBytes + docBytes) > maxBatchBytes;

    if (wouldExceedDocs || wouldExceedBytes) {
      batches.push(currentBatch);
      currentBatch = [];
      currentBytes = 0;
    }

    currentBatch.push(doc);
    currentBytes += docBytes;
  }

  if (currentBatch.length > 0) {
    batches.push(currentBatch);
  }

  return batches;
}

function getEmbeddingDocsForBatch(db: Database, batch: PendingEmbeddingDoc[]): EmbeddingDoc[] {
  if (batch.length === 0) return [];

  const placeholders = batch.map(() => "?").join(",");
  // Bounded: batch size max 64 (maxDocsPerBatch), so IN list max 64 hashes.
  // Use iterate() to stream rows instead of materializing all at once, nicer for large batches.
  const stmt = db.prepare(`
    SELECT hash, doc as body
    FROM content
    WHERE hash IN (${placeholders})
  `);
  const bodyByHash = new Map<string, string>();
  for (const row of stmt.iterate(...batch.map(doc => doc.hash)) as IterableIterator<{ hash: string; body: string }>) {
    bodyByHash.set(row.hash, row.body);
  }

  return batch.map((doc) => ({
    ...doc,
    body: bodyByHash.get(doc.hash) ?? "",
  }));
}

/**
 * The on-disk file behind this connection's main database, or null when it has
 * none (a true in-memory or temp database). `PRAGMA database_list` reports the
 * file SQLite actually opened, so a plain path and any `file:` URI alias for
 * the same index resolve to one lock instead of two, and a URI that names a
 * shared on-disk database is still serialized. `realpathSync` collapses the
 * remaining spellings (relative vs absolute, symlinks) once the file exists.
 */
function mainDatabaseFilePath(db: Database): string | null {
  const rows = db.prepare(`PRAGMA database_list`).all() as { name?: string; file?: string }[];
  const main = rows.find(row => row.name === "main");
  const file = main?.file;
  if (!file) return null;
  try {
    return realpathSync(file);
  } catch {
    return file;
  }
}

/**
 * Take the index's exclusive embed lock for one run over `db`, or null when the
 * connection has no shared on-disk database (a true in-memory or temp
 * database, which no other process can be embedding).
 *
 * Every run takes its own ownership: there is no way for a caller to hand one
 * in, because a stale or unrelated handle would silently disable the mutual
 * exclusion that keeps two runs from deleting each other's chunks. A caller
 * that already holds the lock (an embedding run clearing its own vectors for
 * `force`) calls the `...WithIndexLockHeld` body instead of re-acquiring here.
 */
export function acquireEmbedLockForDb(db: Database): EmbedLockHandle | null {
  const file = mainDatabaseFilePath(db);
  if (!file) return null;
  const lockPath = embedLockPathForDb(file);
  const result = acquireEmbedLock(lockPath);
  if (result.status === "busy") throw new EmbedLockBusyError(lockPath, result.reason);
  return result.handle;
}

/**
 * Generate vector embeddings for documents that need them.
 * Pure function — no console output, no db lifecycle management.
 * Uses the store's LlamaCpp instance if set, otherwise the global singleton.
 *
 * Exclusive per index: the run holds the sidecar embed lock from before it
 * clears, copies or reads pending vectors until after its last publication, so
 * a concurrent CLI/SDK/direct run cannot interleave partial-chunk cleanup and
 * vector writes with this one. Rejects with {@link EmbedLockBusyError} when
 * another run already owns the lock; the lock is released on success, error
 * and cancellation. A `force` clear goes through the lock-held body: this run
 * already owns the lock and must not try to acquire it again.
 */
export async function generateEmbeddings(
  store: IndexingStore,
  options?: EmbedOptions
): Promise<EmbedResult> {
  // Reject invalid batch options before taking the lock, so a caller with a bad
  // option sees that error rather than a "busy" from someone else's run.
  assertWritable(store.db);
  const batchOptions = resolveEmbedOptions(options);
  const lock = acquireEmbedLockForDb(store.db);
  try {
    return await embedWithIndexLockHeld(store, batchOptions, options);
  } finally {
    // Success, failure or cancellation: the next run must be able to start.
    lock?.release();
  }
}

/** The embedding run itself; generateEmbeddings() owns the index lock. */
async function embedWithIndexLockHeld(
  store: IndexingStore,
  batchOptions: ResolvedEmbedBatchOptions,
  options?: EmbedOptions
): Promise<EmbedResult> {
  const { maxDocsPerBatch, maxBatchBytes } = batchOptions;
  const db = store.db;
  const llm = getLlm(store);
  const model = options?.model ?? llm.embedModelName ?? DEFAULT_EMBED_MODEL_URI;
  options?.signal?.throwIfAborted();
  if (llm.embedModelName && model !== llm.embedModelName) {
    throw new IndexError('INDEX_INCOMPATIBLE', 'Configure the embedding model on the Store or its shared LLM');
  }
  const collection = options?.collection;
  await llm.locateCachedEmbedModel?.();
  options?.signal?.throwIfAborted();
  const { strategy: chunkStrategy, compatible, fingerprint: priorFingerprint, legacy: fingerprint } = vectorTarget(db, llm, { collection, model, chunkStrategy: options?.chunkStrategy });
  if (collection !== undefined && !compatible && db.prepare(`SELECT 1 FROM documents d
      JOIN content_vectors cv ON cv.hash = d.hash WHERE d.active = 1 AND d.collection <> ? LIMIT 1`).get(collection)) {
    throw new IndexError('INDEX_INCOMPATIBLE', 'Changing the embedding configuration requires a whole-index embed');
  }
  const now = new Date().toISOString();
  const encoder = new TextEncoder();

  if (options?.force) {
    clearEmbeddingsWithIndexLockHeld(db, collection);
  }

  const chunksCopied = copyVectorsToNewCollections(db, collection).copied;
  const docsToEmbed = withLazyContentVectorMigration(db, () => getPendingEmbeddingDocs(db, llm, { collection, model, chunkStrategy }));

  if (docsToEmbed.length === 0) {
    return { docsProcessed: 0, chunksEmbedded: 0, chunksCopied, errors: 0, durationMs: 0, nothingToDo: true };
  }
  const totalBytes = docsToEmbed.reduce((sum, doc) => sum + Math.max(0, doc.bytes), 0);
  const totalDocs = docsToEmbed.length;
  const startTime = Date.now();

  // Use store's LlamaCpp or global singleton, wrapped in a session
  const embedModelUri = model;

  // Create a session manager for this llm instance
  const result = await withLLMSessionForLlm(llm, async (session) => {
    let chunksEmbedded = 0;
    let bytesProcessed = 0;
    let totalChunks = 0;
    let inputFingerprint: string | undefined;
    let pendingConfig: string | undefined;
    const publishConfig = () => {
      if (pendingConfig) db.prepare(`INSERT OR REPLACE INTO store_config(key, value) VALUES ('vector_config', ?)`).run(pendingConfig);
    };
    const saveChunk = (chunk: ChunkItem, vector: number[]) => {
      session.signal.throwIfAborted();
      const values = new Float32Array(vector);
      if (!values.every(Number.isFinite) || !values.some(value => value !== 0)) throw new Error('Invalid embedding');
      insertEmbedding(db, chunk.hash, chunk.seq, chunk.pos, values, model, now,
        chunk.expectedTotalChunks, fingerprint, `${inputFingerprint}:${chunk.expectedTotalChunks}:${chunk.pathKey}`);
    };
    const BATCH_SIZE = 32;
    const RETRY_AFTER_SUCCESSFUL_CHUNKS = 64;
    const MAX_RETRY_ATTEMPTS = 3;
    // Chunk retry lifecycle. A failed chunk starts `retryable`; each attempt
    // spends one of MAX_RETRY_ATTEMPTS; the transition to `exhausted` is what
    // removes a chunk from the retry pass and lets the forced pass terminate.
    // A model whose batch call is one bounded attempt (remote) starts exhausted,
    // so its failures are reported but never retried individually.
    type RetryPhase = "retryable" | "exhausted";
    type FailedChunk = { chunk: ChunkItem; attempts: number; phase: RetryPhase; reason: string };
    const failuresAreRetryable = !model.startsWith("remote-openai:");
    const failedChunks = new Map<string, FailedChunk>();
    let successesSinceRetry = 0;

    const failureList = (): EmbedFailure[] =>
      [...failedChunks.values()].map(({ chunk, attempts, reason }) => ({
        path: chunk.path,
        hash: chunk.hash,
        seq: chunk.seq,
        attempts,
        reason,
      }));
    const activeErrorCount = () => failedChunks.size;
    const chunkKey = (chunk: ChunkItem) => `${chunk.hash}:${chunk.seq}`;
    const reasonFromError = (error: unknown) => {
      const raw = error instanceof Error ? error.message : String(error);
      return raw.length > 180 ? `${raw.slice(0, 177)}...` : raw;
    };
    const retryableChunks = (): FailedChunk[] =>
      [...failedChunks.values()].filter((state) => state.phase === "retryable");
    const recordFailure = (chunk: ChunkItem, reason: string) => {
      const key = chunkKey(chunk);
      const attempts = (failedChunks.get(key)?.attempts ?? 0) + 1;
      const phase: RetryPhase = failuresAreRetryable && attempts < MAX_RETRY_ATTEMPTS ? "retryable" : "exhausted";
      failedChunks.set(key, { chunk, attempts, phase, reason });
    };
    const clearFailure = (chunk: ChunkItem) => {
      failedChunks.delete(chunkKey(chunk));
    };
    // This writer expects to own every transaction it writes in; an open one
    // belongs to another writer on the shared connection, and embedding rows
    // written now would be committed or rolled back with that writer's work.
    // The chunk fails instead, so the loss shows up as a retryable error.
    const assertNoForeignTransaction = (): void => {
      if (db.inTransaction) {
        throw new Error("connection is inside another writer's transaction");
      }
    };
    const tryEmbedChunk = async (chunk: ChunkItem): Promise<boolean> => {
      try {
        const text = formatDocForEmbedding(chunk.text, chunk.title, embedModelUri);
        const result = await session.embed(text, { model });
        if (!result) {
          recordFailure(chunk, "embedding returned no vector");
          return false;
        }
        assertNoForeignTransaction();
        db.transaction(() => {
          saveChunk(chunk, result.embedding);
          publishConfig();
        }).immediate();
        pendingConfig = undefined;
        chunksEmbedded++;
        successesSinceRetry++;
        clearFailure(chunk);
        return true;
      } catch (error) {
        recordFailure(chunk, reasonFromError(error));
        return false;
      }
    };
    const retryFailedChunks = async (force = false) => {
      if (!session.isValid) return;
      if (!force && successesSinceRetry < RETRY_AFTER_SUCCESSFUL_CHUNKS) return;
      if (retryableChunks().length === 0) return;
      successesSinceRetry = 0;

      // Normal mode: one retry pass after enough unrelated chunks succeeded.
      // Force mode: we have run out of other chunks for this batch, so keep
      // retrying what is still retryable until it recovers or is exhausted.
      do {
        let retried = 0;
        for (const state of retryableChunks()) {
          retried++;
          await tryEmbedChunk(state.chunk);
        }
        if (!force || retried === 0) break;
      } while (session.isValid && retryableChunks().length > 0);
    };
    const batches = buildEmbeddingBatches(docsToEmbed, maxDocsPerBatch, maxBatchBytes);

    for (const batchMeta of batches) {
      // Abort early if session has been invalidated
      if (!session.isValid) {
        console.warn(`⚠ Session expired — skipping remaining document batches`);
        break;
      }

      const batchDocs = getEmbeddingDocsForBatch(db, batchMeta);
      const batchChunks: ChunkItem[] = [];
      const expectedChunksByHash = new Map<string, number>();
      const batchBytes = batchMeta.reduce((sum, doc) => sum + Math.max(0, doc.bytes), 0);

      for (const doc of batchDocs) {
        if (!doc.body.trim()) continue;

        const heading = contentTitle(doc.body, doc.path);
        const title = heading ?? filenameTitle(doc.path);
        const pathKey = vectorPathKey(doc.path, heading !== null);
        const chunks = await chunkDocumentByTokensWithLlm(
          llm,
          doc.body,
          undefined, undefined, undefined,
          doc.path,
          chunkStrategy,
          session.signal,
          title,
        );

        for (let seq = 0; seq < chunks.length; seq++) {
          batchChunks.push({
            hash: doc.hash,
            path: doc.path,
            pathKey,
            title: chunks[seq]!.header || title,
            text: chunks[seq]!.text,
            seq,
            pos: chunks[seq]!.pos,
            tokens: chunks[seq]!.tokens,
            bytes: encoder.encode(chunks[seq]!.text).length,
            expectedTotalChunks: chunks.length,
          });
        }
        expectedChunksByHash.set(doc.hash, chunks.length);
      }

      totalChunks += batchChunks.length;

      if (batchChunks.length === 0) {
        bytesProcessed += batchBytes;
        options?.onProgress?.({ chunksEmbedded, totalChunks, bytesProcessed, totalBytes, errors: activeErrorCount(), failures: failureList() });
        continue;
      }

      if (!inputFingerprint) {
        const firstChunk = batchChunks[0]!;
        const firstText = formatDocForEmbedding(firstChunk.text, firstChunk.title, embedModelUri);
        const firstResult = await session.embed(firstText, { model });
        if (!firstResult) {
          throw new Error("Failed to get embedding dimensions from first chunk");
        }
        session.signal.throwIfAborted();
        assertNoForeignTransaction();
        const dimensions = firstResult.embedding.length;
        store.ensureVecTable(dimensions);
        inputFingerprint = vectorFingerprint(model, llm.embedModelRevision, dimensions, chunkStrategy);
        if (collection !== undefined && compatible && inputFingerprint !== priorFingerprint) {
          throw new IndexError('INDEX_INCOMPATIBLE', 'Embedding model changed during scoped embed');
        }
        if (!compatible || inputFingerprint !== priorFingerprint) pendingConfig = `${dimensions}:${chunkStrategy}:${inputFingerprint}`;
      }
      assertNoForeignTransaction();
      db.transaction(() => {
        const clear = db.prepare('DELETE FROM content_vectors WHERE hash = ?');
        for (const hash of expectedChunksByHash.keys()) {
          deletePartitionRowsOfHash(db, hash);
          clear.run(hash);
        }
      }).immediate();

      const totalBatchChunkBytes = batchChunks.reduce((sum, chunk) => sum + chunk.bytes, 0);
      let batchChunkBytesProcessed = 0;

      for (let batchStart = 0; batchStart < batchChunks.length; batchStart += BATCH_SIZE) {
        // Abort early if session has been invalidated (e.g. max duration exceeded)
        if (!session.isValid) {
          const remainingChunks = batchChunks.slice(batchStart);
          for (const chunk of remainingChunks) recordFailure(chunk, "LLM session expired before embedding chunk");
          console.warn(`⚠ Session expired — skipping ${remainingChunks.length} remaining chunks`);
          break;
        }

        // Abort early if active error rate is too high (>80% of attempted chunks failed)
        const processed = chunksEmbedded + activeErrorCount();
        if (processed >= BATCH_SIZE && activeErrorCount() > processed * 0.8) {
          const remainingChunks = batchChunks.slice(batchStart);
          for (const chunk of remainingChunks) recordFailure(chunk, "embedding aborted because error rate was too high");
          console.warn(`⚠ Error rate too high (${activeErrorCount()}/${processed}) — aborting embedding`);
          break;
        }

        const batchEnd = Math.min(batchStart + BATCH_SIZE, batchChunks.length);
        const chunkBatch = batchChunks.slice(batchStart, batchEnd);
        const texts = chunkBatch.map(chunk => formatDocForEmbedding(chunk.text, chunk.title, embedModelUri));

        try {
          const embeddings = await session.embedBatch(texts, { model });
          // One IMMEDIATE transaction per batch: every chunk writes several
          // rows across three tables, and a kill mid-batch must not leave
          // them out of step. Failure bookkeeping runs after the commit.
          // Checked after the await, immediately before the write, because the
          // transaction this writer opens must be its own.
          assertNoForeignTransaction();
          const stored: ChunkItem[] = [];
          const unembedded: ChunkItem[] = [];
          db.transaction(() => {
            for (let i = 0; i < chunkBatch.length; i++) {
              const chunk = chunkBatch[i]!;
              const embedding = embeddings[i];
              if (embedding) {
                saveChunk(chunk, embedding.embedding);
                stored.push(chunk);
              } else {
                unembedded.push(chunk);
              }
            }
            if (stored.length) publishConfig();
          }).immediate();
          if (stored.length) pendingConfig = undefined;
          for (const chunk of stored) {
            chunksEmbedded++;
            successesSinceRetry++;
            clearFailure(chunk);
          }
          for (const chunk of unembedded) recordFailure(chunk, "batch embedding returned no vector");
          batchChunkBytesProcessed += chunkBatch.reduce((sum, chunk) => sum + chunk.bytes, 0);
          await retryFailedChunks();
        } catch (error) {
          options?.signal?.throwIfAborted();
          // Batch failed — try individual embeddings as fallback. If an
          // individual retry succeeds, any prior failure for that chunk is
          // cleared, so the visible error count reflects outstanding failures.
          const batchReason = reasonFromError(error);
          if (db.inTransaction) {
            // The per-batch transaction is this writer's own and is always
            // closed by the time the catch runs, so an open one belongs to
            // another writer. Individual retries would write their rows into
            // that transaction and be committed or rolled back with it, so the
            // batch fails instead of writing outside its own transaction.
            for (const chunk of chunkBatch) recordFailure(chunk, `batch failed: ${batchReason}`);
            batchChunkBytesProcessed += chunkBatch.reduce((sum, c) => sum + c.bytes, 0);
          } else if (!session.isValid || !failuresAreRetryable) {
            // A remote batch is one bounded attempt; malformed/partial responses
            // must not be rescued by individual HTTP calls.
            for (const chunk of chunkBatch) recordFailure(chunk, `batch failed: ${batchReason}`);
            batchChunkBytesProcessed += chunkBatch.reduce((sum, c) => sum + c.bytes, 0);
          } else {
            for (const chunk of chunkBatch) {
              await tryEmbedChunk(chunk);
              batchChunkBytesProcessed += chunk.bytes;
              await retryFailedChunks();
            }
          }
        }

        const proportionalBytes = totalBatchChunkBytes === 0
          ? batchBytes
          : Math.min(batchBytes, Math.round((batchChunkBytesProcessed / totalBatchChunkBytes) * batchBytes));
        options?.onProgress?.({
          chunksEmbedded,
          totalChunks,
          bytesProcessed: bytesProcessed + proportionalBytes,
          totalBytes,
          errors: activeErrorCount(),
          failures: failureList(),
        });
      }

      await retryFailedChunks(true);

      const removedPartialChunks = removeIncompleteEmbeddings(db, expectedChunksByHash, model);
      if (removedPartialChunks > 0) {
        chunksEmbedded = Math.max(0, chunksEmbedded - removedPartialChunks);
      }

      bytesProcessed += batchBytes;
      options?.onProgress?.({ chunksEmbedded, totalChunks, bytesProcessed, totalBytes, errors: activeErrorCount(), failures: failureList() });
    }

    return { chunksEmbedded, errors: activeErrorCount(), failures: failureList() };
  }, { maxDuration: options?.maxDurationMs ?? DEFAULT_EMBED_MAX_DURATION_MS, signal: options?.signal, name: 'generateEmbeddings' });

  return {
    docsProcessed: totalDocs,
    chunksEmbedded: result.chunksEmbedded,
    chunksCopied,
    errors: result.errors,
    failures: result.failures,
    durationMs: Date.now() - startTime,
    nothingToDo: false,
  };
}

export type LegacyFingerprintAdoptionResult = {
  checked: boolean;
  adopted: number;
  reason: string;
};

export async function maybeAdoptLegacyEmbeddingFingerprint(store: IndexingStore, model: string = DEFAULT_EMBED_MODEL_URI): Promise<LegacyFingerprintAdoptionResult> {
  const db = store.db;
  const fingerprint = getEmbeddingFingerprint(model);
  const legacyCount = withLazyContentVectorMigration(db, () => {
    const row = db.prepare(`SELECT COUNT(DISTINCT hash) AS count FROM content_vectors WHERE model = ? AND embed_fingerprint = ''`).get(model) as { count: number };
    return row.count;
  });
  if (legacyCount === 0) {
    return { checked: false, adopted: 0, reason: "no legacy empty-fingerprint embeddings" };
  }

  // Pick the sample through indexes, then read one body by rowid; a join that
  // carries c.doc costs one body copy per legacy chunk × active path. Both
  // EXISTS filters depend only on hash, so this is still the lowest (hash, seq).
  // One read transaction keeps the pick and the load on the same snapshot.
  const sample = withLazyContentVectorMigration(db, () => {
    const pickSample = db.prepare(`
      SELECT cv.rowid AS rid
      FROM content_vectors cv
      WHERE cv.model = ? AND cv.embed_fingerprint = ''
        AND cv.hash = (
          SELECT l.hash
          FROM content_vectors l
          WHERE l.model = ? AND l.embed_fingerprint = ''
            AND EXISTS (SELECT 1 FROM documents d WHERE d.hash = l.hash AND d.active = 1)
            AND EXISTS (SELECT 1 FROM content c WHERE c.hash = l.hash)
          ORDER BY l.hash
          LIMIT 1
        )
      ORDER BY cv.seq
      LIMIT 1
    `);
    const loadSample = db.prepare(`
      SELECT cv.hash, cv.seq, cv.pos, cv.total_chunks, c.doc AS body,
        (SELECT MIN(d.path) FROM documents d WHERE d.hash = cv.hash AND d.active = 1) AS path
      FROM content_vectors cv
      JOIN content c ON c.hash = cv.hash
      WHERE cv.rowid = ?
    `);
    return db.transaction(() => {
      const pick = pickSample.get(model, model) as { rid: number } | null | undefined;
      return pick ? loadSample.get(pick.rid) : undefined;
    })() as { hash: string; seq: number; pos: number; total_chunks: number; body: string; path: string } | null | undefined;
  });

  if (!sample) {
    return { checked: false, adopted: 0, reason: `${legacyCount} legacy docs have no active sample` };
  }

  if (!hasVectorIndex(db)) {
    return { checked: false, adopted: 0, reason: "vector index is missing" };
  }

  const expectedHashSeq = `${sample.hash}_${sample.seq}`;
  const title = extractTitle(sample.body, sample.path);
  const llm = getLlm(store);

  return await withLLMSessionForLlm(llm, async (session) => {
    const chunks = await chunkDocumentByTokensWithLlm(
      llm,
      sample.body,
      undefined,
      undefined,
      undefined,
      sample.path,
      undefined,
      session.signal,
      title,
    );
    const chunk = chunks[sample.seq];
    if (!chunk) {
      return { checked: true, adopted: 0, reason: `sample chunk ${expectedHashSeq} no longer exists` };
    }

    const result = await session.embed(formatDocForEmbedding(chunk.text, chunk.header || title, model), { model });
    if (!result) {
      return { checked: true, adopted: 0, reason: "failed to embed legacy sample" };
    }

    const nearest = db.prepare(`
      SELECT rowid, distance
      FROM ${VEC_TABLE}
      WHERE embedding MATCH ? AND k = 1
    `).get(new Float32Array(result.embedding)) as { rowid: number; distance: number } | undefined;
    const nearestKey = nearest ? partitionRowKey(db, nearest.rowid) : undefined;

    if (!nearest || !nearestKey) {
      return { checked: true, adopted: 0, reason: "legacy sample vector not found" };
    }

    const threshold = 0.0001;
    const nearestHashSeq = `${nearestKey.hash}_${nearestKey.seq}`;
    if (nearestHashSeq !== expectedHashSeq || nearest.distance > threshold) {
      return { checked: true, adopted: 0, reason: `legacy sample differs from current fingerprint (nearest ${nearestHashSeq}, distance ${nearest.distance.toFixed(6)})` };
    }

    withLazyContentVectorMigration(db, () => db.prepare(`UPDATE content_vectors SET embed_fingerprint = ? WHERE model = ? AND embed_fingerprint = ''`).run(fingerprint, model));
    return { checked: true, adopted: directChanges(db), reason: `sample ${expectedHashSeq} matched current fingerprint at distance ${nearest.distance.toFixed(6)}` };
  });
}

/**
 * Clear embeddings for the whole index, or just for one collection.
 *
 * Takes the index's exclusive embed lock, like an embedding run, because a
 * clear and a run both delete vector rows: a whole-index clear drops the vec0
 * table under a run that is publishing chunks into it, and a scoped clear that
 * commits between a run's pending-vector read and its writes can resurrect
 * vectors the user asked to delete. Throws {@link EmbedLockBusyError} instead
 * of interleaving. An embedding run clearing its own vectors for `force` calls
 * the lock-held body, since it already owns the lock.
 *
 * When `collection` is omitted the content_vectors and vector_rows tables are
 * emptied and the vec0 table is dropped (it is recreated with the right
 * dimensions on the next embed run).
 *
 * When `collection` is provided, only chunks whose hash is referenced
 * exclusively by active documents in that collection are removed, from that
 * collection's partition and from content_vectors. Hashes shared with active
 * documents in other collections are left in place so vector search keeps
 * working there (content_vectors is keyed globally by content hash; identical
 * document bodies across collections share a row). The vec0 table is dropped
 * only when the scoped clear empties content_vectors entirely, so the next
 * embed can recreate it with the current dimensions.
 */
export function clearAllEmbeddings(db: Database, collection?: string): void {
  assertWritable(db);
  const lock = acquireEmbedLockForDb(db);
  try {
    clearEmbeddingsWithIndexLockHeld(db, collection);
  } finally {
    // Success or failure: the next run or clear must be able to start.
    lock?.release();
  }
}
