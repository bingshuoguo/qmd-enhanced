import { type Database } from "../storage/db.js";

export type ReindexProgress = {
  file: string;
  current: number;
  total: number;
};

export type ReindexSkippedFile = {
  file: string;
  code: string;
};

export type ReindexResult = {
  indexed: number;
  updated: number;
  unchanged: number;
  removed: number;
  orphanedCleaned: number;
  skipped: number;
  skippedFiles: ReindexSkippedFile[];
  /** Documents whose qmd.metadata frontmatter failed extraction this pass. */
  metadataErrors: number;
};

/**
 * Lifecycle of the write transaction a scan batch owns:
 *
 *   idle --next()--> open --commit()/rollback()--> idle
 *
 * `commit()` returns the batch to `idle` instead of closing it, so callers can
 * release the transaction between files (and must, before awaiting).
 *
 * One SQLite connection holds at most one transaction, and three guards follow
 * from that: `next()` refuses to begin while `db.inTransaction` (which covers
 * every writer on the connection, batched or not); the registry below
 * identifies the batch that owns the open transaction, so a second batch can
 * never commit or roll back somebody else's rows; and `next()` re-checks the
 * lease every file, so a transaction that user code (`onProgress`, a processor)
 * ended fails the scan instead of degrading it to one autocommit per file.
 *
 * Writers that bypass `scanWriteBatch` (`db.transaction(...)`, a bare
 * `insertEmbedding`, …) are not tracked here. Isolation from them rests on the
 * rule above: an open batch transaction never spans an `await`, so every other
 * writer runs in a task where no batch transaction is open. Synchronous SQL run
 * by a callback the scan itself invokes joins the batch by design.
 */
type WriteBatchPhase = "idle" | "open";

const writeBatchOwners = new WeakMap<Database, symbol>();

/**
 * Groups the per-file writes of a collection scan into short transactions.
 * Committed one by one, a first index of a large collection writes a content
 * row, a document, its metadata and a sync row per file, each its own WAL
 * commit: 20,000 files took about 176 s that way. A batch closes after
 * `maxFiles` files or `maxMs`, so other writers never wait longer than that.
 *
 * An open transaction must never outlive the synchronous stretch that opened
 * it: while the batch is suspended on an `await`, any other writer's statements
 * would execute inside this transaction. `commit()` before awaiting.
 */
export function scanWriteBatch(db: Database, maxFiles: number = 500, maxMs: number = 250) {
  const token = Symbol("scanWriteBatch");
  let phase: WriteBatchPhase = "idle";
  let files = 0;
  let startedAt = 0;

  const assertOwnsOpenTransaction = (action: string): void => {
    const owner = writeBatchOwners.get(db);
    if (owner === token) return;
    throw new Error(
      owner
        ? `scanWriteBatch: cannot ${action} — another write batch owns this connection's transaction; serialize writers that share one store`
        : `scanWriteBatch: cannot ${action} — this batch's transaction was closed outside the batch`
    );
  };

  const openTransaction = (): void => {
    if (db.inTransaction) {
      throw new Error(
        "scanWriteBatch: cannot BEGIN — the connection already has an open transaction; " +
          "serialize writers that share one store instead of interleaving their scans"
      );
    }
    if (writeBatchOwners.has(db)) {
      // An owner with no transaction holds nothing: it was committed or rolled
      // back outside its batch. Reclaim the connection instead of failing every
      // later scan on it.
      writeBatchOwners.delete(db);
    }
    db.exec("BEGIN");
    writeBatchOwners.set(db, token);
    phase = "open";
    files = 0;
    startedAt = Date.now();
  };

  const closeTransaction = (statement: "COMMIT" | "ROLLBACK"): void => {
    assertOwnsOpenTransaction(statement === "COMMIT" ? "commit" : "roll back");
    if (!db.inTransaction) {
      // The transaction went away behind the batch's back. Reporting a commit
      // here would claim writes that no longer exist, so it fails; a rollback
      // has nothing left to undo.
      writeBatchOwners.delete(db);
      phase = "idle";
      if (statement === "COMMIT") {
        throw new Error("scanWriteBatch: cannot commit — this batch's transaction was closed outside the batch");
      }
      return;
    }
    db.exec(statement);
    writeBatchOwners.delete(db);
    phase = "idle";
  };

  return {
    /** Call before a file's writes; closes the batch when it is full or old. */
    next(): void {
      if (phase === "open") {
        if (!db.inTransaction) {
          // User code that runs inside the batch - a progress callback, a
          // processor - or anything else on the connection ended the
          // transaction. Writing on would autocommit every file, so fail here
          // with the cause instead of losing atomicity silently.
          writeBatchOwners.delete(db);
          phase = "idle";
          throw new Error("scanWriteBatch: the batch's transaction was closed while the batch was open");
        }
        if (files < maxFiles && Date.now() - startedAt < maxMs) {
          files++;
          return;
        }
        closeTransaction("COMMIT");
      }
      openTransaction();
      files = 1;
    },
    commit(): void {
      if (phase === "idle") return;
      closeTransaction("COMMIT");
    },
    rollback(): void {
      if (phase === "idle") return;
      closeTransaction("ROLLBACK");
    },
  };
}
