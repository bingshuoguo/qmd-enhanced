/**
 * Processor bookkeeping tables (processor_specs / modes / sources / outputs):
 * schema plus per-collection removal and rename.
 */

import type { Database } from "./db.js";

export function initializeProcessorSchema(db: Database): void {
  db.transaction(() => db.exec(`
    CREATE TABLE IF NOT EXISTS processor_specs (collection TEXT PRIMARY KEY, spec TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS processor_modes (collection TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS processor_sources (
      collection TEXT NOT NULL, source TEXT NOT NULL, fingerprint TEXT NOT NULL, output_count INTEGER NOT NULL,
      PRIMARY KEY(collection, source)
    );
    CREATE TABLE IF NOT EXISTS processor_outputs (
      collection TEXT NOT NULL, source TEXT NOT NULL, path TEXT NOT NULL, hash TEXT NOT NULL, current INTEGER NOT NULL DEFAULT 1,
      PRIMARY KEY(collection, path)
    );
    CREATE INDEX IF NOT EXISTS idx_processor_outputs_source ON processor_outputs(collection, source);
  `)).immediate();
}

export function hasProcessorMode(db: Database, collection: string): boolean {
  return !!db.prepare("SELECT 1 FROM processor_modes WHERE collection = ?").get(collection);
}

export function removeProcessorState(db: Database, collection: string): void {
  for (const table of ["processor_outputs", "processor_sources", "processor_modes", "processor_specs"]) {
    db.prepare(`DELETE FROM ${table} WHERE collection = ?`).run(collection);
  }
}

export function renameProcessorState(db: Database, oldName: string, newName: string): void {
  removeProcessorState(db, newName);
  for (const table of ["processor_outputs", "processor_sources", "processor_modes", "processor_specs"]) {
    db.prepare(`UPDATE ${table} SET collection = ? WHERE collection = ?`).run(newName, oldName);
  }
}
