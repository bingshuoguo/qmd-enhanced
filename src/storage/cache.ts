/**
 * llm_cache rows: cache key derivation, get, set, and clear.
 */

import { createHash } from "node:crypto";
import { type Database, isReadOnly } from "./db.js";

export type CacheKeyBody = {
  query?: string;
  model?: string;
  chunk?: string;
  file?: string;
  /** Digest of the ordered candidate list, for scores relative to that list. */
  candidates?: string;
};

export function getCacheKey(url: string, body: CacheKeyBody): string {
  const hash = createHash("sha256");
  hash.update(url);
  hash.update(JSON.stringify(body));
  return hash.digest("hex");
}

export function getCachedResult(db: Database, cacheKey: string): string | null {
  const row = db.prepare(`SELECT result FROM llm_cache WHERE hash = ?`).get(cacheKey) as { result: string } | null;
  return row?.result ?? null;
}

export function setCachedResult(db: Database, cacheKey: string, result: string): void {
  if (isReadOnly(db)) return;
  const now = new Date().toISOString();
  db.prepare(`INSERT OR REPLACE INTO llm_cache (hash, result, created_at) VALUES (?, ?, ?)`).run(cacheKey, result, now);
  if (Math.random() < 0.01) {
    db.exec(`DELETE FROM llm_cache WHERE hash NOT IN (SELECT hash FROM llm_cache ORDER BY created_at DESC LIMIT 1000)`);
  }
}

export function clearCache(db: Database): void {
  db.exec(`DELETE FROM llm_cache`);
}
