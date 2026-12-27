/**
 * Query expansion: the CJK skip policy, cached LLM expansion, and expansion
 * cache invalidation.
 */

import { type ExpandedQuery } from "../core/results.js";
import { DEFAULT_GENERATE_MODEL_URI } from "../core/model-presets.js";
import { type Database, isReadOnly } from "../storage/db.js";
import { LlamaCpp, getDefaultLlamaCpp } from "../runtime/llm.js";
import { getCacheKey, getCachedResult, setCachedResult } from "../storage/cache.js";
import { containsCjk } from "../core/text.js";

/**
 * Drop exact repeats. Every entry costs one FTS or vector search, and the
 * model can emit the same line many times (#921). vec and hyde entries with
 * the same text are both kept because they route to different searches.
 */
function uniqueExpansions(expansions: ExpandedQuery[]): ExpandedQuery[] {
  const seen = new Set<string>();
  return expansions.filter((e) => {
    const key = `${e.type}\n${e.query}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

export async function expandQuery(query: string, model: string = DEFAULT_GENERATE_MODEL_URI, db: Database, llmOverride?: LlamaCpp): Promise<ExpandedQuery[]> {
  // Check cache first — stored as JSON preserving types. Intent is
  // deliberately absent from both the cache key and the generation call:
  // the expansion prompt takes only the query (see LlamaCpp.expandQuery),
  // so keying the cache by intent would only multiply identical entries.
  const cacheKey = getCacheKey("expandQuery", { query, model });
  const cached = getCachedResult(db, cacheKey);
  if (cached) {
    try {
      const parsed = JSON.parse(cached) as unknown;
      if (!Array.isArray(parsed)) return [];
      const rows = parsed as Array<Record<string, unknown>>;
      // Migrate old cache format: { type, text } → { type, query }
      if (rows.length > 0 && typeof rows[0]?.query === "string") {
        return uniqueExpansions(rows.map((r) => ({ type: r.type as ExpandedQuery["type"], query: String(r.query) })));
      } else if (rows.length > 0 && typeof rows[0]?.text === "string") {
        return uniqueExpansions(rows.map((r) => ({ type: r.type as ExpandedQuery["type"], query: String(r.text) })));
      }
    } catch {
      // Old cache format (pre-typed, newline-separated text) — re-expand
    }
  }

  const llm = llmOverride ?? getDefaultLlamaCpp();
  // Note: LlamaCpp uses hardcoded model, model parameter is ignored
  const results = await llm.expandQuery(query);

  // Map Queryable[] → ExpandedQuery[] (same shape, decoupled from llm.ts internals).
  // Filter out entries that duplicate the original query text.
  const expanded = uniqueExpansions(results
    .filter(r => r.text !== query)
    .map(r => ({ type: r.type, query: r.text })));

  if (expanded.length > 0) {
    setCachedResult(db, cacheKey, JSON.stringify(expanded));
  }

  return expanded;
}

/**
 * Delete the cached expansion for a query. hybridQuery() calls this when an
 * expansion's sub-queries all came back empty — left in place, the dud entry
 * would replay the same misses on every warm repeat of the query.
 */
export function deleteExpansionCacheEntry(db: Database, query: string, model: string = DEFAULT_GENERATE_MODEL_URI): void {
  if (isReadOnly(db)) return;
  const cacheKey = getCacheKey("expandQuery", { query, model });
  db.prepare(`DELETE FROM llm_cache WHERE hash = ?`).run(cacheKey);
}

/**
 * Return true when the query contains CJK characters and the active expansion
 * model is the built-in English query-expansion model, so English expansions do
 * not pollute Chinese retrieval or waste 300-800 ms of LLM latency.
 */
export function shouldSkipExpansionForQuery(
  query: string,
  generateModelUri: string | undefined,
  defaultGenerateModelUri: string,
): boolean {
  if (!containsCjk(query)) return false;
  if (!generateModelUri) return true;
  if (generateModelUri === defaultGenerateModelUri) return true;
  // Built-in English expansion model family
  return /qmd-query-expansion/i.test(generateModelUri);
}
