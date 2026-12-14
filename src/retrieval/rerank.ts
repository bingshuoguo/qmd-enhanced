/**
 * Cross-encoder reranking with llm_cache, keyed by the resolved rerank model.
 */

import { createHash } from "node:crypto";
import { DEFAULT_RERANK_MODEL_URI } from "../core/model-presets.js";
import { type Database } from "../storage/db.js";
import { LlamaCpp, getDefaultLlamaCpp, withLLMSessionForLlm } from "../runtime/llm.js";
import { getCacheKey, getCachedResult, setCachedResult } from "../storage/cache.js";
import { type RerankDocument } from "../runtime/llm-types.js";

export async function rerank(query: string, documents: { file: string; text: string }[], model: string = DEFAULT_RERANK_MODEL_URI, db: Database, intent?: string, llmOverride?: LlamaCpp, signal?: AbortSignal): Promise<{ file: string; score: number }[]> {
  signal?.throwIfAborted();
  // Snapshot cache inputs too: caller mutation during HTTP must not change keys.
  documents = documents.map(doc => ({ file: doc.file, text: doc.text }));
  // Prepend intent to rerank query so the reranker scores with domain context
  const rerankQuery = intent ? `${intent}\n\n${query}` : query;
  const llm = llmOverride ?? getDefaultLlamaCpp();
  // Prefer the LLM instance's resolved identity so a models.rerank swap cannot
  // reuse another model's cache entries (#764).
  const cacheModel = llm.rerankModelName ?? model;

  // A choice-style reranker returns one distribution over the ordered
  // candidate list. Such a score is cached under that exact list, and a call
  // is served from cache only when every candidate is: scoring just the
  // missing ones would rank them against a different, smaller list.
  const candidateSet = llm.rerankScoresDependOnCandidateSet === true
    ? createHash("sha256").update(JSON.stringify([...new Set(documents.map(doc => doc.text))])).digest("hex")
    : undefined;
  const rerankCacheKey = (chunk: string): string => candidateSet === undefined
    ? getCacheKey("rerank", { query: rerankQuery, model: cacheModel, chunk })
    : getCacheKey("rerank", { query: rerankQuery, model: cacheModel, chunk, candidates: candidateSet });

  const cachedResults: Map<string, number> = new Map();
  const uncachedDocsByChunk: Map<string, RerankDocument> = new Map();

  // Check cache for each document
  // Cache key includes chunk text — different queries can select different chunks
  // from the same file, and the reranker score depends on which chunk was sent.
  // File path is excluded from the new cache key because the reranker score
  // depends on the chunk content, not where it came from.
  for (const doc of documents) {
    const cacheKey = rerankCacheKey(doc.text);
    const legacyCacheKey = getCacheKey("rerank", { query, file: doc.file, model: cacheModel, chunk: doc.text });
    const cached = getCachedResult(db, cacheKey)
      ?? (candidateSet === undefined ? getCachedResult(db, legacyCacheKey) : null);
    if (cached !== null) {
      cachedResults.set(doc.text, parseFloat(cached));
    } else {
      uncachedDocsByChunk.set(doc.text, { file: doc.file, text: doc.text });
    }
  }

  if (candidateSet !== undefined && uncachedDocsByChunk.size > 0) {
    cachedResults.clear();
    uncachedDocsByChunk.clear();
    for (const doc of documents) {
      if (!uncachedDocsByChunk.has(doc.text)) uncachedDocsByChunk.set(doc.text, { file: doc.file, text: doc.text });
    }
  }

  // Rerank uncached documents using LlamaCpp
  if (uncachedDocsByChunk.size > 0) {
    const uncachedDocs = [...uncachedDocsByChunk.values()];
    const callOptions = signal ? { model: cacheModel, signal } : { model: cacheModel };
    const rerankResult = cacheModel.startsWith("remote-typesafe:")
      ? await withLLMSessionForLlm(llm, session => session.rerank(rerankQuery, uncachedDocs, callOptions), { signal, name: "rerank" })
      : await llm.rerank(rerankQuery, uncachedDocs, callOptions);
    signal?.throwIfAborted();

    // Complete scores arrive before any writes. Index, not file, identifies a
    // chunk: two different chunks can have the same file name.
    db.transaction(() => {
      for (const result of rerankResult.results) {
        signal?.throwIfAborted();
        const chunk = uncachedDocs[result.index]!.text;
        setCachedResult(db, rerankCacheKey(chunk), result.score.toString());
        cachedResults.set(chunk, result.score);
      }
      signal?.throwIfAborted();
    })();
  }

  // Return all results sorted by score, including a fully cached call.
  const results = documents
    .map(doc => ({ file: doc.file, score: cachedResults.get(doc.text) || 0 }))
    .sort((a, b) => b.score - a.score);
  signal?.throwIfAborted();
  return results;
}
