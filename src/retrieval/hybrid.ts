/**
 * Hybrid retrieval orchestration: executeHybridRetrieval (probe, expand,
 * route, fuse, select passages, rerank, rank-fuse, dedup), hybridQuery,
 * structuredSearch for caller-supplied expansions, vectorSearchQuery, and the
 * benchmark entry point.
 */

import { type ExpandedQuery, type SearchResult, type RankedResult } from "../core/results.js";
import { type MetadataFilter } from "../core/metadata-filter.js";
import { type ChunkStrategy, chunkDocumentAsync } from "../indexing/chunker-legacy.js";
import { type DocumentMetadata } from "../core/metadata.js";
import { type HybridQueryExplain, type RRFScoreTrace } from "../core/explain.js";
import { type Database } from "../storage/db.js";
import { getMetadataByFilepath } from "../storage/metadata-store.js";
import { type RetrievalStore } from "./retrieval-store.js";
import { containsCjk } from "../core/text.js";
import {
  ZH_TWO_WAY_PER_LIST_LIMIT,
  type RankedListMeta,
  shouldUseConvexFusion,
  type ConvexTrace,
  fuseConvexTwoWay,
  getHybridRrfWeights,
  reciprocalRankFusion,
  buildRrfTrace,
  fuseRerankRanks,
} from "./fusion.js";
import { hasVectorIndex } from "../storage/vec-layout.js";
import { shouldSkipExpansionForQuery } from "./expansion.js";
import { DEFAULT_GENERATE_MODEL_URI } from "../core/model-presets.js";
import {
  ftsResultMeta,
  probeStrongSignalFTS,
  scopedCollectionNames,
  validateLexQuery,
  validateSemanticQuery,
} from "./fts-search.js";
import { getLlm } from "../runtime/llm-holder.js";
import { assertRemoteEmbeddingBoundary } from "./vector-search.js";
import { formatQueryForEmbedding } from "../core/embedding-contract.js";
import { extractIntentTerms, INTENT_WEIGHT_CHUNK } from "./snippet.js";
import { getPublishedDbZhDictSnapshot } from "../storage/fts-index.js";
import { selectBestChunkForRerank } from "./passages.js";

// Hybrid query: strong BM25 signal detection thresholds
// Skip expensive LLM expansion when top result is strong AND clearly separated from runner-up
export const STRONG_SIGNAL_MIN_SCORE = 0.85;
export const STRONG_SIGNAL_MIN_GAP = 0.15;
// Max candidates to pass to reranker — balances quality vs latency.
// 40 keeps rank 31-40 visible to the reranker (matters for recall on broad queries).
export const RERANK_CANDIDATE_LIMIT = 40;

/**
 * Optional progress hooks for search orchestration.
 * CLI wires these to stderr for user feedback; MCP leaves them unset.
 */
export interface SearchHooks {
  /** BM25 probe found strong signal — expansion will be skipped */
  onStrongSignal?: (topScore: number) => void;
  /** Query expansion starting */
  onExpandStart?: () => void;
  /** Query expansion complete. Empty array = strong signal skip. elapsedMs = time taken. */
  onExpand?: (original: string, expanded: ExpandedQuery[], elapsedMs: number) => void;
  /** Embedding starting (vec/hyde queries) */
  onEmbedStart?: (count: number) => void;
  /** Embedding complete */
  onEmbedDone?: (elapsedMs: number) => void;
  /** Reranking is about to start */
  onRerankStart?: (chunkCount: number) => void;
  /** Reranking finished */
  onRerankDone?: (elapsedMs: number) => void;
}

export interface HybridQueryOptions {
  signal?: AbortSignal;
  collection?: string | readonly string[];
  filter?: MetadataFilter;  // metadata filter applied to every retrieval call
  limit?: number;           // default 10
  minScore?: number;        // default 0
  candidateLimit?: number;  // default RERANK_CANDIDATE_LIMIT
  explain?: boolean;        // include backend/RRF/rerank score traces
  intent?: string;          // domain intent hint for disambiguation
  skipRerank?: boolean;     // skip LLM reranking, use only RRF scores
  chunkStrategy?: ChunkStrategy;
  hooks?: SearchHooks;
}

export interface HybridQueryResult {
  file: string;             // internal filepath (qmd://collection/path)
  displayPath: string;
  title: string;
  body: string;             // full document body (for snippet extraction)
  bestChunk: string;        // best chunk text
  bestChunkPos: number;     // char offset of best chunk in body
  score: number;            // blended score (full precision)
  context: string | null;   // user-set context
  docid: string;            // content hash prefix (6 chars)
  metadata: DocumentMetadata; // indexed qmd.metadata for the document
  explain?: HybridQueryExplain;
}

/**
 * Attach canonical metadata to final search results with one batch query.
 * Runs after RRF/reranking so metadata is never duplicated through the
 * intermediate ranked lists.
 */
function attachResultMetadata<T extends { file: string }>(
  db: Database,
  results: T[],
): (T & { metadata: DocumentMetadata })[] {
  const metadataByFilepath = getMetadataByFilepath(db, results.map(r => r.file));
  return results.map(r => ({ ...r, metadata: metadataByFilepath.get(r.file) ?? {} }));
}


export interface ExecuteHybridRetrievalOptions {
  signal?: AbortSignal;
  originalQuery: string;
  /**
   * Pre-computed original FTS results. Omit to let the executor run the BM25
   * probe itself (production path, including the strong-signal shortcut);
   * supply to pin the probe for benchmark/frozen-expansion runs.
   */
  originalFts?: SearchResult[];
  /**
   * Pre-generated expansions. Omit to let the executor expand online unless
   * the strong-signal shortcut fires.
   */
  expansions?: ExpandedQuery[];
  collection?: string | readonly string[];
  filter?: MetadataFilter;
  resultLimit?: number;      // default 10
  perListLimit?: number;     // default 20
  candidateLimit?: number;   // default RERANK_CANDIDATE_LIMIT
  rerank?: boolean;          // default true
  minScore?: number;
  explain?: boolean;
  intent?: string;
  chunkStrategy?: ChunkStrategy;
  hooks?: SearchHooks;
}


/**
 * Shared hybrid retrieval executor.
 *
 * The caller owns the original BM25 probe and expansion policy. Keeping those
 * outside this function lets production retain its strong-signal shortcut
 * while the benchmark supplies frozen expansions without invoking a model.
 */
export async function executeHybridRetrieval(
  store: RetrievalStore,
  options: ExecuteHybridRetrievalOptions,
): Promise<HybridQueryResult[]> {
  const signal = options.signal;
  signal?.throwIfAborted();
  const query = options.originalQuery;
  const queryHasCjk = containsCjk(query);
  const limit = options.resultLimit ?? 10;
  const perListLimit = options.perListLimit ?? (queryHasCjk ? ZH_TWO_WAY_PER_LIST_LIMIT : 20);
  const minScore = options.minScore ?? 0;
  const candidateLimit = options.candidateLimit ?? RERANK_CANDIDATE_LIMIT;
  const collection = options.collection;
  const filter = options.filter;
  const explain = options.explain ?? false;
  const intent = options.intent;
  const skipRerank = options.rerank === false;
  const hooks = options.hooks;

  const rankedLists: RankedResult[][] = [];
  const rankedListMeta: RankedListMeta[] = [];
  const docidMap = new Map<string, string>(); // filepath -> docid
  const bestVecChunkPosByFile = new Map<string, { pos: number; score: number }>();
  const hasVectors = hasVectorIndex(store.db);

  // Skip built-in English query expansion for CJK queries unless caller supplied
  // explicit expansions or configured a custom non-default expansion model.
  const skipCjkEnglishExpansion = options.expansions === undefined
    && shouldSkipExpansionForQuery(query, store.llm?.generateModelName, DEFAULT_GENERATE_MODEL_URI);

  // Step 1: BM25 probe — strong signal skips expensive LLM expansion
  const initialFts = options.originalFts ?? store.searchFTS(query, perListLimit, collection, filter);
  const initialFtsMeta = ftsResultMeta.get(initialFts);
  let topScore = initialFts[0]?.score ?? 0;
  let secondScore = initialFts[1]?.score ?? 0;

  if (
    !skipCjkEnglishExpansion
    && options.originalFts === undefined
    && !intent
    && initialFts.length > 0
    && initialFtsMeta
    && initialFtsMeta.queryTermCount >= 3
  ) {
    const probe = probeStrongSignalFTS(store.db, query, scopedCollectionNames(collection), filter);
    topScore = probe?.topScore ?? 0;
    secondScore = probe?.secondScore ?? 0;
  }

  // When skipping expansion for CJK queries, never short-circuit vector search
  // via strong-signal BM25 bypass — dense vectors are the primary Chinese signal.
  const hasStrongSignal = !skipCjkEnglishExpansion
    && options.originalFts === undefined
    && !intent
    && initialFts.length > 0
    && !(initialFtsMeta?.queryTermCount === 2 && initialFtsMeta.relaxed)
    && topScore >= STRONG_SIGNAL_MIN_SCORE
    && (topScore - secondScore) >= STRONG_SIGNAL_MIN_GAP;

  if (hasStrongSignal) hooks?.onStrongSignal?.(topScore);

  // Step 2: Expand query (or skip if strong signal / CJK default English model / caller pinned expansions).
  hooks?.onExpandStart?.();
  signal?.throwIfAborted();
  const expandStart = Date.now();
  const expanded = options.expansions ?? (hasStrongSignal || !hasVectors || skipCjkEnglishExpansion
    ? []
    : await store.expandQuery(query));
  signal?.throwIfAborted();

  hooks?.onExpand?.(query, expanded, Date.now() - expandStart);
  signal?.throwIfAborted();

  // Seed with initial FTS results (avoid re-running original query FTS).
  if (initialFts.length > 0) {
    for (const r of initialFts) docidMap.set(r.filepath, r.docid);
    rankedLists.push(initialFts.map(r => ({
      file: r.filepath, displayPath: r.displayPath,
      title: r.title, body: r.body || "", score: r.score,
    })));
    const isOriginalFtsRelaxed = Boolean(initialFtsMeta?.relaxed) && !hasStrongSignal;
    rankedListMeta.push({
      source: "fts",
      queryType: "original",
      query,
      ...(isOriginalFtsRelaxed ? { relaxed: true } : {}),
      ...(queryHasCjk || initialFtsMeta?.hasCjkToken ? { hasCjk: true } : {}),
    });
  }

  // Step 3: Route searches by query type
  //
  // Strategy: run all FTS queries immediately (they're sync/instant), then
  // batch-embed all vector queries in one embedBatch() call, then run
  // sqlite-vec lookups with pre-computed embeddings.

  // 3a: Run FTS for all lex expansions right away (no LLM needed)
  for (const q of expanded) {
    if (q.type === 'lex') {
      const ftsResults = store.searchFTS(q.query, perListLimit, collection, filter);
      if (ftsResults.length > 0) {
        for (const r of ftsResults) docidMap.set(r.filepath, r.docid);
        rankedLists.push(ftsResults.map(r => ({
          file: r.filepath, displayPath: r.displayPath,
          title: r.title, body: r.body || "", score: r.score,
        })));
        rankedListMeta.push({ source: "fts", queryType: "lex", query: q.query });
      }
    }
  }

  // 3b: Collect all texts that need vector search (original query + vec/hyde expansions)
  if (hasVectors) {
    const vecQueries: { text: string; queryType: "original" | "vec" | "hyde" }[] = [
      { text: query, queryType: "original" },
    ];
    for (const q of expanded) {
      if (q.type === 'vec' || q.type === 'hyde') {
        vecQueries.push({ text: q.query, queryType: q.type });
      }
    }

    // Batch embed all vector queries in a single call
    const llm = getLlm(store);
    const embedModel = llm.embedModelName;
    assertRemoteEmbeddingBoundary(store.db, embedModel, collection, filter);
    const textsToEmbed = vecQueries.map(q => formatQueryForEmbedding(q.text, embedModel));
    hooks?.onEmbedStart?.(textsToEmbed.length);
    const embedStart = Date.now();
    signal?.throwIfAborted();
    const embeddings = await llm.embedBatch(textsToEmbed, signal ? { signal } : undefined);
    signal?.throwIfAborted();
    hooks?.onEmbedDone?.(Date.now() - embedStart);
    signal?.throwIfAborted();

    // Run sqlite-vec lookups with pre-computed embeddings
    for (let i = 0; i < vecQueries.length; i++) {
      const embedding = embeddings[i]?.embedding;
      if (!embedding) continue;

      const vecResults = await store.searchVec(
        vecQueries[i]!.text, embedModel, perListLimit, collection,
        undefined, embedding, filter
      );
      signal?.throwIfAborted();
      if (vecResults.length > 0) {
        for (const r of vecResults) {
          docidMap.set(r.filepath, r.docid);
          if (r.chunkPos !== undefined) {
            const existing = bestVecChunkPosByFile.get(r.filepath);
            if (!existing || r.score > existing.score) {
              bestVecChunkPosByFile.set(r.filepath, { pos: r.chunkPos, score: r.score });
            }
          }
        }
        rankedLists.push(vecResults.map(r => ({
          file: r.filepath, displayPath: r.displayPath,
          title: r.title, body: r.body || "", score: r.score,
        })));
        rankedListMeta.push({
          source: "vec",
          queryType: vecQueries[i]!.queryType,
          query: vecQueries[i]!.text,
          ...(queryHasCjk ? { hasCjk: true } : {}),
        });
      }
    }
  }

  // Step 3c: drop a cached expansion whose sub-queries all came back empty —
  // the dud is cached per (query, model), so left in place it deterministically
  // replays the same misses on every warm repeat. Only judge sub-queries the
  // store could actually run: on FTS-only stores, vec/hyde expansions never
  // execute and say nothing about the expansion's quality.
  signal?.throwIfAborted();
  if (expanded.length > 0) {
    const runnable = expanded.filter(q => q.type === "lex" || hasVectors);
    const expansionContributed = rankedListMeta.some(m => m.queryType !== "original");
    if (runnable.length > 0 && !expansionContributed) {
      store.invalidateExpansionCache(query);
    }
  }

  // Step 4: Hybrid fusion
  // - Two-way CJK without expansion: Convex score fusion (0.85 Vec + 0.15 BM25,
  //   nudged to 0.20 when identifiers/numbers/quotes are present).
  // - Multi-way / English: weighted RRF with top_rank_bonus.
  const useConvex = shouldUseConvexFusion(query, rankedListMeta);
  let fused: RankedResult[];
  let rrfTraceByFile: Map<string, RRFScoreTrace> | null = null;
  let convexTraceByFile: Map<string, ConvexTrace> | null = null;

  if (useConvex) {
    const convexOut = fuseConvexTwoWay(query, rankedLists, rankedListMeta, initialFtsMeta?.rankScores);
    fused = convexOut.results;
    convexTraceByFile = explain ? convexOut.traceByFile : null;
  } else {
    const weights = getHybridRrfWeights(rankedListMeta);
    fused = reciprocalRankFusion(rankedLists, weights);
    rrfTraceByFile = explain ? buildRrfTrace(rankedLists, weights, rankedListMeta) : null;
  }
  const candidates = fused.slice(0, candidateLimit);

  if (candidates.length === 0) return [];

  const buildExplainData = (
    file: string,
    rrfRank: number,
    positionScore: number,
    rerankScore: number,
    rerankRank: number,
    blendedScore: number,
  ): HybridQueryExplain | undefined => {
    if (!explain) return undefined;
    if (useConvex) {
      const cTrace = convexTraceByFile?.get(file);
      return {
        fusionMode: "convex",
        ftsScores: cTrace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
        vectorScores: cTrace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
        rrf: {
          rank: rrfRank,
          positionScore,
          baseScore: cTrace?.totalScore ?? 0,
          topRankBonus: 0,
          totalScore: cTrace?.totalScore ?? 0,
          contributions: cTrace?.contributions.map(c => ({
            listIndex: c.listIndex,
            source: c.source,
            queryType: c.queryType,
            query: c.query,
            rank: c.rank,
            weight: c.weight,
            backendScore: c.backendScore,
            rrfContribution: c.contribution,
          })) ?? [],
        },
        ...(cTrace ? {
          convex: {
            vecNorm: cTrace.vecNorm,
            ftsNorm: cTrace.ftsNorm,
            wFts: cTrace.wFts,
            totalScore: cTrace.totalScore,
          },
        } : {}),
        rerankScore,
        rerankRank,
        blendedScore,
      };
    }
    const trace = rrfTraceByFile?.get(file);
    return {
      fusionMode: "rrf",
      ftsScores: trace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
      vectorScores: trace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
      rrf: {
        rank: rrfRank,
        positionScore,
        baseScore: trace?.baseScore ?? 0,
        topRankBonus: trace?.topRankBonus ?? 0,
        totalScore: trace?.totalScore ?? 0,
        contributions: trace?.contributions ?? [],
      },
      rerankScore,
      rerankRank,
      blendedScore,
    };
  };

  // Step 5: Pick best passage per candidate doc for reranking.
  // Priority 1: vector hits slice directly at `bestVecChunkPos` (zero earlier overlap tail).
  // Priority 2: BM25-only docs chunk and score via CJK-aware `extractQueryTerms()`.
  // Attaches Markdown heading-path header to rerankText so rerankers see section context.
  const intentTerms = intent ? extractIntentTerms(intent) : [];
  const dictSnapshot = getPublishedDbZhDictSnapshot(store.db);
  const docChunkMap = new Map<string, {
    bestChunk: { text: string; pos: number };
    rerankText: string;
  }>();

  const chunkStrategy = options.chunkStrategy;
  for (const cand of candidates) {
    signal?.throwIfAborted();
    const bestVecPos = bestVecChunkPosByFile.get(cand.file)?.pos;
    const chunks = bestVecPos !== undefined
      ? []
      : await chunkDocumentAsync(cand.body, undefined, undefined, undefined, cand.file, chunkStrategy);
    signal?.throwIfAborted();
    if (bestVecPos === undefined && chunks.length === 0) continue;

    const selected = selectBestChunkForRerank({
      chunks,
      body: cand.body,
      filepath: cand.file,
      title: cand.title,
      query,
      intentTerms,
      intentWeight: INTENT_WEIGHT_CHUNK,
      bestVecChunkPos: bestVecPos,
      dictInput: dictSnapshot,
    });
    docChunkMap.set(cand.file, { bestChunk: selected.bestChunk, rerankText: selected.rerankText });
  }

  if (skipRerank) {
    // Skip LLM reranking — return candidates scored by fusion rank (consistent 1/rank
    // scale for minScore regardless of RRF vs Convex; raw Convex metrics live in explain).
    const seenFiles = new Set<string>();
    const rrfResults = candidates
      .map((cand, i) => {
        const chunkInfo = docChunkMap.get(cand.file);
        const bestChunk = chunkInfo?.bestChunk.text || cand.body || "";
        const bestChunkPos = chunkInfo?.bestChunk.pos || 0;
        const rrfRank = i + 1;
        const rrfScore = 1 / rrfRank;
        const explainData = buildExplainData(cand.file, rrfRank, rrfScore, 0, 0, rrfScore);

        return {
          file: cand.file,
          displayPath: cand.displayPath,
          title: cand.title,
          body: cand.body,
          bestChunk,
          bestChunkPos,
          score: rrfScore,
          context: store.getContextForFile(cand.file),
          docid: docidMap.get(cand.file) || "",
          ...(explainData ? { explain: explainData } : {}),
        };
      })
      .filter(r => {
        if (seenFiles.has(r.file)) return false;
        seenFiles.add(r.file);
        return true;
      })
      .filter(r => r.score >= minScore)
      .slice(0, limit);
    const results = attachResultMetadata(store.db, rrfResults);
    signal?.throwIfAborted();
    return results;
  }

  // Step 6: Rerank chunks (NOT full bodies), with heading-path header attached
  const chunksToRerank: { file: string; text: string }[] = [];
  for (const cand of candidates) {
    const chunkInfo = docChunkMap.get(cand.file);
    if (chunkInfo) {
      chunksToRerank.push({ file: cand.file, text: chunkInfo.rerankText });
    }
  }

  hooks?.onRerankStart?.(chunksToRerank.length);
  const rerankStart = Date.now();
  const reranked = await store.rerank(query, chunksToRerank, undefined, intent, signal);
  signal?.throwIfAborted();
  hooks?.onRerankDone?.(Date.now() - rerankStart);

  // Step 7: Fuse retrieval rank with reranker rank
  const candidateMap = new Map(candidates.map(c => [c.file, {
    displayPath: c.displayPath, title: c.title, body: c.body,
  }]));
  const rrfRankMap = new Map(candidates.map((c, i) => [c.file, i + 1]));
  const fusion = fuseRerankRanks(reranked, rrfRankMap, candidateLimit);

  const blended = reranked.map(r => {
    const { rrfRank, rerankRank, positionScore, score: blendedScore } = fusion.get(r.file)!;

    const candidate = candidateMap.get(r.file);
    const chunkInfo = docChunkMap.get(r.file);
    const bestChunk = chunkInfo?.bestChunk.text || candidate?.body || "";
    const bestChunkPos = chunkInfo?.bestChunk.pos || 0;
    const explainData = buildExplainData(r.file, rrfRank, positionScore, r.score, rerankRank, blendedScore);

    return {
      file: r.file,
      displayPath: candidate?.displayPath || "",
      title: candidate?.title || "",
      body: candidate?.body || "",
      bestChunk,
      bestChunkPos,
      score: blendedScore,
      context: store.getContextForFile(r.file),
      docid: docidMap.get(r.file) || "",
      ...(explainData ? { explain: explainData } : {}),
    };
  }).sort((a, b) => b.score - a.score || fusion.get(a.file)!.rrfRank - fusion.get(b.file)!.rrfRank);

  // Step 8: Dedup by file (safety net — prevents duplicate output)
  const seenFiles = new Set<string>();
  const finalResults = blended
    .filter(r => {
      if (seenFiles.has(r.file)) return false;
      seenFiles.add(r.file);
      return true;
    })
    .filter(r => r.score >= minScore)
    .slice(0, limit);
  const results = attachResultMetadata(store.db, finalResults);
  signal?.throwIfAborted();
  return results;
}

/**
 * Production hybrid search. This preserves the existing strong-signal and
 * online-expansion behavior, then delegates retrieval and ranking to the
 * shared executor.
 */
export async function hybridQuery(
  store: RetrievalStore,
  query: string,
  options?: HybridQueryOptions
): Promise<HybridQueryResult[]> {
  return executeHybridRetrieval(store, {
    signal: options?.signal,
    originalQuery: query,
    collection: options?.collection,
    filter: options?.filter,
    resultLimit: options?.limit ?? 10,
    candidateLimit: options?.candidateLimit ?? RERANK_CANDIDATE_LIMIT,
    rerank: !(options?.skipRerank ?? false),
    minScore: options?.minScore,
    explain: options?.explain,
    intent: options?.intent,
    chunkStrategy: options?.chunkStrategy,
    hooks: options?.hooks,
  });
}

export interface BenchmarkRetrievalOptions {
  originalQuery: string;
  expansions: ExpandedQuery[];
  collection: string;
  resultLimit: number;
  perListLimit: number;
  candidateLimit: number;
  rerank: boolean;
  hooks?: SearchHooks;
}

/**
 * Internal benchmark seam for frozen, pre-generated expansions.
 * It deliberately has no strong-signal shortcut or online expansion call.
 */
export async function retrieveForBenchmark(
  store: RetrievalStore,
  options: BenchmarkRetrievalOptions,
): Promise<HybridQueryResult[]> {
  const originalFts = store.searchFTS(
    options.originalQuery,
    options.perListLimit,
    options.collection,
  );
  return executeHybridRetrieval(store, {
    ...options,
    originalFts,
  });
}

export interface VectorSearchOptions {
  collection?: string | readonly string[];
  filter?: MetadataFilter;  // metadata filter applied to every retrieval call
  limit?: number;           // default 10
  minScore?: number;        // default 0.3
  intent?: string;          // domain intent hint for disambiguation
  hooks?: Pick<SearchHooks, 'onExpand'>;
}

export interface VectorSearchResult {
  file: string;
  displayPath: string;
  title: string;
  body: string;
  score: number;
  context: string | null;
  docid: string;
  metadata: DocumentMetadata;
}

/**
 * Vector-only semantic search with query expansion.
 *
 * Pipeline:
 * 1. expandQuery() → typed variants, filter to vec/hyde only (lex irrelevant here)
 * 2. searchVec() for original + vec/hyde variants (sequential — node-llama-cpp embed limitation)
 * 3. Dedup by filepath (keep max score)
 * 4. Sort by score descending, filter by minScore, slice to limit
 */
export async function vectorSearchQuery(
  store: RetrievalStore,
  query: string,
  options?: VectorSearchOptions
): Promise<VectorSearchResult[]> {
  const limit = options?.limit ?? 10;
  const minScore = options?.minScore ?? 0.3;
  const collection = options?.collection;
  const filter = options?.filter;
  const intent = options?.intent;

  const hasVectors = hasVectorIndex(store.db);
  if (!hasVectors) return [];

  // Expand query — filter to vec/hyde only (skip English expansion for CJK queries)
  const expandStart = Date.now();
  const skipCjkExpansion = shouldSkipExpansionForQuery(query, store.llm?.generateModelName, DEFAULT_GENERATE_MODEL_URI);
  const allExpanded = skipCjkExpansion ? [] : await store.expandQuery(query);
  const vecExpanded = allExpanded.filter(q => q.type !== 'lex');
  options?.hooks?.onExpand?.(query, vecExpanded, Date.now() - expandStart);

  // Run original + vec/hyde expanded through vector, sequentially — concurrent embed() hangs
  const embedModel = getLlm(store).embedModelName;
  const queryTexts = [query, ...vecExpanded.map(q => q.query)];
  const allResults = new Map<string, VectorSearchResult>();
  for (const q of queryTexts) {
    const vecResults = await store.searchVec(q, embedModel, limit, collection, undefined, undefined, filter);
    for (const r of vecResults) {
      const existing = allResults.get(r.filepath);
      if (!existing || r.score > existing.score) {
        allResults.set(r.filepath, {
          file: r.filepath,
          displayPath: r.displayPath,
          title: r.title,
          body: r.body || "",
          score: r.score,
          context: store.getContextForFile(r.filepath),
          docid: r.docid,
          metadata: r.metadata,
        });
      }
    }
  }

  return Array.from(allResults.values())
    .sort((a, b) => b.score - a.score)
    .filter(r => r.score >= minScore)
    .slice(0, limit);
}

/**
 * A single sub-search in a structured search request.
 * Matches the format used in QMD training data.
 */
export interface StructuredSearchOptions {
  signal?: AbortSignal;
  collections?: string[];   // Filter to specific collections (OR match)
  filter?: MetadataFilter;  // metadata filter applied to every retrieval call
  limit?: number;           // default 10
  minScore?: number;        // default 0
  candidateLimit?: number;  // default RERANK_CANDIDATE_LIMIT
  explain?: boolean;        // include backend/RRF/rerank score traces
  /** Domain intent hint for disambiguation — steers reranking and chunk selection */
  intent?: string;
  /** Skip LLM reranking, use only RRF scores */
  skipRerank?: boolean;
  chunkStrategy?: ChunkStrategy;
  hooks?: SearchHooks;
}

/**
 * Structured search: execute pre-expanded queries without LLM query expansion.
 *
 * Designed for LLM callers (MCP/HTTP) that generate their own query expansions.
 * Skips the internal expandQuery() step — goes directly to:
 *
 * Pipeline:
 * 1. Route searches: lex→FTS, vec/hyde→vector (batch embed)
 * 2. RRF fusion across all result lists
 * 3. Chunk documents + keyword-best-chunk selection
 * 4. Rerank on chunks
 * 5. Rank fusion of RRF and reranker orders
 * 6. Dedup, filter, slice
 *
 * This is the recommended endpoint for capable LLMs — they can generate
 * better query variations than our small local model, especially for
 * domain-specific or nuanced queries.
 */
export async function structuredSearch(
  store: RetrievalStore,
  searches: ExpandedQuery[],
  options?: StructuredSearchOptions
): Promise<HybridQueryResult[]> {
  const signal = options?.signal;
  signal?.throwIfAborted();
  const limit = options?.limit ?? 10;
  const minScore = options?.minScore ?? 0;
  const candidateLimit = options?.candidateLimit ?? RERANK_CANDIDATE_LIMIT;
  const explain = options?.explain ?? false;
  const intent = options?.intent;
  const skipRerank = options?.skipRerank ?? false;
  const hooks = options?.hooks;

  const collections = options?.collections;
  const filter = options?.filter;

  if (searches.length === 0) return [];

  // Validate queries before executing
  for (const search of searches) {
    const location = search.line ? `Line ${search.line}` : 'Structured search';
    if (/[\r\n]/.test(search.query)) {
      throw new Error(`${location} (${search.type}): queries must be single-line. Remove newline characters.`);
    }
    if (search.type === 'lex') {
      const error = validateLexQuery(search.query);
      if (error) {
        throw new Error(`${location} (lex): ${error}`);
      }
    } else if (search.type === 'vec' || search.type === 'hyde') {
      const error = validateSemanticQuery(search.query);
      if (error) {
        throw new Error(`${location} (${search.type}): ${error}`);
      }
    }
  }

  const rankedLists: RankedResult[][] = [];
  const rankedListMeta: RankedListMeta[] = [];
  const docidMap = new Map<string, string>(); // filepath -> docid
  const bestVecChunkPosByFile = new Map<string, { pos: number; score: number }>();
  const matchedLexQueriesByFile = new Map<string, string[]>();
  const hasVectors = hasVectorIndex(store.db);

  // Each search yields ONE ranked list over the union of the named collections
  // (undefined = all). searchFTS/searchVec merge per-collection results by score,
  // so the RRF weight below boosts the first search, not the first collection.

  // Step 1: Run FTS for all lex searches (sync, instant)
  for (const search of searches) {
    if (search.type === 'lex') {
      const ftsResults = store.searchFTS(search.query, 20, collections, filter);
      if (ftsResults.length > 0) {
        for (const r of ftsResults) {
          docidMap.set(r.filepath, r.docid);
          let list = matchedLexQueriesByFile.get(r.filepath);
          if (!list) {
            list = [];
            matchedLexQueriesByFile.set(r.filepath, list);
          }
          list.push(search.query);
        }
        rankedLists.push(ftsResults.map(r => ({
          file: r.filepath, displayPath: r.displayPath,
          title: r.title, body: r.body || "", score: r.score,
        })));
        rankedListMeta.push({
          source: "fts",
          queryType: "lex",
          query: search.query,
        });
      }
    }
  }

  // Step 2: Batch embed and run vector searches for vec/hyde
  if (hasVectors) {
    const vecSearches = searches.filter(
      (s): s is ExpandedQuery & { type: 'vec' | 'hyde' } =>
        s.type === 'vec' || s.type === 'hyde'
    );
    if (vecSearches.length > 0) {
      const llm = getLlm(store);
      const embedModel = llm.embedModelName;
      assertRemoteEmbeddingBoundary(store.db, embedModel, collections, filter);
      const textsToEmbed = vecSearches.map(s => formatQueryForEmbedding(s.query, embedModel));
      hooks?.onEmbedStart?.(textsToEmbed.length);
      const embedStart = Date.now();
      signal?.throwIfAborted();
      const embeddings = await llm.embedBatch(textsToEmbed, signal ? { signal } : undefined);
      signal?.throwIfAborted();
      hooks?.onEmbedDone?.(Date.now() - embedStart);
      signal?.throwIfAborted();

      for (let i = 0; i < vecSearches.length; i++) {
        const embedding = embeddings[i]?.embedding;
        if (!embedding) continue;

        const vecResults = await store.searchVec(
          vecSearches[i]!.query, embedModel, 20, collections,
          undefined, embedding, filter
        );
        signal?.throwIfAborted();
        if (vecResults.length > 0) {
          for (const r of vecResults) {
            docidMap.set(r.filepath, r.docid);
            if (r.chunkPos !== undefined) {
              const existing = bestVecChunkPosByFile.get(r.filepath);
              if (!existing || r.score > existing.score) {
                bestVecChunkPosByFile.set(r.filepath, { pos: r.chunkPos, score: r.score });
              }
            }
          }
          rankedLists.push(vecResults.map(r => ({
            file: r.filepath, displayPath: r.displayPath,
            title: r.title, body: r.body || "", score: r.score,
          })));
          rankedListMeta.push({
            source: "vec",
            queryType: vecSearches[i]!.type,
            query: vecSearches[i]!.query,
          });
        }
      }
    }
  }

  if (rankedLists.length === 0) return [];

  // Step 3: RRF fusion — first list gets 2x weight (assume caller ordered by importance)
  const weights = rankedLists.map((_, i) => i === 0 ? 2.0 : 1.0);
  const fused = reciprocalRankFusion(rankedLists, weights);
  const rrfTraceByFile = explain ? buildRrfTrace(rankedLists, weights, rankedListMeta) : null;
  const candidates = fused.slice(0, candidateLimit);

  if (candidates.length === 0) return [];

  hooks?.onExpand?.("", [], 0); // Signal no expansion (pre-expanded)
  signal?.throwIfAborted();

  // Step 4: Pick best passage per doc for reranking.
  // Vector hits slice directly at `bestVecChunkPos`; BM25-only docs match against
  // the actual `lex` clause(s) that recalled them (not only the first lex clause).
  const primaryQuery = searches.find(s => s.type === 'lex')?.query
    || searches.find(s => s.type === 'vec')?.query
    || searches[0]?.query || "";
  const intentTerms = intent ? extractIntentTerms(intent) : [];
  const dictSnapshot = getPublishedDbZhDictSnapshot(store.db);
  const docChunkMap = new Map<string, {
    bestChunk: { text: string; pos: number };
    rerankText: string;
  }>();
  const ssChunkStrategy = options?.chunkStrategy;

  for (const cand of candidates) {
    signal?.throwIfAborted();
    const bestVecPos = bestVecChunkPosByFile.get(cand.file)?.pos;
    const chunks = bestVecPos !== undefined
      ? []
      : await chunkDocumentAsync(cand.body, undefined, undefined, undefined, cand.file, ssChunkStrategy);
    signal?.throwIfAborted();
    if (bestVecPos === undefined && chunks.length === 0) continue;

    const matchedLex = matchedLexQueriesByFile.get(cand.file);
    const passageQuery = matchedLex && matchedLex.length > 0 ? matchedLex.join(" ") : primaryQuery;

    const selected = selectBestChunkForRerank({
      chunks,
      body: cand.body,
      filepath: cand.file,
      title: cand.title,
      query: passageQuery,
      intentTerms,
      intentWeight: INTENT_WEIGHT_CHUNK,
      bestVecChunkPos: bestVecPos,
      dictInput: dictSnapshot,
    });
    docChunkMap.set(cand.file, { bestChunk: selected.bestChunk, rerankText: selected.rerankText });
  }

  if (skipRerank) {
    // Skip LLM reranking — return candidates scored by RRF only
    const seenFiles = new Set<string>();
    const rrfResults = candidates
      .map((cand, i) => {
        const chunkInfo = docChunkMap.get(cand.file);
        const bestChunk = chunkInfo?.bestChunk.text || cand.body || "";
        const bestChunkPos = chunkInfo?.bestChunk.pos || 0;
        const rrfRank = i + 1;
        const rrfScore = 1 / rrfRank;
        const trace = rrfTraceByFile?.get(cand.file);
        const explainData: HybridQueryExplain | undefined = explain ? {
          ftsScores: trace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
          vectorScores: trace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
          rrf: {
            rank: rrfRank,
            positionScore: rrfScore,
            baseScore: trace?.baseScore ?? 0,
            topRankBonus: trace?.topRankBonus ?? 0,
            totalScore: trace?.totalScore ?? 0,
            contributions: trace?.contributions ?? [],
          },
          rerankScore: 0,
          rerankRank: 0,
          blendedScore: rrfScore,
        } : undefined;

        return {
          file: cand.file,
          displayPath: cand.displayPath,
          title: cand.title,
          body: cand.body,
          bestChunk,
          bestChunkPos,
          score: rrfScore,
          context: store.getContextForFile(cand.file),
          docid: docidMap.get(cand.file) || "",
          ...(explainData ? { explain: explainData } : {}),
        };
      })
      .filter(r => {
        if (seenFiles.has(r.file)) return false;
        seenFiles.add(r.file);
        return true;
      })
      .filter(r => r.score >= minScore)
      .slice(0, limit);
    const results = attachResultMetadata(store.db, rrfResults);
    signal?.throwIfAborted();
    return results;
  }

  // Step 5: Rerank chunks (with heading-path header attached)
  const chunksToRerank: { file: string; text: string }[] = [];
  for (const cand of candidates) {
    const chunkInfo = docChunkMap.get(cand.file);
    if (chunkInfo) {
      chunksToRerank.push({ file: cand.file, text: chunkInfo.rerankText });
    }
  }

  hooks?.onRerankStart?.(chunksToRerank.length);
  const rerankStart2 = Date.now();
  const reranked = await store.rerank(primaryQuery, chunksToRerank, undefined, intent, signal);
  signal?.throwIfAborted();
  hooks?.onRerankDone?.(Date.now() - rerankStart2);

  // Step 6: Fuse RRF rank with reranker rank
  const candidateMap = new Map(candidates.map(c => [c.file, {
    displayPath: c.displayPath, title: c.title, body: c.body,
  }]));
  const rrfRankMap = new Map(candidates.map((c, i) => [c.file, i + 1]));
  const fusion = fuseRerankRanks(reranked, rrfRankMap, candidateLimit);

  const blended = reranked.map(r => {
    const { rrfRank, rerankRank, positionScore, score: blendedScore } = fusion.get(r.file)!;

    const candidate = candidateMap.get(r.file);
    const chunkInfo = docChunkMap.get(r.file);
    const bestChunk = chunkInfo?.bestChunk.text || candidate?.body || "";
    const bestChunkPos = chunkInfo?.bestChunk.pos || 0;
    const trace = rrfTraceByFile?.get(r.file);
    const explainData: HybridQueryExplain | undefined = explain ? {
      ftsScores: trace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
      vectorScores: trace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
      rrf: {
        rank: rrfRank,
        positionScore,
        baseScore: trace?.baseScore ?? 0,
        topRankBonus: trace?.topRankBonus ?? 0,
        totalScore: trace?.totalScore ?? 0,
        contributions: trace?.contributions ?? [],
      },
      rerankScore: r.score,
      rerankRank,
      blendedScore,
    } : undefined;

    return {
      file: r.file,
      displayPath: candidate?.displayPath || "",
      title: candidate?.title || "",
      body: candidate?.body || "",
      bestChunk,
      bestChunkPos,
      score: blendedScore,
      context: store.getContextForFile(r.file),
      docid: docidMap.get(r.file) || "",
      ...(explainData ? { explain: explainData } : {}),
    };
  }).sort((a, b) => b.score - a.score || fusion.get(a.file)!.rrfRank - fusion.get(b.file)!.rrfRank);

  // Step 7: Dedup by file
  const seenFiles = new Set<string>();
  const finalResults = blended
    .filter(r => {
      if (seenFiles.has(r.file)) return false;
      seenFiles.add(r.file);
      return true;
    })
    .filter(r => r.score >= minScore)
    .slice(0, limit);
  const results = attachResultMetadata(store.db, finalResults);
  signal?.throwIfAborted();
  return results;
}
