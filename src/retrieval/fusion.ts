/**
 * fusion.ts — Hybrid retrieval score fusion.
 *
 * Encapsulates:
 *   1. Chinese expansion policy (`shouldSkipExpansionForQuery`): skips the default
 *      English query-expansion model for CJK queries unless caller explicitly
 *      supplies expansions or configures a non-default expansion model.
 *   2. Two-way Convex score fusion (`fuseConvexTwoWay`): empirically validated
 *      on 30k DuRetrieval / MMarco (`0.85 Vec + 0.15 BM25`, nudged to `0.20` when
 *      exact ASCII identifiers / error codes / quoted phrases are present, or
 *      overridden via `QMD_HYBRID_ZH_FTS_WEIGHT`).
 *   3. CJK-aware RRF weights (`computeHybridRrfWeights`): keeps pure-English
 *      weights untouched (`2.0` original / `1.0` relaxed & expansion) while
 *      downweighting CJK original FTS (`0.6` vs Vec `2.0`) when multi-way
 *      expansions are active.
 *
 * Step 5 rerank chunk selection lives in passages.ts.
 */

import {
  containsCjk,
  hasIdentifierOrExactSignal,
} from "../core/text.js";
import { type RankedResult } from "../core/results.js";
import { type RRFScoreTrace, type RRFContributionTrace, type HybridQueryExplain } from "../core/explain.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { shouldSkipExpansionForQuery } from "./expansion.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { selectBestChunkForRerank, type RerankChunkSelection } from "./passages.js";

// =============================================================================
// Constants
// =============================================================================

export const DEFAULT_ZH_CONVEX_FTS_WEIGHT = 0.15;
export const IDENTIFIER_ZH_CONVEX_FTS_WEIGHT = 0.20;
export const ZH_TWO_WAY_PER_LIST_LIMIT = 50;
export const ZH_RRF_ORIGINAL_FTS_WEIGHT = 0.6;

const EPS = 1e-9;

// =============================================================================
// Types
// =============================================================================

export interface FusionCandidate {
  file: string;
  displayPath: string;
  title: string;
  body: string;
  score: number;
}

export interface FusionListMeta {
  source: "fts" | "vec";
  queryType: "original" | "lex" | "vec" | "hyde";
  query: string;
  relaxed?: boolean;
  hasCjk?: boolean;
}

export interface ConvexContribution {
  listIndex: number;
  source: "fts" | "vec";
  queryType: "original" | "lex" | "vec" | "hyde";
  query: string;
  rank: number;
  weight: number;
  backendScore: number;
  normalizedScore: number;
  contribution: number;
}

export interface ConvexTrace {
  fusionMode: "convex";
  vecNorm: number;
  ftsNorm: number;
  wFts: number;
  totalScore: number;
  contributions: ConvexContribution[];
}

export interface ConvexFusionOutput {
  results: FusionCandidate[];
  traceByFile: Map<string, ConvexTrace>;
  wFts: number;
}

// =============================================================================
// Expansion Policy & Weights
// =============================================================================


/**
 * Resolve the BM25 weight `w_fts` for two-way CJK Convex score fusion.
 * Respects `QMD_HYBRID_ZH_FTS_WEIGHT` override if valid in [0, 1].
 */
export function resolveZhConvexFtsWeight(query: string): number {
  const envRaw = process.env.QMD_HYBRID_ZH_FTS_WEIGHT?.trim();
  if (envRaw !== undefined && envRaw !== "") {
    const parsed = Number(envRaw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1) {
      return parsed;
    }
  }
  return hasIdentifierOrExactSignal(query)
    ? IDENTIFIER_ZH_CONVEX_FTS_WEIGHT
    : DEFAULT_ZH_CONVEX_FTS_WEIGHT;
}

/**
 * Determine whether two-way Convex fusion should be used instead of RRF.
 * Active for CJK queries with no expansion lists (original FTS + original Vec).
 */
export function shouldUseConvexFusion(
  query: string,
  rankedListMeta: readonly FusionListMeta[],
): boolean {
  if (!containsCjk(query)) return false;
  if (rankedListMeta.length === 0) return false;
  return rankedListMeta.every(m => m.queryType === "original");
}

/**
 * RRF list weights for multi-way hybrid retrieval.
 *
 * - Pure English: 100% preserves existing weights (`2.0` for original non-relaxed,
 *   `1.0` for relaxed or expansion lists).
 * - CJK multi-way (when expansions exist): original FTS gets `0.6` relative to
 *   original Vec `2.0` so RRF rank compression does not degrade strong dense vectors.
 */
export function computeHybridRrfWeights(rankedListMeta: readonly FusionListMeta[]): number[] {
  return rankedListMeta.map(meta => {
    if (meta.hasCjk && meta.source === "fts" && meta.queryType === "original") {
      return ZH_RRF_ORIGINAL_FTS_WEIGHT;
    }
    return meta.queryType === "original" && !meta.relaxed ? 2.0 : 1.0;
  });
}

// =============================================================================
// Two-Way Convex Score Fusion
// =============================================================================

/**
 * Fuse original Vec + original FTS lists using robust normalized Convex
 * combination:
 *   S_hybrid(d) = (1 - w_fts) * norm_vec(d) + w_fts * norm_fts(d)
 *
 * - Vector scores: min-max normalized over the retrieved list (1.0 when 1 item
 *   or all equal).
 * - FTS scores: max-normalized over `rawFtsRankScores` (cov_boost rankScore) if
 *   provided, falling back to `item.score`.
 */
export function fuseConvexTwoWay(
  query: string,
  rankedLists: readonly (readonly FusionCandidate[])[],
  rankedListMeta: readonly FusionListMeta[],
  rawFtsRankScores?: ReadonlyMap<string, number>,
): ConvexFusionOutput {
  const wFts = resolveZhConvexFtsWeight(query);
  const wVec = 1 - wFts;

  let vecListIndex = -1;
  let ftsListIndex = -1;
  for (let i = 0; i < rankedListMeta.length; i++) {
    const meta = rankedListMeta[i]!;
    if (meta.source === "vec" && vecListIndex === -1) vecListIndex = i;
    if (meta.source === "fts" && ftsListIndex === -1) ftsListIndex = i;
  }

  const vecList = vecListIndex >= 0 ? rankedLists[vecListIndex]! : [];
  const ftsList = ftsListIndex >= 0 ? rankedLists[ftsListIndex]! : [];

  // Compute vector min/max for min-max normalization
  let vecMin = Infinity;
  let vecMax = -Infinity;
  for (const item of vecList) {
    if (item.score < vecMin) vecMin = item.score;
    if (item.score > vecMax) vecMax = item.score;
  }
  const vecSpan = vecMax - vecMin;

  // Compute FTS max raw rankScore for max-normalization
  let ftsMax = 0;
  for (const item of ftsList) {
    const raw = rawFtsRankScores?.get(item.file) ?? item.score;
    if (raw > ftsMax) ftsMax = raw;
  }

  interface Accumulator {
    candidate: FusionCandidate;
    vecNorm: number;
    ftsNorm: number;
    vecRank: number;
    ftsRank: number;
    contributions: ConvexContribution[];
  }

  const byFile = new Map<string, Accumulator>();

  const getOrCreate = (item: FusionCandidate): Accumulator => {
    let acc = byFile.get(item.file);
    if (!acc) {
      acc = {
        candidate: { ...item },
        vecNorm: 0,
        ftsNorm: 0,
        vecRank: Number.POSITIVE_INFINITY,
        ftsRank: Number.POSITIVE_INFINITY,
        contributions: [],
      };
      byFile.set(item.file, acc);
    }
    return acc;
  };

  if (vecListIndex >= 0) {
    const meta = rankedListMeta[vecListIndex]!;
    for (let i = 0; i < vecList.length; i++) {
      const item = vecList[i]!;
      const norm = vecList.length <= 1 || vecSpan <= EPS
        ? 1.0
        : (item.score - vecMin) / (vecSpan + EPS);
      const acc = getOrCreate(item);
      if (norm > acc.vecNorm) {
        acc.vecNorm = norm;
        acc.vecRank = i + 1;
      }
      acc.contributions.push({
        listIndex: vecListIndex,
        source: "vec",
        queryType: meta.queryType,
        query: meta.query,
        rank: i + 1,
        weight: wVec,
        backendScore: item.score,
        normalizedScore: norm,
        contribution: wVec * norm,
      });
    }
  }

  if (ftsListIndex >= 0) {
    const meta = rankedListMeta[ftsListIndex]!;
    for (let i = 0; i < ftsList.length; i++) {
      const item = ftsList[i]!;
      const raw = rawFtsRankScores?.get(item.file) ?? item.score;
      const norm = ftsMax > EPS ? raw / (ftsMax + EPS) : 0;
      const acc = getOrCreate(item);
      if (norm > acc.ftsNorm) {
        acc.ftsNorm = norm;
        acc.ftsRank = i + 1;
      }
      acc.contributions.push({
        listIndex: ftsListIndex,
        source: "fts",
        queryType: meta.queryType,
        query: meta.query,
        rank: i + 1,
        weight: wFts,
        backendScore: item.score,
        normalizedScore: norm,
        contribution: wFts * norm,
      });
    }
  }

  const traceByFile = new Map<string, ConvexTrace>();
  const scored: { candidate: FusionCandidate; vecRank: number; ftsRank: number }[] = [];

  for (const acc of byFile.values()) {
    // If only one modality returned results, normalize directly by that modality
    const totalScore = vecList.length > 0 && ftsList.length > 0
      ? wVec * acc.vecNorm + wFts * acc.ftsNorm
      : vecList.length > 0
        ? acc.vecNorm
        : acc.ftsNorm;

    const result: FusionCandidate = {
      ...acc.candidate,
      score: totalScore,
    };
    scored.push({ candidate: result, vecRank: acc.vecRank, ftsRank: acc.ftsRank });
    traceByFile.set(acc.candidate.file, {
      fusionMode: "convex",
      vecNorm: acc.vecNorm,
      ftsNorm: acc.ftsNorm,
      wFts,
      totalScore,
      contributions: acc.contributions,
    });
  }

  scored.sort((a, b) =>
    b.candidate.score - a.candidate.score
    || a.vecRank - b.vecRank
    || a.ftsRank - b.ftsRank
    || (a.candidate.file < b.candidate.file ? -1 : a.candidate.file > b.candidate.file ? 1 : 0)
  );

  return {
    results: scored.map(s => s.candidate),
    traceByFile,
    wFts,
  };
}

// =============================================================================
// Step 5: Reranker Chunk Selection (Vec chunkPos Priority + CJK Term Fallback)
// =============================================================================

export function reciprocalRankFusion(
  resultLists: RankedResult[][],
  weights: number[] = [],
  k: number = 60
): RankedResult[] {
  const scores = new Map<string, { result: RankedResult; rrfScore: number; topRank: number }>();

  for (let listIdx = 0; listIdx < resultLists.length; listIdx++) {
    const list = resultLists[listIdx];
    if (!list) continue;
    const weight = weights[listIdx] ?? 1.0;

    for (let rank = 0; rank < list.length; rank++) {
      const result = list[rank];
      if (!result) continue;
      const rrfContribution = weight / (k + rank + 1);
      const existing = scores.get(result.file);

      if (existing) {
        existing.rrfScore += rrfContribution;
        existing.topRank = Math.min(existing.topRank, rank);
      } else {
        scores.set(result.file, {
          result,
          rrfScore: rrfContribution,
          topRank: rank,
        });
      }
    }
  }

  // Top-rank bonus
  for (const entry of scores.values()) {
    if (entry.topRank === 0) {
      entry.rrfScore += 0.05;
    } else if (entry.topRank <= 2) {
      entry.rrfScore += 0.02;
    }
  }

  return Array.from(scores.values())
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .map(e => ({ ...e.result, score: e.rrfScore }));
}

/**
 * Build per-document RRF contribution traces for explain/debug output.
 */
export function buildRrfTrace(
  resultLists: RankedResult[][],
  weights: number[] = [],
  listMeta: RankedListMeta[] = [],
  k: number = 60
): Map<string, RRFScoreTrace> {
  const traces = new Map<string, RRFScoreTrace>();

  for (let listIdx = 0; listIdx < resultLists.length; listIdx++) {
    const list = resultLists[listIdx];
    if (!list) continue;
    const weight = weights[listIdx] ?? 1.0;
    const meta = listMeta[listIdx] ?? {
      source: "fts",
      queryType: "original",
      query: "",
    } as const;

    for (let rank0 = 0; rank0 < list.length; rank0++) {
      const result = list[rank0];
      if (!result) continue;
      const rank = rank0 + 1; // 1-indexed rank for explain output
      const contribution = weight / (k + rank);
      const existing = traces.get(result.file);

      const detail: RRFContributionTrace = {
        listIndex: listIdx,
        source: meta.source,
        queryType: meta.queryType,
        query: meta.query,
        rank,
        weight,
        backendScore: result.score,
        rrfContribution: contribution,
      };

      if (existing) {
        existing.baseScore += contribution;
        existing.topRank = Math.min(existing.topRank, rank);
        existing.contributions.push(detail);
      } else {
        traces.set(result.file, {
          contributions: [detail],
          baseScore: contribution,
          topRank: rank,
          topRankBonus: 0,
          totalScore: 0,
        });
      }
    }
  }

  for (const trace of traces.values()) {
    let bonus = 0;
    if (trace.topRank === 1) bonus = 0.05;
    else if (trace.topRank <= 3) bonus = 0.02;
    trace.topRankBonus = bonus;
    trace.totalScore = trace.baseScore + bonus;
  }

  return traces;
}

export type RankedListMeta = {
  source: "fts" | "vec";
  queryType: "original" | "lex" | "vec" | "hyde";
  query: string;
  /** True when FTS relied on relaxed OR / partial-term matching instead of full-term match. */
  relaxed?: boolean;
  hasCjk?: boolean;
};

/**
 * RRF list weights for hybridQuery.
 *
 * Original-query retrieval paths are the primary evidence and get 2x weight:
 * - original FTS (when exact / all-term matched; downweighted to 1x when relaxed;
 *   0.6x for CJK multi-way lists so dense vectors stay primary)
 * - original vector search
 *
 * Expansion-derived lists (lex/vec/hyde) stay at 1x regardless of list order,
 * so a lex expansion inserted before original vector search cannot steal the
 * original vector boost.
 */
export function getHybridRrfWeights(rankedListMeta: RankedListMeta[]): number[] {
  return computeHybridRrfWeights(rankedListMeta);
}

const RERANK_FUSION_K = 60;

/**
 * Fuse the RRF retrieval order with the reranker order by rank:
 * 1/(k + rrfRank) + 1/(k + rerankRank), normalized by the best case 2/(k + 1).
 * Rank-based, so it is monotonic in both orders and independent of how the
 * reranker's scores are calibrated.
 */
export function fuseRerankRanks(
  reranked: { file: string; score: number }[],
  rrfRankMap: Map<string, number>,
  candidateLimit: number,
): Map<string, { rrfRank: number; rerankRank: number; positionScore: number; score: number }> {
  const rrfRankOf = (file: string) => rrfRankMap.get(file) || candidateLimit;
  const byRerank = [...reranked].sort((a, b) => b.score - a.score || rrfRankOf(a.file) - rrfRankOf(b.file));
  const fusion = new Map<string, { rrfRank: number; rerankRank: number; positionScore: number; score: number }>();
  byRerank.forEach((r, i) => {
    const rrfRank = rrfRankOf(r.file);
    const rerankRank = i + 1;
    const positionScore = 1 / (RERANK_FUSION_K + rrfRank);
    const score = (positionScore + 1 / (RERANK_FUSION_K + rerankRank)) / (2 / (RERANK_FUSION_K + 1));
    fusion.set(r.file, { rrfRank, rerankRank, positionScore, score });
  });
  return fusion;
}

// =============================================================================
// Explain payloads (`--explain`)
// =============================================================================

/** Ranks and scores of one result after rerank fusion (or fusion rank only without rerank). */
export type ExplainRanks = {
  rrfRank: number;
  positionScore: number;
  rerankScore: number;
  rerankRank: number;
  blendedScore: number;
};

/**
 * Explain payload for an RRF-fused result. `withFusionMode` adds
 * `fusionMode: "rrf"` (executeHybridRetrieval); structuredSearch has never
 * emitted it.
 */
export function rrfExplain(
  trace: RRFScoreTrace | undefined,
  r: ExplainRanks,
  opts: { withFusionMode: boolean },
): HybridQueryExplain {
  return {
    ...(opts.withFusionMode ? { fusionMode: "rrf" as const } : {}),
    ftsScores: trace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
    vectorScores: trace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
    rrf: {
      rank: r.rrfRank,
      positionScore: r.positionScore,
      baseScore: trace?.baseScore ?? 0,
      topRankBonus: trace?.topRankBonus ?? 0,
      totalScore: trace?.totalScore ?? 0,
      contributions: trace?.contributions ?? [],
    },
    rerankScore: r.rerankScore,
    rerankRank: r.rerankRank,
    blendedScore: r.blendedScore,
  };
}

/** Explain payload for a Convex-fused (two-way CJK) result. */
export function convexExplain(cTrace: ConvexTrace | undefined, r: ExplainRanks): HybridQueryExplain {
  return {
    fusionMode: "convex",
    ftsScores: cTrace?.contributions.filter(c => c.source === "fts").map(c => c.backendScore) ?? [],
    vectorScores: cTrace?.contributions.filter(c => c.source === "vec").map(c => c.backendScore) ?? [],
    rrf: {
      rank: r.rrfRank,
      positionScore: r.positionScore,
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
    rerankScore: r.rerankScore,
    rerankRank: r.rerankRank,
    blendedScore: r.blendedScore,
  };
}
