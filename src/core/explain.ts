/**
 * Retrieval score trace types (`--explain`). Public SDK types: shape is part
 * of the API (spec 2026-12-09 D3).
 */

export type RRFContributionTrace = {
  listIndex: number;
  source: "fts" | "vec";
  queryType: "original" | "lex" | "vec" | "hyde";
  query: string;
  rank: number;            // 1-indexed rank within list
  weight: number;
  backendScore: number;    // Backend-normalized score before fusion
  rrfContribution: number; // weight / (k + rank)
};

export type RRFScoreTrace = {
  contributions: RRFContributionTrace[];
  baseScore: number;       // Sum of reciprocal-rank contributions
  topRank: number;         // Best (lowest) rank seen across lists
  topRankBonus: number;    // +0.05 for rank 1, +0.02 for rank 2-3
  totalScore: number;      // baseScore + topRankBonus
};

export type HybridQueryExplain = {
  fusionMode?: "rrf" | "convex";
  ftsScores: number[];
  vectorScores: number[];
  rrf: {
    rank: number;          // Rank after fusion (1-indexed)
    positionScore: number; // Position term: 1/(k + rank) when reranked, 1/rank without rerank
    baseScore: number;
    topRankBonus: number;
    totalScore: number;
    contributions: RRFContributionTrace[];
  };
  convex?: {
    vecNorm: number;
    ftsNorm: number;
    wFts: number;
    totalScore: number;
  };
  rerankScore: number;
  rerankRank: number;      // Rank by reranker score (1-indexed, ties broken by fusion rank; 0 without rerank)
  blendedScore: number;    // Normalized rank fusion score in (0, 1]
};
