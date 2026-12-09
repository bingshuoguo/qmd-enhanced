/**
 * hybrid-fusion.ts — Hybrid retrieval fusion strategies & Step 5 rerank chunk selection.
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
 *   4. Step 5 Reranker chunk selection (`selectBestChunkForRerank`):
 *      - Priority 1: reuse `searchVec()`'s matched `chunkPos` directly;
 *      - Priority 2 (BM25-only docs): score chunks using `extractQueryTerms()`
 *        (keeps 2-char Chinese words, removes stopwords, length-weighted);
 *      - Injects the chunk's Markdown heading-path header for reranker context
 *        (benefiting both local Qwen3-Reranker-0.6B and remote JevReranker).
 */

import {
  extractQueryTerms,
  type TokenizeDictInput,
} from "./core/zh-tokenizer.js";
import { estimateCharsPerToken } from "./indexing/chunker.js";
import { formatChunkHeader, parseMarkdownStructure } from "./core/markdown.js";
import {
  containsCjk,
  hasIdentifierOrExactSignal,
  normalizeFullwidthAlnum,
} from "./core/text.js";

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

export interface RerankChunkSelection {
  bestIdx: number;
  bestChunk: { text: string; pos: number };
  /** Chunk text optionally prefixed with its Markdown heading-path header for reranking. */
  rerankText: string;
  header?: string;
}

const DEFAULT_VEC_PASSAGE_TOKENS = 900;

/**
 * Slice a clean passage directly starting at `bestVecChunkPos` (the exact stored
 * vector chunk start), avoiding re-chunk drift that could prepend an earlier
 * section's overlap tail before the matched content.
 */
function sliceDirectVectorPassage(
  body: string,
  startPos: number,
  structure: ReturnType<typeof parseMarkdownStructure>,
): { text: string; pos: number } {
  const safeStart = Math.max(0, Math.min(startPos, body.length));
  const probeWindow = body.slice(safeStart, Math.min(body.length, safeStart + 1800));
  const estChars = Math.max(400, Math.round(DEFAULT_VEC_PASSAGE_TOKENS * estimateCharsPerToken(probeWindow)));
  let endPos = Math.min(body.length, safeStart + estChars);

  // Stop at the next sibling/higher Markdown section heading (outside fences)
  // so a short matched section never pulls in the following unrelated section.
  let startSectionLevel = 2;
  for (const h of structure.headings) {
    if (h.pos <= safeStart) {
      startSectionLevel = h.level;
    } else {
      break;
    }
  }
  const headingCapLevel = Math.max(2, startSectionLevel);
  let cappedAtHeading = false;
  for (const h of structure.headings) {
    if (h.pos <= safeStart) continue;
    if (h.pos >= endPos) break;
    if (h.level <= headingCapLevel && body.slice(safeStart, h.pos).trim().length > 0) {
      endPos = h.pos;
      cappedAtHeading = true;
      break;
    }
  }

  if (!cappedAtHeading && endPos < body.length) {
    // Prefer ending on a paragraph/newline or Chinese/English sentence boundary in the last 25%
    const windowStart = safeStart + Math.floor((endPos - safeStart) * 0.75);
    const tail = body.slice(windowStart, endPos);
    const paraBreak = tail.lastIndexOf("\n\n");
    if (paraBreak >= 0) {
      endPos = windowStart + paraBreak;
    } else {
      const sentMatch = [...tail.matchAll(/(?:[。！？；]+(?:[”’」』）】》"'])?|[.!?](?=\s|$)|\n)/g)];
      if (sentMatch.length > 0) {
        const last = sentMatch[sentMatch.length - 1]!;
        endPos = windowStart + last.index! + last[0].length;
      }
    }
  }

  return {
    text: body.slice(safeStart, endPos).trimEnd(),
    pos: safeStart,
  };
}

export function selectBestChunkForRerank(params: {
  chunks: readonly { text: string; pos: number }[];
  body: string;
  filepath: string;
  title: string;
  query: string;
  intentTerms: readonly string[];
  intentWeight: number;
  bestVecChunkPos?: number;
  dictInput?: TokenizeDictInput;
}): RerankChunkSelection {
  const { chunks, body, filepath, title, query, intentTerms, intentWeight, bestVecChunkPos, dictInput } = params;

  // Priority 1: Vector hit — slice directly from the stored `chunkPos` span so
  // the reranker sees the exact matched passage (never an earlier overlap tail
  // and never bleeding past the next sibling/higher Markdown section heading).
  if (bestVecChunkPos !== undefined && bestVecChunkPos >= 0 && bestVecChunkPos < body.length) {
    const structure = parseMarkdownStructure(body, filepath);
    const directChunk = sliceDirectVectorPassage(body, bestVecChunkPos, structure);
    const headingPath = structure.getHeadingPath(directChunk.pos);
    const header = formatChunkHeader(
      title || structure.frontmatter.title,
      headingPath,
      structure.frontmatter.tags,
      directChunk.text,
    );
    const rerankText = header ? `${header}\n${directChunk.text}` : directChunk.text;
    // Map to nearest chunk index for callers that inspect `bestIdx`
    let nearestIdx = 0;
    let nearestDist = Infinity;
    for (let i = 0; i < chunks.length; i++) {
      const dist = Math.abs(chunks[i]!.pos - bestVecChunkPos);
      if (dist < nearestDist) {
        nearestDist = dist;
        nearestIdx = i;
      }
    }
    return {
      bestIdx: nearestIdx,
      bestChunk: directChunk,
      rerankText,
      ...(header ? { header } : {}),
    };
  }

  if (chunks.length === 0) {
    return {
      bestIdx: 0,
      bestChunk: { text: body, pos: 0 },
      rerankText: body,
    };
  }

  // Priority 2 (BM25-only candidates): CJK-aware length-weighted keyword match
  const queryTerms = extractQueryTerms(query, dictInput);
  let bestIdx = 0;
  let bestScore = -1;
  let bestMatchOffset = -1;
  for (let i = 0; i < chunks.length; i++) {
    const chunkLower = normalizeFullwidthAlnum(chunks[i]!.text).toLowerCase();
    let score = 0;
    let topTermWeight = -1;
    let topTermOffset = -1;
    for (const term of queryTerms) {
      const idx = chunkLower.indexOf(term.text);
      if (idx !== -1) {
        const w = term.isCjk ? term.weight : 1.0;
        score += w;
        if (w > topTermWeight) {
          topTermWeight = w;
          topTermOffset = idx;
        }
      }
    }
    for (const term of intentTerms) {
      if (chunkLower.includes(term)) score += intentWeight;
    }
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
      bestMatchOffset = topTermOffset;
    }
  }

  const bestChunk = chunks[bestIdx]!;
  const anchorPos = bestMatchOffset >= 0 ? bestChunk.pos + bestMatchOffset : bestChunk.pos;
  const structure = parseMarkdownStructure(body, filepath);
  const headingPath = structure.getHeadingPath(anchorPos);
  const header = formatChunkHeader(
    title || structure.frontmatter.title,
    headingPath,
    structure.frontmatter.tags,
    bestChunk.text,
  );
  const rerankText = header ? `${header}\n${bestChunk.text}` : bestChunk.text;

  return {
    bestIdx,
    bestChunk,
    rerankText,
    ...(header ? { header } : {}),
  };
}
