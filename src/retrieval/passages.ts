/**
 * passages.ts — Step 5 reranker chunk selection (`selectBestChunkForRerank`):
 *   - Priority 1: reuse `searchVec()`'s matched `chunkPos` directly;
 *   - Priority 2 (BM25-only docs): score chunks using `extractQueryTerms()`
 *     (keeps 2-char Chinese words, removes stopwords, length-weighted);
 *   - Injects the chunk's Markdown heading-path header for reranker context
 *     (benefiting both local Qwen3-Reranker-0.6B and remote JevReranker).
 */

import { parseMarkdownStructure, formatChunkHeader } from "../core/markdown.js";
import { estimateCharsPerToken, normalizeFullwidthAlnum } from "../core/text.js";
import { type TokenizeDictInput, extractQueryTerms } from "../core/zh-tokenizer.js";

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
