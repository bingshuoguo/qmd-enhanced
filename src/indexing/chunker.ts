/**
 * chunker.ts — Structured Markdown token-space chunking & dynamic CJK sync estimation.
 *
 * Replaces the legacy fixed `avgCharsPerToken = 3` heuristic + recursive `/2`
 * re-splitting with:
 *   1. `estimateCharsPerToken(text)` — CJK-ratio weighted harmonic estimator
 *      for sync character-based fallback (`1.35` pure zh, `2.02` 50/50, `4.0` en).
 *   2. `chunkDocumentByTokensStructured()` — linear atomic-unit splitting
 *      (headings, code fences, paragraphs, Chinese/English sentence boundaries)
 *      + batch `tokenize()` + token-space prefix-sum packing with Header token
 *      budget (`MAX_HEADER_TOKENS = 80`, `SAFETY_MARGIN = 24`) and squared-
 *      distance decay in token space.
 *   3. Exact UTF-16 source-offset binary search for oversized single units so
 *      `content.slice(chunk.pos, chunk.pos + chunk.text.length) === chunk.text`
 *      holds on every chunk, AND every returned chunk verifies its full formatted
 *      embedding payload (`formatPayload`) against `maxTokens`.
 *   4. Strict preservation of the `remote-openai:` v1 legacy char-chunk contract
 *      (never invokes local tokenizer and never applies v2 Chinese sentence breaks).
 */

import {
  formatChunkHeader,
  parseMarkdownStructure,
  splitMarkdownAtomicUnits,
  type AtomicUnit,
} from "../core/markdown.js";
import { isSurrogateSplit, snapOffSurrogateBoundary, estimateCharsPerToken } from "../core/text.js";
import { chunkDocumentLegacyV1, chunkDocumentAsync, type ChunkStrategy } from "./chunker-legacy.js";
import { LlamaCpp, getDefaultLlamaCpp } from "../runtime/llm.js";
import {
  CHUNK_SIZE_TOKENS,
  CHUNK_OVERLAP_TOKENS,
  CHUNK_WINDOW_TOKENS,
  formatDocForEmbedding,
} from "../core/embedding-contract.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { estimateCharsPerToken } from "../core/text.js";
// Transitional re-export (spec 2026-12-09 D1); removed in B7.
export { CHUNKER_VERSION, CHUNK_HEADER_VERSION } from "../core/embedding-contract.js";

// =============================================================================
// Version Constants (encoded in local getEmbeddingFingerprint)
// =============================================================================


export const MAX_HEADER_TOKENS = 80;
export const TOKEN_PACK_SAFETY_MARGIN = 24;

// =============================================================================
// Types
// =============================================================================

export interface TokenChunkTokenizer {
  embedModelName?: string;
  tokenize(text: string): Promise<readonly number[]>;
  detokenize(tokens: readonly number[]): Promise<string>;
}

export interface TokenChunk {
  text: string;
  pos: number;
  tokens: number;
  /** Structural heading-path header (e.g. `Doc > Section > Sub [tags]`). */
  header?: string;
}

export interface StructuredChunkOptions {
  maxTokens: number;
  overlapTokens: number;
  windowTokens: number;
  filepath?: string;
  title?: string;
  chunkStrategy?: "auto" | "regex";
  signal?: AbortSignal;
  /**
   * Optional formatter matching the exact payload sent to `embed()`
   * (e.g. `formatDocForEmbedding(text, header || title, modelUri)`).
   * When supplied, every chunk is verified so its formatted payload fits
   * within `maxTokens`.
   */
  formatPayload?: (text: string, header?: string) => string;
}

// =============================================================================
// Dynamic CJK-Aware Char/Token Estimator (Sync Fallback)
// =============================================================================


// =============================================================================
// UTF-16 Surrogate Safety
// =============================================================================

function advanceOneCodePoint(text: string, pos: number): number {
  if (pos >= text.length) return text.length;
  const code = text.charCodeAt(pos);
  if (code >= 0xd800 && code <= 0xdbff && pos + 1 < text.length) {
    const next = text.charCodeAt(pos + 1);
    if (next >= 0xdc00 && next <= 0xdfff) return pos + 2;
  }
  return pos + 1;
}

/**
 * Strip any unpaired UTF-16 surrogate at the start or end of `text` so the
 * result is always well-formed UTF-16 (and JSON-serializable for remote APIs).
 */
export function stripUnpairedSurrogates(text: string): string {
  let start = 0;
  let end = text.length;
  if (end > 0) {
    const first = text.charCodeAt(0);
    const firstIsLow = first >= 0xdc00 && first <= 0xdfff;
    const firstIsHigh = first >= 0xd800 && first <= 0xdbff;
    if (firstIsLow) {
      start = 1;
    } else if (firstIsHigh) {
      const second = end > 1 ? text.charCodeAt(1) : NaN;
      const secondIsLow = second >= 0xdc00 && second <= 0xdfff;
      if (!secondIsLow) start = 1;
    }
  }
  if (end > start) {
    const last = text.charCodeAt(end - 1);
    const lastIsHigh = last >= 0xd800 && last <= 0xdbff;
    const lastIsLow = last >= 0xdc00 && last <= 0xdfff;
    if (lastIsHigh) {
      end -= 1;
    } else if (lastIsLow) {
      const prev = end - 1 > start ? text.charCodeAt(end - 2) : NaN;
      const prevIsHigh = prev >= 0xd800 && prev <= 0xdbff;
      if (!prevIsHigh) end -= 1;
    }
  }
  return start === 0 && end === text.length ? text : text.slice(start, end);
}

// =============================================================================
// Oversized Single-Unit Splitter (Exact UTF-16 Source Offsets)
// =============================================================================

async function countFormattedTokens(
  tokenizer: TokenChunkTokenizer,
  text: string,
  header: string | undefined,
  formatPayload?: (text: string, header?: string) => string,
): Promise<number> {
  const payload = formatPayload ? formatPayload(text, header) : text;
  return (await tokenizer.tokenize(payload)).length;
}

type SliceContext = {
  tokenizer: TokenChunkTokenizer;
  text: string;
  basePos: number;
  maxTokens: number;
  header: string | undefined;
  formatPayload?: (text: string, header?: string) => string;
  signal?: AbortSignal;
};

/** `text.slice(cursor, end)` without unpaired surrogates, and its formatted token count (0 when empty). */
async function measureSlice(ctx: SliceContext, cursor: number, end: number): Promise<{ candidate: string; toks: number }> {
  const candidate = stripUnpairedSurrogates(ctx.text.slice(cursor, end));
  const toks = candidate.length > 0
    ? await countFormattedTokens(ctx.tokenizer, candidate, ctx.header, ctx.formatPayload)
    : 0;
  return { candidate, toks };
}

function chunkAt(ctx: SliceContext, text: string, cursor: number, tokens: number): TokenChunk {
  return {
    text,
    pos: ctx.basePos + cursor,
    tokens,
    ...(ctx.header ? { header: ctx.header } : {}),
  };
}

type ChunkEndBracket =
  | { done: true; tail?: TokenChunk }
  | { done: false; lo: number; hi: number; bestEnd: number };

/**
 * Bounded exponential search to bracket the exact UTF-16 chunk end in
 * O(chunkChars * log(chunkChars)) instead of re-tokenizing the entire
 * remaining suffix on every iteration (avoids O(N^2) work on huge lines).
 * Returns `done` with the final chunk when the whole remainder fits.
 */
async function bracketChunkEnd(ctx: SliceContext, cursor: number, minEnd: number, estChars: number): Promise<ChunkEndBracket> {
  const { text } = ctx;
  const remainingLen = text.length - cursor;
  let probeSpan = Math.min(remainingLen, Math.max(minEnd - cursor, estChars));
  let lo = minEnd;
  let bestEnd = -1;

  for (;;) {
    ctx.signal?.throwIfAborted();
    const rawProbe = Math.min(text.length, cursor + probeSpan);
    const probeEnd = rawProbe >= text.length
      ? text.length
      : snapOffSurrogateBoundary(text, rawProbe, cursor);
    const { candidate, toks } = await measureSlice(ctx, cursor, probeEnd);

    if (toks > ctx.maxTokens) {
      let hi = probeEnd - 1;
      while (hi > cursor && isSurrogateSplit(text, hi)) hi--;
      return { done: false, lo, hi, bestEnd };
    }
    if (probeEnd >= text.length) {
      if (candidate.length === 0) return { done: true };
      const bodyToks = ctx.formatPayload ? (await ctx.tokenizer.tokenize(candidate)).length : toks;
      return { done: true, tail: chunkAt(ctx, candidate, cursor, bodyToks) };
    }
    bestEnd = probeEnd;
    lo = advanceOneCodePoint(text, probeEnd);
    probeSpan = Math.min(remainingLen, Math.max(probeSpan * 2, (probeEnd - cursor) * 2));
  }
}

/** Binary search in [lo, hi] for the largest chunk end that fits; `bestEnd` is the best end found so far (-1 if none). */
async function refineChunkEnd(ctx: SliceContext, cursor: number, lo: number, hi: number, bestEnd: number): Promise<number> {
  const { text } = ctx;
  while (lo <= hi) {
    ctx.signal?.throwIfAborted();
    const rawMid = (lo + hi) >>> 1;
    const mid = snapOffSurrogateBoundary(text, rawMid, cursor);
    if (mid < lo || mid > hi) break;
    const { toks } = await measureSlice(ctx, cursor, mid);
    if (toks <= ctx.maxTokens) {
      bestEnd = mid;
      lo = advanceOneCodePoint(text, mid);
      continue;
    }
    hi = mid - 1;
    while (hi > cursor && isSurrogateSplit(text, hi)) hi--;
  }
  return bestEnd;
}

/** Exact source-offset overlap: binary search in (cursor, bestEnd) for the next chunk's start. */
async function overlapStart(ctx: SliceContext, cursor: number, minEnd: number, bestEnd: number, overlapTokens: number): Promise<number> {
  if (overlapTokens <= 0 || bestEnd <= minEnd) return bestEnd;
  const { text } = ctx;
  const targetOverlap = Math.min(overlapTokens, Math.floor(ctx.maxTokens / 2));
  let oLo = advanceOneCodePoint(text, cursor);
  let oHi = bestEnd;
  let bestStart = bestEnd;
  while (oLo <= oHi) {
    ctx.signal?.throwIfAborted();
    const rawMid = (oLo + oHi) >>> 1;
    const mid = snapOffSurrogateBoundary(text, rawMid, cursor);
    if (mid < oLo || mid > oHi) break;
    const overlapToks = (await ctx.tokenizer.tokenize(text.slice(mid, bestEnd))).length;
    if (overlapToks > targetOverlap) {
      oLo = advanceOneCodePoint(text, mid);
      continue;
    }
    bestStart = mid;
    oHi = mid - 1;
    while (oHi > cursor && isSurrogateSplit(text, oHi)) oHi--;
  }
  return bestStart > cursor ? bestStart : bestEnd;
}

/**
 * Split a single oversized string using binary search directly over UTF-16
 * source offsets (snapped to surrogate-pair boundaries). Every emitted chunk
 * satisfies `text.slice(chunk.pos - basePos, ...) === chunk.text` (modulo lone
 * malformed surrogates already present in source) and fits `maxTokens` after
 * `formatPayload`.
 */
async function sliceByExactSourceOffsets(
  tokenizer: TokenChunkTokenizer,
  text: string,
  basePos: number,
  maxTokens: number,
  overlapTokens: number,
  header: string | undefined,
  formatPayload?: (text: string, header?: string) => string,
  signal?: AbortSignal,
): Promise<TokenChunk[]> {
  const ctx: SliceContext = { tokenizer, text, basePos, maxTokens, header, formatPayload, signal };
  const out: TokenChunk[] = [];
  let cursor = 0;
  let lastChunkChars = 0;

  while (cursor < text.length) {
    signal?.throwIfAborted();
    const minEnd = advanceOneCodePoint(text, cursor);
    const sample = text.slice(cursor, Math.min(text.length, cursor + 512));
    const estChars = lastChunkChars > 0
      ? Math.ceil(lastChunkChars * 1.25)
      : Math.max(16, Math.ceil(maxTokens * Math.max(1.5, estimateCharsPerToken(sample) * 1.35)));

    const bracket = await bracketChunkEnd(ctx, cursor, minEnd, estChars);
    if (bracket.done) {
      if (bracket.tail) out.push(bracket.tail);
      break;
    }
    const bestEnd = await refineChunkEnd(ctx, cursor, bracket.lo, bracket.hi, bracket.bestEnd);
    if (bestEnd < 0) {
      // Even a single code point exceeds maxTokens: drop it rather than emitting
      // an over-budget chunk or splitting a surrogate pair.
      cursor = minEnd;
      continue;
    }

    lastChunkChars = bestEnd - cursor;
    const slice = stripUnpairedSurrogates(text.slice(cursor, bestEnd));
    if (slice.length > 0) {
      out.push(chunkAt(ctx, slice, cursor, (await tokenizer.tokenize(slice)).length));
    }
    if (bestEnd >= text.length) break;

    const nextCursor = await overlapStart(ctx, cursor, minEnd, bestEnd, overlapTokens);
    cursor = nextCursor > cursor ? nextCursor : bestEnd;
  }

  return out;
}

async function splitOversizedUnit(
  tokenizer: TokenChunkTokenizer,
  unit: AtomicUnit,
  budget: number,
  maxTokens: number,
  overlapTokens: number,
  header: string | undefined,
  formatPayload?: (text: string, header?: string) => string,
  signal?: AbortSignal,
): Promise<TokenChunk[]> {
  const results: TokenChunk[] = [];
  const text = unit.text;

  // If unit contains newlines (e.g. a huge code block), pack line-by-line in token space first
  if (text.includes("\n")) {
    const lines: { text: string; pos: number; tokens: number }[] = [];
    let offset = 0;
    while (offset < text.length) {
      signal?.throwIfAborted();
      const nl = text.indexOf("\n", offset);
      const end = nl === -1 ? text.length : nl + 1;
      const lineText = text.slice(offset, end);
      const lineTokens = (await tokenizer.tokenize(lineText)).length;
      lines.push({ text: lineText, pos: unit.pos + offset, tokens: lineTokens });
      offset = end;
    }

    let i = 0;
    while (i < lines.length) {
      signal?.throwIfAborted();
      let accTokens = 0;
      let j = i;
      while (j < lines.length && (j === i || accTokens + lines[j]!.tokens <= budget)) {
        accTokens += lines[j]!.tokens;
        j++;
      }

      // Shrink by line if formatted payload exceeds maxTokens
      let sliceText = stripUnpairedSurrogates(lines.slice(i, j).map(l => l.text).join(""));
      let payloadToks = sliceText.length > 0
        ? await countFormattedTokens(tokenizer, sliceText, header, formatPayload)
        : 0;
      while (payloadToks > maxTokens && j > i + 1) {
        j--;
        sliceText = stripUnpairedSurrogates(lines.slice(i, j).map(l => l.text).join(""));
        payloadToks = sliceText.length > 0
          ? await countFormattedTokens(tokenizer, sliceText, header, formatPayload)
          : 0;
      }

      if (j === i + 1 && payloadToks > maxTokens) {
        const single = lines[i]!;
        const sub = await sliceByExactSourceOffsets(
          tokenizer,
          single.text,
          single.pos,
          maxTokens,
          overlapTokens,
          header,
          formatPayload,
          signal,
        );
        results.push(...sub);
        i++;
        continue;
      }

      if (sliceText.length > 0) {
        const bodyToks = formatPayload ? (await tokenizer.tokenize(sliceText)).length : payloadToks;
        results.push({
          text: sliceText,
          pos: lines[i]!.pos,
          tokens: bodyToks,
          ...(header ? { header } : {}),
        });
      }

      if (j >= lines.length) break;
      if (overlapTokens > 0) {
        let back = j - 1;
        let overlapAcc = 0;
        while (back > i && overlapAcc + lines[back]!.tokens <= overlapTokens) {
          overlapAcc += lines[back]!.tokens;
          back--;
        }
        const nextI = back + 1;
        i = nextI > i ? nextI : j;
      } else {
        i = j;
      }
    }
    return results;
  }

  return sliceByExactSourceOffsets(
    tokenizer,
    text,
    unit.pos,
    maxTokens,
    overlapTokens,
    header,
    formatPayload,
    signal,
  );
}

// =============================================================================
// Core Token-Space Atomic Packer
// =============================================================================

const CODE_EXTENSIONS = new Set([
  ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
  ".py", ".go", ".rs", ".java", ".c", ".cc", ".cpp", ".h", ".hpp",
]);

function isCodeFilePath(filepath?: string): boolean {
  if (!filepath) return false;
  const dot = filepath.lastIndexOf(".");
  if (dot < 0) return false;
  return CODE_EXTENSIONS.has(filepath.slice(dot).toLowerCase());
}

/**
 * Chunk a document in exact token space using atomic Markdown semantic units
 * and structural heading-path headers.
 */
export async function chunkDocumentByTokensStructured(
  tokenizer: TokenChunkTokenizer,
  content: string,
  options: StructuredChunkOptions,
): Promise<TokenChunk[]> {
  const {
    maxTokens,
    overlapTokens,
    windowTokens,
    filepath,
    title,
    chunkStrategy = "regex",
    signal,
    formatPayload,
  } = options;

  // Remote OpenAI-compatible embeddings use the fixed v1 legacy char-chunk
  // contract (no local tokenizer, no v2 Chinese sentence breakpoints), so
  // remote chunk boundaries stay byte-for-byte identical under one fingerprint.
  if (tokenizer.embedModelName?.startsWith("remote-openai:")) {
    signal?.throwIfAborted();
    return chunkDocumentLegacyV1(content, 900 * 4, Math.floor(900 * 0.15) * 4, 200 * 4)
      .map(chunk => ({ ...chunk, tokens: Math.ceil(chunk.text.length / 4) }));
  }

  if (!content) return [];

  // For AST-chunked source code files, preserve AST break-point boundaries
  // using dynamic char estimation + exact token enforcement.
  if (chunkStrategy === "auto" && isCodeFilePath(filepath)) {
    return chunkCodeWithExactTokens(tokenizer, content, options);
  }

  const structure = parseMarkdownStructure(content, filepath);
  const docTitle = title?.trim() || structure.frontmatter.title;
  const units = splitMarkdownAtomicUnits(structure, content);

  // Frontmatter-only or whitespace-only document: emit no noisy raw-YAML body chunk.
  if (units.length === 0) {
    return [];
  }

  // Step 2: Batch exact tokenization of all atomic units
  const unitTokens: number[] = new Array(units.length);
  const prefixTokens: number[] = new Array(units.length + 1);
  prefixTokens[0] = 0;

  for (let i = 0; i < units.length; i++) {
    signal?.throwIfAborted();
    const toks = (await tokenizer.tokenize(units[i]!.text)).length;
    unitTokens[i] = toks;
    prefixTokens[i + 1] = prefixTokens[i]! + toks;
  }

  const safetyMargin = Math.min(TOKEN_PACK_SAFETY_MARGIN, Math.floor(maxTokens * 0.1));
  const maxHeaderCap = Math.min(MAX_HEADER_TOKENS, Math.floor(maxTokens * 0.25));
  const results: TokenChunk[] = [];
  let startIdx = 0;

  // Step 3: Token-space packing with squared-distance decay
  while (startIdx < units.length) {
    signal?.throwIfAborted();
    const startUnit = units[startIdx]!;
    const rawHeader = formatChunkHeader(
      docTitle,
      startUnit.headingPath,
      structure.frontmatter.tags,
      startUnit.text,
    );

    let header: string | undefined = rawHeader || undefined;
    let headerTokens = 0;
    if (header) {
      if (maxHeaderCap <= 0) {
        header = undefined;
      } else {
        const hToks = await tokenizer.tokenize(header);
        if (hToks.length > maxHeaderCap) {
          // Trim header cleanly at a source character boundary (avoid detokenize drift)
          const trimmedChunks = await sliceByExactSourceOffsets(
            tokenizer,
            header,
            0,
            maxHeaderCap,
            0,
            undefined,
            undefined,
            signal,
          );
          header = trimmedChunks[0]?.text.trim() || undefined;
          headerTokens = header ? (await tokenizer.tokenize(header)).length : 0;
        } else {
          headerTokens = hToks.length;
        }
      }
    }

    const budget = Math.max(
      Math.min(200, Math.max(1, maxTokens - headerTokens)),
      maxTokens - headerTokens - safetyMargin,
    );
    const startTok = prefixTokens[startIdx]!;
    const remainingTok = prefixTokens[units.length]! - startTok;

    // Fast path: all remaining units fit into one chunk
    if (remainingTok <= budget) {
      const endOffset = units[units.length - 1]!.end;
      const chunkText = stripUnpairedSurrogates(content.slice(startUnit.pos, endOffset));
      if (chunkText.length > 0) {
        const payloadTokens = await countFormattedTokens(tokenizer, chunkText, header, formatPayload);
        if (payloadTokens <= maxTokens) {
          const bodyTokens = formatPayload ? (await tokenizer.tokenize(chunkText)).length : payloadTokens;
          results.push({
            text: chunkText,
            pos: startUnit.pos,
            tokens: bodyTokens,
            ...(header ? { header } : {}),
          });
          break;
        }
        // Formatted payload overflowed maxTokens: fall through to normal packing below
      } else {
        break;
      }
    }

    // Find the largest exclusive end index that fits within `budget`
    let maxFitEnd = startIdx;
    while (maxFitEnd < units.length && (prefixTokens[maxFitEnd + 1]! - startTok) <= budget) {
      maxFitEnd++;
    }

    // Single oversized unit: split it cleanly at exact source offsets and advance
    if (maxFitEnd === startIdx) {
      const subChunks = await splitOversizedUnit(
        tokenizer,
        startUnit,
        budget,
        maxTokens,
        overlapTokens,
        header,
        formatPayload,
        signal,
      );
      results.push(...subChunks);
      startIdx++;
      continue;
    }

    // Score candidate break points in [targetTok - windowTok, targetTok]
    const targetTok = startTok + budget;
    const effectiveWindow = Math.min(windowTokens, Math.max(1, Math.floor(budget * 0.4)));
    const windowStartTok = targetTok - effectiveWindow;

    let bestEnd = maxFitEnd;
    let bestScore = -1;

    for (let k = startIdx + 1; k <= maxFitEnd; k++) {
      const boundaryTok = prefixTokens[k]!;
      if (boundaryTok < windowStartTok) continue;
      const dist = targetTok - boundaryTok;
      const normDist = effectiveWindow > 0 ? dist / effectiveWindow : 0;
      const multiplier = 1.0 - 0.7 * normDist * normDist;
      const candidateScore = (k < units.length ? units[k]!.breakScore : 100) * multiplier;
      if (candidateScore > bestScore) {
        bestScore = candidateScore;
        bestEnd = k;
      }
    }

    // Step 4: Final exact verification of the FULL formatted payload against `maxTokens`
    let chosenEnd = bestEnd;
    let chunkText = stripUnpairedSurrogates(content.slice(startUnit.pos, units[chosenEnd - 1]!.end));
    let payloadTokens = await countFormattedTokens(tokenizer, chunkText, header, formatPayload);

    while (payloadTokens > maxTokens && chosenEnd > startIdx + 1) {
      chosenEnd--;
      chunkText = stripUnpairedSurrogates(content.slice(startUnit.pos, units[chosenEnd - 1]!.end));
      payloadTokens = await countFormattedTokens(tokenizer, chunkText, header, formatPayload);
    }

    if (payloadTokens > maxTokens && chosenEnd === startIdx + 1) {
      const subChunks = await splitOversizedUnit(
        tokenizer,
        startUnit,
        budget,
        maxTokens,
        overlapTokens,
        header,
        formatPayload,
        signal,
      );
      results.push(...subChunks);
      startIdx++;
      continue;
    }

    if (chunkText.length > 0) {
      const bodyTokens = formatPayload ? (await tokenizer.tokenize(chunkText)).length : payloadTokens;
      results.push({
        text: chunkText,
        pos: startUnit.pos,
        tokens: bodyTokens,
        ...(header ? { header } : {}),
      });
    }

    if (chosenEnd >= units.length) break;

    // Overlap: walk backwards by complete atomic units up to `overlapTokens`.
    // When crossing a major section heading (# or ##) that carries its own
    // heading-path header, skip tail overlap to prevent cross-section pollution.
    const nextUnit = units[chosenEnd]!;
    const isMajorHeadingBoundary = nextUnit.isHeading && nextUnit.headingLevel <= 2 && Boolean(docTitle || nextUnit.headingPath.length > 0);
    if (overlapTokens > 0 && !isMajorHeadingBoundary) {
      let overlapStart = chosenEnd;
      let accOverlap = 0;
      for (let k = chosenEnd - 1; k > startIdx; k--) {
        const uTok = unitTokens[k]!;
        if (accOverlap + uTok > overlapTokens) break;
        accOverlap += uTok;
        overlapStart = k;
      }
      if (overlapStart === chosenEnd && chosenEnd - 1 > startIdx) {
        const lastIdx = chosenEnd - 1;
        const lastTok = unitTokens[lastIdx]!;
        if (!units[lastIdx]!.isCodeBlock && lastTok <= Math.min(overlapTokens * 2, Math.floor(budget * 0.5))) {
          overlapStart = lastIdx;
        }
      }
      startIdx = overlapStart > startIdx ? overlapStart : chosenEnd;
    } else {
      startIdx = chosenEnd;
    }
  }

  return results;
}

async function chunkCodeWithExactTokens(
  tokenizer: TokenChunkTokenizer,
  content: string,
  options: StructuredChunkOptions,
): Promise<TokenChunk[]> {
  const { maxTokens, overlapTokens, windowTokens, filepath, chunkStrategy, signal, formatPayload } = options;
  const estRatio = Math.min(3, estimateCharsPerToken(content));
  const maxChars = Math.max(100, Math.floor(maxTokens * estRatio));
  const overlapChars = Math.floor(overlapTokens * estRatio);
  const windowChars = Math.floor(windowTokens * estRatio);

  const initialChunks = await chunkDocumentAsync(content, maxChars, overlapChars, windowChars, filepath, chunkStrategy);
  const results: TokenChunk[] = [];
  for (const chunk of initialChunks) {
    signal?.throwIfAborted();
    const safe = stripUnpairedSurrogates(chunk.text);
    if (!safe) continue;
    const payloadToks = await countFormattedTokens(tokenizer, safe, undefined, formatPayload);
    if (payloadToks <= maxTokens) {
      const bodyToks = formatPayload ? (await tokenizer.tokenize(safe)).length : payloadToks;
      results.push({ text: safe, pos: chunk.pos, tokens: bodyToks });
    } else {
      const fakeUnit: AtomicUnit = {
        text: safe,
        pos: chunk.pos,
        end: chunk.pos + safe.length,
        breakType: "codeblock",
        breakScore: 80,
        headingPath: [],
        isHeading: false,
        headingLevel: 0,
        isCodeBlock: true,
      };
      results.push(...await splitOversizedUnit(tokenizer, fakeUnit, maxTokens, maxTokens, overlapTokens, undefined, formatPayload, signal));
    }
  }
  return results;
}

/**
 * Chunk a document by actual token count using the LLM tokenizer.
 * Uses structured Markdown atomic-unit packing in token space (src/chunker.ts)
 * while preserving the remote-openai: fixed char-chunk contract.
 */
export async function chunkDocumentByTokensWithLlm(
  llm: LlamaCpp,
  content: string,
  maxTokens: number = CHUNK_SIZE_TOKENS,
  overlapTokens: number = CHUNK_OVERLAP_TOKENS,
  windowTokens: number = CHUNK_WINDOW_TOKENS,
  filepath?: string,
  chunkStrategy: ChunkStrategy = "regex",
  signal?: AbortSignal,
  title?: string,
): Promise<TokenChunk[]> {
  const embedModelUri = llm.embedModelName;
  const formatPayload = embedModelUri && !embedModelUri.startsWith("remote-openai:")
    ? (chunkText: string, header?: string) => formatDocForEmbedding(chunkText, header || title, embedModelUri)
    : undefined;
  return chunkDocumentByTokensStructured(llm, content, {
    maxTokens,
    overlapTokens,
    windowTokens,
    filepath,
    title,
    chunkStrategy,
    signal,
    formatPayload,
  });
}

export async function chunkDocumentByTokens(
  content: string,
  maxTokens: number = CHUNK_SIZE_TOKENS,
  overlapTokens: number = CHUNK_OVERLAP_TOKENS,
  windowTokens: number = CHUNK_WINDOW_TOKENS,
  filepath?: string,
  chunkStrategy: ChunkStrategy = "regex",
  signal?: AbortSignal,
  title?: string,
): Promise<TokenChunk[]> {
  return await chunkDocumentByTokensWithLlm(
    getDefaultLlamaCpp(),
    content,
    maxTokens,
    overlapTokens,
    windowTokens,
    filepath,
    chunkStrategy,
    signal,
    title,
  );
}
