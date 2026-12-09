/**
 * markdown-structure.ts — Linear-time Markdown structural parser & atomic unit splitter.
 *
 * Performs a single O(|D|) pass over a Markdown document to extract:
 *   1. Leading YAML frontmatter bounds (`bodyStartOffset`) + lightweight semantic
 *      tags/aliases (never mutating the raw document; offsets always stay aligned
 *      with the original file for snippet line numbers and chunk positions).
 *   2. Code fence regions (both ``` and ~~~, including fences at offset 0).
 *   3. ATX heading tree (`HeadingNode[]`) with O(log H) `getHeadingPath(pos)` lookup
 *      and `headingsText` for the BM25 `headings` column.
 *   4. Atomic semantic units (`AtomicUnit[]`) for token-space chunk packing with
 *      Chinese and English sentence-ending boundaries.
 */

import YAML from "yaml";
import { METADATA_LIMITS } from "./metadata.js";

// =============================================================================
// Public Types
// =============================================================================

export interface MarkdownCodeFence {
  /** Character offset of the opening fence line in the original document. */
  start: number;
  /** Character offset immediately after the closing fence line (or document end). */
  end: number;
}

export interface MarkdownFrontmatter {
  /** Exact character offset where the Markdown body starts (0 when no frontmatter). */
  bodyStartOffset: number;
  /** Raw YAML text between opening and closing delimiters (undefined if absent). */
  raw?: string;
  /** Optional frontmatter title. */
  title?: string;
  /** Deduplicated semantic tags/topics extracted from frontmatter. */
  tags: string[];
  /** Deduplicated aliases extracted from frontmatter. */
  aliases: string[];
  /** Concise single-line semantic summary (e.g. `tags: Redis, 缓存`) or empty string. */
  semanticSummary: string;
}

export interface HeadingNode {
  level: number;
  text: string;
  /** Character offset of the start of the heading line in the original document. */
  pos: number;
  /** Character offset immediately after the heading line. */
  end: number;
  /** Full ancestor-to-self heading path (e.g. ["Backend", "Redis", "Config"]). */
  path: string[];
}

export interface MarkdownStructure {
  frontmatter: MarkdownFrontmatter;
  codeFences: MarkdownCodeFence[];
  headings: HeadingNode[];
  /** Concatenated ##~###### headings + frontmatter semantic labels for BM25 `headings` column. */
  headingsText: string;
  /** Frontmatter-stripped body text for FTS indexing (with semantic summary prepended if present). */
  bodyForFts: string;
  /** O(log H) lookup of the active heading path at any original document char offset. */
  getHeadingPath(pos: number): string[];
}

export type AtomicBreakType =
  | "start"
  | "h1"
  | "h2"
  | "h3"
  | "h4"
  | "h5"
  | "h6"
  | "codeblock"
  | "hr"
  | "blank"
  | "sentence"
  | "list"
  | "newline"
  | "comma"
  | "hard";

export interface AtomicUnit {
  text: string;
  /** Character offset in the ORIGINAL document (including frontmatter). */
  pos: number;
  /** Exclusive end offset in the ORIGINAL document. */
  end: number;
  breakType: AtomicBreakType;
  /** Quality score for breaking immediately BEFORE this unit. */
  breakScore: number;
  /** Active heading path for this unit. */
  headingPath: string[];
  isHeading: boolean;
  headingLevel: number;
  isCodeBlock: boolean;
}

// =============================================================================
// Frontmatter Parsing
// =============================================================================

const FRONTMATTER_EXTENSIONS = new Set([".md", ".markdown", ".mdx"]);
const MAX_SEMANTIC_TAGS = 12;
const MAX_SEMANTIC_TAG_LEN = 48;

function isMarkdownLikePath(filepath?: string): boolean {
  if (!filepath) return true;
  const dot = filepath.lastIndexOf(".");
  if (dot < 0) return true;
  return FRONTMATTER_EXTENSIONS.has(filepath.slice(dot).toLowerCase());
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function collectShortStrings(value: unknown, out: string[], seen: Set<string>): void {
  if (out.length >= MAX_SEMANTIC_TAGS) return;
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed && trimmed.length <= MAX_SEMANTIC_TAG_LEN) {
      const key = trimmed.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        out.push(trimmed);
      }
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      if (out.length >= MAX_SEMANTIC_TAGS) break;
      if (typeof item === "string") {
        collectShortStrings(item, out, seen);
      }
    }
  }
}

function parseLeadingFrontmatter(content: string, filepath?: string): MarkdownFrontmatter {
  const empty: MarkdownFrontmatter = {
    bodyStartOffset: 0,
    tags: [],
    aliases: [],
    semanticSummary: "",
  };
  if (!content || !isMarkdownLikePath(filepath)) return empty;

  const bomOffset = content.charCodeAt(0) === 0xfeff ? 1 : 0;
  const sliced = bomOffset > 0 ? content.slice(bomOffset) : content;
  const openMatch = sliced.match(/^---[ \t]*\r?\n/);
  if (!openMatch) return empty;

  const yamlStart = openMatch[0].length;
  const closeMatch = sliced.slice(yamlStart).match(/^(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/m);
  if (!closeMatch || closeMatch.index === undefined) return empty;

  const rawYaml = sliced.slice(yamlStart, yamlStart + closeMatch.index);
  const bodyStartOffset = bomOffset + yamlStart + closeMatch.index + closeMatch[0].length;

  if (Buffer.byteLength(rawYaml, "utf-8") > METADATA_LIMITS.maxFrontmatterBytes) {
    return { ...empty, bodyStartOffset, raw: rawYaml };
  }

  let parsed: unknown;
  try {
    parsed = YAML.parse(rawYaml, { maxAliasCount: METADATA_LIMITS.maxYamlAliasCount });
  } catch {
    return { ...empty, bodyStartOffset, raw: rawYaml };
  }

  if (!isPlainObject(parsed)) {
    return { ...empty, bodyStartOffset, raw: rawYaml };
  }

  const title = typeof parsed["title"] === "string" && parsed["title"].trim()
    ? parsed["title"].trim()
    : undefined;

  const tags: string[] = [];
  const seenTags = new Set<string>();
  collectShortStrings(parsed["tags"], tags, seenTags);
  collectShortStrings(parsed["tag"], tags, seenTags);
  collectShortStrings(parsed["keywords"], tags, seenTags);
  collectShortStrings(parsed["categories"], tags, seenTags);
  collectShortStrings(parsed["category"], tags, seenTags);

  // Also inspect qmd.metadata string/array values (e.g. topics, domain)
  const qmdNs = parsed["qmd"];
  if (isPlainObject(qmdNs) && isPlainObject(qmdNs["metadata"])) {
    for (const [k, v] of Object.entries(qmdNs["metadata"])) {
      if (tags.length >= MAX_SEMANTIC_TAGS) break;
      if (k === "status" || k === "draft" || k === "date") continue;
      collectShortStrings(v, tags, seenTags);
    }
  }

  const aliases: string[] = [];
  const seenAliases = new Set<string>();
  collectShortStrings(parsed["aliases"], aliases, seenAliases);
  collectShortStrings(parsed["alias"], aliases, seenAliases);

  const summaryParts: string[] = [];
  if (tags.length > 0) summaryParts.push(`tags: ${tags.join(", ")}`);
  if (aliases.length > 0) summaryParts.push(`aliases: ${aliases.join(", ")}`);

  return {
    bodyStartOffset,
    raw: rawYaml,
    title,
    tags,
    aliases,
    semanticSummary: summaryParts.join(" | "),
  };
}

// =============================================================================
// Linear-Time Code Fence & Heading Scanner
// =============================================================================

// CommonMark §2.2 / §4.2 / §4.5: at most 3 leading ASCII spaces (a leading
// tab reaches column 4 and starts an indented code block, not a fence/heading).
const FENCE_OPEN_RE = /^ {0,3}(`{3,}|~{3,})/;
const FENCE_CLOSE_RE = /^ {0,3}(`{3,}|~{3,})[ \t]*$/;
const ATX_HEADING_RE = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$/;

function matchOpeningFence(lineText: string): { char: string; length: number } | null {
  const m = lineText.match(FENCE_OPEN_RE);
  if (!m) return null;
  const marker = m[1]!;
  const char = marker[0]!;
  const rest = lineText.slice(m[0].length);
  // CommonMark: backtick info strings cannot contain backticks
  if (char === "`" && rest.includes("`")) return null;
  return { char, length: marker.length };
}

function isClosingFence(lineText: string, openFenceChar: string, openFenceLen: number): boolean {
  // CommonMark §4.5: closing code fence may have at most 3 leading spaces and
  // only optional trailing spaces/tabs. 4-space indented lines stay inside fence.
  const m = lineText.match(FENCE_CLOSE_RE);
  if (!m) return false;
  const marker = m[1]!;
  return marker[0] === openFenceChar && marker.length >= openFenceLen;
}

interface LineSpan {
  start: number;
  /** End of line content excluding \r?\n. */
  contentEnd: number;
  /** End of line including trailing \r?\n. */
  end: number;
}

function scanLines(content: string, fromOffset: number): LineSpan[] {
  const lines: LineSpan[] = [];
  let pos = fromOffset;
  const len = content.length;
  while (pos < len) {
    const nl = content.indexOf("\n", pos);
    if (nl === -1) {
      const contentEnd = len > pos && content.charCodeAt(len - 1) === 13 ? len - 1 : len;
      lines.push({ start: pos, contentEnd, end: len });
      break;
    }
    const contentEnd = nl > pos && content.charCodeAt(nl - 1) === 13 ? nl - 1 : nl;
    lines.push({ start: pos, contentEnd, end: nl + 1 });
    pos = nl + 1;
  }
  return lines;
}

/**
 * Find all fenced code blocks (``` and ~~~), including a fence on line 0.
 */
export function findMarkdownCodeFences(content: string, fromOffset: number = 0): MarkdownCodeFence[] {
  const fences: MarkdownCodeFence[] = [];
  const lines = scanLines(content, fromOffset);
  let openFenceChar: string | null = null;
  let openFenceLen = 0;
  let fenceStart = 0;

  for (const line of lines) {
    const text = content.slice(line.start, line.contentEnd);
    if (openFenceChar === null) {
      const opened = matchOpeningFence(text);
      if (opened) {
        openFenceChar = opened.char;
        openFenceLen = opened.length;
        fenceStart = line.start;
      }
    } else if (isClosingFence(text, openFenceChar, openFenceLen)) {
      fences.push({ start: fenceStart, end: line.end });
      openFenceChar = null;
      openFenceLen = 0;
    }
  }

  if (openFenceChar !== null) {
    fences.push({ start: fenceStart, end: content.length });
  }

  return fences;
}

function lookupHeadingPath(headings: readonly HeadingNode[], pos: number): string[] {
  if (headings.length === 0) return [];
  let lo = 0;
  let hi = headings.length - 1;
  let best = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (headings[mid]!.pos <= pos) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best >= 0 ? headings[best]!.path : [];
}

/**
 * Parse a Markdown document in a single linear scan.
 */
export function parseMarkdownStructure(content: string, filepath?: string): MarkdownStructure {
  const frontmatter = parseLeadingFrontmatter(content, filepath);
  const lines = scanLines(content, frontmatter.bodyStartOffset);
  const codeFences: MarkdownCodeFence[] = [];
  const headings: HeadingNode[] = [];
  const subHeadingTexts: string[] = [];

  let openFenceChar: string | null = null;
  let openFenceLen = 0;
  let fenceStart = 0;

  // Stack of active headings for ancestor path tracking
  const stack: { level: number; text: string }[] = [];

  for (const line of lines) {
    const text = content.slice(line.start, line.contentEnd);

    if (openFenceChar !== null) {
      if (isClosingFence(text, openFenceChar, openFenceLen)) {
        codeFences.push({ start: fenceStart, end: line.end });
        openFenceChar = null;
        openFenceLen = 0;
      }
      continue;
    }

    const opened = matchOpeningFence(text);
    if (opened) {
      openFenceChar = opened.char;
      openFenceLen = opened.length;
      fenceStart = line.start;
      continue;
    }

    const headingMatch = text.match(ATX_HEADING_RE);
    if (headingMatch) {
      const level = headingMatch[1]!.length;
      // CommonMark §4.2: optional closing sequence of `#` must be preceded by whitespace
      // (or constitute the entire heading), so `## C#` keeps its `#`.
      const headingText = (headingMatch[2] ?? "").replace(/(?:^|[ \t]+)#+[ \t]*$/, "").trim();
      if (headingText) {
        while (stack.length > 0 && stack[stack.length - 1]!.level >= level) {
          stack.pop();
        }
        stack.push({ level, text: headingText });
        const path = stack.map(h => h.text);
        headings.push({
          level,
          text: headingText,
          pos: line.start,
          end: line.end,
          path,
        });
        if (level >= 2) {
          subHeadingTexts.push(headingText);
        }
      }
    }
  }

  if (openFenceChar !== null) {
    codeFences.push({ start: fenceStart, end: content.length });
  }

  // Combine ##~###### headings with frontmatter semantic tags/aliases for BM25 `headings` column
  const headingColumnParts: string[] = [...subHeadingTexts];
  if (frontmatter.tags.length > 0) headingColumnParts.push(frontmatter.tags.join(" "));
  if (frontmatter.aliases.length > 0) headingColumnParts.push(frontmatter.aliases.join(" "));
  const headingsText = headingColumnParts.join("\n");

  // Body for FTS: strip YAML frontmatter syntax noise; preserve semantic labels if present
  const strippedBody = frontmatter.bodyStartOffset > 0
    ? content.slice(frontmatter.bodyStartOffset)
    : content;
  const bodyForFts = frontmatter.semanticSummary
    ? `${frontmatter.semanticSummary}\n${strippedBody}`
    : strippedBody;

  return {
    frontmatter,
    codeFences,
    headings,
    headingsText,
    bodyForFts,
    getHeadingPath: (pos: number) => lookupHeadingPath(headings, pos),
  };
}

// =============================================================================
// Chunk Header Formatting
// =============================================================================

const DEFAULT_MAX_HEADER_CHARS = 120;

function stripLeadingHeadingMarkup(line: string): string {
  return line.replace(/^ {0,3}#{1,6}[ \t]+/, "").replace(/[ \t]+#+[ \t]*$/, "").trim();
}

/**
 * Format a chunk's structural header (`DocTitle > H2 > H3 [tag1, tag2]`).
 *
 * - Deduplicates `docTitle` against `headingPath[0]`.
 * - Avoids echoing the leaf heading if the chunk itself opens with that heading.
 * - Truncates deep paths to `DocTitle > ... > Parent > Leaf` when over budget.
 */
export function formatChunkHeader(
  docTitle: string | undefined,
  headingPath: readonly string[],
  tags: readonly string[] = [],
  chunkText: string = "",
  maxChars: number = DEFAULT_MAX_HEADER_CHARS,
): string {
  const parts: string[] = [];
  const cleanTitle = docTitle?.trim() || "";
  if (cleanTitle) parts.push(cleanTitle);

  for (const seg of headingPath) {
    const trimmed = seg.trim();
    if (!trimmed) continue;
    if (parts.length > 0 && parts[parts.length - 1]!.toLowerCase() === trimmed.toLowerCase()) {
      continue;
    }
    parts.push(trimmed);
  }

  // If the chunk begins verbatim with the leaf heading line and we have parent
  // context, drop the redundant leaf from the header.
  if (parts.length > 1 && chunkText) {
    const firstNonEmptyLine = chunkText.split(/\r?\n/).find(l => l.trim().length > 0) ?? "";
    if (/^ {0,3}#{1,6}[ \t]+/.test(firstNonEmptyLine)) {
      const lineHeading = stripLeadingHeadingMarkup(firstNonEmptyLine);
      if (lineHeading.toLowerCase() === parts[parts.length - 1]!.toLowerCase()) {
        parts.pop();
      }
    }
  }

  const tagSuffix = tags.length > 0 ? ` [${tags.slice(0, 6).join(", ")}]` : "";
  if (parts.length === 0) return tagSuffix.trim();

  let pathStr = parts.join(" > ");
  if (pathStr.length + tagSuffix.length > maxChars && parts.length > 3) {
    // Keep document title + "..." + last two heading levels
    const compact = [parts[0]!, "...", parts[parts.length - 2]!, parts[parts.length - 1]!];
    pathStr = compact.join(" > ");
  }

  const combined = `${pathStr}${tagSuffix}`;
  if (combined.length <= maxChars) return combined;

  // Still over maxChars: drop tags first, then trim path from the middle/end
  if (pathStr.length <= maxChars) return pathStr;
  return `${pathStr.slice(0, Math.max(16, maxChars - 3)).trimEnd()}...`;
}

// =============================================================================
// Atomic Unit Splitting (Phase 2)
// =============================================================================

const HEADING_SCORES: readonly number[] = [0, 100, 90, 80, 70, 60, 50];
const HR_LINE_RE = /^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$/;
const LIST_LINE_RE = /^[ \t]*(?:[-*+]|\d+\.)[ \t]+/;
// Chinese and English sentence endings (matching through closing quote/bracket)
const SENTENCE_END_RE = /(?:[。！？；]+(?:[”’」』）】》"'])?|[.!?]+(?=\s|$))/g;
const COMMA_SPLIT_RE = /[，,、]+/g;
const MAX_SINGLE_SENTENCE_CHARS = 600;
const FALLBACK_SLICE_CHARS = 120;

function isSurrogateSplit(text: string, pos: number): boolean {
  if (pos <= 0 || pos >= text.length) return false;
  const hi = text.charCodeAt(pos - 1);
  const lo = text.charCodeAt(pos);
  return hi >= 0xd800 && hi <= 0xdbff && lo >= 0xdc00 && lo <= 0xdfff;
}

function splitLongSpanByCommaOrChars(
  text: string,
  basePos: number,
  initialBreakType: AtomicBreakType,
  initialBreakScore: number,
  headingPath: string[],
  out: AtomicUnit[],
): void {
  if (text.length <= MAX_SINGLE_SENTENCE_CHARS) {
    out.push({
      text,
      pos: basePos,
      end: basePos + text.length,
      breakType: initialBreakType,
      breakScore: initialBreakScore,
      headingPath,
      isHeading: false,
      headingLevel: 0,
      isCodeBlock: false,
    });
    return;
  }

  // Try splitting on Chinese/ASCII commas first
  const cuts: { offset: number; type: AtomicBreakType; score: number }[] = [
    { offset: 0, type: initialBreakType, score: initialBreakScore },
  ];
  COMMA_SPLIT_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  let lastCut = 0;
  while ((m = COMMA_SPLIT_RE.exec(text)) !== null) {
    const endIdx = m.index + m[0].length;
    if (endIdx < text.length && endIdx - lastCut >= 40) {
      cuts.push({ offset: endIdx, type: "comma", score: 1 });
      lastCut = endIdx;
    }
  }

  for (let i = 0; i < cuts.length; i++) {
    const start = cuts[i]!.offset;
    const end = i + 1 < cuts.length ? cuts[i + 1]!.offset : text.length;
    const seg = text.slice(start, end);
    if (seg.length <= MAX_SINGLE_SENTENCE_CHARS) {
      out.push({
        text: seg,
        pos: basePos + start,
        end: basePos + end,
        breakType: cuts[i]!.type,
        breakScore: cuts[i]!.score,
        headingPath,
        isHeading: false,
        headingLevel: 0,
        isCodeBlock: false,
      });
    } else {
      // Surrogate-safe fixed-stride fallback for pathological unbroken strings
      let cursor = 0;
      let first = true;
      while (cursor < seg.length) {
        let next = Math.min(cursor + FALLBACK_SLICE_CHARS, seg.length);
        if (next < seg.length) {
          // Prefer snapping to nearby trailing whitespace to avoid mid-word splits
          const wsSearchStart = Math.max(cursor + Math.floor(FALLBACK_SLICE_CHARS * 0.6), next - 24);
          const lastSpace = seg.lastIndexOf(" ", next - 1);
          if (lastSpace >= wsSearchStart) {
            next = lastSpace + 1;
          }
          if (next < seg.length && isSurrogateSplit(seg, next)) {
            next = next - 1 > cursor ? next - 1 : next + 1;
          }
        }
        out.push({
          text: seg.slice(cursor, next),
          pos: basePos + start + cursor,
          end: basePos + start + next,
          breakType: first ? cuts[i]!.type : "hard",
          breakScore: first ? cuts[i]!.score : 0.5,
          headingPath,
          isHeading: false,
          headingLevel: 0,
          isCodeBlock: false,
        });
        cursor = next;
        first = false;
      }
    }
  }
}

function splitParagraphLineIntoSentenceUnits(
  lineText: string,
  basePos: number,
  initialBreakType: AtomicBreakType,
  initialBreakScore: number,
  headingPath: string[],
  out: AtomicUnit[],
): void {
  SENTENCE_END_RE.lastIndex = 0;
  let lastIdx = 0;
  let m: RegExpExecArray | null;
  let first = true;

  while ((m = SENTENCE_END_RE.exec(lineText)) !== null) {
    let endIdx = m.index + m[0].length;
    // Include trailing spaces on the same line with the finished sentence
    while (endIdx < lineText.length && (lineText[endIdx] === " " || lineText[endIdx] === "\t")) {
      endIdx++;
    }
    if (endIdx <= lastIdx) continue;
    const piece = lineText.slice(lastIdx, endIdx);
    splitLongSpanByCommaOrChars(
      piece,
      basePos + lastIdx,
      first ? initialBreakType : "sentence",
      first ? initialBreakScore : 8,
      headingPath,
      out,
    );
    lastIdx = endIdx;
    first = false;
  }

  if (lastIdx < lineText.length) {
    const tail = lineText.slice(lastIdx);
    splitLongSpanByCommaOrChars(
      tail,
      basePos + lastIdx,
      first ? initialBreakType : "sentence",
      first ? initialBreakScore : 8,
      headingPath,
      out,
    );
  }
}

/**
 * Split a Markdown document (after frontmatter) into atomic semantic units.
 *
 * Concatenating all unit `.text` fields reproduces `content.slice(bodyStartOffset)`
 * losslessly, and every unit's `.pos` / `.end` maps directly to original file
 * character coordinates.
 */
export function splitMarkdownAtomicUnits(
  structure: MarkdownStructure,
  content: string,
): AtomicUnit[] {
  const bodyStart = structure.frontmatter.bodyStartOffset;
  if (bodyStart >= content.length) return [];
  if (content.slice(bodyStart).trim().length === 0) return [];

  const units: AtomicUnit[] = [];
  const headingByPos = new Map<number, HeadingNode>();
  for (const h of structure.headings) {
    headingByPos.set(h.pos, h);
  }

  const fences = structure.codeFences;
  let fenceIdx = 0;
  const lines = scanLines(content, bodyStart);
  let i = 0;
  let pendingBlank = false;

  while (i < lines.length) {
    const line = lines[i]!;

    // Advance fence cursor past earlier fences
    while (fenceIdx < fences.length && fences[fenceIdx]!.end <= line.start) {
      fenceIdx++;
    }
    const activeFence = fences[fenceIdx];

    // 1. Entire fenced code block as one atomic unit
    if (activeFence && line.start >= activeFence.start && line.start < activeFence.end) {
      const fenceEnd = activeFence.end;
      const text = content.slice(activeFence.start, fenceEnd);
      units.push({
        text,
        pos: activeFence.start,
        end: fenceEnd,
        breakType: units.length === 0 ? "start" : "codeblock",
        breakScore: units.length === 0 ? 100 : 80,
        headingPath: structure.getHeadingPath(activeFence.start),
        isHeading: false,
        headingLevel: 0,
        isCodeBlock: true,
      });
      pendingBlank = false;
      while (i < lines.length && lines[i]!.start < fenceEnd) i++;
      continue;
    }

    const rawLine = content.slice(line.start, line.end);
    const trimmed = content.slice(line.start, line.contentEnd).trim();

    // 2. Blank lines: attach to previous unit if any, and mark next unit with blank break (score 20)
    if (trimmed.length === 0) {
      if (units.length > 0) {
        const prev = units[units.length - 1]!;
        prev.text += rawLine;
        prev.end = line.end;
      } else {
        units.push({
          text: rawLine,
          pos: line.start,
          end: line.end,
          breakType: "start",
          breakScore: 100,
          headingPath: structure.getHeadingPath(line.start),
          isHeading: false,
          headingLevel: 0,
          isCodeBlock: false,
        });
      }
      pendingBlank = true;
      i++;
      continue;
    }

    // 3. ATX Heading line
    const heading = headingByPos.get(line.start);
    if (heading) {
      const score = HEADING_SCORES[heading.level] ?? 50;
      const breakType = `h${heading.level}` as AtomicBreakType;
      units.push({
        text: rawLine,
        pos: line.start,
        end: line.end,
        breakType: units.length === 0 ? "start" : breakType,
        breakScore: units.length === 0 ? 100 : score,
        headingPath: heading.path,
        isHeading: true,
        headingLevel: heading.level,
        isCodeBlock: false,
      });
      pendingBlank = false;
      i++;
      continue;
    }

    // 4. Horizontal rule
    if (HR_LINE_RE.test(trimmed)) {
      units.push({
        text: rawLine,
        pos: line.start,
        end: line.end,
        breakType: units.length === 0 ? "start" : "hr",
        breakScore: units.length === 0 ? 100 : 60,
        headingPath: structure.getHeadingPath(line.start),
        isHeading: false,
        headingLevel: 0,
        isCodeBlock: false,
      });
      pendingBlank = false;
      i++;
      continue;
    }

    // 5. Regular paragraph / list line — split internally on Chinese & English sentence boundaries
    const isList = LIST_LINE_RE.test(content.slice(line.start, line.contentEnd));
    let breakType: AtomicBreakType = "newline";
    let breakScore = 1;
    if (units.length === 0) {
      breakType = "start";
      breakScore = 100;
    } else if (pendingBlank) {
      breakType = "blank";
      breakScore = 20;
    } else if (isList) {
      breakType = "list";
      breakScore = 5;
    }

    splitParagraphLineIntoSentenceUnits(
      rawLine,
      line.start,
      breakType,
      breakScore,
      structure.getHeadingPath(line.start),
      units,
    );
    pendingBlank = false;
    i++;
  }

  return units;
}
