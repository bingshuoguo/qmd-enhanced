/**
 * fts-query.ts — FTS5 query parser & pluggable BM25 scoring strategies.
 *
 * Architecture (Strategy Pattern):
 *   - `parseFTS5Query(query, dictInput?)` handles outer syntax (`"phrase"`,
 *     `-neg`, plain) and inner CJK/Latin boundary segmentation:
 *       * Pure English / Latin terms preserve 100% existing behavior (separator
 *         compound phrases, >=3 char prefix `*`, English stopwords, contractions).
 *       * Chinese Han segments use `jieba.cut()` on the store's isolated dict
 *         snapshot + Chinese stopword filtering (with all-stopword fallback),
 *         NEVER append `*`, and cap pasted long queries at 16 priority terms.
 *       * Multi-word quoted Chinese phrases use a generous `NEAR(..., span)`
 *         proportional to word count (`max(4, k * 4)`) so `cut_for_search`
 *         subwords never cause false misses, paired with exact ordered phrase
 *         verification (and exact exclusion for negated multi-word CJK phrases).
 *   - Two explicit scoring strategies in `executeFtsScoring()`:
 *       * `LatinSoftMsmStrategy` (`!hasCjkToken`): 100% existing English Soft-MSM.
 *       * `CjkCovBoostStrategy` (`hasCjkToken`): OR Top-200 + smooth `cov_boost`
 *         (alpha = 0.55), plus exact ordered phrase filtering when quoted CJK
 *         phrases or negated CJK phrases are present.
 *   - 4-column BM25 weights: `bm25(documents_fts, 1.5, 4.0, 2.5, 1.0)`.
 */

import {
  tokenizeHanQuery,
  type TokenizeDictInput,
} from "../core/zh-tokenizer.js";
import {
  containsCjk,
  containsHan,
  isZhStopWord,
  normalizeFullwidthAlnum,
  splitHanSegments,
} from "../core/text.js";

// =============================================================================
// Constants
// =============================================================================

export const FTS_BM25_WEIGHTS_SQL = "bm25(documents_fts, 1.5, 4.0, 2.5, 1.0)";

const MIN_FTS_PREFIX_LENGTH = 3;
const MAX_CJK_POSITIVE_TERMS = 16;

export const FTS_SOFT_MSM_POOL_LIMIT = 200;
const FTS_SOFT_MSM_MISS_PENALTY = 0.45;
const FTS_SOFT_MSM_LEN_BASE = 0.4;
const FTS_SOFT_MSM_LEN_WEIGHT = 0.6;
const CJK_COV_BOOST_ALPHA = 0.55;
// Upper bound on extra BM25 re-score queries issued for candidates that failed
// an exact quoted-phrase check. Without it one search could fan out into up to
// FTS_SOFT_MSM_POOL_LIMIT extra SQL queries (one per distinct matched-term
// subset). Candidates whose subset falls beyond the cap are dropped, the same
// treatment as candidates that do not re-match their verified terms.
const MAX_EXACT_PHRASE_RESCORE_QUERIES = 8;

const FTS5_SEPARATOR_RUN = /[^\p{L}\p{N}'_]+/u;
// Only run expensive NFD + combining-mark stripping when accented Latin / combining marks are present
// (avoids running NFD on every CJK character across 200 candidate documents per query).
const DIACRITIC_CANDIDATE_PATTERN = /[\u00C0-\u024F\u1E00-\u1EFF\u0300-\u036F]/;
const KANA_HANGUL_RUN_PATTERN = /[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;

/**
 * High-frequency English function words omitted from positive AND chains when
 * content terms remain. Kept separate from INTENT_STOP_WORDS so content words
 * like "notes", "search", "find", "show", and "get" remain searchable.
 */
export const FTS_STOP_WORDS: ReadonlySet<string> = new Set([
  "a", "i",
  "am", "an", "as", "at", "be", "by", "do", "he", "if",
  "in", "is", "it", "me", "my", "no", "of", "on", "or", "so",
  "to", "up", "us", "we",
  "all", "and", "any", "are", "but", "can", "did", "for",
  "has", "her", "him", "his", "how", "its", "let", "may", "not",
  "our", "out", "the", "too", "was", "who", "why", "you",
  "about", "also", "does", "from", "have", "into", "more",
  "some", "that", "them", "this", "what", "when", "where",
  "which", "will", "with", "your",
]);

// =============================================================================
// Types
// =============================================================================

export interface ParsedFTS5Token {
  ftsTerm: string;
  /** Sanitized lowercase text used for coverage matching. */
  sanitizedText: string;
  /** For CJK quoted phrases, ordered parts verified against normalized doc text. */
  phraseParts?: string[];
  /** Exact normalized quoted phrase regex pattern source (when ordered phrase match required). */
  exactPhrasePattern?: RegExp;
  len: number;
  isPhrase: boolean;
  isPrefix: boolean;
  isCjk: boolean;
  isHan: boolean;
}

export interface ParsedFTS5Query {
  positive: ParsedFTS5Token[];
  rawPositiveTerms: string[];
  negative: string[];
  /** Multi-word negated CJK phrases post-filtered against normalized document text. */
  negativePhrasePatterns: RegExp[];
  usedStopwordFallback: boolean;
  hasCjkToken: boolean;
}

export interface FtsSearchMeta {
  relaxed: boolean;
  queryTermCount: number;
  hasCjkToken: boolean;
}

export interface RawFtsCandidateRow {
  filepath: string;
  display_path: string;
  title: string;
  body: string;
  hash: string;
  bm25_score: number;
  metadata_json: string | null;
}

export interface ScoredFtsRow<TRow extends RawFtsCandidateRow = RawFtsCandidateRow> {
  row: TRow;
  score: number;
  rankScore: number;
  matchedCount?: number;
}

export interface FtsStrategyResult<TRow extends RawFtsCandidateRow = RawFtsCandidateRow> {
  rows: ScoredFtsRow<TRow>[];
  meta: FtsSearchMeta;
}

// =============================================================================
// Term Sanitization & Query Parsing
// =============================================================================

export function sanitizeFTS5Term(term: string): string {
  return term.replace(/[^\p{L}\p{N}'_]/gu, "").toLowerCase();
}

export function splitFTS5CompoundTerm(term: string): string[] {
  return term.split(FTS5_SEPARATOR_RUN).map(p => sanitizeFTS5Term(p)).filter(Boolean);
}

function shouldUsePrefixMatch(term: string): boolean {
  if (FTS_STOP_WORDS.has(term)) return false;
  if (term.includes("'")) return false;
  const segments = term.includes("_") ? term.split("_").filter(Boolean) : [term];
  const lastSegment = segments[segments.length - 1] ?? "";
  return lastSegment.length >= MIN_FTS_PREFIX_LENGTH && !FTS_STOP_WORDS.has(lastSegment);
}

function stripDiacriticsLower(text: string): string {
  const lower = text.toLowerCase();
  if (!DIACRITIC_CANDIDATE_PATTERN.test(lower)) return lower;
  return lower.normalize("NFD").replace(/\p{Mn}+/gu, "");
}

function spaceKanaHangul(text: string): string {
  return text.replace(KANA_HANGUL_RUN_PATTERN, run => ` ${Array.from(run).join(" ")} `);
}

function sanitizeNonHanPhrase(phrase: string): string {
  return spaceKanaHangul(normalizeFullwidthAlnum(phrase))
    .split(/\s+/)
    .flatMap(t => splitFTS5CompoundTerm(t))
    .join(" ");
}

export function attachFtsNegatives(expr: string, negative: readonly string[]): string {
  let result = expr;
  for (const neg of negative) {
    result = `${result} NOT ${neg}`;
  }
  return result;
}

export function normalizeBm25Score(bm25Score: number): number {
  return Math.abs(bm25Score) / (1 + Math.abs(bm25Score));
}

export function compareFilepaths(a: { filepath: string }, b: { filepath: string }): number {
  return a.filepath < b.filepath ? -1 : a.filepath > b.filepath ? 1 : 0;
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Compile an exact ordered regex for a CJK/mixed phrase that allows optional
 * whitespace/separators between segmented tokens (so `"中华人民共和国 南京市长江大桥"`
 * matches both spaced and unspaced verbatim text in exact order).
 */
function compileExactOrderedPhraseRegex(phrase: string): RegExp | undefined {
  const pieces = stripDiacriticsLower(normalizeFullwidthAlnum(phrase))
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
  if (pieces.length === 0) return undefined;
  return new RegExp(pieces.map(escapeRegExp).join("[^\\p{L}\\p{N}]*"), "u");
}

function capLongCjkTokens(tokens: ParsedFTS5Token[]): ParsedFTS5Token[] {
  if (tokens.length <= MAX_CJK_POSITIVE_TERMS) return tokens;
  const ranked = tokens.map((tok, idx) => {
    let priority = tok.len;
    if (tok.isPhrase) priority += 20;
    if (!tok.isCjk) priority += 10;
    return { tok, idx, priority };
  });
  ranked.sort((a, b) => b.priority - a.priority || a.idx - b.idx);
  const keepIndices = new Set(ranked.slice(0, MAX_CJK_POSITIVE_TERMS).map(r => r.idx));
  return tokens.filter((_, idx) => keepIndices.has(idx));
}

export function parseFTS5Query(query: string, dictInput?: TokenizeDictInput): ParsedFTS5Query {
  const unfilteredPositive: ParsedFTS5Token[] = [];
  const filteredPositive: ParsedFTS5Token[] = [];
  const negative: string[] = [];
  const negativePhrasePatterns: RegExp[] = [];

  const pushTerm = (
    ftsTerm: string,
    sanitizedText: string,
    len: number,
    negated: boolean,
    isStopWord: boolean,
    isPhrase: boolean,
    isCjk: boolean,
    isHan: boolean,
    phraseParts?: string[],
    exactPhrasePattern?: RegExp,
  ) => {
    if (negated) {
      negative.push(ftsTerm);
      return;
    }
    const tok: ParsedFTS5Token = {
      ftsTerm,
      sanitizedText,
      ...(phraseParts ? { phraseParts } : {}),
      ...(exactPhrasePattern ? { exactPhrasePattern } : {}),
      len: Math.max(1, len),
      isPhrase,
      isPrefix: ftsTerm.endsWith("*"),
      isCjk,
      isHan,
    };
    unfilteredPositive.push(tok);
    if (!isStopWord) {
      filteredPositive.push(tok);
    }
  };

  const pushNonHanPlain = (rawTerm: string, negated: boolean) => {
    if (containsCjk(rawTerm)) {
      const sanitized = sanitizeNonHanPhrase(rawTerm);
      if (sanitized) {
        const displayLen = Array.from(rawTerm.replace(/[^\p{L}\p{N}]+/gu, "")).length || sanitized.length;
        pushTerm(`"${sanitized}"`, sanitized, displayLen, negated, false, true, true, false);
      }
      return;
    }

    const parts = splitFTS5CompoundTerm(rawTerm);
    if (parts.length === 0) return;
    if (parts.length > 1) {
      const joined = parts.join(" ");
      pushTerm(`"${joined}"`, joined, joined.length, negated, false, true, false, false);
    } else {
      const single = parts[0]!;
      const ftsTerm = shouldUsePrefixMatch(single) ? `"${single}"*` : `"${single}"`;
      pushTerm(ftsTerm, single, single.length, negated, FTS_STOP_WORDS.has(single), false, false, false);
    }
  };

  /** FTS tokens of a phrase containing Han: jieba words for Han runs, sanitized words otherwise. */
  const hanPhraseTokens = (phrase: string): string[] => {
    const tokens: string[] = [];
    for (const seg of splitHanSegments(phrase)) {
      if (!seg.isHan) {
        tokens.push(...sanitizeNonHanPhrase(seg.text).split(/\s+/).filter(Boolean));
        continue;
      }
      for (const word of tokenizeHanQuery(seg.text, dictInput)) {
        const clean = sanitizeFTS5Term(word);
        if (clean) tokens.push(clean);
      }
    }
    return tokens;
  };

  const buildCjkQuotedPhrase = (phrase: string, negated: boolean) => {
    if (!containsHan(phrase)) {
      const sanitized = sanitizeNonHanPhrase(phrase);
      if (sanitized) {
        const displayLen = Array.from(phrase.replace(/\s+/g, "")).length;
        pushTerm(`"${sanitized}"`, sanitized, displayLen, negated, false, true, true, false);
      }
      return;
    }

    const phraseTokens = hanPhraseTokens(phrase);
    if (phraseTokens.length === 0) return;
    const displayLen = Array.from(phrase.replace(/\s+/g, "")).length;
    const exactRegex = compileExactOrderedPhraseRegex(phrase);

    if (phraseTokens.length === 1) {
      const single = phraseTokens[0]!;
      pushTerm(`"${single}"`, single, displayLen, negated, false, true, true, true, phraseTokens, exactRegex);
      return;
    }

    if (negated) {
      // Multi-word negated CJK phrases are post-filtered against normalized doc
      // text so `cut_for_search` subword offsets never cause an exclusion miss.
      if (exactRegex) negativePhrasePatterns.push(exactRegex);
      return;
    }

    // Generous NEAR span scaled by token count so `cut_for_search` subwords inside
    // compound Chinese words never overflow the span; exact order is verified in JS.
    const nearSpan = Math.max(4, phraseTokens.length * 4);
    const nearExpr = `NEAR(${phraseTokens.map(t => `"${t}"`).join(" ")}, ${nearSpan})`;
    pushTerm(nearExpr, phraseTokens.join(" "), displayLen, false, false, true, true, true, phraseTokens, exactRegex);
  };

  const pushQuotedPhrase = (phrase: string, negated: boolean) => {
    if (phrase.length === 0) return;
    if (containsCjk(phrase)) {
      buildCjkQuotedPhrase(phrase, negated);
      return;
    }
    const sanitized = sanitizeNonHanPhrase(phrase);
    if (sanitized) {
      pushTerm(`"${sanitized}"`, sanitized, sanitized.length, negated, false, true, false, false);
    }
  };

  /** Unquoted Han-containing term: one token per jieba word; non-Han pieces go through pushNonHanPlain. */
  const pushHanSegments = (term: string) => {
    for (const seg of splitHanSegments(term)) {
      if (!seg.isHan) {
        for (const piece of seg.text.split(/\s+/).filter(Boolean)) pushNonHanPlain(piece, false);
        continue;
      }
      for (const word of tokenizeHanQuery(seg.text, dictInput)) {
        const clean = sanitizeFTS5Term(word);
        if (!clean) continue;
        const charLen = Array.from(clean).length;
        pushTerm(`"${clean}"`, clean, charLen, false, isZhStopWord(clean), false, true, true);
      }
    }
  };

  const pushPlainTerm = (term: string, negated: boolean) => {
    if (!containsHan(term)) {
      pushNonHanPlain(term, negated);
      return;
    }
    // A negated Han term is excluded as a whole phrase, not word by word.
    if (negated) {
      buildCjkQuotedPhrase(term, true);
      return;
    }
    pushHanSegments(term);
  };

  let i = 0;
  const s = query.trim();

  while (i < s.length) {
    while (i < s.length && /\s/.test(s[i]!)) i++;
    if (i >= s.length) break;

    const negated = s[i] === "-";
    if (negated) i++;

    if (s[i] === '"') {
      const start = i + 1;
      i++;
      while (i < s.length && s[i] !== '"') i++;
      const phrase = s.slice(start, i).trim();
      i++; // skip closing quote
      pushQuotedPhrase(phrase, negated);
    } else {
      const start = i;
      while (i < s.length && !/[\s"]/.test(s[i]!)) i++;
      pushPlainTerm(s.slice(start, i), negated);
    }
  }

  const usedStopwordFallback = filteredPositive.length === 0 && unfilteredPositive.length > 0;
  const chosen = usedStopwordFallback ? unfilteredPositive : filteredPositive;
  const rawPositiveTerms = chosen.map(t => t.ftsTerm);

  const seen = new Set<string>();
  let positive = chosen.filter(t => {
    if (seen.has(t.ftsTerm)) return false;
    seen.add(t.ftsTerm);
    return true;
  });

  const hasCjkToken = positive.some(t => t.isCjk);
  if (hasCjkToken && positive.length > MAX_CJK_POSITIVE_TERMS) {
    positive = capLongCjkTokens(positive);
  }

  return { positive, rawPositiveTerms, negative, negativePhrasePatterns, usedStopwordFallback, hasCjkToken };
}

export function buildFTS5Query(query: string, dictInput?: TokenizeDictInput): string | null {
  const parsed = parseFTS5Query(query, dictInput);
  if (parsed.rawPositiveTerms.length === 0) return null;
  return attachFtsNegatives(parsed.rawPositiveTerms.join(" AND "), parsed.negative);
}

// =============================================================================
// Coverage Matchers & Pluggable Scoring Strategies
// =============================================================================

interface TokenMatcher {
  test: (textNorm: string) => boolean;
  len: number;
}

function compileLatinMatcher(token: ParsedFTS5Token): TokenMatcher {
  const parts = stripDiacriticsLower(token.sanitizedText)
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
  if (parts.length === 0) return { test: () => false, len: token.len };
  const body = parts.map(escapeRegExp).join("[^\\p{L}\\p{N}]+");
  const pat = token.isPrefix && !token.isPhrase
    ? new RegExp(`(?:^|[^\\p{L}\\p{N}])${body}`, "u")
    : new RegExp(`(?:^|[^\\p{L}\\p{N}])${body}(?:$|[^\\p{L}\\p{N}])`, "u");
  return { test: (textNorm: string) => pat.test(textNorm), len: token.len };
}

function compileCjkCovMatchers(tokens: readonly ParsedFTS5Token[]): TokenMatcher[] {
  return tokens.map(token => {
    if (token.isHan) {
      if (token.isPhrase && token.exactPhrasePattern) {
        const rx = token.exactPhrasePattern;
        return {
          test: (textNorm: string) => rx.test(textNorm),
          len: token.len,
        };
      }
      const needle = token.sanitizedText;
      return {
        test: (textNorm: string) => textNorm.includes(needle),
        len: token.len,
      };
    }
    if (token.isCjk) {
      const compact = token.sanitizedText.replace(/\s+/g, "");
      return {
        test: (textNorm: string) => compact.length > 0 && textNorm.includes(compact),
        len: token.len,
      };
    }
    return compileLatinMatcher(token);
  });
}

function normalizeCandidateText<TRow extends RawFtsCandidateRow>(
  row: TRow,
  getFullBody?: (row: TRow) => string,
): string {
  const body = getFullBody ? getFullBody(row) : row.body;
  return stripDiacriticsLower(
    normalizeFullwidthAlnum(`${row.display_path}\n${row.title}\n${body}`),
  );
}

function matchesAnyNegativePhrase(textNorm: string, patterns: readonly RegExp[]): boolean {
  for (const rx of patterns) {
    if (rx.test(textNorm)) return true;
  }
  return false;
}

export interface FtsExecutionRunner<TRow extends RawFtsCandidateRow> {
  runRaw(ftsQuery: string, limit: number): TRow[];
  /**
   * Optional uncapped full-body loader used only when exact phrase or negative
   * phrase verification runs on a document whose display body was truncated.
   */
  getFullBody?: (row: TRow) => string;
}

interface FtsScoringStrategy {
  execute<TRow extends RawFtsCandidateRow>(
    parsed: ParsedFTS5Query,
    limit: number,
    runner: FtsExecutionRunner<TRow>,
  ): FtsStrategyResult<TRow>;
}

/**
 * English / Latin strategy: 100% preserves existing QMD Soft-MSM rules so
 * English benchmarks and tests have zero regressions.
 */
const LatinSoftMsmStrategy: FtsScoringStrategy = {
  execute<TRow extends RawFtsCandidateRow>(
    parsed: ParsedFTS5Query,
    limit: number,
    runner: FtsExecutionRunner<TRow>,
  ): FtsStrategyResult<TRow> {
    const n = parsed.positive.length;
    const hasNegPhrases = parsed.negativePhrasePatterns.length > 0;
    const filterNeg = (rows: TRow[]): TRow[] => {
      if (!hasNegPhrases) return rows;
      return rows.filter(row => !matchesAnyNegativePhrase(normalizeCandidateText(row, runner.getFullBody), parsed.negativePhrasePatterns));
    };

    if (n === 1 || parsed.usedStopwordFallback) {
      const ftsQuery = attachFtsNegatives(parsed.positive.map(t => t.ftsTerm).join(" AND "), parsed.negative);
      const fetchLimit = hasNegPhrases ? Math.max(FTS_SOFT_MSM_POOL_LIMIT, limit) : limit;
      const rows = filterNeg(runner.runRaw(ftsQuery, fetchLimit)).slice(0, limit);
      return {
        rows: rows.map(row => ({
          row,
          rankScore: Math.abs(row.bm25_score),
          score: normalizeBm25Score(row.bm25_score),
        })),
        meta: { relaxed: false, queryTermCount: n, hasCjkToken: false },
      };
    }

    if (n === 2) {
      const andQuery = attachFtsNegatives(parsed.positive.map(t => t.ftsTerm).join(" AND "), parsed.negative);
      const fetchLimit = hasNegPhrases ? Math.max(FTS_SOFT_MSM_POOL_LIMIT, limit) : limit;
      const andRows = filterNeg(runner.runRaw(andQuery, fetchLimit)).slice(0, limit);
      if (andRows.length > 0) {
        return {
          rows: andRows.map(row => ({
            row,
            rankScore: Math.abs(row.bm25_score),
            score: normalizeBm25Score(row.bm25_score),
          })),
          meta: { relaxed: false, queryTermCount: n, hasCjkToken: false },
        };
      }

      const orQuery = attachFtsNegatives(`(${parsed.positive.map(t => t.ftsTerm).join(" OR ")})`, parsed.negative);
      const orRows = filterNeg(runner.runRaw(orQuery, fetchLimit)).slice(0, limit);
      return {
        rows: orRows.map(row => ({
          row,
          rankScore: Math.abs(row.bm25_score) * FTS_SOFT_MSM_MISS_PENALTY,
          score: normalizeBm25Score(row.bm25_score * FTS_SOFT_MSM_MISS_PENALTY),
        })),
        meta: { relaxed: true, queryTermCount: n, hasCjkToken: false },
      };
    }

    const orQuery = attachFtsNegatives(`(${parsed.positive.map(t => t.ftsTerm).join(" OR ")})`, parsed.negative);
    const poolLimit = Math.max(FTS_SOFT_MSM_POOL_LIMIT, limit);
    const candidates = filterNeg(runner.runRaw(orQuery, poolLimit));
    if (candidates.length === 0) {
      return { rows: [], meta: { relaxed: true, queryTermCount: n, hasCjkToken: false } };
    }

    const matchers = parsed.positive.map(compileLatinMatcher);
    const mSoft = n <= 5 ? 2 : 3;
    let totalLen = 0;
    for (const m of matchers) totalLen += m.len;

    const rescored = candidates.map(row => {
      const textNorm = stripDiacriticsLower(`${row.display_path}\n${row.title}\n${row.body}`);
      let matchedCount = 0;
      let matchedLen = 0;
      for (const m of matchers) {
        if (m.test(textNorm)) {
          matchedCount++;
          matchedLen += m.len;
        }
      }
      const gate = matchedCount >= mSoft ? 1.0 : FTS_SOFT_MSM_MISS_PENALTY;
      const lenCoord = totalLen > 0 ? matchedLen / totalLen : 0;
      const rankScore = Math.abs(row.bm25_score) * gate * (FTS_SOFT_MSM_LEN_BASE + FTS_SOFT_MSM_LEN_WEIGHT * lenCoord);
      return {
        row,
        filepath: row.filepath,
        matchedCount,
        rankScore,
        score: normalizeBm25Score(rankScore),
      };
    });

    rescored.sort((a, b) => b.rankScore - a.rankScore || compareFilepaths(a, b));
    const top = rescored.slice(0, limit);
    return {
      rows: top,
      meta: {
        relaxed: (top[0]?.matchedCount ?? 0) < n,
        queryTermCount: n,
        hasCjkToken: false,
      },
    };
  },
};

/**
 * CJK / mixed-language strategy:
 *   - n === 1 or all-stopword fallback: exact match (with ordered phrase check
 *     for multi-word quoted CJK phrases and negative-phrase exclusion).
 *   - n >= 2 (including n === 2): broad OR Top-200 recall + smooth length-weighted
 *     `cov_boost` rerank (alpha = 0.55), with exact ordered verification for
 *     quoted CJK phrases and exact exclusion for negated CJK phrases.
 */
const CjkCovBoostStrategy: FtsScoringStrategy = {
  execute<TRow extends RawFtsCandidateRow>(
    parsed: ParsedFTS5Query,
    limit: number,
    runner: FtsExecutionRunner<TRow>,
  ): FtsStrategyResult<TRow> {
    const n = parsed.positive.length;
    const hasNegPhrases = parsed.negativePhrasePatterns.length > 0;

    if (n === 1 || parsed.usedStopwordFallback) {
      const ftsQuery = attachFtsNegatives(parsed.positive.map(t => t.ftsTerm).join(" AND "), parsed.negative);
      const exactPhraseChecks = parsed.positive
        .map(t => t.exactPhrasePattern)
        .filter((rx): rx is RegExp => Boolean(rx));
      const needsPostFilter = hasNegPhrases || exactPhraseChecks.length > 0;
      const fetchLimit = needsPostFilter ? Math.max(FTS_SOFT_MSM_POOL_LIMIT, limit) : limit;
      let rows = runner.runRaw(ftsQuery, fetchLimit);
      if (needsPostFilter) {
        rows = rows.filter(row => {
          const textNorm = normalizeCandidateText(row, runner.getFullBody);
          if (hasNegPhrases && matchesAnyNegativePhrase(textNorm, parsed.negativePhrasePatterns)) {
            return false;
          }
          for (const rx of exactPhraseChecks) {
            if (!rx.test(textNorm)) return false;
          }
          return true;
        });
      }
      const sliced = rows.slice(0, limit);
      return {
        rows: sliced.map(row => ({
          row,
          rankScore: Math.abs(row.bm25_score),
          score: normalizeBm25Score(row.bm25_score),
        })),
        meta: { relaxed: false, queryTermCount: n, hasCjkToken: true },
      };
    }

    const orQuery = attachFtsNegatives(`(${parsed.positive.map(t => t.ftsTerm).join(" OR ")})`, parsed.negative);
    const poolLimit = Math.max(FTS_SOFT_MSM_POOL_LIMIT, limit);
    const rawCandidates = runner.runRaw(orQuery, poolLimit);
    if (rawCandidates.length === 0) {
      return { rows: [], meta: { relaxed: true, queryTermCount: n, hasCjkToken: true } };
    }

    const matchers = compileCjkCovMatchers(parsed.positive);
    const exactPhraseIndices: number[] = [];
    for (let i = 0; i < parsed.positive.length; i++) {
      if (parsed.positive[i]!.exactPhrasePattern) {
        exactPhraseIndices.push(i);
      }
    }
    const hasExactPhraseTerms = exactPhraseIndices.length > 0;
    let totalLen = 0;
    for (const m of matchers) totalLen += m.len;

    interface PendingCandidate {
      row: TRow;
      filepath: string;
      matchedCount: number;
      matchedLen: number;
      matchedIndices: number[];
      failedExactPhrase: boolean;
    }

    const pending: PendingCandidate[] = [];
    const subsetQueriesNeeded = new Map<string, number[]>();

    for (const row of rawCandidates) {
      const textNorm = normalizeCandidateText(row, (hasNegPhrases || hasExactPhraseTerms) ? runner.getFullBody : undefined);
      if (hasNegPhrases && matchesAnyNegativePhrase(textNorm, parsed.negativePhrasePatterns)) {
        continue;
      }
      let matchedCount = 0;
      let matchedLen = 0;
      const matchedIndices: number[] = [];
      for (let i = 0; i < matchers.length; i++) {
        if (matchers[i]!.test(textNorm)) {
          matchedCount++;
          matchedLen += matchers[i]!.len;
          matchedIndices.push(i);
        }
      }
      if (hasExactPhraseTerms && matchedCount === 0) {
        // Candidate only matched via an unordered NEAR false positive; drop it.
        continue;
      }
      let failedExactPhrase = false;
      if (hasExactPhraseTerms) {
        for (const idx of exactPhraseIndices) {
          if (!matchedIndices.includes(idx)) {
            failedExactPhrase = true;
            break;
          }
        }
      }
      if (failedExactPhrase && matchedIndices.length > 0) {
        const subsetKey = matchedIndices.join(",");
        if (!subsetQueriesNeeded.has(subsetKey) && subsetQueriesNeeded.size < MAX_EXACT_PHRASE_RESCORE_QUERIES) {
          subsetQueriesNeeded.set(subsetKey, matchedIndices);
        }
      }
      pending.push({
        row,
        filepath: row.filepath,
        matchedCount,
        matchedLen,
        matchedIndices,
        failedExactPhrase,
      });
    }

    // For candidates that failed an exact quoted phrase check (e.g. an out-of-order
    // NEAR match), re-score BM25 against ONLY their verified matching terms so the
    // rejected NEAR clause contributes zero BM25 weight.
    const cleanBm25BySubset = new Map<string, Map<string, number>>();
    for (const [subsetKey, indices] of subsetQueriesNeeded) {
      const terms = indices.map(i => parsed.positive[i]!.ftsTerm);
      const expr = terms.length === 1 ? terms[0]! : `(${terms.join(" OR ")})`;
      const subsetFtsQuery = attachFtsNegatives(expr, parsed.negative);
      const cleanRows = runner.runRaw(subsetFtsQuery, poolLimit);
      const scoreMap = new Map<string, number>();
      for (const r of cleanRows) {
        scoreMap.set(r.filepath, Math.abs(r.bm25_score));
      }
      cleanBm25BySubset.set(subsetKey, scoreMap);
    }

    const rescored: {
      row: TRow;
      filepath: string;
      matchedCount: number;
      rankScore: number;
      score: number;
    }[] = [];

    for (const item of pending) {
      let baseBm25 = Math.abs(item.row.bm25_score);
      if (item.failedExactPhrase) {
        const subsetKey = item.matchedIndices.join(",");
        const cleanScore = cleanBm25BySubset.get(subsetKey)?.get(item.filepath);
        if (cleanScore === undefined) {
          // Document did not actually match any verified term in FTS5, or its
          // subset was past MAX_EXACT_PHRASE_RESCORE_QUERIES.
          continue;
        }
        baseBm25 = cleanScore;
      }
      const lenCoord = totalLen > 0 ? item.matchedLen / totalLen : 0;
      const boost = CJK_COV_BOOST_ALPHA + (1 - CJK_COV_BOOST_ALPHA) * lenCoord;
      const rankScore = baseBm25 * boost;
      rescored.push({
        row: item.row,
        filepath: item.filepath,
        matchedCount: item.matchedCount,
        rankScore,
        score: normalizeBm25Score(rankScore),
      });
    }

    rescored.sort((a, b) => b.rankScore - a.rankScore || compareFilepaths(a, b));
    const top = rescored.slice(0, limit);
    return {
      rows: top,
      meta: {
        relaxed: (top[0]?.matchedCount ?? 0) < n,
        queryTermCount: n,
        hasCjkToken: true,
      },
    };
  },
};

export function executeFtsScoring<TRow extends RawFtsCandidateRow>(
  parsed: ParsedFTS5Query,
  limit: number,
  runner: FtsExecutionRunner<TRow>,
): FtsStrategyResult<TRow> {
  const strategy = parsed.hasCjkToken ? CjkCovBoostStrategy : LatinSoftMsmStrategy;
  return strategy.execute(parsed, limit, runner);
}
