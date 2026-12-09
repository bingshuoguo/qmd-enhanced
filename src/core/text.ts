/**
 * Pure text utilities: CJK script detection, fullwidth normalization,
 * Chinese stopwords, and Han/non-Han segmentation. No dictionary or
 * segmenter state (see cjk.ts for the jieba tokenizer).
 */

const HAN_CHAR_PATTERN = /\p{Script=Han}/u;
export const HAN_SEGMENT_PATTERN = /(\p{Script=Han}+)/gu;
const CJK_CHAR_PATTERN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
export const KANA_HANGUL_RUN_PATTERN = /[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;
const FULLWIDTH_PATTERN = /[\uFF01-\uFF5E\u3000]/;
const FULLWIDTH_GLOBAL_PATTERN = /[\uFF01-\uFF5E\u3000]+/g;

/**
 * Curated Chinese function & question stopwords (~78 high-frequency words).
 * Filtered from positive FTS OR queries (with all-stopword fallback) to avoid
 * scanning huge posting lists and distorting coverage scores, while preserving
 * meaningful verbs, negations, and technical words.
 */
export const ZH_STOP_WORDS: ReadonlySet<string> = new Set([
  // Structural particles & auxiliaries
  "的", "了", "着", "过", "地", "得", "之", "所", "等", "等等",
  // Copula / existential / high-frequency light verbs
  "是", "在", "有", "为", "做", "作",
  // Conjunctions & prepositions
  "和", "与", "及", "以及", "或", "或者", "还是", "而", "并且", "并", "且",
  "把", "被", "给", "让", "对", "对于", "关于", "从", "向", "往", "到",
  "以", "于", "按", "按照", "根据", "因为", "所以", "但是", "但", "不过",
  "如果", "虽然", "虽", "尽管",
  // Adverbs & modal particles
  "就", "也", "都", "很", "更", "最", "挺", "太", "又", "再", "才", "已经", "正在",
  "吗", "呢", "吧", "啊", "呀", "么", "嘛", "啦", "哦",
  // Pronouns & demonstratives
  "我", "你", "他", "她", "它", "我们", "你们", "他们", "自己",
  "这", "那", "这个", "那个", "这些", "那些", "这样", "那样", "这里", "那里",
  "一", "一个", "一种", "一些", "一下",
  // Question words & conversational filler
  "什么", "怎么", "怎样", "怎么样", "如何", "为什么", "为何",
  "哪", "哪个", "哪些", "哪里", "哪儿", "谁", "多少", "几",
  "请问", "可以", "能否", "是否", "能不能", "好不好", "是不是",
]);

/** True when `text` contains any Han, Hiragana, Katakana, or Hangul character. */
export function containsCjk(text: string): boolean {
  return CJK_CHAR_PATTERN.test(text);
}

/** True when `text` contains any Chinese / Han ideograph. */
export function containsHan(text: string): boolean {
  return HAN_CHAR_PATTERN.test(text);
}

/**
 * Ratio of CJK characters among non-whitespace characters, in [0, 1].
 * Used by dynamic char/token estimation and corpus language detection.
 */
export function cjkCharRatio(text: string): number {
  let cjk = 0;
  let total = 0;
  for (const ch of text) {
    if (/\s/.test(ch)) continue;
    total++;
    if (CJK_CHAR_PATTERN.test(ch)) cjk++;
  }
  return total === 0 ? 0 : cjk / total;
}

/**
 * Normalize fullwidth ASCII letters, digits, symbols (`\uFF01-\uFF5E`) and
 * ideographic space (`\u3000`) to standard ASCII via NFKC.
 * Zero-allocation fast path when no fullwidth characters are present.
 */
export function normalizeFullwidthAlnum(text: string): string {
  if (!FULLWIDTH_PATTERN.test(text)) return text;
  return text.replace(FULLWIDTH_GLOBAL_PATTERN, run => run.normalize("NFKC"));
}

export function isZhStopWord(term: string): boolean {
  return ZH_STOP_WORDS.has(term);
}

/**
 * Split a string containing Han/non-Han characters into ordered typed segments.
 */
export interface ScriptSegment {
  text: string;
  isHan: boolean;
}

export function splitHanSegments(text: string): ScriptSegment[] {
  const normalized = normalizeFullwidthAlnum(text);
  if (!containsHan(normalized)) {
    return normalized ? [{ text: normalized, isHan: false }] : [];
  }
  const parts = normalized.split(HAN_SEGMENT_PATTERN);
  const segments: ScriptSegment[] = [];
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    segments.push({ text: part, isHan: i % 2 === 1 });
  }
  return segments;
}

/**
 * Detect whether a CJK/mixed query carries strong lexical exact-match signals
 * (ASCII identifiers, error codes like `DEC-0054`, numbers, camelCase/snake_case,
 * or quoted phrases). Used by Hybrid Convex fusion to nudge BM25 weight from
 * 0.15 up to 0.20 where lexical precision shines.
 */
export function hasIdentifierOrExactSignal(query: string): boolean {
  const normalized = normalizeFullwidthAlnum(query);
  if (/"[^"]+"/.test(normalized)) return true;
  if (/[A-Za-z][A-Za-z0-9_-]{1,}/.test(normalized)) return true;
  if (/\d{2,}/.test(normalized)) return true;
  return false;
}

/**
 * True if `pos` sits between a UTF-16 high surrogate (at pos-1) and a low
 * surrogate (at pos) — i.e. slicing at `pos` would split an astral-plane
 * character (emoji, etc.) into two unpaired surrogates.
 */
export function isSurrogateSplit(content: string, pos: number): boolean {
  if (pos <= 0 || pos >= content.length) return false;
  const high = content.charCodeAt(pos - 1);
  const low = content.charCodeAt(pos);
  return high >= 0xd800 && high <= 0xdbff && low >= 0xdc00 && low <= 0xdfff;
}

/**
 * Nudges `pos` off a surrogate-pair boundary so a slice ending or starting
 * at `pos` never contains an unpaired surrogate. Prefers retreating by one
 * code unit (excludes the pair from this slice, deferring it to the next
 * chunk); when that would violate forward progress (`pos - 1 <= floor`,
 * the caller-supplied lower bound, e.g. the previous chunk's start),
 * advances by one code unit instead (includes the whole pair in this
 * slice, slightly exceeding the caller's target width).
 *
 * Advancing is always safe: `isSurrogateSplit` only returns true
 * for `pos < content.length`, so `pos + 1 <= content.length`; and every
 * call site already guarantees `pos > floor` before calling this function,
 * so `pos + 1 > floor` too. This means a surrogate pair is never split —
 * unlike a plain "give up and leave pos unchanged" fallback, which would
 * let recursive re-chunking (e.g. chunkDocumentByTokens shrinking maxChars
 * toward 1 for astral-dense content) reproduce the exact bug this exists
 * to prevent.
 */
export function snapOffSurrogateBoundary(content: string, pos: number, floor: number): number {
  if (!isSurrogateSplit(content, pos)) return pos;
  const retreat = pos - 1;
  return retreat > floor ? retreat : pos + 1;
}

const ZH_CHARS_PER_TOKEN = 1.35;
const EN_CHARS_PER_TOKEN = 4.0;

/**
 * Estimate average characters per token using the Stage 0 empirical harmonic
 * formula: `1 / (r_cjk / 1.35 + (1 - r_cjk) / 4.0)`.
 */
export function estimateCharsPerToken(text: string): number {
  const r = cjkCharRatio(text);
  if (r <= 0) return EN_CHARS_PER_TOKEN;
  if (r >= 1) return ZH_CHARS_PER_TOKEN;
  return 1 / (r / ZH_CHARS_PER_TOKEN + (1 - r) / EN_CHARS_PER_TOKEN);
}
