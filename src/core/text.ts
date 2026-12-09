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
