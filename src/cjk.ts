/**
 * cjk.ts — Unified Chinese / CJK lexical analysis & query term extraction.
 *
 * Design:
 * - Isolated, lazy synchronous WASM instances over `jieba-wasm` (pure WASM,
 *   zero native compilation, identical results on Node.js and Bun).
 *   Pure-English workspaces never instantiate any WASM module (zero startup cost).
 * - Each distinct dictionary snapshot (`dictHash`) gets its own clean
 *   `WebAssembly.Instance` in a bounded LRU cache (max 4 instances), so:
 *     * Unsetting or replacing `zh_dict` never leaks previously added words;
 *     * Multiple Store instances with different `zh_dict` configs in the same
 *       process are 100% isolated (no shared mutable global dictionary state).
 * - User dictionary reads are strictly bounded to regular files <= 4 MiB using
 *   `O_NONBLOCK` + `fstatSync` + chunked `readSync` (safe against FIFOs,
 *   device nodes like `/dev/zero`, symlinks to special files, and giant files).
 */

import { createHash } from "node:crypto";
import { closeSync, constants, fstatSync, openSync, readSync } from "node:fs";
import { createRequire } from "node:module";

// =============================================================================
// Constants & Script Detection
// =============================================================================

export const JIEBA_WASM_SIGNATURE_VERSION = "2.4";
export const FTS_SCHEMA_VERSION = "v2";
export const MAX_ZH_DICT_BYTES = 4 * 1024 * 1024; // 4 MiB hard cap

const MAX_CACHED_SEGMENTERS = 4;

const HAN_CHAR_PATTERN = /\p{Script=Han}/u;
const HAN_SEGMENT_PATTERN = /(\p{Script=Han}+)/gu;
const CJK_CHAR_PATTERN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
const KANA_HANGUL_RUN_PATTERN = /[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;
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

/**
 * Built-in technical terms injected into jieba on initialization so common
 * engineering, AI, database, and knowledge-base compounds are not over-split.
 */
export const BUILTIN_ZH_TECH_TERMS: readonly string[] = [
  // Search, IR & AI
  "向量检索", "全文检索", "混合检索", "语义搜索", "语义检索", "倒排索引", "正排索引",
  "词法分析", "中文分词", "分词器", "停用词", "停用词表", "词干提取", "前缀匹配",
  "短语匹配", "近似匹配", "余弦相似度", "点积", "欧氏距离", "召回率", "准确率",
  "精确率", "重排模型", "精排", "粗排", "多路召回", "分数融合", "知识库", "知识图谱",
  "大模型", "语言模型", "嵌入模型", "向量模型", "向量库", "向量数据库", "微调",
  "提示词", "上下文窗口", "注意力机制", "词向量", "文本切块", "语义切块", "文档切块",
  "幻觉", "检索增强", "智能体", "工作流", "工具调用", "流式输出", "量化模型",
  // Databases & Storage
  "关系数据库", "时序数据库", "图数据库", "列式存储", "行式存储", "聚簇索引",
  "联合索引", "覆盖索引", "回表", "慢查询", "执行计划", "查询优化器", "事务隔离",
  "隔离级别", "脏读", "幻读", "不可重复读", "乐观锁", "悲观锁", "行级锁", "表级锁",
  "死锁", "读写分离", "分库分表", "主从复制", "数据一致性", "最终一致性", "强一致性",
  "持久化", "预写日志", "检查点", "快照隔离", "多版本并发控制", "冷热分离",
  "索引重建", "原子重建", "影子表", "触发器", "存储过程", "连接池", "长连接",
  // Caching & Distributed Systems
  "缓存穿透", "缓存击穿", "缓存雪崩", "布隆过滤器", "本地缓存", "分布式缓存",
  "缓存一致性", "双写一致性", "淘汰策略", "分布式锁", "分布式事务", "幂等性",
  "服务发现", "服务注册", "服务治理", "微服务", "单体架构", "事件驱动", "消息队列",
  "死信队列", "延迟队列", "削峰填谷", "消费组", "顺序消费", "重复消费", "消息积压",
  "负载均衡", "反向代理", "限流", "熔断", "降级", "重试机制", "超时控制",
  "背压", "心跳检测", "选主", "脑裂", "一致性哈希", "分片", "副本集",
  // Engineering, Frontend, Backend & DevOps
  "架构设计", "架构评审", "技术方案", "设计文档", "需求评审", "代码评审", "代码重构",
  "单元测试", "集成测试", "回归测试", "压力测试", "基准测试", "性能剖析", "性能调优",
  "内存泄漏", "内存溢出", "垃圾回收", "线程池", "协程", "事件循环", "异步编程",
  "回调函数", "并发安全", "线程安全", "竞态条件", "原子操作", "无锁队列",
  "前端组件", "状态管理", "虚拟列表", "服务端渲染", "静态生成", "打包构建", "热更新",
  "路由守卫", "响应式设计", "跨站脚本", "跨域请求", "鉴权", "身份认证", "权限控制",
  "访问控制", "密钥管理", "对称加密", "非对称加密", "数字签名", "哈希冲突",
  "容器编排", "镜像构建", "持续集成", "持续部署", "灰度发布", "蓝绿部署", "金丝雀发布",
  "可观测性", "链路追踪", "指标监控", "日志聚合", "告警规则", "故障排查", "根因分析",
  "复盘报告", "应急响应", "容量规划", "高可用", "容灾", "多活架构",
  // Markdown & Documentation
  "代码块", "标题层级", "标题路径", "目录结构", "元数据", "前置元数据", "摘要提取",
  "双向链接", "笔记系统", "配置文件", "环境变量", "命令行", "子命令", "工作目录",
  "绝对路径", "相对路径", "符号链接", "文件监听", "增量同步", "全量同步",
];

// =============================================================================
// Public Script & Normalization Utilities
// =============================================================================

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

// =============================================================================
// Bounded Regular-File Dictionary Reader & Immutable Snapshot
// =============================================================================

export interface ParsedDictEntry {
  word: string;
  freq?: number;
  tag?: string;
}

export interface ZhDictSnapshot {
  dictPath: string | undefined;
  dictHash: string;
  entries: readonly ParsedDictEntry[];
}

export interface DictReadResult {
  content: string;
  rejectedReason?: string;
}

/**
 * Safely read a user dictionary file with strict regular-file and byte-cap
 * guards (`O_NONBLOCK` + `fstatSync` + bounded `readSync`), preventing hangs
 * on FIFOs/pipes/devices (`/dev/zero`) or OOM on huge files.
 */
export function readBoundedRegularDictFile(dictPath: string): DictReadResult {
  const nonBlockFlag = typeof constants.O_NONBLOCK === "number" ? constants.O_NONBLOCK : 0;
  let fd: number | null = null;
  try {
    fd = openSync(dictPath, constants.O_RDONLY | nonBlockFlag);
    const stat = fstatSync(fd);
    if (!stat.isFile()) {
      return { content: "", rejectedReason: `zh_dict path is not a regular file: ${dictPath}` };
    }
    if (stat.size > MAX_ZH_DICT_BYTES) {
      return {
        content: "",
        rejectedReason: `zh_dict file exceeds ${MAX_ZH_DICT_BYTES} bytes (${stat.size} bytes): ${dictPath}`,
      };
    }

    const chunks: Buffer[] = [];
    let totalBytes = 0;
    const bufSize = Math.min(65536, Math.max(4096, stat.size || 4096));
    const buf = Buffer.allocUnsafe(bufSize);

    for (;;) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      totalBytes += n;
      if (totalBytes > MAX_ZH_DICT_BYTES) {
        return {
          content: "",
          rejectedReason: `zh_dict file exceeded ${MAX_ZH_DICT_BYTES} bytes while reading: ${dictPath}`,
        };
      }
      chunks.push(Buffer.from(buf.subarray(0, n)));
    }

    return { content: Buffer.concat(chunks, totalBytes).toString("utf-8") };
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === "ENOENT") {
      return { content: "" };
    }
    return {
      content: "",
      rejectedReason: `zh_dict could not be read (${err instanceof Error ? err.message : String(err)})`,
    };
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd);
      } catch {
        // ignore
      }
    }
  }
}

export function resolveZhDictPath(explicitPath?: string): string | undefined {
  // Explicit per-store path takes precedence when passed; otherwise fall back
  // to QMD_ZH_DICT_PATH environment variable (process-level override).
  const candidate = explicitPath !== undefined
    ? explicitPath.trim()
    : (process.env.QMD_ZH_DICT_PATH?.trim() ?? "");
  return candidate || undefined;
}

export function parseUserDictEntries(raw: string): ParsedDictEntry[] {
  const entries: ParsedDictEntry[] = [];
  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    const word = parts[0];
    if (!word) continue;
    let freq: number | undefined;
    let tag: string | undefined;
    if (parts[1] !== undefined) {
      const parsedFreq = Number(parts[1]);
      if (Number.isFinite(parsedFreq) && parsedFreq >= 0) {
        freq = Math.floor(parsedFreq);
        tag = parts[2];
      } else {
        tag = parts[1];
      }
    }
    entries.push({ word, freq, tag });
  }
  return entries;
}

let _builtinHashCache: string | null = null;

function hashDictContent(userRaw: string): string {
  if (!userRaw && _builtinHashCache) return _builtinHashCache;
  const hasher = createHash("sha256");
  hasher.update("builtin:\n");
  for (const term of BUILTIN_ZH_TECH_TERMS) {
    hasher.update(term);
    hasher.update("\n");
  }
  if (userRaw) {
    hasher.update("user:\n");
    hasher.update(userRaw);
  }
  const digest = hasher.digest("hex").slice(0, 8);
  if (!userRaw) _builtinHashCache = digest;
  return digest;
}

export function getBuiltinZhDictSnapshot(): ZhDictSnapshot {
  return {
    dictPath: undefined,
    dictHash: hashDictContent(""),
    entries: [],
  };
}

/**
 * Serialize a published dictionary snapshot for atomic persistence in
 * `store_config` alongside `fts_tokenizer_signature`.
 */
export function serializeZhDictSnapshot(snapshot: ZhDictSnapshot): string {
  return JSON.stringify({
    dictHash: snapshot.dictHash,
    entries: snapshot.entries,
  });
}

/**
 * Deserialize a previously published dictionary snapshot from `store_config`.
 * Returns `null` if missing or malformed.
 */
export function deserializeZhDictSnapshot(raw: string | undefined | null): ZhDictSnapshot | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as { dictHash?: unknown; entries?: unknown };
    if (typeof parsed.dictHash !== "string" || !Array.isArray(parsed.entries)) {
      return null;
    }
    const entries: ParsedDictEntry[] = [];
    for (const item of parsed.entries) {
      if (!item || typeof item !== "object") continue;
      const obj = item as { word?: unknown; freq?: unknown; tag?: unknown };
      if (typeof obj.word !== "string" || !obj.word) continue;
      entries.push({
        word: obj.word,
        ...(typeof obj.freq === "number" && Number.isFinite(obj.freq) ? { freq: obj.freq } : {}),
        ...(typeof obj.tag === "string" ? { tag: obj.tag } : {}),
      });
    }
    return {
      dictPath: undefined,
      dictHash: parsed.dictHash,
      entries,
    };
  } catch {
    return null;
  }
}

/**
 * Capture a single immutable dictionary snapshot (content + parsed entries +
 * deterministic hash) so a full rebuild or query uses one consistent snapshot
 * even if the file changes on disk concurrently.
 */
export function captureZhDictSnapshot(explicitDictPath?: string): ZhDictSnapshot {
  const dictPath = resolveZhDictPath(explicitDictPath);
  if (!dictPath) {
    return getBuiltinZhDictSnapshot();
  }
  const read = readBoundedRegularDictFile(dictPath);
  if (read.rejectedReason) {
    console.warn(`QMD Warning: ${read.rejectedReason}`);
  }
  const userRaw = read.content;
  return {
    dictPath,
    dictHash: hashDictContent(userRaw),
    entries: userRaw ? parseUserDictEntries(userRaw) : [],
  };
}

/**
 * Compute deterministic 8-char SHA-256 hash of built-in + active user dictionary.
 */
export function getZhDictHash(explicitDictPath?: string): string {
  return captureZhDictSnapshot(explicitDictPath).dictHash;
}

/**
 * Build the persisted FTS tokenizer & schema signature stored in `store_config`.
 */
export function formatFtsTokenizerSignature(contentlessDelete: boolean, dictHash: string): string {
  return `${FTS_SCHEMA_VERSION}:jieba-wasm@${JIEBA_WASM_SIGNATURE_VERSION}:cols=4:cl=${contentlessDelete ? 1 : 0}:dict=${dictHash}`;
}

export function getFtsTokenizerSignature(
  contentlessDelete: boolean,
  explicitDictPath?: string,
): string {
  return formatFtsTokenizerSignature(contentlessDelete, getZhDictHash(explicitDictPath));
}

// =============================================================================
// Isolated, Dictionary-Keyed Lazy WASM Segmenter Cache (LRU)
// =============================================================================

export interface CjkSegmenter {
  cut(text: string): string[];
  cutForSearch(text: string): string[];
  addWord(word: string, freq?: number, tag?: string): void;
}

interface JiebaWasmModule {
  cut(text: string, hmm?: boolean | null): string[];
  cut_for_search(text: string, hmm?: boolean | null): string[];
  add_word(word: string, freq?: number | null, tag?: string | null): number;
}

const DEFAULT_CUSTOM_WORD_FREQ = 20_000;
const cjsRequire = createRequire(import.meta.url);

// Map from `dictHash` -> isolated WebAssembly Jieba segmenter (LRU ordered).
const _segmenterByHash = new Map<string, CjkSegmenter>();
let _overrideSegmenter: CjkSegmenter | null = null;

function createIsolatedJiebaWasmSegmenter(entries: readonly ParsedDictEntry[]): CjkSegmenter {
  // Evict the CJS cache entry so each distinct dictionary hash gets a fresh,
  // isolated WebAssembly.Instance (jieba-rs keeps a module-global Jieba static
  // that only supports add_word, never remove_word).
  const resolved = cjsRequire.resolve("jieba-wasm");
  delete cjsRequire.cache[resolved];
  const mod = cjsRequire(resolved) as JiebaWasmModule;

  const seg: CjkSegmenter = {
    cut: (text: string) => mod.cut(text, true),
    cutForSearch: (text: string) => mod.cut_for_search(text, true),
    addWord: (word: string, freq?: number, tag?: string) => {
      mod.add_word(word, freq ?? DEFAULT_CUSTOM_WORD_FREQ, tag ?? null);
    },
  };

  for (const term of BUILTIN_ZH_TECH_TERMS) {
    seg.addWord(term, DEFAULT_CUSTOM_WORD_FREQ);
  }
  for (const entry of entries) {
    seg.addWord(entry.word, entry.freq ?? DEFAULT_CUSTOM_WORD_FREQ, entry.tag);
  }
  return seg;
}

function getSegmenterForSnapshot(snapshot: ZhDictSnapshot): CjkSegmenter {
  if (_overrideSegmenter) return _overrideSegmenter;

  const existing = _segmenterByHash.get(snapshot.dictHash);
  if (existing) {
    // Refresh LRU order
    _segmenterByHash.delete(snapshot.dictHash);
    _segmenterByHash.set(snapshot.dictHash, existing);
    return existing;
  }

  const created = createIsolatedJiebaWasmSegmenter(snapshot.entries);
  _segmenterByHash.set(snapshot.dictHash, created);
  if (_segmenterByHash.size > MAX_CACHED_SEGMENTERS) {
    const oldestKey = _segmenterByHash.keys().next().value;
    if (oldestKey !== undefined) {
      _segmenterByHash.delete(oldestKey);
    }
  }
  return created;
}

export type TokenizeDictInput = string | ZhDictSnapshot | undefined;

function toSnapshot(dictInput?: TokenizeDictInput): ZhDictSnapshot {
  if (dictInput && typeof dictInput === "object") {
    return dictInput;
  }
  return captureZhDictSnapshot(dictInput);
}

/** Eagerly warm up the WASM segmenter (optional; lazy init handles cold calls). */
export function initCjkTokenizer(dictInput?: TokenizeDictInput): void {
  getSegmenterForSnapshot(toSnapshot(dictInput));
}

/** @internal Replace segmenter in unit tests. Pass null to restore default. */
export function _setCjkSegmenterForTesting(segmenter: CjkSegmenter | null): void {
  _overrideSegmenter = segmenter;
}

// =============================================================================
// Index & Query Tokenization Pipelines
// =============================================================================

/**
 * Segment text for FTS5 indexing (`documents_fts`).
 *
 * - Pure non-CJK text: only fullwidth ASCII normalization, returning original
 *   English / code identifiers untouched for `porter unicode61`.
 * - Text with Han characters: splits into Han vs non-Han segments; Han segments
 *   are indexed via `jieba.cut_for_search()` on the snapshot's isolated WASM
 *   instance; non-Han segments preserve Latin/numbers verbatim and keep
 *   character-spacing for Japanese Kana / Korean Hangul.
 */
export function tokenizeForIndex(text: string, dictInput?: TokenizeDictInput): string {
  if (!text) return "";
  const normalized = normalizeFullwidthAlnum(text);
  if (!containsCjk(normalized)) return normalized;

  if (!containsHan(normalized)) {
    return normalized.replace(KANA_HANGUL_RUN_PATTERN, run => ` ${Array.from(run).join(" ")} `);
  }

  const seg = getSegmenterForSnapshot(toSnapshot(dictInput));
  const parts = normalized.split(HAN_SEGMENT_PATTERN);
  const out: string[] = [];

  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    if (i % 2 === 1) {
      const tokens = seg.cutForSearch(part).filter(t => t.trim().length > 0);
      if (tokens.length > 0) {
        out.push(` ${tokens.join(" ")} `);
      }
    } else {
      out.push(part.replace(KANA_HANGUL_RUN_PATTERN, run => ` ${Array.from(run).join(" ")} `));
    }
  }

  return out.join("");
}

/**
 * Segment a contiguous Chinese Han query run using jieba accurate mode (`cut`).
 */
export function tokenizeHanQuery(hanSegment: string, dictInput?: TokenizeDictInput): string[] {
  if (!hanSegment) return [];
  const seg = getSegmenterForSnapshot(toSnapshot(dictInput));
  return seg.cut(hanSegment).map(t => t.trim()).filter(Boolean);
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
 * Unified query term extractor used by `extractSnippet()` and Step 5 rerank
 * chunk selection. Extracts lowercase non-stopword terms across Chinese (via
 * jieba `cut`, preserving 2-char Chinese words!), Kana/Hangul, and Latin/numbers.
 */
export interface ExtractedQueryTerm {
  text: string;
  isCjk: boolean;
  /** Weight proportional to semantic specificity (character length). */
  weight: number;
}

const LATIN_STOP_WORDS_MINI: ReadonlySet<string> = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
  "has", "have", "how", "i", "in", "is", "it", "of", "on", "or", "that",
  "the", "this", "to", "was", "what", "when", "where", "which", "who",
  "why", "will", "with",
]);

export function extractQueryTerms(query: string, dictInput?: TokenizeDictInput): ExtractedQueryTerm[] {
  const normalized = normalizeFullwidthAlnum(query).trim();
  if (!normalized) return [];

  const snapshot = containsHan(normalized) ? toSnapshot(dictInput) : undefined;
  const unfiltered: ExtractedQueryTerm[] = [];
  const filtered: ExtractedQueryTerm[] = [];
  const seenFiltered = new Set<string>();
  const seenUnfiltered = new Set<string>();

  const push = (raw: string, isCjk: boolean, isStop: boolean) => {
    const text = raw.toLowerCase();
    if (!text) return;
    const len = Array.from(text).length;
    const item: ExtractedQueryTerm = { text, isCjk, weight: Math.max(1, len) };
    if (!seenUnfiltered.has(text)) {
      seenUnfiltered.add(text);
      unfiltered.push(item);
    }
    if (!isStop && !seenFiltered.has(text)) {
      seenFiltered.add(text);
      filtered.push(item);
    }
  };

  for (const seg of splitHanSegments(normalized)) {
    if (seg.isHan) {
      for (const word of tokenizeHanQuery(seg.text, snapshot)) {
        push(word, true, ZH_STOP_WORDS.has(word));
      }
    } else {
      const rawPieces = seg.text.split(/[\s"'`()[\]{}<>,.;:!?！？。，、；：]+/).filter(Boolean);
      for (const piece of rawPieces) {
        if (containsCjk(piece)) {
          push(piece, true, false);
          continue;
        }
        const cleaned = piece.replace(/^[^\p{L}\p{N}_-]+|[^\p{L}\p{N}_-]+$/gu, "").toLowerCase();
        if (!cleaned) continue;
        const positive = cleaned.startsWith("-") ? cleaned.slice(1) : cleaned;
        if (!positive) continue;
        push(positive, false, LATIN_STOP_WORDS_MINI.has(positive) || positive.length < 2);
      }
    }
  }

  return filtered.length > 0 ? filtered : unfiltered;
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
