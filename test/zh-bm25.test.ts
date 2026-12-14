/**
 * zh-bm25.test.ts — Phase 1 unit & integration tests for Chinese word-level BM25,
 * 4-column contentless_delete=1 FTS5 schema, headings boost, custom zh_dict,
 * CJK query parsing (NEAR / stopwords / cov_boost / 16-term cap), and extractSnippet.
 */

import { describe, test, expect, beforeAll, afterAll } from "vitest";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import YAML from "yaml";
import {
  extractQueryTerms,
  getFtsTokenizerSignature,
  readBoundedRegularDictFile,
  tokenizeForIndex,
  tokenizeHanQuery,
} from "../src/core/zh-tokenizer.js";
import { buildFTS5Query, parseFTS5Query } from "../src/retrieval/fts-query.js";
import {
  createStore,
} from "../src/store.js";
import type { CollectionConfig } from "../src/config/collections.js";
import { containsCjk, containsHan, normalizeFullwidthAlnum } from "../src/core/text.js";
import { extractSnippet } from "../src/retrieval/snippet.js";
import { insertContent, insertDocument } from "../src/storage/documents.js";
import { rebuildFTSForCjkNormalization } from "../src/storage/schema.js";
import { renameCollection, syncConfigToDb } from "../src/storage/collections.js";
import { inspectDocumentsFtsSchema, supportsContentlessDelete } from "../src/storage/fts-index.js";

let workDir: string;

beforeAll(async () => {
  workDir = await mkdtemp(join(tmpdir(), "qmd-zh-bm25-"));
  const cfgDir = join(workDir, "cfg");
  await import("node:fs/promises").then(fs => fs.mkdir(cfgDir, { recursive: true }));
  process.env.QMD_CONFIG_DIR = cfgDir;
  const empty: CollectionConfig = { collections: {} };
  await writeFile(join(cfgDir, "index.yml"), YAML.stringify(empty));
});

afterAll(async () => {
  delete process.env.QMD_CONFIG_DIR;
  await rm(workDir, { recursive: true, force: true });
});

function freshDb(name: string): string {
  return join(workDir, `${name}-${Date.now()}-${Math.random().toString(36).slice(2)}.sqlite`);
}

describe("src/cjk.ts — lexical analysis & normalization", () => {
  test("pure English text passes through untouched (preserves identifiers and paths)", () => {
    const english = "DEC-0054 src/lib/i18n.ts useCallback apply_secrets";
    expect(containsCjk(english)).toBe(false);
    expect(tokenizeForIndex(english)).toBe(english);
  });

  test("normalizes fullwidth ASCII alphanumerics and hyphens via NFKC", () => {
    expect(normalizeFullwidthAlnum("ＳＱＬｉｔｅ－ＢＭ２５　测试")).toBe("SQLite-BM25 测试");
    expect(containsHan("测试")).toBe(true);
    expect(containsHan("テスト")).toBe(false);
    expect(containsCjk("テスト")).toBe(true);
  });

  test("segments Chinese with cut_for_search while preserving adjacent English tokens", () => {
    const out = tokenizeForIndex("SQLite的BM25数据库索引优化和布隆过滤器");
    expect(out).toContain("SQLite");
    expect(out).toContain("BM25");
    expect(out).toContain("数据库");
    expect(out).toContain("索引");
    expect(out).toContain("优化");
    expect(out).toContain("布隆过滤器");
  });

  test("extractQueryTerms preserves 2-char Chinese words and strips Chinese stopwords", () => {
    const terms = extractQueryTerms("如何配置Redis的缓存穿透和限流策略？");
    const texts = terms.map(t => t.text);
    expect(texts).toContain("redis");
    expect(texts).toContain("配置");
    expect(texts).toContain("缓存穿透");
    expect(texts).toContain("限流");
    expect(texts).toContain("策略");
    expect(texts).not.toContain("如何");
    expect(texts).not.toContain("的");
    expect(texts).not.toContain("和");
  });
});

describe("src/fts-query.ts — CJK query parsing", () => {
  test("parses mixed Chinese/English query with negation and stopwords", () => {
    const parsed = parseFTS5Query("SQLite的BM25索引优化 -旧版");
    expect(parsed.hasCjkToken).toBe(true);
    expect(parsed.positive.map(t => t.ftsTerm)).toEqual([
      '"sqlite"*',
      '"bm25"*',
      '"索引"',
      '"优化"',
    ]);
    expect(parsed.negative).toEqual(['"旧版"']);
  });

  test("compiles multi-word Chinese quoted phrase to NEAR with scaled span", () => {
    const parsed = parseFTS5Query('"数据库索引" 优化');
    expect(parsed.positive[0]!.ftsTerm).toMatch(/^NEAR\("数据库" "索引", \d+\)$/);
    expect(parsed.positive[1]!.ftsTerm).toBe('"优化"');
  });

  test("caps pasted ultra-long CJK queries at 16 high-priority terms", () => {
    const longQuery = "分布式架构设计中如何通过缓存穿透防护、布隆过滤器、倒排索引、向量检索、连接池调优、主从复制、事务隔离、死锁排查、消息队列削峰填谷、限流熔断降级、链路追踪、容器编排、蓝绿部署、可观测性监控、容量规划与高可用容灾保障核心服务稳定运行";
    const parsed = parseFTS5Query(longQuery);
    expect(parsed.positive.length).toBeLessThanOrEqual(16);
    expect(parsed.positive.length).toBeGreaterThan(8);
  });

  test("recovers all-stopword Chinese query via stopword fallback", () => {
    const parsed = parseFTS5Query("如何怎么什么");
    expect(parsed.usedStopwordFallback).toBe(true);
    expect(parsed.positive.length).toBeGreaterThan(0);
    expect(buildFTS5Query("如何怎么什么")).not.toBeNull();
  });
});

describe("Phase 1 FTS5 integration — 4-column schema, cov_boost, headings, dict, rename", () => {
  test("creates 4-column contentless_delete=1 FTS5 table and supports DELETE + optimize", () => {
    const store = createStore(freshDb("schema"));
    try {
      const schema = inspectDocumentsFtsSchema(store.db);
      expect(schema.exists).toBe(true);
      expect(schema.columns).toEqual(["filepath", "title", "headings", "body"]);
      expect(schema.contentlessDelete).toBe(supportsContentlessDelete());
      expect(schema.signature).toBe(schema.expectedSignature);

      const now = new Date().toISOString();
      insertContent(store.db, "h1", "# 架构文档\n\n## 缓存穿透防护\n\n使用布隆过滤器拦截非法请求。", now);
      insertDocument(store.db, "notes", "arch.md", "架构文档", "h1", now, now);

      expect(store.searchFTS("布隆过滤器", 10)).toHaveLength(1);

      // DELETE and FTS5 optimize both succeed under contentless_delete=1
      store.db.prepare(`DELETE FROM documents WHERE path = 'arch.md'`).run();
      expect(store.searchFTS("布隆过滤器", 10)).toHaveLength(0);
      expect(() => store.db.exec(`INSERT INTO documents_fts(documents_fts) VALUES('optimize')`)).not.toThrow();
    } finally {
      store.close();
    }
  });

  test("natural Chinese queries (including n=2) use OR + cov_boost with zero false misses", () => {
    const store = createStore(freshDb("cov-boost"));
    try {
      const now = new Date().toISOString();
      insertContent(store.db, "h1", "# Redis 性能调优\n\n介绍如何排查缓存穿透与连接池瓶颈，优化高并发查询延迟。", now);
      insertContent(store.db, "h2", "# 数据库基础\n\n仅简要提及连接池的基本概念。", now);
      insertContent(store.db, "h3", "# 厨艺笔记\n\n红烧肉与番茄炒蛋的家常做法。", now);
      insertDocument(store.db, "docs", "redis.md", "Redis 性能调优", "h1", now, now);
      insertDocument(store.db, "docs", "db.md", "数据库基础", "h2", now, now);
      insertDocument(store.db, "docs", "cook.md", "厨艺笔记", "h3", now, now);

      // n=2 query where only one term exists in corpus: must NOT zero-hit (no hard AND)
      const twoTerm = store.searchFTS("布隆过滤器 缓存穿透", 10, "docs");
      expect(twoTerm.length).toBeGreaterThan(0);
      expect(twoTerm[0]!.displayPath).toBe("docs/redis.md");

      // Multi-term natural question: doc covering more content terms ranks #1
      const multi = store.searchFTS("如何优化缓存穿透和连接池延迟", 10, "docs");
      expect(multi.length).toBeGreaterThanOrEqual(2);
      expect(multi[0]!.displayPath).toBe("docs/redis.md");

      // Quoted phrase NEAR match + negation
      const phrased = store.searchFTS('"缓存穿透" -红烧肉', 10, "docs");
      expect(phrased.map(r => r.displayPath)).toEqual(["docs/redis.md"]);
    } finally {
      store.close();
    }
  });

  test("headings column boosts documents matching in ## subheadings over body-only mentions", () => {
    const store = createStore(freshDb("headings"));
    try {
      const now = new Date().toISOString();
      const filler = "这是一段用于平衡文档长度的背景描述文本，介绍日常系统维护流程与部署注意事项。".repeat(8);
      insertContent(store.db, "h-sub", `# 后端手册\n\n## 灰度发布策略\n\n${filler}\n灰度发布用于降低变更风险。`, now);
      insertContent(store.db, "h-body", `# 后端手册\n\n## 常规流程\n\n${filler}\n顺带提到一次灰度发布。`, now);
      insertDocument(store.db, "docs", "sub.md", "后端手册", "h-sub", now, now);
      insertDocument(store.db, "docs", "body.md", "后端手册", "h-body", now, now);

      const hits = store.searchFTS("灰度发布", 10, "docs");
      expect(hits).toHaveLength(2);
      expect(hits[0]!.displayPath).toBe("docs/sub.md");
    } finally {
      store.close();
    }
  });

  test("renameCollection refreshes 4-column FTS filepath without triggers", () => {
    const store = createStore(freshDb("rename"));
    try {
      const config: CollectionConfig = {
        collections: {
          oldcol: { path: workDir, pattern: "**/*.md" },
        },
      };
      syncConfigToDb(store.db, config);
      const now = new Date().toISOString();
      insertContent(store.db, "h1", "# 笔记\n\n关于倒排索引的设计。", now);
      insertDocument(store.db, "oldcol", "note.md", "笔记", "h1", now, now);

      renameCollection(store.db, "oldcol", "newcol");

      const hits = store.searchFTS("newcol 倒排索引", 10);
      expect(hits).toHaveLength(1);
      expect(hits[0]!.displayPath).toBe("newcol/note.md");
    } finally {
      store.close();
    }
  });

  test("custom zh_dict updates tokenizer signature and triggers automatic FTS rebuild", async () => {
    const dictPath = join(workDir, "custom-zh-dict.txt");
    await writeFile(dictPath, "# custom domain terms\n星穹检索引擎 50000 n\n");

    const dbPath = freshDb("zh-dict");
    const store = createStore(dbPath);
    try {
      const sigBefore = getFtsTokenizerSignature(supportsContentlessDelete());
      const now = new Date().toISOString();
      insertContent(store.db, "h1", "# 内部系统\n\n星穹检索引擎支持毫秒级检索。", now);
      insertDocument(store.db, "docs", "sys.md", "内部系统", "h1", now, now);

      syncConfigToDb(store.db, {
        zh_dict: dictPath,
        collections: { docs: { path: workDir, pattern: "**/*.md" } },
      });

      const schemaAfter = inspectDocumentsFtsSchema(store.db, dictPath);
      expect(schemaAfter.signature).not.toBe(sigBefore);
      expect(schemaAfter.signature).toBe(getFtsTokenizerSignature(supportsContentlessDelete(), dictPath));

      const hits = store.searchFTS("星穹检索引擎", 10, "docs");
      expect(hits).toHaveLength(1);
      expect(hits[0]!.displayPath).toBe("docs/sys.md");
    } finally {
      store.close();
    }
  });

  test("isolated jieba instances prevent cross-store pollution and cleanly drop removed custom words", async () => {
    const dictA = join(workDir, "dict-a.txt");
    await writeFile(dictA, "星辰超维索引 50000 n\n");

    const storeA = createStore(freshDb("store-a"));
    const storeB = createStore(freshDb("store-b"));
    try {
      const now = new Date().toISOString();
      syncConfigToDb(storeA.db, {
        zh_dict: dictA,
        collections: { docs: { path: workDir, pattern: "**/*.md" } },
      });
      insertContent(storeA.db, "ha", "# 词典A文档\n\n星辰超维索引性能卓越。", now);
      insertDocument(storeA.db, "docs", "a.md", "词典A文档", "ha", now, now);

      // Configuring Store B without dictA must NOT break Store A's tokenization or search
      syncConfigToDb(storeB.db, {
        collections: { docs: { path: workDir, pattern: "**/*.md" } },
      });
      insertContent(storeB.db, "hb", "# 默认词典文档\n\n星辰超维索引测试。", now);
      insertDocument(storeB.db, "docs", "b.md", "默认词典文档", "hb", now, now);

      expect(storeA.searchFTS("星辰超维索引", 10, "docs")).toHaveLength(1);
      expect(storeB.searchFTS("星辰超维索引", 10, "docs")).toHaveLength(1);

      // Tokenizing with dictA keeps the custom word; tokenizing with no dict splits it cleanly
      expect(tokenizeHanQuery("星辰超维索引", dictA)).toEqual(["星辰超维索引"]);
      expect(tokenizeHanQuery("星辰超维索引", "")).not.toEqual(["星辰超维索引"]);
    } finally {
      storeA.close();
      storeB.close();
    }
  });

  test("readBoundedRegularDictFile rejects non-regular paths safely without hanging", () => {
    const dirResult = readBoundedRegularDictFile(workDir);
    expect(dirResult.content).toBe("");
    expect(dirResult.rejectedReason).toMatch(/not a regular file/i);
  });

  test("multi-word quoted Chinese compound phrases match verbatim and negated phrases exclude accurately", () => {
    const store = createStore(freshDb("zh-near-phrase"));
    try {
      const now = new Date().toISOString();
      insertContent(store.db, "h1", "# 机构记录\n\n中华人民共和国 南京市长江大桥 中国科学院 联合发布报告。", now);
      insertContent(store.db, "h2", "# 反序记录\n\n中国科学院 与 南京市长江大桥 在 中华人民共和国 召开会议。", now);
      insertDocument(store.db, "docs", "verbatim.md", "机构记录", "h1", now, now);
      insertDocument(store.db, "docs", "reordered.md", "反序记录", "h2", now, now);

      // Verbatim multi-word compound phrase MUST match doc 1 (not zero-hit!) and NOT match reversed doc 2
      const exactHits = store.searchFTS('"中华人民共和国 南京市长江大桥 中国科学院"', 10, "docs");
      expect(exactHits.map(r => r.displayPath)).toEqual(["docs/verbatim.md"]);

      // Negated multi-word Chinese phrase MUST exclude doc 1 and keep doc 2
      const excluded = store.searchFTS('中国科学院 -"中华人民共和国 南京市长江大桥"', 10, "docs");
      expect(excluded.map(r => r.displayPath)).toEqual(["docs/reordered.md"]);
    } finally {
      store.close();
    }
  });

  test("extractSnippet locates Chinese hit line accurately for no-space queries", () => {
    const lines = [
      "# 后端系统架构笔记",
      ...Array.from({ length: 40 }, (_, i) => `第 ${i + 1} 行：常规基础运维与监控巡检说明。`),
      "核心结论：启用布隆过滤器可以彻底消除Redis缓存穿透问题。",
      ...Array.from({ length: 20 }, (_, i) => `后续第 ${i + 1} 行：其他无关日志记录。`),
    ];
    const body = lines.join("\n");
    const result = extractSnippet(body, "如何解决缓存穿透", 300);
    expect(result.line).toBe(42);
    expect(result.snippet).toContain("布隆过滤器");
    expect(result.snippet).toContain("缓存穿透");
  });

  test("published dictionary generation stays consistent across disk edits and transactional writes until rebuild", async () => {
    const dictPath = join(workDir, "live-edit-dict.txt");
    await writeFile(dictPath, "星际跃迁引擎 100000 n\n");

    const store = createStore(join(workDir, "tx-gen.sqlite"));
    try {
      syncConfigToDb(store.db, { collections: {}, zh_dict: dictPath });
      const sigV1 = inspectDocumentsFtsSchema(store.db).signature;
      const now = new Date().toISOString();

      insertContent(store.db, "h1", "# 飞船推进\n\n第一艘飞船搭载星际跃迁引擎进行深空探索。", now);
      insertDocument(store.db, "notes", "ship1.md", "飞船推进", "h1", now, now);

      expect(store.searchFTS("星际跃迁引擎", 10).map(r => r.filepath)).toEqual(["qmd://notes/ship1.md"]);

      // Edit dictionary on disk BEFORE committing a rebuild
      await writeFile(dictPath, "量子脉冲炮 100000 n\n");

      // 1. Existing document MUST remain searchable under published generation v1
      expect(store.searchFTS("星际跃迁引擎", 10).map(r => r.filepath)).toEqual(["qmd://notes/ship1.md"]);

      // 2. Transactional insert MUST also tokenize under published generation v1 (never mix v1 & v2!)
      store.db.transaction(() => {
        insertContent(store.db, "h2", "# 二号飞船\n\n二号飞船同样安装了星际跃迁引擎。", now);
        insertDocument(store.db, "notes", "ship2.md", "二号飞船", "h2", now, now);
      })();

      expect(inspectDocumentsFtsSchema(store.db).signature).toBe(sigV1);
      const bothV1 = store.searchFTS("星际跃迁引擎", 10).map(r => r.filepath).sort();
      expect(bothV1).toEqual(["qmd://notes/ship1.md", "qmd://notes/ship2.md"]);

      // 3. Explicit rebuild commits v2 atomically across ALL rows
      rebuildFTSForCjkNormalization(store.db);
      const sigV2 = inspectDocumentsFtsSchema(store.db).signature;
      expect(sigV2).not.toBe(sigV1);
      const bothV2 = store.searchFTS("星际跃迁引擎", 10).map(r => r.filepath).sort();
      expect(bothV2).toEqual(["qmd://notes/ship1.md", "qmd://notes/ship2.md"]);
    } finally {
      store.close();
    }
  });

  test("quoted and negated Chinese phrases work accurately beyond the 262,144 display body cap", () => {
    const store = createStore(join(workDir, "long-body-phrase.sqlite"));
    try {
      const now = new Date().toISOString();
      const padding = "架构说明常规段落内容。".repeat(28_000); // > 300k chars (exceeds 262,144 cap)
      const tailPhrase = "\n\n末尾关键结论：中华人民共和国 南京市长江大桥 中国科学院 联合发布。";
      insertContent(store.db, "long1", `# 超长文档\n\n${padding}${tailPhrase}`, now);
      insertContent(store.db, "short1", "# 正常文档\n\n架构说明常规段落内容，无特定机构。", now);
      insertDocument(store.db, "notes", "long.md", "超长文档", "long1", now, now);
      insertDocument(store.db, "notes", "short.md", "正常文档", "short1", now, now);

      // Positive quoted phrase past 262,144 chars must hit
      const posHits = store.searchFTS('"中华人民共和国 南京市长江大桥 中国科学院"', 10);
      expect(posHits.map(r => r.filepath)).toEqual(["qmd://notes/long.md"]);

      // Negated quoted phrase past 262,144 chars must exclude the long doc
      const negHits = store.searchFTS('架构 -"中华人民共和国 南京市长江大桥 中国科学院"', 10);
      expect(negHits.map(r => r.filepath)).toEqual(["qmd://notes/short.md"]);
    } finally {
      store.close();
    }
  });

  test("multi-term quoted CJK phrase drops out-of-order NEAR-only hits and removes NEAR BM25 leakage", () => {
    const store = createStore(join(workDir, "multi-phrase-near.sqlite"));
    try {
      const now = new Date().toISOString();
      // Doc A: ONLY out-of-order words (no 数据库) -> must be dropped completely
      insertContent(store.db, "pa", "# 倒序文档\n\n中国科学院 南京市长江大桥 中华人民共和国。", now);
      // Doc B: 数据库 + out-of-order words -> rejected NEAR must contribute ZERO BM25 boost
      insertContent(store.db, "pb", "# 混合倒序\n\n数据库索引优化，中国科学院 南京市长江大桥 中华人民共和国。", now);
      // Doc C: 数据库 + verbatim phrase -> must rank #1
      insertContent(store.db, "pc", "# 精确命中\n\n数据库索引优化，中华人民共和国 南京市长江大桥 中国科学院。", now);
      // Doc D: clean 数据库 doc without extra words (shorter doc -> higher pure BM25 on 数据库 than Doc B)
      insertContent(store.db, "pd", "# 纯数据库\n\n数据库索引优化方案详解。", now);

      insertDocument(store.db, "notes", "a.md", "倒序文档", "pa", now, now);
      insertDocument(store.db, "notes", "b.md", "混合倒序", "pb", now, now);
      insertDocument(store.db, "notes", "c.md", "精确命中", "pc", now, now);
      insertDocument(store.db, "notes", "d.md", "纯数据库", "pd", now, now);

      const hits = store.searchFTS('"中华人民共和国 南京市长江大桥 中国科学院" 数据库', 10);
      const files = hits.map(r => r.filepath);
      expect(files).not.toContain("qmd://notes/a.md");
      expect(files[0]).toBe("qmd://notes/c.md");
      // Doc B's rejected out-of-order NEAR must NOT let it beat cleaner Doc D on "数据库"
      expect(files.indexOf("qmd://notes/d.md")).toBeLessThan(files.indexOf("qmd://notes/b.md"));
    } finally {
      store.close();
    }
  });
});
