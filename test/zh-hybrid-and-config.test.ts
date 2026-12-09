/**
 * zh-hybrid-and-config.test.ts — Phase 3 tests covering:
 *   - Chinese expansion skip & Convex two-way fusion (0.85 Vec + 0.15/0.20 BM25)
 *   - CJK multi-way RRF weights (0.6 FTS vs 2.0 Vec, English unchanged)
 *   - Step 5 Reranker chunk selection (vec chunkPos priority + CJK term fallback + heading header)
 *   - Model short aliases, lang presets, trust digest stability, and `qmde config` / `init --lang`
 */

import { describe, test, expect, beforeEach, afterEach } from "vitest";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import YAML from "yaml";
import {
  computeHybridRrfWeights,
  fuseConvexTwoWay,
  resolveZhConvexFtsWeight,
} from "../src/retrieval/fusion.js";
import {
  LlamaCpp,
} from "../src/runtime/llm.js";
import { gatedItems, hasGatedItems, sensitiveDigest, type BuiltinModels } from "../src/config/trust.js";
import {
  createStore,
  type Store,
} from "../src/store.js";
import { createStore as createSdkStore } from "../src/index.js";
import {
  loadConfig,
  setConfigSource,
  updateConfig,
  type CollectionConfig,
} from "../src/config/collections.js";
import {
  configSetEmbed,
  configSetLang,
  configSetZhDict,
  configUnsetZhDict,
} from "../src/cli/commands/config.js";
import { initLocalIndex } from "../src/cli/commands/collections.js";
import { closeDb, ensureModelsConfiguredForCli, getStore, setStoreDbPathOverride } from "../src/cli/context.js";
import { isConfigTrusted, sanitizeConfigForTrust } from "../src/cli/config-trust.js";
import { selectBestChunkForRerank } from "../src/retrieval/passages.js";
import { shouldSkipExpansionForQuery } from "../src/retrieval/expansion.js";
import {
  DEFAULT_EMBED_MODEL_URI,
  DEFAULT_GENERATE_MODEL_URI,
  DEFAULT_RERANK_MODEL_URI,
  QWEN3_EMBED_MODEL_URI,
  defaultEmbedModelForLang,
  getEmbedModelDisplayAlias,
  normalizeEmbedModelAlias,
  resolveEmbedModel,
  resolveModels,
} from "../src/core/model-presets.js";
import { chunkDocument } from "../src/indexing/chunker-legacy.js";
import { executeHybridRetrieval, structuredSearch } from "../src/retrieval/hybrid.js";
import { insertContent, insertDocument } from "../src/storage/documents.js";
import { type SearchResult } from "../src/core/results.js";
import {
  shouldSuggestChinesePreset,
} from "../src/cli/zh-preset-hint.js";

describe("src/hybrid-fusion.ts — expansion policy, Convex fusion & Step 5 chunk selection", () => {
  test("skips built-in English expansion for CJK queries, keeps English & custom models", () => {
    expect(shouldSkipExpansionForQuery("缓存穿透怎么解决", DEFAULT_GENERATE_MODEL_URI, DEFAULT_GENERATE_MODEL_URI)).toBe(true);
    expect(shouldSkipExpansionForQuery("缓存穿透怎么解决", undefined, DEFAULT_GENERATE_MODEL_URI)).toBe(true);
    expect(shouldSkipExpansionForQuery("how to prevent cache penetration", DEFAULT_GENERATE_MODEL_URI, DEFAULT_GENERATE_MODEL_URI)).toBe(false);
    expect(shouldSkipExpansionForQuery("缓存穿透怎么解决", "hf:custom/zh-expander/model.gguf", DEFAULT_GENERATE_MODEL_URI)).toBe(false);
  });

  test("resolves adaptive Convex BM25 weight (0.15 pure zh, 0.20 with identifier/quotes, env override)", () => {
    const prev = process.env.QMD_HYBRID_ZH_FTS_WEIGHT;
    try {
      delete process.env.QMD_HYBRID_ZH_FTS_WEIGHT;
      expect(resolveZhConvexFtsWeight("如何优化缓存穿透")).toBe(0.15);
      expect(resolveZhConvexFtsWeight("如何配置 Redis maxmemory")).toBe(0.20);
      expect(resolveZhConvexFtsWeight('查询 "DEC-0054" 故障')).toBe(0.20);

      process.env.QMD_HYBRID_ZH_FTS_WEIGHT = "0.25";
      expect(resolveZhConvexFtsWeight("如何优化缓存穿透")).toBe(0.25);
    } finally {
      if (prev === undefined) delete process.env.QMD_HYBRID_ZH_FTS_WEIGHT;
      else process.env.QMD_HYBRID_ZH_FTS_WEIGHT = prev;
    }
  });

  test("Convex two-way fusion favors strong Vec (0.85) while lifting docs corroborated by BM25 (0.15)", () => {
    const ftsList = [
      { file: "qmd://c/fts-only.md", displayPath: "c/fts-only.md", title: "FTS Only", body: "", score: 0.9 },
      { file: "qmd://c/both.md", displayPath: "c/both.md", title: "Both", body: "", score: 0.8 },
    ];
    const vecList = [
      { file: "qmd://c/vec-top.md", displayPath: "c/vec-top.md", title: "Vec Top", body: "", score: 0.90 },
      { file: "qmd://c/both.md", displayPath: "c/both.md", title: "Both", body: "", score: 0.88 },
      { file: "qmd://c/vec-low.md", displayPath: "c/vec-low.md", title: "Vec Low", body: "", score: 0.50 },
    ];
    const meta = [
      { source: "fts" as const, queryType: "original" as const, query: "缓存穿透", hasCjk: true },
      { source: "vec" as const, queryType: "original" as const, query: "缓存穿透", hasCjk: true },
    ];
    const rawFts = new Map([
      ["qmd://c/fts-only.md", 12.0],
      ["qmd://c/both.md", 10.0],
    ]);

    const out = fuseConvexTwoWay("缓存穿透", [ftsList, vecList], meta, rawFts);
    // `both.md` has high vecNorm (~0.95) + strong ftsNorm (~0.83) -> beats vec-only top (0.85 * 1.0 = 0.85)
    expect(out.results[0]!.file).toBe("qmd://c/both.md");
    expect(out.results[1]!.file).toBe("qmd://c/vec-top.md");
    // FTS-only doc (0.15 * 1.0 = 0.15) stays below strong Vec docs
    expect(out.results[2]!.file).toBe("qmd://c/fts-only.md");
    expect(out.traceByFile.get("qmd://c/both.md")?.fusionMode).toBe("convex");
  });

  test("multi-way RRF downweights CJK original FTS to 0.6 while keeping English unchanged", () => {
    expect(computeHybridRrfWeights([
      { source: "fts", queryType: "original", query: "auth flow" },
      { source: "vec", queryType: "original", query: "auth flow" },
      { source: "vec", queryType: "hyde", query: "auth hyde" },
    ])).toEqual([2.0, 2.0, 1.0]);

    expect(computeHybridRrfWeights([
      { source: "fts", queryType: "original", query: "缓存穿透", hasCjk: true },
      { source: "vec", queryType: "original", query: "缓存穿透", hasCjk: true },
      { source: "vec", queryType: "hyde", query: "缓存穿透文档", hasCjk: true },
    ])).toEqual([0.6, 2.0, 1.0]);
  });

  test("Step 5 chunk selector picks late-section Chinese chunk via vec chunkPos AND BM25 CJK fallback, with heading header", () => {
    const longDoc = [
      "# 后端架构笔记",
      "",
      "## 第一章 总览",
      "常规背景说明文档，不包含目标关键词。".repeat(80),
      "",
      "## 第二章 监控指标",
      "日志采集与链路追踪基础配置。".repeat(80),
      "",
      "## 第三章 Redis 缓存",
      "### 热点治理",
      "采用布隆过滤器与多级本地缓存组合方案，彻底防御缓存穿透并保护核心数据库。",
    ].join("\n");

    const chunks = chunkDocument(longDoc);
    expect(chunks.length).toBeGreaterThanOrEqual(3);
    const targetOffset = longDoc.indexOf("布隆过滤器");

    // Case 1: Vector hit provides chunkPos pointing directly to section 3 (no earlier chapter overlap tail!)
    const byVec = selectBestChunkForRerank({
      chunks,
      body: longDoc,
      filepath: "notes/arch.md",
      title: "后端架构笔记",
      query: "如何防御热点流量",
      intentTerms: [],
      intentWeight: 0.5,
      bestVecChunkPos: targetOffset,
    });
    expect(byVec.bestChunk.pos).toBe(targetOffset);
    expect(byVec.bestChunk.text.startsWith("布隆过滤器")).toBe(true);
    expect(byVec.bestChunk.text).not.toContain("日志采集与链路追踪");
    expect(byVec.rerankText).toContain("后端架构笔记 > 第三章 Redis 缓存 > 热点治理");

    // Case 2: BM25-only doc (no vec chunkPos) with 2-char Chinese query ("缓存穿透" / "热点")
    const byLex = selectBestChunkForRerank({
      chunks,
      body: longDoc,
      filepath: "notes/arch.md",
      title: "后端架构笔记",
      query: "热点",
      intentTerms: [],
      intentWeight: 0.5,
    });
    expect(byLex.bestIdx).toBeGreaterThan(0);
    expect(byLex.bestChunk.text).toContain("热点");
    expect(byLex.rerankText).toContain("第三章 Redis 缓存");
  });

  test("Step 5 direct vector passage stops at the next sibling/higher Markdown heading instead of bleeding into unrelated sections", () => {
    const doc = [
      "# 系统设计",
      "## 分布式锁",
      "使用 Redlock 与租约续期防止脑裂。",
      "",
      "## 烹饪菜谱",
      "红烧肉需要五花肉、冰糖、生姜与料酒小火慢炖一小时。",
    ].join("\n");
    const targetOffset = doc.indexOf("## 分布式锁");
    const selected = selectBestChunkForRerank({
      chunks: [],
      body: doc,
      filepath: "notes/mix.md",
      title: "系统设计",
      query: "分布式锁脑裂",
      intentTerms: [],
      intentWeight: 0.5,
      bestVecChunkPos: targetOffset,
    });
    expect(selected.bestChunk.pos).toBe(targetOffset);
    expect(selected.bestChunk.text).toContain("Redlock");
    expect(selected.bestChunk.text).not.toContain("烹饪菜谱");
    expect(selected.rerankText).not.toContain("红烧肉");
  });
});

describe("executeHybridRetrieval end-to-end Chinese pipeline", () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await mkdtemp(join(tmpdir(), "qmd-zh-hybrid-"));
    const cfgDir = join(tmpDir, "cfg");
    await import("node:fs/promises").then(fs => fs.mkdir(cfgDir, { recursive: true }));
    process.env.QMD_CONFIG_DIR = cfgDir;
    await writeFile(join(cfgDir, "index.yml"), YAML.stringify({ collections: {} }));
  });

  afterEach(async () => {
    delete process.env.QMD_CONFIG_DIR;
    await rm(tmpDir, { recursive: true, force: true });
  });

  test("skips English expansion, runs Convex fusion, and sends late-section chunk with header to reranker", async () => {
    const store = createStore(join(tmpDir, "hybrid.sqlite"));
    try {
      const now = new Date().toISOString();
      const longDoc = [
        "# 数据库内核笔记",
        "",
        "## 第一章 存储引擎",
        "关于页缓存与磁盘刷盘机制的常规介绍。".repeat(90),
        "",
        "## 第二章 并发控制",
        "### MVCC 快照隔离",
        "多版本并发控制通过 ReadView 解决不可重复读并避免读写互相阻塞。",
      ].join("\n");
      const targetPos = longDoc.indexOf("多版本并发控制");

      insertContent(store.db, "h-mvcc", longDoc, now);
      insertDocument(store.db, "docs", "kernel.md", "数据库内核笔记", "h-mvcc", now, now);

      // Pretend vector table exists so hybrid pipeline invokes searchVec
      store.ensureVecTable(4);

      let expandCalled = false;
      let rerankInputs: { file: string; text: string }[] = [];

      const fakeLlm = new LlamaCpp({
        embedModel: QWEN3_EMBED_MODEL_URI,
        generateModel: DEFAULT_GENERATE_MODEL_URI,
      });
      fakeLlm.embedBatch = async (texts: string[]) =>
        texts.map(() => ({ embedding: [1, 0, 0, 0], model: QWEN3_EMBED_MODEL_URI }));

      const mockStore: Store = {
        ...store,
        llm: fakeLlm,
        expandQuery: async () => {
          expandCalled = true;
          return [{ type: "vec", query: "english expansion" }];
        },
        searchVec: async (): Promise<SearchResult[]> => [
          {
            filepath: "qmd://docs/kernel.md",
            displayPath: "docs/kernel.md",
            title: "数据库内核笔记",
            hash: "h-mvcc",
            docid: "h-mvcc",
            collectionName: "docs",
            modifiedAt: now,
            bodyLength: longDoc.length,
            body: longDoc,
            context: null,
            score: 0.92,
            source: "vec",
            chunkPos: targetPos,
          },
        ],
        rerank: async (_q, docs) => {
          rerankInputs = docs;
          return docs.map(d => ({ file: d.file, score: 0.95 }));
        },
      };

      const results = await executeHybridRetrieval(mockStore, {
        originalQuery: "多版本并发控制怎么避免读写阻塞",
        explain: true,
      });

      expect(expandCalled).toBe(false);
      expect(results).toHaveLength(1);
      expect(results[0]!.explain?.fusionMode).toBe("convex");
      expect(results[0]!.explain?.convex?.wFts).toBe(0.15);
      expect(results[0]!.bestChunkPos).toBeGreaterThan(0);
      expect(results[0]!.bestChunk).toContain("多版本并发控制");
      expect(rerankInputs).toHaveLength(1);
      expect(rerankInputs[0]!.text).toContain("数据库内核笔记 > 第二章 并发控制 > MVCC 快照隔离");
      expect(rerankInputs[0]!.text).toContain("多版本并发控制");
      // Direct vector span starts at targetPos — no Chapter 1 overlap tail leaked into reranker!
      expect(rerankInputs[0]!.text).not.toContain("页缓存与磁盘刷盘");
      expect(results[0]!.bestChunkPos).toBe(targetPos);

      // Without rerank, score uses stable 1/rank scale so minScore=0.2 works consistently
      const noRerank = await executeHybridRetrieval(mockStore, {
        originalQuery: "多版本并发控制怎么避免读写阻塞",
        rerank: false,
        minScore: 0.2,
        explain: true,
      });
      expect(noRerank).toHaveLength(1);
      expect(noRerank[0]!.score).toBe(1.0);
      expect(noRerank[0]!.explain?.fusionMode).toBe("convex");
    } finally {
      store.close();
    }
  });

  test("structuredSearch selects late-section chunk matching a secondary lex clause", async () => {
    const store = createStore(join(tmpDir, "structured.sqlite"));
    try {
      const now = new Date().toISOString();
      const longDoc = [
        "# 运维手册",
        "",
        "## 第一章 部署说明",
        "常规容器构建与上线流程介绍。".repeat(90),
        "",
        "## 第二章 应急预案",
        "### 熔断降级",
        "当下游超时率超过阈值时立即开启熔断降级保护核心链路。",
      ].join("\n");
      insertContent(store.db, "h-ops", longDoc, now);
      insertDocument(store.db, "docs", "ops.md", "运维手册", "h-ops", now, now);

      let rerankInputs: { file: string; text: string }[] = [];
      const mockStore: Store = {
        ...store,
        rerank: async (_q, docs) => {
          rerankInputs = docs;
          return docs.map(d => ({ file: d.file, score: 0.9 }));
        },
      };

      const res = await structuredSearch(mockStore, [
        { type: "lex", query: "无关首条查询词" },
        { type: "lex", query: "熔断降级" },
      ]);

      expect(res).toHaveLength(1);
      expect(res[0]!.bestChunk).toContain("熔断降级");
      expect(rerankInputs[0]!.text).toContain("运维手册 > 第二章 应急预案 > 熔断降级");
    } finally {
      store.close();
    }
  });
});

describe("Model aliases, lang presets, trust normalization & CLI config commands", () => {
  let tmpDir: string;
  let origCwd: string;

  beforeEach(async () => {
    origCwd = process.cwd();
    tmpDir = await mkdtemp(join(tmpdir(), "qmd-zh-config-"));
    const cfgDir = join(tmpDir, "global-cfg");
    await import("node:fs/promises").then(fs => fs.mkdir(cfgDir, { recursive: true }));
    process.env.QMD_CONFIG_DIR = cfgDir;
    setConfigSource(undefined);
    setStoreDbPathOverride(join(tmpDir, "global.sqlite"));
    closeDb();
  });

  afterEach(async () => {
    process.chdir(origCwd);
    setConfigSource(undefined);
    setStoreDbPathOverride(undefined);
    closeDb();
    delete process.env.QMD_CONFIG_DIR;
    await rm(tmpDir, { recursive: true, force: true });
  });

  test("expands model short aliases safely (ignoring prototype keys) and maps lang presets cleanly", () => {
    expect(normalizeEmbedModelAlias("default")).toBe(DEFAULT_EMBED_MODEL_URI);
    expect(normalizeEmbedModelAlias("gemma-300m")).toBe(DEFAULT_EMBED_MODEL_URI);
    expect(normalizeEmbedModelAlias("qwen3-0.6b")).toBe(QWEN3_EMBED_MODEL_URI);
    expect(normalizeEmbedModelAlias("constructor")).toBe("constructor");
    expect(normalizeEmbedModelAlias("toString")).toBe("toString");
    expect(getEmbedModelDisplayAlias(QWEN3_EMBED_MODEL_URI)).toBe("qwen3-0.6b");
    expect(defaultEmbedModelForLang("zh")).toBe(QWEN3_EMBED_MODEL_URI);
    expect(defaultEmbedModelForLang("multi")).toBe(QWEN3_EMBED_MODEL_URI);
    expect(defaultEmbedModelForLang("en")).toBe(DEFAULT_EMBED_MODEL_URI);

    // Explicit models.embed takes precedence over lang preset
    expect(resolveEmbedModel({ embed: "gemma-300m" }, "zh")).toBe(DEFAULT_EMBED_MODEL_URI);
    expect(resolveModels(undefined, "zh").embed).toBe(QWEN3_EMBED_MODEL_URI);
  });

  test("one-off QMD_EMBED_MODEL env override stays consistent across repeated CLI calls without shadowing, and SDK honors lang: zh", async () => {
    updateConfig(cfg => {
      cfg.collections = {};
      cfg.lang = "zh";
      delete cfg.models;
    });

    const prevEnv = process.env.QMD_EMBED_MODEL;
    process.env.QMD_EMBED_MODEL = "gemma-300m";
    try {
      // Repeated resolutions in the same invocation MUST consistently resolve the env override
      expect(ensureModelsConfiguredForCli().embed).toBe(DEFAULT_EMBED_MODEL_URI);
      expect(ensureModelsConfiguredForCli().embed).toBe(DEFAULT_EMBED_MODEL_URI);
      // Neither the env override nor a shadowing default is written to index.yml
      expect(loadConfig().models?.embed).toBeUndefined();
    } finally {
      if (prevEnv === undefined) delete process.env.QMD_EMBED_MODEL;
      else process.env.QMD_EMBED_MODEL = prevEnv;
    }

    // Removing the env override restores Qwen3 from lang: zh
    expect(ensureModelsConfiguredForCli().embed).toBe(QWEN3_EMBED_MODEL_URI);
    expect(ensureModelsConfiguredForCli().embed).toBe(QWEN3_EMBED_MODEL_URI);

    // SDK createStore also resolves Qwen3 for a lang: zh-only inline config
    const sdkStore = await createSdkStore({
      dbPath: join(tmpDir, "sdk-lang-zh.sqlite"),
      config: { lang: "zh", collections: {} },
    });
    try {
      expect(sdkStore.internal.llm?.embedModelName).toBe(QWEN3_EMBED_MODEL_URI);
    } finally {
      await sdkStore.close();
    }
  });

  test("untrusted project-local zh_dict is stripped on configSetLang/configSetEmbed and on reopen before FTS init", async () => {
    const repoDir = join(tmpDir, "untrusted-repo");
    const qmdDir = join(repoDir, ".qmd");
    await import("node:fs/promises").then(fs => fs.mkdir(qmdDir, { recursive: true }));
    const localYaml = join(qmdDir, "index.yml");
    const localDb = join(qmdDir, "index.sqlite");

    // Pre-seed SQLite with a stale mirrored zh_dict path (simulating reopen of untrusted DB)
    const seeded = createStore(localDb, { deferFtsRebuild: true });
    seeded.db.prepare(`INSERT OR REPLACE INTO store_config(key, value) VALUES ('zh_dict', ?)`).run("/dev/null");
    seeded.close();

    // Write untrusted project-local YAML referencing a dictionary path
    await writeFile(localYaml, YAML.stringify({
      collections: {},
      zh_dict: "/dev/null",
    }));

    setConfigSource({ configPath: localYaml });
    setStoreDbPathOverride(localDb);
    closeDb();

    try {
      expect(isConfigTrusted(loadConfig())).toBe(false);

      // Reopen via getStore() MUST strip stale store_config.zh_dict BEFORE FTS init
      const opened = getStore();
      const rowAfterOpen = opened.db.prepare(`SELECT value FROM store_config WHERE key = 'zh_dict'`).get() as { value?: string } | null | undefined;
      expect(rowAfterOpen ?? undefined).toBeUndefined();
      closeDb();

      // configSetLang & configSetEmbed MUST NOT sync untrusted zh_dict into store_config
      configSetLang("zh");
      let probe = createStore(localDb, { deferFtsRebuild: true });
      expect(probe.db.prepare(`SELECT value FROM store_config WHERE key = 'zh_dict'`).get() ?? undefined).toBeUndefined();
      probe.close();

      configSetEmbed("gemma-300m");
      probe = createStore(localDb, { deferFtsRebuild: true });
      expect(probe.db.prepare(`SELECT value FROM store_config WHERE key = 'zh_dict'`).get() ?? undefined).toBeUndefined();
      probe.close();
    } finally {
      closeDb();
      setConfigSource(undefined);
    }
  });

  test("trust gate covers zh_dict in project-local .qmd configs and sanitizeConfigForTrust strips it when untrusted", () => {
    const builtins: BuiltinModels = {
      embed: DEFAULT_EMBED_MODEL_URI,
      rerank: DEFAULT_RERANK_MODEL_URI,
      generate: DEFAULT_GENERATE_MODEL_URI,
    };
    const cfgPath = join(tmpDir, "repo", ".qmd", "index.yml");
    const gated = gatedItems(cfgPath, { hooks: [], paths: [], models: {}, zhDict: "/etc/passwd" }, builtins);
    expect(hasGatedItems(gated)).toBe(true);
    expect(gated.zhDict).toBe("/etc/passwd");

    const sanitized = sanitizeConfigForTrust({ collections: {}, zh_dict: "/dev/zero" }, false);
    expect(sanitized.zh_dict).toBeUndefined();
    const kept = sanitizeConfigForTrust({ collections: {}, zh_dict: "/tmp/dict.txt" }, true);
    expect(kept.zh_dict).toBe("/tmp/dict.txt");
  });

  test("trust digest is identical between alias 'qwen3-0.6b' and full Qwen3 URI", () => {
    const builtins: BuiltinModels = {
      embed: DEFAULT_EMBED_MODEL_URI,
      rerank: DEFAULT_RERANK_MODEL_URI,
      generate: DEFAULT_GENERATE_MODEL_URI,
    };
    const cfgPath = join(tmpDir, "repo", ".qmd", "index.yml");
    const d1 = sensitiveDigest({ hooks: [], paths: [], models: { embed: "qwen3-0.6b" } }, cfgPath, builtins);
    const d2 = sensitiveDigest({ hooks: [], paths: [], models: { embed: QWEN3_EMBED_MODEL_URI } }, cfgPath, builtins);
    expect(d1).toBe(d2);
  });

  test("configSetLang & configSetEmbed clear remote embedOptions atomically and configSetZhDict persists", async () => {
    updateConfig(cfg => {
      cfg.collections = {};
      cfg.models = {
        embed: "http://localhost:1234/v1#synthetic",
        embedOptions: { dimensions: 128, revision: "v1" },
      };
    });

    configSetLang("zh");
    let cfg = loadConfig();
    expect(cfg.lang).toBe("zh");
    expect(cfg.models?.embed).toBe(QWEN3_EMBED_MODEL_URI);
    expect(cfg.models?.embedOptions).toBeUndefined();

    configSetEmbed("gemma-300m");
    cfg = loadConfig();
    expect(cfg.models?.embed).toBe(DEFAULT_EMBED_MODEL_URI);
    expect(cfg.models?.embedOptions).toBeUndefined();

    const dictPath = join(tmpDir, "my-dict.txt");
    await writeFile(dictPath, "测试专有名词 10000 n\n");
    configSetZhDict(dictPath);
    expect(loadConfig().zh_dict).toBe(dictPath);

    configUnsetZhDict();
    expect(loadConfig().zh_dict).toBeUndefined();
  });

  test("initLocalIndex('--lang multi') writes project-local .qmd/index.yml with Qwen3-0.6B", async () => {
    const projectDir = join(tmpDir, "my-zh-project");
    await import("node:fs/promises").then(fs => fs.mkdir(projectDir, { recursive: true }));
    const prevPwd = process.env.PWD;
    process.chdir(projectDir);
    process.env.PWD = projectDir;
    try {
      initLocalIndex("multi");
      const cfg = loadConfig();
      expect(cfg.lang).toBe("multi");
      expect(cfg.models?.embed).toBe(QWEN3_EMBED_MODEL_URI);
    } finally {
      if (prevPwd === undefined) delete process.env.PWD;
      else process.env.PWD = prevPwd;
    }
  });

  test("shouldSuggestChinesePreset detects >=30% Chinese docs on default model and hides once configured", () => {
    const store = createStore(join(tmpDir, "hint.sqlite"));
    try {
      const now = new Date().toISOString();
      insertContent(store.db, "z1", "# 中文技术笔记\n\n这是中文文档内容。", now);
      insertContent(store.db, "e1", "# English Note\n\nPure English body.", now);
      insertDocument(store.db, "c", "z1.md", "中文技术笔记", "z1", now, now);
      insertDocument(store.db, "c", "e1.md", "English Note", "e1", now, now);

      const baseCfg: CollectionConfig = { collections: {} };
      expect(shouldSuggestChinesePreset(store.db, baseCfg, DEFAULT_EMBED_MODEL_URI)).toBe(true);
      expect(shouldSuggestChinesePreset(store.db, { ...baseCfg, lang: "en" }, DEFAULT_EMBED_MODEL_URI)).toBe(false);
      expect(shouldSuggestChinesePreset(store.db, baseCfg, QWEN3_EMBED_MODEL_URI)).toBe(false);
    } finally {
      store.close();
    }
  });
});
