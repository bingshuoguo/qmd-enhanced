/**
 * zh-chunking.test.ts — Phase 2 tests for Markdown structure parsing, heading-path
 * headers, dynamic CJK sync estimation, and token-space atomic unit packing.
 */

import { describe, test, expect } from "vitest";
import {
  formatChunkHeader,
  parseMarkdownStructure,
  splitMarkdownAtomicUnits,
} from "../src/core/markdown.js";
import {
  chunkDocumentByTokensStructured,
  estimateCharsPerToken,
  type TokenChunkTokenizer,
} from "../src/indexing/chunker.js";
import { chunkDocument } from "../src/store.js";

/**
 * Deterministic mock tokenizer reflecting Stage 0 empirical compression ratios:
 * ~1 token per Chinese character (realistic worst-case ~1.35 chars/tok),
 * ~1 token per 4 ASCII chars.
 */
function createMockTokenizer(embedModelName?: string): TokenChunkTokenizer & { tokenizeCalls: number } {
  const mock: TokenChunkTokenizer & { tokenizeCalls: number } = {
    embedModelName,
    tokenizeCalls: 0,
    async tokenize(text: string): Promise<number[]> {
      mock.tokenizeCalls++;
      const tokens: number[] = [];
      let asciiRun = 0;
      for (const ch of text) {
        const cp = ch.codePointAt(0)!;
        if (cp > 0x7f) {
          if (asciiRun > 0) {
            for (let k = 0; k < Math.ceil(asciiRun / 4); k++) tokens.push(1);
            asciiRun = 0;
          }
          tokens.push(cp);
        } else {
          asciiRun++;
        }
      }
      if (asciiRun > 0) {
        for (let k = 0; k < Math.ceil(asciiRun / 4); k++) tokens.push(1);
      }
      return tokens;
    },
    async detokenize(tokens: readonly number[]): Promise<string> {
      return tokens.map(t => (t > 0x7f ? String.fromCodePoint(t) : "abcd")).join("");
    },
  };
  return mock;
}

describe("src/markdown-structure.ts — structure parsing & headers", () => {
  test("strips YAML frontmatter while keeping exact original bodyStartOffset and semantic tags", () => {
    const doc = [
      "---",
      "title: Redis 运维手册",
      "tags: [Redis, 缓存, 高可用]",
      "aliases:",
      "  - 缓存配置指南",
      "---",
      "# Redis 运维手册",
      "",
      "## 内存淘汰策略",
      "",
      "将 maxmemory 设置为物理内存的 70%。",
      "",
      "### 热点 Key 治理",
      "",
      "使用本地缓存分担热点流量。",
    ].join("\n");

    const structure = parseMarkdownStructure(doc, "redis.md");
    expect(structure.frontmatter.bodyStartOffset).toBeGreaterThan(0);
    expect(doc.slice(structure.frontmatter.bodyStartOffset).startsWith("# Redis 运维手册")).toBe(true);
    expect(structure.frontmatter.tags).toEqual(["Redis", "缓存", "高可用"]);
    expect(structure.frontmatter.aliases).toEqual(["缓存配置指南"]);
    expect(structure.headingsText).toContain("内存淘汰策略");
    expect(structure.headingsText).toContain("热点 Key 治理");
    expect(structure.headingsText).toContain("Redis");

    const leafOffset = doc.indexOf("使用本地缓存分担热点流量");
    expect(structure.getHeadingPath(leafOffset)).toEqual([
      "Redis 运维手册",
      "内存淘汰策略",
      "热点 Key 治理",
    ]);

    const header = formatChunkHeader(
      structure.frontmatter.title,
      structure.getHeadingPath(leafOffset),
      structure.frontmatter.tags,
      "使用本地缓存分担热点流量。",
    );
    expect(header).toBe("Redis 运维手册 > 内存淘汰策略 > 热点 Key 治理 [Redis, 缓存, 高可用]");
  });

  test("recognizes code fences at offset 0 and ~~~ fences, ignoring 4-space indented closing fences and # comments inside fences", () => {
    const doc = [
      "```python",
      "# Not a markdown heading",
      "    ```",
      "## Still inside python fence",
      "def foo():",
      "    return 42",
      "```",
      "",
      "## C#",
      "",
      "## 真实标题 ##",
      "",
      "~~~bash",
      "# Also not a heading",
      "echo hi",
      "~~~",
    ].join("\n");

    const structure = parseMarkdownStructure(doc, "code.md");
    expect(structure.codeFences).toHaveLength(2);
    expect(structure.codeFences[0]!.start).toBe(0);
    expect(structure.headings.map(h => h.text)).toEqual(["C#", "真实标题"]);
  });

  test("formatChunkHeader deduplicates leading heading and compacts deep paths", () => {
    const dedup = formatChunkHeader(
      "后端笔记",
      ["后端笔记", "Redis 缓存", "配置方法"],
      ["Redis"],
      "### 配置方法\n正文内容",
    );
    expect(dedup).toBe("后端笔记 > Redis 缓存 [Redis]");

    const deep = formatChunkHeader(
      "超长系统设计文档总览标题",
      [
        "超长系统设计文档总览标题",
        "第一部分基础设施与存储架构设计细节",
        "第二部分分布式一致性协议与状态机复制",
        "第三部分高并发读写分离链路与容错机制",
        "第四部分最终落地参数配置说明",
      ],
      [],
      "正文",
      80,
    );
    expect(deep).toContain("...");
    expect(deep).toContain("第四部分最终落地参数配置说明");
  });

  test("splitMarkdownAtomicUnits losslessly covers body with exact original offsets", () => {
    const doc = "---\ntitle: Demo\n---\n# 标题\n\n第一句测试。第二句测试！第三句测试？\n\n```ts\nconst a = 1;\n```\n";
    const structure = parseMarkdownStructure(doc, "demo.md");
    const units = splitMarkdownAtomicUnits(structure, doc);
    expect(units.map(u => u.text).join("")).toBe(doc.slice(structure.frontmatter.bodyStartOffset));
    for (const u of units) {
      expect(doc.slice(u.pos, u.end)).toBe(u.text);
    }
  });
});

describe("src/chunker.ts — dynamic estimation & token-space atomic packing", () => {
  test("estimateCharsPerToken follows empirical harmonic formula", () => {
    expect(estimateCharsPerToken("pure english text with words")).toBeCloseTo(4.0, 2);
    expect(estimateCharsPerToken("这是一段纯中文测试文本没有任何英文字母")).toBeCloseTo(1.35, 2);
    const mixed = estimateCharsPerToken("中文测试abcd");
    expect(mixed).toBeGreaterThan(1.8);
    expect(mixed).toBeLessThan(2.3);
  });

  test("packs long Chinese Markdown cleanly on sentence/section boundaries with exact pos & headers", async () => {
    const frontmatter = "---\ntitle: 分布式缓存架构\ntags: [Redis, 缓存]\n---\n";
    const sec1 = "# 分布式缓存架构\n\n## 第一章 缓存穿透\n\n" +
      "布隆过滤器可以在请求进入数据库之前快速拦截不存在的键，从而显著降低后端存储压力。".repeat(12) + "\n\n";
    const sec2 = "## 第二章 缓存雪崩\n\n" +
      "为不同业务键设置随机过期时间并配合本地多级缓存与熔断降级机制，可以避免大批热点同时失效。".repeat(12) + "\n\n";
    const sec3 = "## 第三章 热点治理\n\n" +
      "通过实时统计访问频次识别热点键，并将只读热点自动下推到应用进程内本地缓存。".repeat(8);
    const doc = frontmatter + sec1 + sec2 + sec3;

    const tokenizer = createMockTokenizer("hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf");
    const chunks = await chunkDocumentByTokensStructured(tokenizer, doc, {
      maxTokens: 350,
      overlapTokens: 50,
      windowTokens: 80,
      filepath: "cache.md",
      title: "分布式缓存架构",
      remoteLegacyCharChunk: chunkDocument,
    });

    expect(chunks.length).toBeGreaterThanOrEqual(3);
    for (const chunk of chunks) {
      expect(chunk.tokens).toBeLessThanOrEqual(350);
      expect(chunk.pos).toBeGreaterThanOrEqual(frontmatter.length);
      // Chunk pos aligns directly with the original file slice
      expect(doc.slice(chunk.pos, chunk.pos + chunk.text.length)).toBe(chunk.text);
      // Every chunk ends cleanly on a Chinese sentence ending or newline (no mid-sentence cuts!)
      expect(/[。！？；\n]$/.test(chunk.text.trimEnd()) || chunk.text.endsWith("\n")).toBe(true);
      expect(chunk.header).toContain("分布式缓存架构");
    }

    // Later chunk carries section heading context in its header
    const sec2Chunk = chunks.find(c => c.text.includes("随机过期时间"));
    expect(sec2Chunk).toBeDefined();
    expect(sec2Chunk!.header).toContain("分布式缓存架构");
  });

  test("handles emoji / astral surrogate pairs without producing unpaired surrogates", async () => {
    const doc = "# Emoji 测试 🚀\n\n" + "你好世界🎉🔥🚀🌟✨，这是包含表情符号的测试句子。".repeat(40);
    const tokenizer = createMockTokenizer();
    const chunks = await chunkDocumentByTokensStructured(tokenizer, doc, {
      maxTokens: 120,
      overlapTokens: 20,
      windowTokens: 30,
      filepath: "emoji.md",
      remoteLegacyCharChunk: chunkDocument,
    });
    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(chunk.text.isWellFormed()).toBe(true);
    }
  });

  test("remote-openai: early exit uses exact legacy v1 boundaries and never invokes local tokenizer", async () => {
    const tokenizer = createMockTokenizer("remote-openai:deadbeef");
    // Pure Chinese sentences with 。 — legacy v1 MUST split at 3600 / 3060, NOT at Chinese sentence ends
    const doc = "测试文档内容。".repeat(700); // 4900 chars, no newlines
    const legacyChunk = (content: string, maxChars: number, overlapChars: number) => {
      // Inline mirror of legacy v1 (no Chinese sentence breaks -> cuts at exact maxChars)
      const out: { text: string; pos: number }[] = [];
      let pos = 0;
      while (pos < content.length) {
        const end = Math.min(content.length, pos + maxChars);
        out.push({ text: content.slice(pos, end), pos });
        if (end >= content.length) break;
        pos = end - overlapChars;
      }
      return out;
    };
    const chunks = await chunkDocumentByTokensStructured(tokenizer, doc, {
      maxTokens: 900,
      overlapTokens: 135,
      windowTokens: 200,
      filepath: "remote.md",
      remoteLegacyCharChunk: legacyChunk,
    });
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0]!.text.length).toBe(3600);
    expect(chunks[1]!.pos).toBe(3060);
    expect(tokenizer.tokenizeCalls).toBe(0);
  });

  test("oversized mixed ASCII/Han single line keeps exact source offsets and obeys formatted payload limit", async () => {
    const mixedLine = "```txt\n" + "ABCDE中文测试12345索引优化".repeat(40) + "\n```";
    const tokenizer = createMockTokenizer("hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf");
    const formatPayload = (text: string, header?: string) => (header ? `${header}\n${text}` : text);
    const maxTokens = 120;

    const chunks = await chunkDocumentByTokensStructured(tokenizer, mixedLine, {
      maxTokens,
      overlapTokens: 20,
      windowTokens: 30,
      filepath: "mixed.md",
      title: "混排文档标题",
      formatPayload,
      remoteLegacyCharChunk: chunkDocument,
    });

    expect(chunks.length).toBeGreaterThan(2);
    for (const chunk of chunks) {
      // Exact source slice alignment
      expect(mixedLine.slice(chunk.pos, chunk.pos + chunk.text.length)).toBe(chunk.text);
      // Full formatted payload (including header) fits strictly within maxTokens
      const fullTokens = (await tokenizer.tokenize(formatPayload(chunk.text, chunk.header))).length;
      expect(fullTokens).toBeLessThanOrEqual(maxTokens);
    }
  });

  test("tab-indented fence line does not close a code fence (CommonMark column 4)", () => {
    const md = [
      "# Top",
      "```ts",
      "\t```",
      "## Inside Fence Heading",
      "```",
      "## Real Heading After",
    ].join("\n");
    const s = parseMarkdownStructure(md);
    const headingTexts = s.headings.map(h => h.text);
    expect(headingTexts).toEqual(["Top", "Real Heading After"]);
    expect(headingTexts).not.toContain("Inside Fence Heading");
  });

  test("frontmatter-only document emits no raw-YAML body chunk (even with trailing blank lines)", async () => {
    const tokenizer = createMockTokenizer();
    for (const doc of [
      "---\ntitle: Only Frontmatter\ntags: [a, b]\n---\n",
      "---\ntitle: Only Frontmatter With Blank\n---\n\n   \n",
    ]) {
      const chunks = await chunkDocumentByTokensStructured(tokenizer, doc, {
        maxTokens: 200,
        overlapTokens: 30,
        windowTokens: 40,
        filepath: "fm-only.md",
        remoteLegacyCharChunk: chunkDocument,
      });
      expect(chunks).toEqual([]);
    }
  });

  test("oversized 50k-char single fenced line scales near-linearly without O(N^2) suffix tokenization", async () => {
    const hugeLine = "```txt\n" + "ab中文12".repeat(8400) + "\n```"; // ~50,411 chars on 1 fenced line
    let totalTokenizedChars = 0;
    const countingTokenizer: TokenChunkTokenizer = {
      embedModelName: "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf",
      async tokenize(text: string): Promise<readonly number[]> {
        totalTokenizedChars += text.length;
        const count = Math.max(1, Math.ceil(text.length / 3));
        return Array.from({ length: count }, (_, i) => i + 1);
      },
      async detokenize(tokens: readonly number[]): Promise<string> {
        return "x".repeat(tokens.length * 3);
      },
    };
    const maxTokens = 900;
    const chunks = await chunkDocumentByTokensStructured(countingTokenizer, hugeLine, {
      maxTokens,
      overlapTokens: 135,
      windowTokens: 200,
      filepath: "huge.md",
      remoteLegacyCharChunk: chunkDocument,
    });
    expect(chunks.length).toBeGreaterThan(10);
    // O(N^2) previously tokenized >4.2M chars for a 50k line; bounded exponential
    // probing stays well below 1.2M chars while keeping exact source alignment.
    expect(totalTokenizedChars).toBeLessThan(1_200_000);
    for (const chunk of chunks) {
      expect(hugeLine.slice(chunk.pos, chunk.pos + chunk.text.length)).toBe(chunk.text);
      expect(chunk.tokens).toBeLessThanOrEqual(maxTokens);
    }
  });
});
