# QMD Enhanced (`qmde`)

[![npm version](https://img.shields.io/npm/v/%40bingshuoguo%2Fqmde)](https://www.npmjs.com/package/@bingshuoguo/qmde)
[![node](https://img.shields.io/node/v/%40bingshuoguo%2Fqmde)](https://nodejs.org/)
[![license](https://img.shields.io/github/license/bingshuoguo/qmd-enhanced)](https://github.com/bingshuoguo/qmd-enhanced/blob/main/LICENSE)

[English](https://github.com/bingshuoguo/qmd-enhanced/blob/main/README.md) | 简体中文

**面向 Markdown 笔记、文档和 AI Agent 知识库的本地混合检索引擎——围绕可量化的检索质量重新构建。**

> **基于 [tobi/qmd](https://github.com/tobi/qmd) 演进而来的独立增强发行版。**
> 以 `qmde` 命令安装（可与上游 `qmd` 并存），同时**与现有 `qmd` 的 SQLite 索引、集合和配置 100% 兼容**——无需任何 schema 迁移，也无需重建索引。

```mermaid
flowchart LR
  Q[User Query] --> X["Query Expansion (VH-SFT)"]
  Q --> FTS["BM25 Search (Soft-MSM)"]
  Q --> VS[Vector Search]
  X --> HYDE[HyDE]
  X --> VEC[Vec dense sentences]
  HYDE --> VS
  VEC --> VS
  VS --> RRF[Reciprocal Rank Fusion]
  FTS --> RRF
  RRF --> RR[LLM Reranker]
  RRF --> RF[Rank Fusion]
  RR --> RF
  RF --> OUT[Final ranked results]
```

所有推理均通过 `node-llama-cpp` 和 GGUF 模型在本地运行。默认的 VH-SFT 查询扩展模型只生成 `hyde`（1 段假设性文档）和 `vec`（1–2 条互补的语义查询），且仅送入向量检索——不再生成 `lex` 扩展。原始查询同时走 BM25（带 Soft-MSM 多词重打分）和向量检索，所有结果列表经 RRF 融合（Top 40）后，再与交叉编码器重排序结果做 Rank Fusion。*（手动编写的结构化查询仍然支持显式的 `lex:` 子查询。）*

---

## 相比上游 `tobi/qmd` 的增强

| 方面 | 上游 `tobi/qmd` | QMD Enhanced (`qmde`) |
|---|---|---|
| **查询扩展** | `tobil/qmd-query-expansion-1.7B`，输出 `lex`/`vec`/`hyde` | 微调后的 **v2-VH SFT**（[`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`](https://huggingface.co/BiteCloud/qmd-query-expansion-vh-1.7B-gguf)），遵循固定的 **Profile D** 契约（仅 `hyde` + `vec`、空 system prompt、贪心解码、严格语法约束及自然停止回退） |
| **BM25 / FTS5** | 严格的全词 `AND` 查询 | 停用词过滤 + 收窄前缀通配 + **Soft-MSM** 多词重打分（`N=1` 精确匹配，`N=2` AND→OR 回退，`N≥3` OR 召回 Top-200 后按软匹配阈值和词长覆盖率重打分）+ 自适应 RRF 权重（放宽时 `2.0×` → `1.0×`） |
| **重排序融合** | 按位置加权的分数混合 | **Rank Fusion**：`1/(60 + rrf_rank) + 1/(60 + rerank_rank)`——对两个排序都单调，不受重排序模型分数校准影响 |
| **评测** | 旧版 v1 fixture 检查 | **Bench v2**：标准 qrels（`nDCG@10`、`R@1..30`、`MRR@10`）、冻结的索引指纹、可断点续跑的扩展生成，以及离线注入接口 |
| **打包** | `@tobilu/qmd`（`qmd` CLI） | `@bingshuoguo/qmde` 包（`qmde` CLI）——可与 `qmd` 并存，并复用现有的 `~/.config/qmd` 和 `~/.cache/qmd` |

### 正面对比基准：上游 `tobi/qmd` vs `qmde`

在**同一个只读 SQLite 索引**上并排评测（256,673 篇文档，`embeddinggemma-300M-Q8_0`，`Qwen3-Reranker-0.6B-Q8_0`，`node-llama-cpp 3.20.0`，`per_list_limit=30`，`candidate_limit=40`），覆盖 **5 个公开 BEIR / FreshStack 基准（2,253 条查询：3 个主数据集 + 2 个域外数据集）**，采用按数据集分层的配对 bootstrap（20,000 次重采样，`seed=42`）。

- **上游 `tobi/qmd`（`v2.8.3` / `v2.9.0` 默认检索）**：严格 `AND` BM25 + 官方 `tobil/qmd-query-expansion-1.7B`（`lex`/`vec`/`hyde`）+ 按位置加权的重排序混合 *（使用已修复的 `node-llama-cpp 3.20.0` 重排序器，避免上游因早期的 double-sigmoid bug 而吃亏）*。
- **`qmde`（当前 `main` 默认）**：Soft-MSM BM25 + `BiteCloud/qmd-query-expansion-vh-1.7B-gguf`（Q8_0，Profile D）+ 自适应 `w1` RRF 权重 + Rank Fusion。

#### 5 个数据集总体宏平均（FiQA、SciFact、CQADup-Android、CQADup-Webmasters、FreshStack）

| CLI 命令 | 上游 `tobi/qmd` `nDCG@10` | `qmde` `nDCG@10` | Δ `nDCG@10`（95% CI） | `R@10`（上游 → `qmde`） | `R@30`（上游 → `qmde`） | 关键影响 |
|---|---:|---:|---:|---:|---:|---|
| **`search`**（纯 BM25） | `0.0974` | **`0.3673`** | **`+0.2699*`** `[+0.2532, +0.2871]` | `0.1009 → 0.4249` | `0.1029 → 0.5256` | 零命中率 **`73.4% → 0.03%`** |
| **`query --no-rerank`**（混合 RRF） | `0.4268` | **`0.4696`** | **`+0.0428*`** `[+0.0326, +0.0530]` | `0.5236 → 0.5656` | `0.6552 → 0.6939` | `MRR@10` `0.4466 → 0.4948` |
| **`query`**（完整混合 + 重排序） | `0.4343` | **`0.5051`** | **`+0.0709*`** `[+0.0597, +0.0820]` | `0.5344 → 0.5995` | `0.6677 → 0.7103` | 候选池 `R@40` **`0.6814 → 0.7281`**，`MRR@10` `0.4563 → 0.5295` |

*\* 所有提升均具有统计显著性（`95%` bootstrap 置信区间严格大于 `0`），并且在主数据集和域外数据集的**每一个数据集**上都是正向提升（零回退）。FreshStack 中有一条 72 KB 的查询（`000549`）在两组中都超出了重排序器的上下文上限（实际评测 `100/101`）。完整的逐数据集、全指标报告（`nDCG@10`、`R@10`、`R@30`、`Pool R@40`、`MRR@10`、零命中率及组件归因）见 [docs/guides/benchmark-results.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmark-results.md)。*

<details>
<summary>逐数据集明细（主数据集 Main-3 与域外 OOD-2）及组件消融</summary>

#### 完整混合检索（`query`）——逐数据集 `nDCG@10` 与 `R@30`

| 数据集（查询数） | 划分 | 上游 `nDCG@10` | `qmde` `nDCG@10` | Δ `nDCG@10` | `R@30`（上游 → `qmde`） | 纯 BM25 `nDCG@10`（上游 → `qmde`） |
|---|---|---:|---:|---:|---:|---:|
| **FiQA** (648) | Main | `0.3874` | **`0.4718`** | **`+0.0844`** | `0.6385 → 0.6675` | `0.0297 → 0.2310` |
| **SciFact** (300) | Main | `0.7234` | **`0.7849`** | **`+0.0615`** | `0.9456 → 0.9589` | `0.0500 → 0.6554` |
| **CQADup-Android** (699) | Main | `0.4527` | **`0.5336`** | **`+0.0808`** | `0.7499 → 0.7760` | `0.2128 → 0.3777` |
| **Main-3 宏平均** (1,647) | **Main** | **`0.5212`** | **`0.5968`** | **`+0.0756*`** `[+0.0641, +0.0871]` | **`0.7780 → 0.8008`** | **`0.0975 → 0.4214`** |
| **CQADup-Webmasters** (506) | OOD | `0.3909` | **`0.4478`** | **`+0.0568`** | `0.6691 → 0.7038` | `0.1943 → 0.3075` |
| **FreshStack** (100) | OOD | `0.2169` | **`0.2877`** | **`+0.0708`** | `0.3355 → 0.4453` | `0.0000 → 0.2648` |
| **OOD-2 宏平均** (606) | **OOD** | **`0.3039`** | **`0.3677`** | **`+0.0638*`** `[+0.0420, +0.0860]` | **`0.5023 → 0.5746`** | **`0.0972 → 0.2862`** |

#### Main-3 上的组件归因（1,647 条查询，完整混合检索 `nDCG@10`）

| 配置 | Main-3 宏平均 `nDCG@10` | 单步 Δ |
|---|---:|---:|
| 上游 `tobi/qmd` 默认（`AND` BM25 + 官方 `offprod` + 按位置加权混合） | `0.5212` | — |
| + **Rank Fusion**（`fuseRerankRanks`，替换按位置加权混合） | `0.5790` | `+0.0578` |
| + **v2-VH SFT 扩展**（`BiteCloud/qmd-query-expansion-vh-1.7B-gguf`，Profile D）+ 停用词/前缀清理 | `0.5906` | `+0.0116` |
| + **Soft-MSM BM25 + 自适应 `w1` RRF 权重**（当前 `qmde` 默认） | **`0.5968`** | `+0.0062` |

</details>

---

## 快速开始

### 系统要求

- **Node.js** `>= 22.0.0`（或 **Bun** `>= 1.0.0`）
- **macOS（仅 Bun）**：需执行 `brew install sqlite` 以支持 SQLite 扩展加载

### 安装与建立索引

```sh
# 全局安装
npm install -g @bingshuoguo/qmde
# 或
bun install -g @bingshuoguo/qmde

# 也可以不安装直接运行
npx @bingshuoguo/qmde --help
bunx @bingshuoguo/qmde --help

# 升级到最新版本
npm install -g @bingshuoguo/qmde@latest
# 或：bun install -g @bingshuoguo/qmde@latest
```

```sh
# 1. 注册 Markdown 集合
qmde collection add ~/notes --name notes
qmde collection add ~/work/docs --name docs

# 2. 添加按目录树生效的上下文描述（会随检索结果一起返回给 LLM）
qmde context add qmd://notes "Personal notes and ideas"
qmde context add qmd://docs "Work documentation"

# 3. 生成向量嵌入（首次使用时自动下载本地 GGUF 模型）
qmde embed

# 4. 检索
qmde search "project timeline"           # 快速 Soft-MSM BM25 全文检索
qmde vsearch "how to deploy"             # 向量语义检索
qmde query "quarterly planning process"  # 完整混合检索：BM25 + 向量 + VH-SFT + 重排序

# 5. 获取文档
qmde get "notes/2025-05-10.md"
qmde get "#abc123"                       # 使用检索结果中显示的 6 位 docid
qmde multi-get "journals/2025-05*.md"
```

> **与上游 `qmd` 的兼容与共存**
> 安装 `qmde` 不会覆盖已有的 `qmd` 可执行文件。默认情况下，`qmde` 读写与 `qmd` 相同的配置（`~/.config/qmd/index.yml`）、SQLite 索引（`~/.cache/qmd/index.sqlite`）、模型缓存（`~/.cache/qmd/models/`）、`qmd://` 虚拟 URI 以及 `QMD_*` 环境变量，因此现有 `qmd` 用户无需重建索引即可直接获得检索质量提升。如需隔离状态，可传入 `--index <name>` 或设置 `QMD_CONFIG_DIR`。

### 本地开发

```sh
git clone https://github.com/bingshuoguo/qmd-enhanced
cd qmd-enhanced
npm install
npm run build
npm link
```

---

## AI Agent、MCP 服务与 SDK

### 面向 Agent 的 CLI 输出

```sh
qmde search "authentication" --format json -n 10
qmde query "error handling" --all --format files --min-score 0.4
qmde get "docs/api-reference.md" --full
```

### MCP 服务

`qmde mcp` 通过 **stdio**（默认）或 **HTTP** 提供 Model Context Protocol 服务。

**提供的工具：**
- `query`——结构化混合检索（`lex`/`vec`/`hyde` 子查询、元数据 `filter`、`collections`、`intent`、`rerank`）
- `get`——按路径、docid（`#abc123`）或行范围（`path:from:count`）获取文档
- `multi_get`——按 glob 模式或逗号分隔列表批量获取
- `status`——索引健康状况、集合列表及高频元数据键
- `metadata`——发现已索引的元数据键、类型及取值计数

**Claude Code 插件：**

```sh
claude plugin marketplace add bingshuoguo/qmd-enhanced
claude plugin install qmd-enhanced@qmd-enhanced
```

**手动配置 MCP**（`~/.claude/settings.json` 或 Claude Desktop 的 `claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "qmde": {
      "command": "qmde",
      "args": ["mcp"]
    }
  }
}
```

或免全局安装，直接通过 `npx` 启动：

```json
{
  "mcpServers": {
    "qmde": {
      "command": "npx",
      "args": ["-y", "@bingshuoguo/qmde", "mcp"]
    }
  }
}
```

**HTTP 传输与后台守护进程**（让 GGUF 模型常驻显存，供多个客户端共享）：

```sh
qmde mcp --http                 # 前台运行于 localhost:8181
qmde mcp --http --port 8080     # 自定义端口
qmde mcp --http --daemon        # 后台守护进程（PID 位于 ~/.cache/qmd/mcp.pid）
qmde mcp stop                   # 停止守护进程
qmde status                     # 显示 MCP 守护进程运行状态
```

HTTP 端点：`POST /mcp`（Streamable HTTP）、`POST /query`（别名 `/search`）、`POST /metadata` 和 `GET /health`。携带非回环地址 `Origin` 或 `Host` 不匹配的请求会以 `403` 拒绝，以防 DNS rebinding 攻击；如确需对外暴露，可通过 `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` 覆盖（使用 `--host 0.0.0.0` 绑定时请自行增加鉴权层）。

<details>
<summary>MCP 工具参数参考</summary>

| 工具 | 主要参数 | 说明 |
|---|---|---|
| `query` | `searches`（`{type, query}[]`，必填，1–10 条）、`collections`（`string[]`）、`filter`（JSON AST）、`intent`、`limit`（10）、`minScore`（0）、`candidateLimit`（40）、`rerank`（`true`） | 第一条子查询获得 `2×` 权重。请使用复数形式 `collections`（数组）。 |
| `get` | `file`（路径、`#docid` 或 `path:from:count`）、`fromLine`、`maxLines`、`lineNumbers`（`true`） | 未命中时给出模糊路径建议。 |
| `multi_get` | `pattern`、`maxBytes`（10240）、`maxLines`、`lineNumbers`（`true`） | 支持 glob 或逗号分隔的路径/docid。 |
| `metadata` | `collections`、`match`（作用于 `key`/`value` 的 AST）、`filter`（作用于文档的 AST）、`keyLimit`（50）、`keyOffset`、`valueLimit`（10）、`valueOffset`、`sort`（`count`\|`value`）、`minCount`（1） | AST 格式与 `query.filter` 相同。 |

</details>

### SDK / 库用法

已有自己的文档管理系统？用 `syncDocuments()` [同步完整快照](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md#externally-managed-collections)，单独调用 `embed()`，再从 `readOnly: true` 的 Store 用 `getVectorHealth()` 检查向量是否就绪。无需源文件目录。

完整的 API、类型和生命周期说明见 [docs/guides/sdk.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md)。

```sh
npm install @bingshuoguo/qmde
```

```typescript
import { createStore } from '@bingshuoguo/qmde'

const store = await createStore({
  dbPath: './my-index.sqlite',
  config: {
    collections: {
      docs: { path: '/path/to/docs', pattern: '**/*.md' },
    },
  },
})

// Hybrid search (BM25 Soft-MSM + Vector + VH-SFT expansion + Rank Fusion rerank)
const results = await store.search({
  query: 'authentication flow',
  limit: 10,
  collections: ['docs'],
})

// Or target individual backends / structured sub-queries:
// store.searchLex(query, opts)
// store.searchVector(query, opts)
// store.search({ queries: [{ type: 'lex', query: '...' }, { type: 'vec', query: '...' }] })

await store.close()
```

---

## 检索与模型的工作原理

索引/嵌入流程、Smart/AST 分块权重及完整打分细节见 [docs/guides/architecture.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/architecture.md)。

### 混合检索流程（`qmde query`）

1. **Soft-MSM BM25（`searchFTS`）**：
   - 移除高频英文停用词，并收窄短词的前缀通配。
   - `N = 1`（或全部为停用词时的回退）：严格的精确 / `AND` 匹配。
   - `N = 2`：先用严格 `AND`；仅在零命中时回退到 `OR`（分数乘以 `0.45×` 惩罚，并标记为 `relaxed`）。
   - `N ≥ 3`：一次 FTS5 `OR` 召回 Top-200 候选，在 TypeScript 中用 Soft-MSM 重新打分（`3..5` 个词时 `m_soft = 2`，`≥ 6` 个词时为 `3`；低于阈值乘以 `0.45×`），并按词长覆盖率加权 `(0.4 + 0.6 * L_hit / L_total) * |bm25|`，分词规则与 SQLite `unicode61`、NFD 去变音符及 CJK 分词保持一致。
   - 保留轻量级的 Tier-1 `AND LIMIT 2` 探测，使强精确匹配结果可以直接跳过 LLM 查询扩展。
2. **VH-SFT 查询扩展（`src/core/expansion/vh.ts`）**：
   - 在固定的 **Profile D** 契约下运行（`temperature=0`、空 system prompt、GBNF 语法要求恰好 1 行 `hyde:` + 1–2 行 `vec:`、必须自然停止）。
   - 格式错误或被截断的生成结果会安全回退为仅使用原始查询，并在 stderr 输出警告。没有向量嵌入的索引会自动跳过此步骤。
3. **倒数排名融合（RRF）**：
   - 合并原始 BM25（权重 `2.0×`，`relaxed` 时自动降为 `1.0×`）、原始向量检索（`2.0×`）以及 `hyde`/`vec` 向量结果列表（各 `1.0×`），`k = 60`，并带有前排奖励（第 1 名 `+0.05`，第 2–3 名 `+0.02`）。
   - 选取前 **40** 个候选（`RERANK_CANDIDATE_LIMIT = 40`）。
4. **交叉编码器重排序与 Rank Fusion**：
   - `Qwen3-Reranker-0.6B` 通过 `node-llama-cpp` 的 `createRankingContext()` 为每个候选打分。
   - 最终分数按排名单调融合：`1 / (60 + rrf_rank) + 1 / (60 + rerank_rank)`，并归一化，使在两个列表中都排第 1 的结果得分为 `1.0`。

### 默认本地 GGUF 模型

模型在首次使用时从 Hugging Face 自动下载，缓存于 `~/.cache/qmd/models/`：

| 角色 | 默认模型 | 大小 |
|---|---|---|
| **嵌入（Embed）** | `hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf` | ~300 MB |
| **重排序（Rerank）** | `hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf` | ~640 MB |
| **生成（查询扩展）** | `hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf` | ~1.8 GB |

可以在 `~/.config/qmd/index.yml` 的 `models:` 下覆盖模型；对于多语言语料，可设置 `QMD_EMBED_MODEL`（例如 `hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf`，然后重新执行 `qmde embed -f`）。中文语料请使用下文的 `lang` 预设。注意：替换 `generate` 模型时，新模型必须按照 [`src/core/expansion/vh.ts`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/src/core/expansion/vh.ts) 中的 VH `hyde:`/`vec:` 契约训练。

远程模型为可选项：`models.embed` 可填 OpenAI 兼容的 API-base URI，`models.rerank` 可填 `typesafe:<model>`；详见 [Remote Models](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md#remote-models-optional)。上文的基准数据均在本地默认模型下测得。

### 中文 Markdown 检索

中文或中英混合笔记，切换语言预设并重建向量：

```sh
qmde config set lang zh      # 中英混合仓库用 `multi`
qmde embed -f                # 用 Qwen3-Embedding-0.6B 重新生成向量
```

- **BM25**：中文用 jieba 分词（内置技术词典，可选 `zh_dict` 自定义词典），写入 4 列 FTS5 索引（`filepath`、`title`、`headings`、`body`）。中文查询按词覆盖率加权的 BM25 打分；带引号的短语会做有序校验。
- **分块**：Markdown 在 token 空间内沿标题和代码块边界分块，每个分块携带所在的标题路径。
- **混合检索**：中文查询跳过英文查询扩展模型，按 `0.85` / `0.15` 融合向量与 BM25 分数（查询含精确标识符或引号短语时 BM25 权重为 `0.20`）。
- **自定义词典**：`qmde config set zh-dict ~/dict.txt`（jieba 用户词典格式，每行 `词 [词频] [词性]`，`#` 开头为注释，上限 4 MiB）。词典变化时 FTS 索引会自动重建。签入仓库的 `.qmd` 配置里的 `zh_dict` 需要先 `qmde trust` 才会生效。

---

## CLI 参考

### 集合、上下文与嵌入

```sh
# Collections
qmde collection add ~/notes --name notes --mask "**/*.md"   # Brace/comma masks supported
qmde collection list
qmde collection show notes                                  # Path, mask, contexts, top metadata keys
qmde collection rename old-name new-name
qmde collection remove notes
qmde collection exclude scratch                             # Skip in unscoped queries (`include` reverses)
qmde collection update-cmd notes "git pull"                 # Pre-update hook before `qmde update`

# Contexts (hierarchical hints attached to qmd:// virtual paths)
qmde context add qmd://notes "Personal notes"
qmde context add / "Global context for all collections"
qmde context list
qmde context rm qmd://notes

# Indexing & Embeddings
qmde update                                                 # Re-index changed files
qmde embed                                                  # 900 tokens/chunk, 15% overlap
qmde embed -f                                               # Force re-embed all chunks
qmde embed --chunk-strategy auto                            # AST-aware chunking for TS/JS/Py/Go/Rs
```

### 检索模式与选项

| 命令 | 别名 | 行为 |
|---|---|---|
| `qmde search <q>` | — | 仅 Soft-MSM BM25 全文检索 |
| `qmde vsearch <q>` | `vector-search` | 仅向量语义检索 |
| `qmde query <q>` | `deep-search` | 完整混合检索：Soft-MSM BM25 + 向量 + VH-SFT + 重排序 |

常用选项：
- `-n <num>`——结果数量上限（默认 `5`，`json`/`files` 格式下为 `20`）
- `-c, --collection <name>`——按集合过滤（可重复使用，按 OR 组合）
- `--all`、`--min-score <num>`——返回所有达到阈值的结果
- `--format <kind>`——`cli`（默认）| `json` | `csv` | `md` | `xml` | `files`
- `--filter <json>`——带类型的 frontmatter 元数据过滤（见下文）
- `--intent "<text>"`——为重排序/检索提供消歧提示
- `--no-rerank`、`-C, --candidate-limit <n>`——跳过重排序，或覆盖默认的 Top-40 候选池
- `--explain`——显示每条结果的 RRF + Rank Fusion 分数明细
- `--full`、`--full-path`、`--line-numbers`、`--index <name>`

### 元数据过滤与发现

文档可以在 YAML frontmatter 的 `qmd.metadata` 下声明带类型的元数据（字符串、数字、布尔值以及扁平的同类型数组）：

```markdown
---
qmd:
  metadata:
    topics: [typescript, search]
    status: published
    priority: 3
    reviewed: true
---
```

先发现已索引的键和值，再把同样的 JSON AST 传给 `search`、`vsearch` 或 `query` 的 `--filter`：

```sh
# Discover metadata keys and value distributions
qmde collection metadata notes
qmde collection metadata notes --match '{"field":"key","operator":"eq","value":"topics"}'
qmde collection metadata notes \
  --match '{"field":"key","operator":"eq","value":"topics"}' \
  --filter '{"field":"status","operator":"eq","value":"published"}'

# Search with composed metadata filters
qmde query "dependency injection" -c notes --filter '{
  "operator": "and",
  "operands": [
    { "field": "status", "operator": "eq", "value": "published" },
    { "field": "topics", "operator": "all", "value": ["typescript"] },
    { "field": "priority", "operator": "gte", "value": 3 }
  ]
}'
```

支持的 AST 运算符：`and`、`or`、`not`、`eq`、`ne`、`gt`、`gte`、`lt`、`lte`、`in`、`nin`、`all`、`contains`、`prefix`、`suffix`、`type`、`exists`（字符串条件还可加上 `"caseInsensitive": true`）。过滤严格在 RRF 融合和重排序之前执行。完整的类型语义、发现分页以及 SDK/MCP 示例见 [docs/guides/metadata.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/metadata.md)。

### 文档获取与维护

```sh
qmde get "notes/plan.md"                  # Full file (line-numbered by default)
qmde get "#abc123:120:40"                 # 40 lines starting at line 120
qmde get "notes/plan.md" --no-line-numbers
qmde multi-get "journals/2025-*.md" -l 80 --max-bytes 20480

qmde status                               # Index health, collections, metadata coverage
qmde doctor                               # Check runtime, sqlite-vec, fingerprints, GPU probe
qmde init [--lang en|zh|multi]            # Create a project-local index in current directory
qmde cleanup                              # Vacuum caches/orphans and repack vector partitions
```

### 语言与词典配置

```sh
qmde config show                          # Active lang, models, zh_dict, FTS schema/signature
qmde config set lang zh                   # en | zh | multi (sets the recommended embed model)
qmde config set embed qwen3-0.6b          # Alias (default, gemma-300m, qwen3-0.6b) or model URI
qmde config set zh-dict ~/dict.txt        # Custom jieba dictionary
qmde config unset zh-dict                 # Back to the built-in dictionary
```

### 基准测试（标准 Qrels v2）

`qmde bench` 同时支持旧版 JSON fixture（`v1`）和标准 qrels 套件（`v2`，宏平均 `nDCG@10`、`MRR@10`、`Recall@1..30`），并使用冻结的索引和可复现的扩展产物：

```sh
# Index a canonical benchmark corpus (from a git checkout)
qmde collection add "$(pwd)/finetune/benchmarks/qmd-expansion-scifact-v1/corpus" \
  --name qmd-expansion-scifact-v1
qmde embed -c qmd-expansion-scifact-v1

# Verify index fingerprint & run raw baseline
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --check-index
qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 --run raw

# Generate resumable frozen expansions & evaluate a named run
npm run bench:expand -- \
  --benchmark finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf

qmde bench finetune/benchmarks/qmd-expansion-scifact-v1 \
  --run default-vh \
  --model hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf
```

训练、蒸馏及实验记录见 [`finetune/README.md`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/finetune/README.md) 和 [`finetune/SFT-EXPERIMENT-ARCHIVE.md`](https://github.com/bingshuoguo/qmd-enhanced/blob/main/finetune/SFT-EXPERIMENT-ARCHIVE.md)。旧版 v1 fixture 以及 v2 完整的失败/校验语义见 [docs/guides/benchmarking.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmarking.md)。

---

## 配置、存储与环境变量

完整的 `index.yml` schema、仓库内 `.qmd` 配置的信任模型、嵌入内存控制、终端 OSC 8 编辑器链接、`--explain` 输出以及 MCP HTTP 安全细节，见 [docs/guides/configuration.md](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md)。

### `index.yml`（`~/.config/qmd/index.yml`）

```yaml
global_context: "Personal knowledge base"
editor_uri: "vscode://file/{path}:{line}"   # Optional terminal hyperlink template
lang: zh                                     # Optional preset: en | zh | multi
zh_dict: /Users/you/dict.txt                 # Optional custom jieba dictionary

models:                                      # Optional per-role GGUF overrides
  embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
  rerank: "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf"
  generate: "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf"

collections:
  notes:
    path: /Users/you/notes
    pattern: "**/*.md"
    context:
      "/": "Personal notes and ideas"
```

### SQLite 存储（`~/.cache/qmd/index.sqlite`）

存储 `collections`、`path_contexts`、`documents`、`documents_fts`（FTS5）、`content_vectors`、分区的 `sqlite-vec` 表（`vector_collection_ids`、`vector_rows`、`vectors_by_collection`）以及 `llm_cache`。

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` | `~/.config` / `~/.cache` | `index.yml` 和 `index.sqlite` 的基础目录 |
| `QMD_CONFIG_DIR` | 未设置 | 直接覆盖配置目录（优先级高于 `XDG_CONFIG_HOME`） |
| `QMD_EMBED_MODEL` | EmbeddingGemma-300M | 覆盖嵌入模型的 GGUF URI |
| `QMD_ZH_DICT_PATH` | 未设置 | 自定义 jieba 词典，优先级高于 `zh_dict` |
| `QMD_HYBRID_ZH_FTS_WEIGHT` | `0.15` / `0.20` | 固定中文向量/BM25 分数融合中的 BM25 权重（0–1） |
| `QMD_LLAMA_GPU` | `auto` | 强制指定 llama.cpp GPU 后端（`metal`、`vulkan`、`cuda`）或设为 `false` |
| `QMD_FORCE_CPU` | 未设置 | 设为 `1`/`true` 时在 GPU 探测前强制使用 CPU（等同于 `--no-gpu`） |
| `QMD_EMBED_PARALLELISM` | 自动 | 嵌入/重排序的上下文并行度（`1`–`8`） |
| `QMD_EDITOR_URI` | 未设置 | 覆盖终端中可点击的编辑器 URI 模板 |
| `QMD_HOST` / `QMD_ALLOWED_ORIGINS` / `QMD_ALLOWED_HOSTS` | `localhost` / 回环地址 | HTTP MCP 绑定地址及 Origin/Host 白名单 |

---

### 完整指南

- [SDK 与库参考](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/sdk.md)——`createStore()` 的完整模式、检索/获取/集合/上下文/元数据方法、TypeScript 类型及工具函数。
- [元数据过滤与发现](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/metadata.md)——带类型的 frontmatter schema、AST 语义、发现分页及混合类型处理。
- [配置、信任与输出](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/configuration.md)——完整的 `index.yml` 参考、更新钩子、本地 `.qmd` 信任模型、批量内存调优、OSC 8 编辑器链接、`--explain` 以及 MCP HTTP 安全。
- [架构与检索内部机制](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/architecture.md)——Smart/AST 分块、Soft-MSM BM25 公式、VH-SFT Profile D 契约、RRF + Rank Fusion 以及 SQLite schema。
- [Collection Processors](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/PROCESSORS.md)——通过 SDK 回调或受信任的命令，把非 Markdown 源文件转换为 Markdown 索引文档。
- [基准测试指南](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmarking.md)——旧版 v1 fixture 与标准 Qrels v2 的可复现评测流程。
- [正面对比基准结果](https://github.com/bingshuoguo/qmd-enhanced/blob/main/docs/guides/benchmark-results.md)——上游 `tobi/qmd` 与 `qmde` 在 5 个数据集上的全指标对比（`search`、`query --no-rerank`、`query` 及组件归因）。

---

## 上游致谢与许可证

QMD Enhanced 是基于 Tobi Lütke 的 [tobi/qmd](https://github.com/tobi/qmd) 演进而来的独立分支。与本发行版相关的问题和 Pull Request 请提交至 [bingshuoguo/qmd-enhanced](https://github.com/bingshuoguo/qmd-enhanced/issues)。

基于 [MIT License](https://github.com/bingshuoguo/qmd-enhanced/blob/main/LICENSE) 发布。
