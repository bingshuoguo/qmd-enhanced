# qmde SDK：外部文档同步与只读混合检索

**状态：已在工作区实现，未发布。** 2026-12-27 · 基线 `@bingshuoguo/qmde` 0.1.1 / `6240e42`。使用示例见 [SDK 指南](./sdk.md#externally-managed-collections)。

宿主决定哪些文档可以进入索引，并负责权限、写入顺序、业务版本和降级策略。qmde 只负责三件事：**原子发布一个 collection 的完整快照、只读检索已提交的数据、证明当前向量是否完整可读**。文档发布成功即可用 BM25；向量化是独立步骤，失败不撤销文档。

## 1. 公开接口

沿用 `createStore` 和 `QMDStore`，只加一个选项、三个方法。下列类型均从包根导出。

```ts
interface StoreOptions { readOnly?: boolean } // 默认 false

interface IndexDocument {
  path: string
  content: string
  title?: string
  metadata?: DocumentMetadata
}
interface SyncDocumentsOptions {
  collection: string
  documents: Iterable<IndexDocument> | AsyncIterable<IndexDocument>
  indexMetadata?: Record<string, unknown>
  signal?: AbortSignal
}
interface SyncDocumentsResult {
  added: number; updated: number; unchanged: number; removed: number; total: number
}
interface VectorHealthOptions {
  collection?: string; model?: string; chunkStrategy?: ChunkStrategy
}
interface VectorHealth {
  activeDocuments: number; indexedDocuments: number
  pendingDocuments: number; incompleteDocuments: number
  expectedChunks: number | null; indexedChunks: number
  modelFingerprint: string | null; readable: boolean; ready: boolean; reasons: string[]
}
interface QMDStore {
  syncDocuments(options: SyncDocumentsOptions): Promise<SyncDocumentsResult>
  getIndexMetadata(options: { collection: string }): Promise<Record<string, unknown> | null>
  getVectorHealth(options?: VectorHealthOptions): Promise<VectorHealth>
}
```

`syncDocuments` **只做完整对账**，不设 `mode`，不提供局部补丁或单独的元数据写入口。传入 `[]` 表示清空，不是跳过。宿主若无法完成枚举，必须抛错或取消，不能提前正常结束迭代。

```ts
import { createStore } from '@bingshuoguo/qmde'

const dbPath = './retrieval.sqlite', collection = 'notes'
const writer = await createStore({ dbPath })
try {
  await writer.syncDocuments({
    collection, indexMetadata: { generation: 'v1' },
    documents: [{ path: 'build/db.md', content: 'SQLite 支持事务回滚。' }],
  })
  await writer.embed({ collection })
} finally { await writer.close() }

const reader = await createStore({ dbPath, readOnly: true })
try {
  const health = await reader.getVectorHealth({ collection })
  const query = '事务回滚'
  const hits = health.ready ? await reader.search({ query, collection })
                            : await reader.searchLex(query, { collection })
  console.log(await reader.getIndexMetadata({ collection }), hits)
} finally { await reader.close() }
```

## 2. A · 发布完整快照

**来源隔离。** 可写打开时只新增一张表 `external_collections(name TEXT PRIMARY KEY, index_metadata TEXT)`。首次成功同步即登记，空集合也保留。现有 `store_collections` 仍只管文件根目录；列举、状态和检索识别两种来源，配置同步、`update()` 和 CLI 扫描只处理文件集合。显式扫描外部集合、同名注册或跨来源改名均报 `COLLECTION_CONFLICT`，不自动接管。显式删除或重命名外部集合时，登记和文档、向量分区一起变更。

**一次同步分两步：**

1. 在主库写事务外逐条校验，计算正文 hash，按路径暂存到本次调用独占的 SQLite 临时表。保持原始大小写和 Unicode；拒绝空路径、绝对路径、反斜杠、空段、`.`、`..`、NUL、重复路径和空白正文。隐藏项及 `build/dist/vendor` 都合法。不读源文件，不走 glob、processor 或文件 metadata 提取器。文档 metadata 沿用[现有类型](./metadata.md)，省略视为 `{}`；索引 metadata 只接受无损 JSON 对象。非法输入或超限整轮报 `INVALID_DOCUMENTS`，不截断或跳过。
2. 迭代正常结束后取得现有库级 embed 锁，在**同一个 SQLite 写事务**内按 `(collection, path)` 对比 active 文档。复用 [reindex 的存储操作](../../src/indexing/reindex.ts) 更新正文、标题、中文 FTS 和 metadata，失活缺席路径，最后发布 `indexMetadata` 并提交。省略索引 metadata 保留旧值，从未设置返回 `null`；显式传入则整份替换，即使文档没变。提交前检查取消；异常回滚，始终释放锁、清理暂存。进程退出由 SQLite 保证全有或全无。锁忙沿用 `EmbedLockBusyError`，取消沿用 `AbortError`。

正文、有效标题或规范化 metadata 任一变化计 `updated`；标题缺省沿用 `extractTitle`。索引 metadata 递归忽略对象键顺序，保留数组顺序。改名按删旧增新。`total = added + updated + unchanged`。不在同步中加载模型或生成向量。只有正文 hash 被替换或路径被移除时才回收孤儿，保留其他引用及其分区向量。CLI 和 SDK 在写配置前拒绝与外部集合重名的文件集合。

**结果身份。** `searchLex` / `searchVector` 的 `filepath` 和 `search` 的 `file` 均为 `qmd://<collection>/<path>`，可交给 `get`。按完整路径而非 `docid` 去重。沿用 `score`、`metadata` 和 `filter`（含 `eq`、`and`），先过滤再截断。宿主的完整 `contentHash` 作为普通 metadata 原样返回，不等同于内部正文 hash。

## 3. B · 只读 Store

- 在 [SQLite 打开层](../../src/storage/db.ts) 分流，Node `better-sqlite3` 和 Bun `bun:sqlite` 均以原生只读、禁止创建的方式打开。跳过 WAL 设置、初始化、迁移、惰性修复和配置同步。只检查必需表列、FTS 分词签名；缺库报 `INDEX_MISSING`，基础结构不兼容报 `INDEX_INCOMPATIBLE`。向量不可用不阻断 BM25。
- 保留 WAL 可见性，不用 `immutable`，不回退可写。只读目录下 WAL 库需已有可读的 `-wal`、`-shm`；可写目录下 SQLite 可能管理边车。无法安全打开报 `READ_ONLY_UNAVAILABLE`。Hybrid 比较查询前后的库级 `store_config.index_revision`，有索引变更则丢弃结果并报 `INDEX_CHANGED`。qmde 写连接在索引写事务内推进版本，缓存写入、回滚和相同快照不推进。独立方法之间不承诺同一快照。
- 在 SDK 写入口统一拒绝 `update`、`syncDocuments`、`embed`、集合及上下文变更、维护和显式缓存写入，报 `READ_ONLY`。扩展和重排可读缓存，未命中正常推理，跳过 [缓存写入及淘汰](../../src/storage/cache.ts)。状态、文档读取和全部检索方法可用。
- 打开、状态检查和 BM25 不加载模型。`close()` 等待在途调用，不释放注入的 `llm`。数据库只读不限制模型文件缓存；离线 Hybrid 需预先备好本地模型。
- 不混用新旧写端：旧写端不会推进版本。长时间向量化期间每批提交都可能触发 `INDEX_CHANGED`，可待重建结束后复查并重试。

## 4. C · 向量健康

现有 [embedding 流程](../../src/indexing/embed.ts) 已在分块后写入 `content_vectors.total_chunks`，但计数不能证明 [集合分区](../../src/storage/vec-layout.ts) 中有实际向量。**不新增健康表或完成标志**，在一个读快照中按以下规则校验：

1. **配置一致。** 扩展[现有指纹](../../src/core/embedding-contract.ts)，包含 embedding 模型标识及可识别版本、维度、文档和查询格式、分块策略、版本及参数，不含扩展和重排模型。每库只保留一套向量配置，复用 `store_config` 记录实际维度与分块策略。健康检查和召回默认用 Store 的模型、库中记录的策略，并核对 vec0 维度。显式健康参数只改变检查目标。无法确定目标时 `modelFingerprint = null`，不报就绪。
2. **共享正文。** 传入的展示标题只影响 FTS。每个 hash 取全库最小 active 路径分块。`content_vectors.vector_input` 记录模型指纹、预期块数、扩展名和标题来源；仅文件名回退时记录回退标题。移动后无需重读正文即可判断是否复用。扩展名或回退标题改变时，仅跳过该 hash 的旧向量，其他向量和词面结果仍可召回。增量 `embed()` 恢复覆盖。
3. **逐块校验。** 按 `(collection, hash)` 核对可信的正整数 `total_chunks = N`、序号恰为 `0..N-1`、`vector_rows` 映射及对应分区 vec0 实体和维度。只计匹配的有效块；缺失、冲突或多余记录均不能算完整。没有可信预期值时不从现有行数反推。`readable` 需当前连接加载扩展并实际成功探读向量索引，不只看表名。
4. **按路径汇总。** 全部有效为 `indexed`，零有效为 `pending`，其余为 `incomplete`，三者之和等于 `activeDocuments`。chunk 数也按路径累计；任一路径预期未知，`expectedChunks = null`。无集合参数时统计全库。`ready` 仅在非空、可读、所有路径完整且无异常时为真。`reasons` 给出稳定原因，如 `empty`、`missing_chunks`、`unknown_coverage`、`incompatible`、`unreadable`。

`embed()` 和健康检查仅在 `collection` 为 `undefined` 时针对全库，空名及非 `regex`、`auto` 策略在清理之前拒绝。省略策略继承库内配置，首次默认 `regex`。冷启动时用模型库的离线解析定位已缓存文件，禁止下载。其他集合有已索引正文时，局部任务不得切换配置；全库切换时新配置和首个成功写入的向量一起提交。重建不是整库原子替换，中断后需复查覆盖率。

健康检查只读索引，不加载模型、不重新分块、不修复。旧库先由可写 Store 补结构；缺少可信指纹的旧向量不参与召回，重新 `embed()` 补齐，维度变化按现有流程全库重建向量。`getStatus()`、`getIndexHealth()` 和 `hasVectorIndex` 不改义。`ready` 不保证推理模型在线，也不替宿主决定降级。

## 5. 验收契约

使用临时库、离线替身及实际打包后的 `@bingshuoguo/qmde` 根入口，在 Node 和 Bun 上验证；不依赖 `store.internal`。

| 范围 | 必须验证 |
|---|---|
| A1–A10 | 三篇含特殊目录和中文的文档均命中；重复、改写、仅改标题或 metadata、删除、清空计数正确；同文多路径、跨集合及文件 `update` 互不误删。迭代失败、非法输入、取消、写失败、提交前杀进程后，旧文档和旧代次一起保留。 |
| B1–B7 | 缺库不创建，旧库不迁移；只读目录及 WAL 一写多读只见已提交快照；写入口拒绝，冷缓存 Hybrid 不写库；重开可读代次，关闭不释放共享模型。 |
| C1–C11 | 未嵌入、长文缺块、失败或取消、分区实体缺失、模型/维度/策略不符、无扩展均不就绪；仅换重排模型仍就绪。同文多路径分别计数，增量补齐后重开仍就绪。 |

**端到端：** 同步 → BM25 命中且向量未就绪 → `embed` 后就绪 → 只读重开核对索引 metadata → 用纯 BM25 零命中的查询验证向量召回、融合、重排及组合过滤后的路径和完整 `contentHash` → 写端新增文档 → 读端看到部分覆盖 → 增量嵌入后再次检索。真实 GGUF 可用时另测，单独报告。

实施顺序 A → B → C。交付前运行 `test:types`、`lint`、`test:node`、`test:bun`、`build`、`test:package`，核对根导出与声明。宿主适配、权限、代次协议、模型预下载、新 CLI 和新排序算法均不在范围内。
