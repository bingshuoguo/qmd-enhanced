/**
 * Model presets: language presets, embedding model aliases, default model
 * URIs, and per-role model resolution. Pure (reads only process.env).
 */

// HuggingFace model URIs for node-llama-cpp
// Format: hf:<user>/<repo>/<file>
// Override via QMD_EMBED_MODEL env var (e.g. hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf)
export const DEFAULT_EMBED_MODEL = "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
export const DEFAULT_RERANK_MODEL = "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf";
// v2-VH SFT Q8_0 (sha256 0b939b9cce52765065b6a94be35f9d8430462f94fc5db157e3b1c0dd891af8f2).
// It only works with the prompt/grammar/decoding in query-expansion-vh.ts.
const DEFAULT_GENERATE_MODEL = "hf:BiteCloud/qmd-query-expansion-vh-1.7B-gguf/qmd-query-expansion-vh-1.7B-q8_0.gguf";

// Alternative generation models for query expansion:
// LiquidAI LFM2 - hybrid architecture optimized for edge/on-device inference
// Use these as base for fine-tuning with configs/sft_lfm2.yaml
export const LFM2_GENERATE_MODEL = "hf:LiquidAI/LFM2-1.2B-GGUF/LFM2-1.2B-Q4_K_M.gguf";
export const LFM2_INSTRUCT_MODEL = "hf:LiquidAI/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q4_K_M.gguf";

export const DEFAULT_EMBED_MODEL_URI = DEFAULT_EMBED_MODEL;
export const QWEN3_EMBED_MODEL_URI = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
export const DEFAULT_RERANK_MODEL_URI = DEFAULT_RERANK_MODEL;
export const DEFAULT_GENERATE_MODEL_URI = DEFAULT_GENERATE_MODEL;
/** Default query-expansion (generation) model; same value as DEFAULT_GENERATE_MODEL_URI. */
export const DEFAULT_QUERY_MODEL = DEFAULT_GENERATE_MODEL;

export type LanguagePreset = "en" | "zh" | "multi";

/**
 * Short aliases accepted in `index.yml`, `QMD_EMBED_MODEL`, SDK config, and
 * `qmde config set embed <alias>`. Normalized to canonical URIs at resolution
 * time so `embed_fingerprint` and trust digests stay stable across alias vs URI.
 */
export const EMBED_MODEL_ALIASES: ReadonlyMap<string, string> = new Map([
  ["default", DEFAULT_EMBED_MODEL],
  ["gemma-300m", DEFAULT_EMBED_MODEL],
  ["qwen3-0.6b", QWEN3_EMBED_MODEL_URI],
]);

export function normalizeEmbedModelAlias(model: string): string {
  const trimmed = model.trim();
  const alias = EMBED_MODEL_ALIASES.get(trimmed.toLowerCase());
  return alias ?? trimmed;
}

export function getEmbedModelDisplayAlias(uri: string): string | undefined {
  const normalized = normalizeEmbedModelAlias(uri);
  if (normalized === DEFAULT_EMBED_MODEL) return "gemma-300m";
  if (normalized === QWEN3_EMBED_MODEL_URI) return "qwen3-0.6b";
  return undefined;
}

export function parseLanguagePreset(raw: string): LanguagePreset {
  const normalized = raw.trim().toLowerCase();
  if (normalized === "en" || normalized === "zh" || normalized === "multi") {
    return normalized;
  }
  throw new Error(`Invalid language '${raw}'. Expected one of: en, zh, multi`);
}

export function defaultEmbedModelForLang(lang?: LanguagePreset): string {
  if (lang === "zh" || lang === "multi") {
    return QWEN3_EMBED_MODEL_URI;
  }
  return DEFAULT_EMBED_MODEL;
}

export type ModelResolutionConfig = {
  embed?: string;
  generate?: string;
  rerank?: string;
};

export type ModelResolutionOptions = {
  /** Ignore process.env overrides (used when seeding persisted config defaults). */
  ignoreEnv?: boolean;
};

export function resolveEmbedModel(
  config?: ModelResolutionConfig,
  lang?: LanguagePreset,
  options?: ModelResolutionOptions,
): string {
  const envEmbed = options?.ignoreEnv ? undefined : process.env.QMD_EMBED_MODEL;
  const raw = config?.embed || envEmbed || defaultEmbedModelForLang(lang);
  if (typeof raw !== "string") throw new Error("Embedding model must be a single URI string");
  return normalizeEmbedModelAlias(raw);
}

export function resolveGenerateModel(
  config?: ModelResolutionConfig,
  options?: ModelResolutionOptions,
): string {
  const envGen = options?.ignoreEnv ? undefined : process.env.QMD_GENERATE_MODEL;
  return config?.generate || envGen || DEFAULT_GENERATE_MODEL;
}

export function resolveRerankModel(
  config?: ModelResolutionConfig,
  options?: ModelResolutionOptions,
): string {
  const envRerank = options?.ignoreEnv ? undefined : process.env.QMD_RERANK_MODEL;
  const model = config?.rerank || envRerank || DEFAULT_RERANK_MODEL;
  if (typeof model !== "string") throw new Error("Rerank model must be a single URI string");
  return model;
}

export function resolveModels(
  config?: ModelResolutionConfig,
  lang?: LanguagePreset,
  options?: ModelResolutionOptions,
): Required<ModelResolutionConfig> {
  return {
    embed: resolveEmbedModel(config, lang, options),
    generate: resolveGenerateModel(config, options),
    rerank: resolveRerankModel(config, options),
  };
}

export function isRemoteEmbedModel(uri: string): boolean {
  return /^https?:/i.test(uri);
}
