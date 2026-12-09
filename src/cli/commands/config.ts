/**
 * `qmde config` command — inspect and safely update index configuration
 * (`lang`, `models.embed`, `zh_dict`) through `updateConfig()` exclusive locks
 * and `withConfigLocked(cfg => syncConfigToDb(...))`.
 */

import { existsSync } from "node:fs";
import { resolve as pathResolve } from "node:path";
import type { Database } from "../../storage/db.js";
import {
  getConfigPath,
  loadConfig,
  updateConfig,
  withConfigLocked,
  type CollectionConfig,
} from "../../config/collections.js";
import { RemoteEmbedder } from "../../runtime/remote-embed.js";
import { readBoundedRegularDictFile, resolveZhDictPath } from "../../core/zh-tokenizer.js";
import { qmdHomedir } from "../../core/paths.js";
import { closeDb, getDb } from "../context.js";
import { localConfigIsFullyTrusted, sanitizeConfigForTrust } from "../config-trust.js";
import { c } from "../term.js";
import { defaultEmbedModelForLang, getEmbedModelDisplayAlias, normalizeEmbedModelAlias, parseLanguagePreset, resolveModels, type LanguagePreset, isRemoteEmbedModel } from "../../core/model-presets.js";
import { containsHan } from "../../core/text.js";
import {
  CHUNKER_VERSION,
  CHUNK_HEADER_VERSION,
  getEmbeddingFingerprint,
} from "../../core/embedding-contract.js";
import {
  syncConfigToDb,
} from "../../storage/collections.js";
import {
  countContentVectors,
} from "../../storage/queries.js";
import {
  getHashesNeedingEmbedding,
} from "../../storage/health.js";
import { DEFAULT_EMBED_MODEL } from "../../core/model-presets.js";
import { inspectDocumentsFtsSchema } from "../../storage/fts-index.js";

function expandHomePath(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed === "~") return qmdHomedir();
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return pathResolve(qmdHomedir(), trimmed.slice(2));
  }
  return pathResolve(trimmed);
}

function formatModelWithAlias(uri: string): string {
  const alias = getEmbedModelDisplayAlias(uri);
  return alias ? `${alias} (${uri})` : uri;
}

/**
 * Sample active documents in `db` to check if >= 30% contain Chinese text
 * while the user has not explicitly configured `lang` and is still on the
 * lightweight English default embedding model.
 */
export function shouldSuggestChinesePreset(
  db: Database,
  config: CollectionConfig | undefined,
  activeEmbedModel: string,
): boolean {
  if (config?.lang !== undefined) return false;
  if (normalizeEmbedModelAlias(activeEmbedModel) !== DEFAULT_EMBED_MODEL) return false;

  try {
    const rows = db.prepare(`
      SELECT d.title AS title, SUBSTR(content.doc, 1, 512) AS sample
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.active = 1
      ORDER BY d.id
      LIMIT 50
    `).all() as { title: string; sample: string }[];
    if (rows.length === 0) return false;
    let zhDocs = 0;
    for (const row of rows) {
      if (containsHan(row.title) || containsHan(row.sample)) {
        zhDocs++;
      }
    }
    return (zhDocs / rows.length) >= 0.3;
  } catch {
    return false;
  }
}

export function formatChinesePresetHint(): string {
  return `Detected Chinese documents while using the lightweight default embedding model (gemma-300m). ` +
    `Run 'qmde config set lang zh' (or 'multi' for bilingual repos) to switch to Qwen3-Embedding-0.6B.`;
}

function printConfigUsage(): void {
  console.log("Usage:");
  console.log("  qmde config show                        Show active config, lang, models, and dictionary");
  console.log("  qmde config set lang <en|zh|multi>      Set language preset and recommended embedding model");
  console.log("  qmde config set embed <alias|uri>       Set embedding model (aliases: default, gemma-300m, qwen3-0.6b)");
  console.log("  qmde config set zh-dict <path>          Set custom jieba dictionary path");
  console.log("  qmde config unset zh-dict               Clear custom jieba dictionary path");
}

function warnIfVectorsNeedRebuild(db: Database, nextEmbedModel: string): void {
  const vectorCount = countContentVectors(db);
  if (vectorCount === 0) return;
  const resolvedModel = isRemoteEmbedModel(nextEmbedModel)
    ? new RemoteEmbedder(nextEmbedModel).modelName
    : nextEmbedModel;
  const pending = getHashesNeedingEmbedding(db, undefined, resolvedModel);
  if (pending > 0) {
    console.log(`${c.yellow}Embedding model updated. Run \`qmde embed -f\` to rebuild vectors.${c.reset}`);
  }
}

export function configShow(): void {
  const configPath = getConfigPath();
  let config: CollectionConfig;
  try {
    config = loadConfig();
  } catch {
    config = { collections: {} };
  }
  const trusted = localConfigIsFullyTrusted();
  const safeConfig = sanitizeConfigForTrust(config, trusted);
  const models = resolveModels(config.models, config.lang);
  const envZhDict = process.env.QMD_ZH_DICT_PATH?.trim() || undefined;
  const effectiveZhDict = resolveZhDictPath(envZhDict ?? safeConfig.zh_dict ?? "");
  let fts: ReturnType<typeof inspectDocumentsFtsSchema>;
  try {
    fts = inspectDocumentsFtsSchema(getDb(), envZhDict ?? safeConfig.zh_dict ?? "");
  } finally {
    closeDb();
  }
  const fingerprint = isRemoteEmbedModel(models.embed)
    ? new RemoteEmbedder(models.embed, config.models?.embedOptions).modelName.slice(0, 24) + "..."
    : getEmbeddingFingerprint(models.embed);

  console.log(`${c.bold}QMD Config${c.reset}`);
  console.log(`  Config path:  ${configPath}`);
  console.log(`  Language:     ${config.lang ?? "en (default)"}`);
  console.log(`  Embedding:    ${formatModelWithAlias(models.embed)}`);
  console.log(`  Fingerprint:  ${fingerprint} (chunker v${CHUNKER_VERSION}, header v${CHUNK_HEADER_VERSION})`);
  console.log(`  Reranking:    ${models.rerank}`);
  console.log(`  Generation:   ${models.generate}`);
  const zhDictDisplay = !trusted && config.zh_dict && !envZhDict
    ? `${config.zh_dict} (untrusted; run 'qmde trust' to enable)`
    : `${effectiveZhDict ?? "(built-in tech dictionary only)"}${envZhDict ? " (via QMD_ZH_DICT_PATH)" : ""}`;
  console.log(`  zh_dict:      ${zhDictDisplay}`);
  console.log(`  FTS5 schema:  ${fts.columns.join(", ")} (contentless_delete=${fts.contentlessDelete ? "on" : "off"})`);
  console.log(`  FTS sig:      ${fts.signature ?? "(pending rebuild)"}`);
}

export function configSetLang(rawLang: string): void {
  const lang: LanguagePreset = parseLanguagePreset(rawLang);
  const targetEmbed = defaultEmbedModelForLang(lang);

  updateConfig((cfg) => {
    cfg.collections ??= {};
    cfg.lang = lang;
    const nextModels = resolveModels({ ...cfg.models, embed: targetEmbed }, lang, { ignoreEnv: true });
    // Clear remote embedOptions in the same locked transaction when switching to a local model.
    cfg.models = {
      ...cfg.models,
      ...nextModels,
      embed: targetEmbed,
    };
    delete cfg.models.embedOptions;
  });

  const db = getDb();
  try {
    withConfigLocked((cfg) => syncConfigToDb(db, sanitizeConfigForTrust(cfg)));
    console.log(`${c.green}✓${c.reset} Set language preset to ${c.bold}${lang}${c.reset} (embed: ${formatModelWithAlias(targetEmbed)})`);
    warnIfVectorsNeedRebuild(db, targetEmbed);
  } finally {
    closeDb();
  }
}

export function configSetEmbed(rawValue: string): void {
  const normalized = normalizeEmbedModelAlias(rawValue);
  if (!normalized) {
    throw new Error("Embedding model cannot be empty");
  }
  const isRemote = isRemoteEmbedModel(normalized);
  if (isRemote) {
    // Fail fast on malformed remote URIs before touching config.
    new RemoteEmbedder(normalized);
  }

  updateConfig((cfg) => {
    cfg.collections ??= {};
    const nextModels = resolveModels({ ...cfg.models, embed: normalized }, cfg.lang, { ignoreEnv: true });
    cfg.models = {
      ...cfg.models,
      ...nextModels,
      embed: normalized,
    };
    if (!isRemote) {
      delete cfg.models.embedOptions;
    }
  });

  const db = getDb();
  try {
    withConfigLocked((cfg) => syncConfigToDb(db, sanitizeConfigForTrust(cfg)));
    console.log(`${c.green}✓${c.reset} Set embedding model to ${formatModelWithAlias(normalized)}`);
    warnIfVectorsNeedRebuild(db, normalized);
  } finally {
    closeDb();
  }
}

export function configSetZhDict(rawPath: string): void {
  const resolved = expandHomePath(rawPath);
  if (!existsSync(resolved)) {
    console.warn(`${c.yellow}Warning:${c.reset} Dictionary file does not exist yet: ${resolved}`);
  } else {
    const check = readBoundedRegularDictFile(resolved);
    if (check.rejectedReason) {
      throw new Error(check.rejectedReason);
    }
  }

  updateConfig((cfg) => {
    cfg.collections ??= {};
    cfg.zh_dict = resolved;
  });

  const db = getDb();
  try {
    withConfigLocked((cfg) => syncConfigToDb(db, sanitizeConfigForTrust(cfg)));
    console.log(`${c.green}✓${c.reset} Set zh_dict to ${resolved}`);
    console.log(`${c.dim}FTS index has been synchronized (or will automatically rebuild on next open/update).${c.reset}`);
  } finally {
    closeDb();
  }
}

export function configUnsetZhDict(): void {
  updateConfig((cfg) => {
    cfg.collections ??= {};
    delete cfg.zh_dict;
  });

  const db = getDb();
  try {
    withConfigLocked((cfg) => syncConfigToDb(db, sanitizeConfigForTrust(cfg)));
    console.log(`${c.green}✓${c.reset} Cleared zh_dict (reverted to built-in Chinese technical dictionary)`);
    console.log(`${c.dim}FTS index has been synchronized (or will automatically rebuild on next open/update).${c.reset}`);
  } finally {
    closeDb();
  }
}

export function runConfigCommand(args: string[]): void {
  const action = args[0];
  if (!action || action === "help" || action === "--help" || action === "-h") {
    printConfigUsage();
    return;
  }

  if (action === "show") {
    configShow();
    return;
  }

  if (action === "set") {
    const key = args[1];
    const value = args[2];
    if (!key || !value) {
      printConfigUsage();
      throw new Error("Usage: qmde config set <lang|embed|zh-dict> <value>");
    }
    if (key === "lang") {
      configSetLang(value);
      return;
    }
    if (key === "embed") {
      configSetEmbed(value);
      return;
    }
    if (key === "zh-dict" || key === "zh_dict") {
      configSetZhDict(value);
      return;
    }
    throw new Error(`Unknown config key '${key}'. Supported keys: lang, embed, zh-dict`);
  }

  if (action === "unset") {
    const key = args[1];
    if (key === "zh-dict" || key === "zh_dict") {
      configUnsetZhDict();
      return;
    }
    throw new Error(`Unknown unsettable config key '${key ?? ""}'. Supported key: zh-dict`);
  }

  printConfigUsage();
  throw new Error(`Unknown config subcommand '${action}'. Expected: show, set, unset`);
}
