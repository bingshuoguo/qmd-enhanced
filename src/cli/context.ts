// Store/index lifecycle and model resolution for the CLI (the only mutable CLI state).

import type { Database } from "../storage/db.js";
import { mcpDaemonStateFiles } from "./mcp-pid.js";
import { resolve as pathResolve } from "path";
import { createStore } from "../store.js";
import { RemoteEmbedder } from "../runtime/remote-embed.js";
import { JevReranker, isJevModel } from "../runtime/jev.js";
import { setDefaultLlamaCpp, LlamaCpp } from "../runtime/llm.js";
import { loadConfig, updateConfig, withConfigLocked, type CollectionConfig } from "../config/collections.js";
import { isConfigTrusted, localConfigIsFullyTrusted, sanitizeConfigForTrust } from "./config-trust.js";
import { resolveModels, isRemoteEmbedModel } from "../core/model-presets.js";
import { homedir, resolve } from "../core/paths.js";
import { getDefaultDbPath } from "../storage/schema.js";
import { syncConfigToDb, invalidateConfigHash } from "../storage/collections.js";

// =============================================================================
// Store/DB lifecycle (no legacy singletons in store.ts)
// =============================================================================

export let store: ReturnType<typeof createStore> | null = null;
let storeDbPathOverride: string | undefined;
let currentIndexName = "index";

export function setStoreDbPathOverride(path: string | undefined): void {
  storeDbPathOverride = path;
}

export function getStore(): ReturnType<typeof createStore> {
  if (!store) {
    const activeModels = ensureModelsConfiguredForCli();
    let config: CollectionConfig;
    try {
      config = loadConfig();
    } catch {
      // Keep diagnostics available for invalid YAML without reading any stale
      // untrusted `zh_dict` stored in SQLite.
      store = createStore(storeDbPathOverride, { deferFtsRebuild: true });
      return store;
    }
    // Untrusted project-local custom model URIs/options must not be loaded;
    // status still displays the YAML values via resolveModelsForCli (#889).
    const trusted = isConfigTrusted(config);
    const modelsForLlm = trusted ? activeModels : resolveModels();
    const llm = new LlamaCpp({
      embedModel: modelsForLlm.embed,
      embedOptions: trusted ? config.models?.embedOptions : undefined,
      generateModel: modelsForLlm.generate,
      rerankModel: modelsForLlm.rerank,
      rerankOptions: trusted ? config.models?.rerankOptions : undefined,
    });
    // Defer FTS initialization until AFTER the locked, trust-sanitized config
    // has been synced to SQLite so a previously mirrored `store_config.zh_dict`
    // is stripped before FTS reads any dictionary file on reopen.
    store = createStore(storeDbPathOverride, { deferFtsRebuild: true });
    withConfigLocked((fresh) => {
      syncConfigToDb(store!.db, sanitizeConfigForTrust(fresh));
    });
    setDefaultLlamaCpp(llm);
    store.llm = llm;
  }
  return store;
}

export function getDb(): Database {
  return getStore().db;
}

/** Re-sync YAML config into SQLite after CLI mutations (add/remove/rename collection, context changes) */
export function resyncConfig(): void {
  const s = getStore();
  withConfigLocked((config) => {
    invalidateConfigHash(s.db);
    syncConfigToDb(s.db, sanitizeConfigForTrust(config));
  });
}

export function closeDb(): void {
  if (store) {
    store.close();
    store = null;
  }
}

export function getDbPath(): string {
  return store?.dbPath ?? storeDbPathOverride ?? getDefaultDbPath();
}

export function getActiveIndexName(): string {
  return currentIndexName;
}

export function mcpDaemonPaths(): { cacheDir: string; pidPath: string; logPath: string } {
  const cacheDir = process.env.XDG_CACHE_HOME
    ? resolve(process.env.XDG_CACHE_HOME, "qmd")
    : resolve(homedir(), ".cache", "qmd");
  const { pidFile, logFile } = mcpDaemonStateFiles(getActiveIndexName());
  return {
    cacheDir,
    pidPath: resolve(cacheDir, pidFile),
    logPath: resolve(cacheDir, logFile),
  };
}

export function setIndexName(name: string | null): void {
  let normalizedName = name;
  // Normalize relative paths to prevent malformed database paths. Windows
  // absolute paths (C:\..., \\server\share) are already absolute -- skip
  // pathResolve() for those and sanitize `:` and `\` alongside `/`.
  if (name) {
    const isWindowsAbsolute = /^[a-zA-Z]:[\\/]/.test(name) || /^\\/.test(name);
    if (isWindowsAbsolute || /[\\/]/.test(name)) {
      const absolutePath = isWindowsAbsolute ? name : pathResolve(process.cwd(), name);
      // Replace path separators with underscores to create a valid filename
      normalizedName = absolutePath.replace(/[:\\/]+/g, '_').replace(/^_+/, '');
    }
  }
  currentIndexName = normalizedName || "index";
  storeDbPathOverride = normalizedName ? getDefaultDbPath(normalizedName) : undefined;
  // Reset open handle so next use opens the new index
  closeDb();
}

function ensureVecTable(_db: Database, dimensions: number): void {
  // Store owns the DB; ignore `_db` and ensure vec table on the active store
  getStore().ensureVecTable(dimensions);
}

function resolveAndValidateConfiguredModels(config: CollectionConfig): { embed: string; generate: string; rerank: string } {
  const models = resolveModels(config.models, config.lang);
  const current = config.models ?? {};
  // Invalid remote selection must fail closed, never fall back to local ML.
  if (isRemoteEmbedModel(models.embed)) new RemoteEmbedder(models.embed, current.embedOptions);
  else if (current.embedOptions !== undefined) throw new Error("embedOptions requires a remote embedding URI");
  if (isJevModel(models.rerank)) new JevReranker(models.rerank, current.rerankOptions);
  else if (current.rerankOptions !== undefined) throw new Error("rerankOptions requires a remote rerank model (typesafe:model or http[s]://endpoint#model)");
  return models;
}

function computePersistedModelPatch(config: CollectionConfig): {
  nextModels: NonNullable<CollectionConfig["models"]>;
  needsWrite: boolean;
} {
  const persisted = resolveModels(config.models, config.lang, { ignoreEnv: true });
  const current = config.models ?? {};
  const nextModels: NonNullable<CollectionConfig["models"]> = { ...current };
  let needsWrite = false;

  // Never materialize a generated default into index.yml for a slot that is
  // currently overridden by a QMD_*_MODEL env var: doing so would cause the
  // newly written config pin to shadow the env override on the very next
  // resolution in the same CLI invocation (and never burn the env var either).
  if (current.embed === undefined) {
    if (!process.env.QMD_EMBED_MODEL) {
      nextModels.embed = persisted.embed;
      needsWrite = true;
    }
  } else if (current.embed !== persisted.embed) {
    nextModels.embed = persisted.embed;
    needsWrite = true;
  }

  if (current.generate === undefined) {
    if (!process.env.QMD_GENERATE_MODEL) {
      nextModels.generate = persisted.generate;
      needsWrite = true;
    }
  } else if (current.generate !== persisted.generate) {
    nextModels.generate = persisted.generate;
    needsWrite = true;
  }

  if (current.rerank === undefined) {
    if (!process.env.QMD_RERANK_MODEL) {
      nextModels.rerank = persisted.rerank;
      needsWrite = true;
    }
  } else if (current.rerank !== persisted.rerank) {
    nextModels.rerank = persisted.rerank;
    needsWrite = true;
  }

  return { nextModels, needsWrite };
}

export function ensureModelsConfiguredForCli(): { embed: string; generate: string; rerank: string } {
  let config: CollectionConfig;
  try {
    config = loadConfig();
  } catch {
    return resolveModels(); // Doctor reports the parse error without loading ML.
  }
  let models = resolveAndValidateConfiguredModels(config);
  const initialPatch = computePersistedModelPatch(config);
  if (initialPatch.needsWrite) {
    updateConfig((latest) => {
      models = resolveAndValidateConfiguredModels(latest);
      const lockedPatch = computePersistedModelPatch(latest);
      if (lockedPatch.needsWrite) {
        latest.models = lockedPatch.nextModels;
      }
    });
  }
  return models;
}

export function resolveEmbedModelForCli(): string {
  const uri = ensureModelsConfiguredForCli().embed;
  return isRemoteEmbedModel(uri) ? new RemoteEmbedder(uri, loadConfig().models?.embedOptions).modelName : uri;
}

export function resolveGenerateModelForCli(): string {
  return ensureModelsConfiguredForCli().generate;
}

export function resolveRerankModelForCli(): string {
  return ensureModelsConfiguredForCli().rerank;
}

export function resolveModelsForCli(): { embed: string; generate: string; rerank: string } {
  return ensureModelsConfiguredForCli();
}

/** Models that may actually be loaded. Falls back to defaults/env when a
 *  project-local config's custom URIs are not trusted (#889). */
export function resolveModelsForRuntime(): { embed: string; generate: string; rerank: string } {
  const configured = ensureModelsConfiguredForCli();
  if (localConfigIsFullyTrusted()) return configured;
  return resolveModels();
}
