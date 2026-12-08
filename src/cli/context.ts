// Store/index lifecycle and model resolution for the CLI (the only mutable CLI state).

import type { Database } from "../db.js";
import { mcpDaemonStateFiles } from "./mcp-pid.js";
import { resolve as pathResolve } from "path";
import { homedir, resolve, createStore, getDefaultDbPath, syncConfigToDb, invalidateConfigHash } from "../store.js";
import { RemoteEmbedder, isRemoteEmbedModel } from "../remote-embed.js";
import { JevReranker, isJevModel } from "../jev.js";
import { setDefaultLlamaCpp, LlamaCpp, resolveModels } from "../llm.js";
import { loadConfig, updateConfig, withConfigLocked, type CollectionConfig } from "../collections.js";
import { localConfigIsFullyTrusted } from "./config-trust.js";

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
      // Keep diagnostics available for invalid YAML. Valid but unsafe remote
      // selections already failed above, outside this parse-only catch.
      store = createStore(storeDbPathOverride);
      return store;
    }
    // Untrusted project-local custom model URIs/options must not be loaded;
    // status still displays the YAML values via resolveModelsForCli (#889).
    const trusted = localConfigIsFullyTrusted();
    const modelsForLlm = trusted ? activeModels : resolveModels();
    const llm = new LlamaCpp({
      embedModel: modelsForLlm.embed,
      embedOptions: trusted ? config.models?.embedOptions : undefined,
      generateModel: modelsForLlm.generate,
      rerankModel: modelsForLlm.rerank,
      rerankOptions: trusted ? config.models?.rerankOptions : undefined,
    });
    store = createStore(storeDbPathOverride);
    // Sync YAML config into SQLite store_collections so store.ts reads from DB.
    withConfigLocked((fresh) => syncConfigToDb(store!.db, fresh));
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
    syncConfigToDb(s.db, config);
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
  const models = resolveModels(config.models);
  const current = config.models ?? {};
  // Invalid remote selection must fail closed, never fall back to local ML.
  if (isRemoteEmbedModel(models.embed)) new RemoteEmbedder(models.embed, current.embedOptions);
  else if (current.embedOptions !== undefined) throw new Error("embedOptions requires a remote embedding URI");
  if (isJevModel(models.rerank)) new JevReranker(models.rerank, current.rerankOptions);
  else if (current.rerankOptions !== undefined) throw new Error("rerankOptions requires a remote rerank model (typesafe:model or http[s]://endpoint#model)");
  return models;
}

export function ensureModelsConfiguredForCli(): { embed: string; generate: string; rerank: string } {
  let config: CollectionConfig;
  try {
    config = loadConfig();
  } catch {
    return resolveModels(); // Doctor reports the parse error without loading ML.
  }
  let models = resolveAndValidateConfiguredModels(config);
  const current = config.models ?? {};
  if (current.embed !== models.embed || current.generate !== models.generate || current.rerank !== models.rerank) {
    updateConfig((latest) => {
      models = resolveAndValidateConfiguredModels(latest);
      latest.models = { ...latest.models, ...models };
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
