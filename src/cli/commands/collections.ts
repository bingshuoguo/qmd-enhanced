// Collection and context management, metadata discovery, and `qmd init`.

import type { Database } from "../../storage/db.js";
import { join as pathJoin, resolve as pathResolve } from "path";
import { realpathSync, existsSync, mkdirSync } from "fs";
import {
  createStore,
} from "../../store.js";
import {
  countDocumentsPendingMetadata,
  countDocumentsWithMetadata,
  listMetadata,
  listMetadataCollectionSummaries,
  MetadataBindingBudgetError,
  type ListMetadataOptions,
  type ListMetadataResult,
} from "../../storage/metadata-store.js";
import { formatMetadataKeySummaries, formatMetadataOverview } from "../metadata-format.js";
import {
  getCollection as getCollectionFromYaml,
  listCollections as yamlListCollections,
  addContext as yamlAddContext,
  removeContext as yamlRemoveContext,
  removeCollection as yamlRemoveCollectionFn,
  renameCollection as yamlRenameCollectionFn,
  setGlobalContext,
  listAllContexts,
  updateConfig,
  hasPendingRename,
  withConfigLocked,
  setConfigSource,
} from "../../config/collections.js";
import { c, formatTimeAgo } from "../term.js";
import { collectSensitiveSnapshot, localConfigIsFullyTrusted, sanitizeConfigForTrust, trustCurrentConfig } from "../config-trust.js";
import {
  store,
  getStore,
  getDb,
  resyncConfig,
  closeDb,
  getDbPath,
  ensureModelsConfiguredForCli,
  setStoreDbPathOverride,
} from "../context.js";
import { resolveModels, parseLanguagePreset, defaultEmbedModelForLang, type LanguagePreset } from "../../core/model-presets.js";
import {
  getPwd,
  getRealPath,
  homedir,
  resolve,
  parseVirtualPath,
  isVirtualPath,
} from "../../core/paths.js";
import {
  listCollections,
  removeCollection,
  deleteStoreCollection,
  hasCollectionIndexState,
  assertFileCollection,
  assertRenameTargetAvailable,
  reconcilePublishedRename,
  syncConfigToDb,
  invalidateConfigHash,
} from "../../storage/collections.js";
import { DEFAULT_GLOB } from "../../core/paths.js";
import {
  collectionSearchFilter,
  parseCliMetadataFilter,
  parseCliMetadataMatch,
  warnPendingMetadata,
} from "../filters.js";
import { indexFiles } from "../index-runner.js";

function sameDirectory(a: string, b: string): boolean {
  try {
    return realpathSync(a) === realpathSync(b);
  } catch {
    return pathResolve(a) === pathResolve(b);
  }
}

export function initLocalIndex(rawLang?: string): void {
  const cwd = getPwd();
  if (sameDirectory(cwd, homedir())) {
    throw new Error("Refusing to initialize a local index in $HOME. The global index is automatically created; run `qmde collection add <path>` for the global index, or run `qmde init` inside a project folder.");
  }

  const lang: LanguagePreset | undefined = rawLang !== undefined ? parseLanguagePreset(rawLang) : undefined;
  const qmdDir = pathJoin(cwd, ".qmd");
  const ymlPath = pathJoin(qmdDir, "index.yml");
  const yamlPath = pathJoin(qmdDir, "index.yaml");
  const configPath = existsSync(yamlPath) ? yamlPath : ymlPath;
  const dbPath = pathJoin(qmdDir, "index.sqlite");

  mkdirSync(qmdDir, { recursive: true });
  setConfigSource({ configPath });
  setStoreDbPathOverride(dbPath);
  closeDb();

  if (!existsSync(configPath)) {
    updateConfig((config) => {
      config.collections ??= {};
      if (lang) config.lang = lang;
      config.models ??= resolveModels(undefined, lang, { ignoreEnv: true });
    });
  } else if (lang) {
    const targetEmbed = defaultEmbedModelForLang(lang);
    updateConfig((config) => {
      config.collections ??= {};
      config.lang = lang;
      config.models = {
        ...config.models,
        ...resolveModels({ ...config.models, embed: targetEmbed }, lang, { ignoreEnv: true }),
        embed: targetEmbed,
      };
      delete config.models.embedOptions;
    });
  } else {
    ensureModelsConfiguredForCli();
  }

  const localStore = createStore(dbPath, { deferFtsRebuild: true });
  try {
    withConfigLocked((config) => {
      syncConfigToDb(localStore.db, sanitizeConfigForTrust(config));
    });
  } finally {
    localStore.close();
  }

  console.log(lang ? `ready to go with new local index (lang: ${lang})` : "ready to go with new local index");
}

/**
 * Detect which collection (if any) contains the given filesystem path.
 * Returns { collectionId, collectionName, relativePath } or null if not in any collection.
 */
function detectCollectionFromPath(db: Database, fsPath: string): { collectionName: string; relativePath: string } | null {
  const realPath = getRealPath(fsPath);

  // Find collections that this path is under from YAML
  const allCollections = yamlListCollections();

  // Find longest matching path
  let bestMatch: { name: string; path: string } | null = null;
  for (const coll of allCollections) {
    if (realPath.startsWith(coll.path + '/') || realPath === coll.path) {
      if (!bestMatch || coll.path.length > bestMatch.path.length) {
        bestMatch = { name: coll.name, path: coll.path };
      }
    }
  }

  if (!bestMatch) return null;

  // Calculate relative path
  let relativePath = realPath;
  if (relativePath.startsWith(bestMatch.path + '/')) {
    relativePath = relativePath.slice(bestMatch.path.length + 1);
  } else if (relativePath === bestMatch.path) {
    relativePath = '';
  }

  return {
    collectionName: bestMatch.name,
    relativePath
  };
}

export async function contextAdd(pathArg: string | undefined, contextText: string): Promise<void> {
  const db = getDb();

  // Handle "/" as global context (applies to all collections)
  if (pathArg === '/') {
    setGlobalContext(contextText);
    resyncConfig();
    console.log(`${c.green}✓${c.reset} Set global context`);
    console.log(`${c.dim}Context: ${contextText}${c.reset}`);
    closeDb();
    return;
  }

  // Resolve path - defaults to current directory if not provided
  let fsPath = pathArg || '.';
  if (fsPath === '.' || fsPath === './') {
    fsPath = getPwd();
  } else if (fsPath.startsWith('~/')) {
    fsPath = homedir() + fsPath.slice(1);
  } else if (!fsPath.startsWith('/') && !fsPath.startsWith('qmd://')) {
    fsPath = resolve(getPwd(), fsPath);
  }

  // Handle virtual paths (qmd://collection/path)
  if (isVirtualPath(fsPath)) {
    const parsed = parseVirtualPath(fsPath);
    if (!parsed) {
      console.error(`${c.yellow}Invalid virtual path: ${fsPath}${c.reset}`);
      process.exit(1);
    }

    const coll = getCollectionFromYaml(parsed.collectionName);
    if (!coll) {
      console.error(`${c.yellow}Collection not found: ${parsed.collectionName}${c.reset}`);
      process.exit(1);
    }

    yamlAddContext(parsed.collectionName, parsed.path, contextText);
    resyncConfig();

    const displayPath = parsed.path
      ? `qmd://${parsed.collectionName}/${parsed.path}`
      : `qmd://${parsed.collectionName}/ (collection root)`;
    console.log(`${c.green}✓${c.reset} Added context for: ${displayPath}`);
    console.log(`${c.dim}Context: ${contextText}${c.reset}`);
    closeDb();
    return;
  }

  // Detect collection from filesystem path
  const detected = detectCollectionFromPath(db, fsPath);
  if (!detected) {
    console.error(`${c.yellow}Path is not in any indexed collection: ${fsPath}${c.reset}`);
    console.error(`${c.dim}Run 'qmde status' to see indexed collections${c.reset}`);
    process.exit(1);
  }

  yamlAddContext(detected.collectionName, detected.relativePath, contextText);
  resyncConfig();

  const displayPath = detected.relativePath ? `qmd://${detected.collectionName}/${detected.relativePath}` : `qmd://${detected.collectionName}/`;
  console.log(`${c.green}✓${c.reset} Added context for: ${displayPath}`);
  console.log(`${c.dim}Context: ${contextText}${c.reset}`);
  closeDb();
}

export function contextList(): void {
  const db = getDb();

  const allContexts = listAllContexts();

  if (allContexts.length === 0) {
    console.log(`${c.dim}No contexts configured. Use 'qmde context add' to add one.${c.reset}`);
    closeDb();
    return;
  }

  console.log(`\n${c.bold}Configured Contexts${c.reset}\n`);

  let lastCollection = '';
  for (const ctx of allContexts) {
    if (ctx.collection !== lastCollection) {
      console.log(`${c.cyan}${ctx.collection}${c.reset}`);
      lastCollection = ctx.collection;
    }

    const displayPath = ctx.path ? `  ${ctx.path}` : '  / (root)';
    console.log(`${displayPath}`);
    console.log(`    ${c.dim}${ctx.context}${c.reset}`);
  }

  closeDb();
}

export function contextRemove(pathArg: string): void {
  if (pathArg === '/') {
    // Remove global context
    setGlobalContext(undefined);
    // Resync so SQLite store_config is updated
    const s = getStore();
    resyncConfig();
    closeDb();
    console.log(`${c.green}✓${c.reset} Removed global context`);
    return;
  }

  // Handle virtual paths
  if (isVirtualPath(pathArg)) {
    const parsed = parseVirtualPath(pathArg);
    if (!parsed) {
      console.error(`${c.yellow}Invalid virtual path: ${pathArg}${c.reset}`);
      process.exit(1);
    }

    const coll = getCollectionFromYaml(parsed.collectionName);
    if (!coll) {
      console.error(`${c.yellow}Collection not found: ${parsed.collectionName}${c.reset}`);
      process.exit(1);
    }

    const success = yamlRemoveContext(coll.name, parsed.path);

    if (!success) {
      console.error(`${c.yellow}No context found for: ${pathArg}${c.reset}`);
      process.exit(1);
    }

    console.log(`${c.green}✓${c.reset} Removed context for: ${pathArg}`);
    return;
  }

  // Handle filesystem paths
  let fsPath = pathArg;
  if (fsPath === '.' || fsPath === './') {
    fsPath = getPwd();
  } else if (fsPath.startsWith('~/')) {
    fsPath = homedir() + fsPath.slice(1);
  } else if (!fsPath.startsWith('/')) {
    fsPath = resolve(getPwd(), fsPath);
  }

  const db = getDb();
  const detected = detectCollectionFromPath(db, fsPath);
  closeDb();

  if (!detected) {
    console.error(`${c.yellow}Path is not in any indexed collection: ${fsPath}${c.reset}`);
    process.exit(1);
  }

  const success = yamlRemoveContext(detected.collectionName, detected.relativePath);

  if (!success) {
    console.error(`${c.yellow}No context found for: qmd://${detected.collectionName}/${detected.relativePath}${c.reset}`);
    process.exit(1);
  }

  console.log(`${c.green}✓${c.reset} Removed context for: qmd://${detected.collectionName}/${detected.relativePath}`);
}

// Collection management commands
export function collectionList(): void {
  const db = getDb();
  const collections = listCollections(db);

  if (collections.length === 0) {
    console.log("No collections found. Run 'qmde collection add .' to create one.");
    closeDb();
    return;
  }

  console.log(`${c.bold}Collections (${collections.length}):${c.reset}\n`);
  const metadataOverviews = listMetadataCollectionSummaries(db, COLLECTION_LIST_METADATA_KEYS);

  for (const coll of collections) {
    const updatedAt = coll.last_modified ? new Date(coll.last_modified) : new Date();
    const timeAgo = formatTimeAgo(updatedAt);
    
    // Get YAML config to check includeByDefault
    const yamlColl = getCollectionFromYaml(coll.name);
    const excluded = yamlColl?.includeByDefault === false;
    const excludeTag = excluded ? ` ${c.yellow}[excluded]${c.reset}` : '';

    console.log(`${c.cyan}${coll.name}${c.reset} ${c.dim}(qmd://${coll.name}/)${c.reset}${excludeTag}`);
    console.log(`  ${c.dim}Pattern:${c.reset}  ${coll.glob_pattern}`);
    if (yamlColl?.ignore?.length) {
      console.log(`  ${c.dim}Ignore:${c.reset}   ${yamlColl.ignore.join(', ')}`);
    }
    console.log(`  ${c.dim}Files:${c.reset}    ${coll.active_count}`);
    const metadataOverview = metadataOverviews.get(coll.name);
    if (metadataOverview) {
      const shownKeys = metadataOverview.keys.map(overview => overview.key);
      const hiddenKeys = metadataOverview.totalKeys - shownKeys.length;
      console.log(`  ${c.dim}Metadata:${c.reset} ${shownKeys.join(', ')}${hiddenKeys > 0 ? `, +${hiddenKeys} more` : ''}`);
    }
    console.log(`  ${c.dim}Updated:${c.reset}  ${timeAgo}`);
    console.log();
  }

  closeDb();
}

/** Key names shown on `collection list`, and keys detailed on `collection show`. */
const COLLECTION_LIST_METADATA_KEYS = 5;

// The Metadata section of `collection show`: top keys by coverage with a
// value preview, and a pointer at the drill-down for the rest.
export function collectionShowMetadata(name: string): void {
  const db = getDb();
  const result = listMetadata(db, { collection: name, keyLimit: COLLECTION_LIST_METADATA_KEYS, valueLimit: 3 });
  const documentsWithMetadata = countDocumentsWithMetadata(db, [name]);
  const pendingMetadata = countDocumentsPendingMetadata(db, [name]);
  closeDb();

  console.log(formatMetadataOverview(result, {
    documentsWithMetadata,
    pendingMetadata,
    drillDownHint: `qmde collection metadata ${name}`,
    colors: c,
  }));
}

/** Canonical --mask, with --glob as the alias OpenClaw and others already pass (#536). */
export function collectionGlobFromCli(values: { mask?: unknown; glob?: unknown }): string {
  const mask = typeof values.mask === "string" && values.mask.length > 0 ? values.mask : undefined;
  const glob = typeof values.glob === "string" && values.glob.length > 0 ? values.glob : undefined;
  return mask ?? glob ?? DEFAULT_GLOB;
}

export async function collectionAdd(pwd: string, globPattern: string, name?: string): Promise<void> {
  // If name not provided, generate from pwd basename
  let collName = name;
  if (!collName) {
    const parts = pwd.split('/').filter(Boolean);
    collName = parts[parts.length - 1] || 'root';
  }

  // Check if collection with this name already exists in YAML
  const existing = getCollectionFromYaml(collName);
  if (existing) {
    console.error(`${c.yellow}Collection '${collName}' already exists.${c.reset}`);
    console.error(`Use a different name with --name <name>`);
    process.exit(1);
  }

  // Check if a collection with this pwd+glob already exists in YAML
  const allCollections = yamlListCollections();
  const existingPwdGlob = allCollections.find(c => c.path === pwd && c.pattern === globPattern);

  if (existingPwdGlob) {
    console.error(`${c.yellow}A collection already exists for this path and pattern:${c.reset}`);
    console.error(`  Name: ${existingPwdGlob.name} (qmd://${existingPwdGlob.name}/)`);
    console.error(`  Pattern: ${globPattern}`);
    console.error(`\nUse 'qmde update' to re-index it, or remove it first with 'qmde collection remove ${existingPwdGlob.name}'`);
    process.exit(1);
  }

  // Typing a path does not approve unrelated processor commands or zh_dict in this config.
  const snap = collectSensitiveSnapshot();
  const mayRefreshTrust = (!snap.processors?.length && !snap.zhDict) || localConfigIsFullyTrusted();
  // Add to YAML config + sync to SQLite
  const { addCollection } = await import("../../config/collections.js");
  inspectExistingIndex(db => assertFileCollection(db, collName));
  addCollection(collName, pwd, globPattern);
  // The user just typed this path, so it needs no separate approval (#889).
  if (mayRefreshTrust) trustCurrentConfig();
  resyncConfig();

  // Create the collection and index files
  console.log(`Creating collection '${collName}'...`);
  const newColl = getCollectionFromYaml(collName);
  await indexFiles(pwd, globPattern, collName, false, newColl?.ignore);
  console.log(`${c.green}✓${c.reset} Collection '${collName}' created successfully`);
}

/** Inspect leftover index state without materializing model defaults in YAML. */
function inspectExistingIndex<T>(inspect: (db: Database) => T): T | undefined {
  if (store) return inspect(store.db);
  const dbPath = getDbPath();
  if (!dbPath.startsWith("file:") && !existsSync(dbPath)) return undefined;
  const probe = createStore(dbPath, { deferFtsRebuild: true });
  try {
    return inspect(probe.db);
  } finally {
    probe.close();
  }
}

export function collectionRemove(name: string): void {
  if (!getCollectionFromYaml(name) && !inspectExistingIndex(db => hasCollectionIndexState(db, name))) {
    console.error(`${c.yellow}Collection not found: ${name}${c.reset}`);
    console.error(`Run 'qmde collection list' to see available collections.`);
    process.exit(1);
  }
  const db = getDb();
  let result = { deletedDocs: 0, cleanedHashes: 0 };
  const removed = yamlRemoveCollectionFn(name, () => db.transaction(() => {
    let changed: boolean;
    if (hasCollectionIndexState(db, name)) {
      result = removeCollection(db, name);
      changed = true;
    } else {
      changed = deleteStoreCollection(db, name);
    }
    invalidateConfigHash(db);
    return changed;
  }).immediate());
  closeDb();
  if (!removed) {
    console.error(`${c.yellow}Collection not found: ${name}${c.reset}`);
    console.error(`Run 'qmde collection list' to see available collections.`);
    process.exit(1);
  }

  console.log(`${c.green}✓${c.reset} Removed collection '${name}'`);
  console.log(`  Deleted ${result.deletedDocs} documents`);
  if (result.cleanedHashes > 0) {
    console.log(`  Cleaned up ${result.cleanedHashes} orphaned content hashes`);
  }
}

export function collectionRename(oldName: string, newName: string): void {
  const original = getCollectionFromYaml(oldName);
  if (!original && !hasPendingRename(oldName, newName)) {
    console.error(`${c.yellow}Collection not found: ${oldName}${c.reset}`);
    console.error(`Run 'qmde collection list' to see available collections.`);
    process.exit(1);
  }
  if (original && getCollectionFromYaml(newName)) {
    console.error(`${c.yellow}Collection name already exists: ${newName}${c.reset}`);
    console.error(`Choose a different name or remove the existing collection first.`);
    process.exit(1);
  }
  const db = getDb();
  assertRenameTargetAvailable(db, newName);
  const renamed = yamlRenameCollectionFn(oldName, newName, () => db.transaction(() => {
    const changed = reconcilePublishedRename(db, oldName, newName);
    invalidateConfigHash(db);
    return changed;
  }).immediate());
  closeDb();
  if (!renamed) {
    console.error(`${c.yellow}Collection not found: ${oldName}${c.reset}`);
    console.error(`Run 'qmde collection list' to see available collections.`);
    process.exit(1);
  }

  console.log(`${c.green}✓${c.reset} Renamed collection '${oldName}' to '${newName}'`);
  console.log(`  Virtual paths updated: ${c.cyan}qmd://${oldName}/${c.reset} → ${c.cyan}qmd://${newName}/${c.reset}`);
}

// Metadata discovery drill-down. Collection names are already validated;
// an empty list means the default collections resolved to nothing, which
// the store reads as "every collection" exactly as search does.
export function collectionMetadata(collectionNames: string[], options: ListMetadataOptions): void {
  const db = getDb();

  if (listCollections(db).length === 0) {
    console.log("No collections found. Run 'qmde collection add .' to create one.");
    closeDb();
    return;
  }

  // Discovery always applies the extraction gate, filter or not.
  warnPendingMetadata(db, collectionNames);

  let result: ListMetadataResult;
  try {
    result = listMetadata(db, { ...options, collection: collectionSearchFilter(collectionNames) });
  } catch (error) {
    if (!(error instanceof MetadataBindingBudgetError)) throw error;
    closeDb();
    console.error(`${c.yellow}${error.message}${c.reset}`);
    process.exit(1);
  }
  closeDb();

  const selection = options.match || options.filter;
  console.log(formatMetadataKeySummaries(result, {
    showCollections: collectionNames.length !== 1,
    valueWindowHint: "--value-limit <n>, --value-offset <n>, or --all-values",
    keyWindowHint: "--key-limit <n>, --key-offset <n>, or --all-keys",
    keyOffset: options.keyOffset ?? 0,
    keyOffsetLabel: "--key-offset",
    emptyMessage: selection
      ? "No metadata matches. Run 'qmde collection metadata' without --match or --filter to see which keys exist."
      : "No metadata found. Add qmd.metadata frontmatter and run 'qmde update'.",
    colors: c,
  }));
}

// Parse the discovery-specific flags; exits with usage on a bad value.
export function parseCliMetadataOptions(values: Record<string, unknown>): ListMetadataOptions {
  const options: ListMetadataOptions = {
    match: parseCliMetadataMatch(values.match),
    filter: parseCliMetadataFilter(values.filter),
  };

  // Discovery windows two dimensions, so the single-window search flags
  // have no reading here. Point at the flags that do.
  if (values.n !== undefined) {
    console.error("-n is not an option of 'qmde collection metadata'");
    console.error("Use --value-limit <n> for values per key, or --key-limit <n> for keys");
    process.exit(1);
  }
  if (values.all) {
    console.error("--all is not an option of 'qmde collection metadata'");
    console.error("Use --all-values, --all-keys, or both");
    process.exit(1);
  }

  const formatAlias = ["json", "csv", "md", "xml", "files"].find(flag => values[flag]);
  const format = typeof values.format === "string" ? values.format.trim().toLowerCase() : undefined;
  if (formatAlias || (format !== undefined && format !== "cli")) {
    console.error(`${formatAlias ? `--${formatAlias}` : `--format ${String(values.format)}`} is not supported by 'qmde collection metadata'`);
    console.error("This command prints text. Use the SDK, MCP metadata tool, or POST /metadata for structured output");
    process.exit(1);
  }

  if (values["all-keys"]) {
    options.keyLimit = Infinity;
  } else if (values["key-limit"] !== undefined) {
    options.keyLimit = parsePositiveInteger(values["key-limit"], "--key-limit");
  }
  if (values["key-offset"] !== undefined) {
    options.keyOffset = parseNonNegativeInteger(values["key-offset"], "--key-offset");
  }

  if (values["all-values"]) {
    options.valueLimit = Infinity;
  } else if (values["value-limit"] !== undefined) {
    options.valueLimit = parsePositiveInteger(values["value-limit"], "--value-limit");
  }
  if (values["value-offset"] !== undefined) {
    options.valueOffset = parseNonNegativeInteger(values["value-offset"], "--value-offset");
  }

  if (values["min-count"] !== undefined) {
    options.minCount = parsePositiveInteger(values["min-count"], "--min-count");
  }

  if (values.sort !== undefined) {
    if (values.sort !== "count" && values.sort !== "value") {
      console.error(`Invalid --sort value: ${String(values.sort)}`);
      console.error("Valid: count, value");
      process.exit(1);
    }
    options.sort = values.sort;
  }

  return options;
}

function parsePositiveInteger(raw: unknown, flag: string): number {
  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed) || parsed < 1) {
    console.error(`Invalid ${flag} value: ${String(raw)}`);
    console.error(`${flag} must be a positive safe integer`);
    process.exit(1);
  }
  return parsed;
}

function parseNonNegativeInteger(raw: unknown, flag: string): number {
  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed) || parsed < 0) {
    console.error(`Invalid ${flag} value: ${String(raw)}`);
    console.error(`${flag} must be a non-negative safe integer`);
    process.exit(1);
  }
  return parsed;
}
