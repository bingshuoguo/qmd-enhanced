// Trust gate for a project-local .qmd config, and the `qmd trust` command.

import { loadConfig, getConfigPath, type CollectionConfig } from "../config/collections.js";
import {
  decideLocalConfigGate,
  gatedItems,
  hasGatedItems,
  isLocalConfigPath,
  isLocalConfigTrustOptedIn,
  isTrusted,
  listTrusted,
  recordTrust,
  revokeTrust,
  sensitiveDigest,
  type BuiltinModels,
  type GatedItems,
  type SensitiveSnapshot,
} from "../config/trust.js";
import { c } from "./term.js";
import { normalizeEmbedModelAlias, defaultEmbedModelForLang } from "../core/model-presets.js";
import { DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, DEFAULT_QUERY_MODEL } from "../core/model-presets.js";

function builtinModels(): BuiltinModels {
  return {
    embed: DEFAULT_EMBED_MODEL,
    rerank: DEFAULT_RERANK_MODEL,
    generate: DEFAULT_QUERY_MODEL,
  };
}

/**
 * Extract the trust-gated surface from an already-loaded config snapshot.
 */
export function collectSensitiveSnapshotFromConfig(config: CollectionConfig): SensitiveSnapshot {
  return {
    processors: Object.entries(config.collections ?? {})
      .filter(([, col]) => col.processor !== undefined)
      .map(([collection, col]) => ({ collection, spec: col.processor! })),
    hooks: Object.entries(config.collections ?? {})
      .filter(([, col]) => !!col.update)
      .map(([name, col]) => ({ collection: name, command: col.update! })),
    paths: Object.entries(config.collections ?? {}).map(([name, col]) => ({
      collection: name,
      path: col.path,
    })),
    models: {
      embed: config.models?.embed
        ? normalizeEmbedModelAlias(config.models.embed)
        : (config.lang ? defaultEmbedModelForLang(config.lang) : undefined),
      embedOptions: config.models?.embedOptions,
      rerank: config.models?.rerank,
      rerankOptions: config.models?.rerankOptions,
      generate: config.models?.generate,
    },
    ...(config.zh_dict?.trim() ? { zhDict: config.zh_dict.trim() } : {}),
  };
}

/**
 * Gated surface of the active YAML: hooks, collection paths, models, zh_dict.
 * Read from the YAML rather than the synced SQLite copy so `qmd trust`
 * and `qmd update` always digest the same set.
 */
export function collectSensitiveSnapshot(): SensitiveSnapshot {
  return collectSensitiveSnapshotFromConfig(loadConfig());
}

function localConfigDigest(configPath: string, snapshot: SensitiveSnapshot): string {
  return sensitiveDigest(snapshot, configPath, builtinModels());
}

function localConfigGated(configPath: string, snapshot: SensitiveSnapshot): GatedItems {
  return gatedItems(configPath, snapshot, builtinModels());
}

/**
 * True when the given config snapshot is approved under the active config path.
 * Always validate the exact locked snapshot passed to `syncConfigToDb`.
 */
export function isConfigTrusted(config: CollectionConfig): boolean {
  const configPath = getConfigPath();
  if (!isLocalConfigPath(configPath)) return true;
  if (isLocalConfigTrustOptedIn()) return true;
  const snapshot = collectSensitiveSnapshotFromConfig(config);
  const gated = localConfigGated(configPath, snapshot);
  if (!hasGatedItems(gated)) return true;
  return isTrusted(configPath, localConfigDigest(configPath, snapshot));
}

/** True when this process may use the local config's gated fields. */
export function localConfigIsFullyTrusted(): boolean {
  const configPath = getConfigPath();
  if (!isLocalConfigPath(configPath)) return true;
  if (isLocalConfigTrustOptedIn()) return true;
  const snapshot = collectSensitiveSnapshot();
  const gated = localConfigGated(configPath, snapshot);
  if (!hasGatedItems(gated)) return true;
  return isTrusted(configPath, localConfigDigest(configPath, snapshot));
}

/**
 * Strip trust-gated fields (`zh_dict`) from a project-local config when the
 * config has not been approved, so SQLite sync and status commands never read
 * an untrusted file path from a cloned repository.
 */
export function sanitizeConfigForTrust(config: CollectionConfig, trusted?: boolean): CollectionConfig {
  const effectiveTrusted = trusted ?? isConfigTrusted(config);
  if (effectiveTrusted || !config.zh_dict) return config;
  const { zh_dict: _omitted, ...rest } = config;
  return rest;
}

/** Record the active config's current gated set as approved. */
export function trustCurrentConfig(): void {
  const configPath = getConfigPath();
  if (!isLocalConfigPath(configPath)) return;
  recordTrust(configPath, localConfigDigest(configPath, collectSensitiveSnapshot()));
}

/** Ask the user a yes/no question. Only called when stdin and stdout are TTYs. */
async function confirmOnTty(question: string): Promise<boolean> {
  const { createInterface } = await import("node:readline/promises");
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  try {
    const answer = (await rl.question(question)).trim().toLowerCase();
    return answer === "y" || answer === "yes";
  } finally {
    rl.close();
  }
}

function printGatedItems(gated: GatedItems): void {
  if (gated.processors?.length) console.log(`${c.yellow}Collection processor commands require approval: ${gated.processors.map(p => p.collection).join(", ")}${c.reset}`);
  if (gated.rerankOptions !== undefined) {
    console.log(`${c.yellow}Custom remote rerank options (revision/credential variable name)${c.reset}`);
  }
  if (gated.embedOptions !== undefined) {
    console.log(`${c.yellow}Custom remote embedding options (dimensions/revision/credential variable name)${c.reset}`);
  }
  if (gated.hooks.length > 0) {
    console.log(`${c.yellow}This project's config defines update commands:${c.reset}`);
    for (const hook of gated.hooks) {
      console.log(`  ${c.bold}${hook.collection}${c.reset}: ${hook.command}`);
    }
  }
  if (gated.paths.length > 0) {
    console.log(`${c.yellow}Collection paths outside this project:${c.reset}`);
    for (const item of gated.paths) {
      console.log(`  ${c.bold}${item.collection}${c.reset}: ${item.path}`);
    }
  }
  if (gated.models.length > 0) {
    console.log(`${c.yellow}Custom models:${c.reset}`);
    for (const item of gated.models) {
      console.log(`  ${c.bold}${item.slot}${c.reset}: ${item.uri}`);
    }
  }
  if (gated.zhDict !== undefined) {
    console.log(`${c.yellow}Custom Chinese dictionary (zh_dict):${c.reset} ${gated.zhDict}`);
  }
}

/**
 * Decide whether this run may use gated fields from a project-local config
 * (update hooks, out-of-project collection paths, custom model URIs).
 * Returns false when those must be skipped — in-project indexing still
 * proceeds, since that is what the caller asked for.
 */
export async function resolveLocalConfigTrust(): Promise<boolean> {
  const configPath = getConfigPath();
  const snapshot = collectSensitiveSnapshot();
  const gated = localConfigGated(configPath, snapshot);
  if (!hasGatedItems(gated)) return true;

  const decision = decideLocalConfigGate({
    configPath,
    snapshot,
    builtins: builtinModels(),
    isInteractive: !!process.stdin.isTTY && !!process.stdout.isTTY,
  });

  if (decision.action === "run") return true;

  printGatedItems(gated);
  console.log(`${c.dim}Config that came with a checkout is not trusted by default.${c.reset}`);

  if (decision.action === "skip") {
    console.log(`${c.yellow}Skipping them — no terminal to confirm on. Indexing of this project continues.${c.reset}`);
    console.log(`${c.dim}Approve with 'qmde trust', or set QMD_TRUST_LOCAL_CONFIG=1 for unattended runs.${c.reset}\n`);
    return false;
  }

  const approved = await confirmOnTty("Trust this project's .qmd config? [y/N] ");
  if (!approved) {
    console.log(`${c.yellow}Skipped. Indexing of this project continues.${c.reset}\n`);
    return false;
  }
  recordTrust(configPath, decision.digest);
  console.log(`${c.green}Trusted ${configPath}.${c.reset} ${c.dim}Editing a hook, path, or model will ask again.${c.reset}\n`);
  return true;
}

/**
 * `qmd trust [list|revoke]` — approve, inspect or drop the approval for
 * the project-local config in scope (hooks, out-of-project paths, custom models).
 */
export function manageTrust(subcommand?: string): void {
  const configPath = getConfigPath();

  if (subcommand === "list") {
    const records = listTrusted();
    if (records.length === 0) {
      console.log(`${c.dim}No trusted project configs.${c.reset}`);
      return;
    }
    for (const record of records) {
      console.log(`${record.path} ${c.dim}(trusted ${record.trustedAt})${c.reset}`);
    }
    return;
  }

  if (subcommand === "revoke") {
    if (!isLocalConfigPath(configPath)) {
      console.log(`${c.dim}No project-local .qmd config in scope — ${configPath} is your own config and is never gated.${c.reset}`);
      console.log(`${c.dim}Run this from inside the project, or see 'qmde trust list'.${c.reset}`);
      return;
    }
    if (revokeTrust(configPath)) {
      console.log(`${c.green}✓ Revoked trust for ${configPath}${c.reset}`);
    } else {
      console.log(`${c.dim}${configPath} was not trusted.${c.reset}`);
    }
    return;
  }

  if (subcommand) {
    console.error(`Usage: qmde trust [list|revoke]`);
    process.exit(1);
  }

  if (!isLocalConfigPath(configPath)) {
    console.log(`${c.dim}${configPath} is your own config — it is never gated. Nothing to trust.${c.reset}`);
    return;
  }

  const snapshot = collectSensitiveSnapshot();
  const gated = localConfigGated(configPath, snapshot);
  if (!hasGatedItems(gated)) {
    console.log(`${c.dim}${configPath} defines no update commands, out-of-project collection paths, or custom models. Nothing to trust.${c.reset}`);
    return;
  }

  printGatedItems(gated);
  recordTrust(configPath, localConfigDigest(configPath, snapshot));
  console.log(`${c.green}✓ Trusted ${configPath}${c.reset}`);
  console.log(`${c.dim}Editing a hook, out-of-project path, or custom model will ask again. Revoke with 'qmde trust revoke'.${c.reset}`);
}
