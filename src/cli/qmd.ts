import { openDatabase } from "../storage/db.js";
import { spawn as nodeSpawn } from "child_process";
import {
  MCP_DAEMON_EXIT_SECTION_BUDGET_MS,
  claimMcpDaemonPidfile,
  pidfileRecordsPid,
  readMcpDaemonPidState,
  removeMcpDaemonPidfileIfRecords,
  stopMcpDaemon,
  waitForDaemonChildIdentity,
  waitForDaemonPidfileOwnership,
} from "./mcp-pid.js";
import { fileURLToPath } from "url";
import { dirname, join as pathJoin } from "path";
import { parseArgs } from "util";
import type { HttpServerHandle } from "../mcp/server.js";
import { realpathSync, statSync, existsSync, openSync, closeSync, mkdirSync } from "fs";
import { isJevModel } from "../runtime/jev.js";
import { disposeDefaultLlamaCpp, pullModels, DEFAULT_MODEL_CACHE_DIR } from "../runtime/llm.js";
import {
  formatSearchResults,
  formatDocuments,
  type OutputFormat,
} from "./formatter.js";
import {
  setConfigIndexName,
  setConfigSource,
  findLocalConfigPath,
  getLocalDbPath,
  getConfigPath,
  configExists,
} from "../config/collections.js";
import {
  c,
  formatBytes,
} from "./term.js";
import {
  collectSensitiveSnapshot,
  localConfigIsFullyTrusted,
  trustCurrentConfig,
  resolveLocalConfigTrust,
  manageTrust,
} from "./config-trust.js";
import {
  getDb,
  closeDb,
  getDbPath,
  mcpDaemonPaths,
  setIndexName,
  resolveModelsForRuntime,
  setStoreDbPathOverride,
} from "./context.js";
import { showSkillsHelp, showHelp, printDoctorHint, showVersion } from "./help.js";
import { getDocument, multiGet, listFiles } from "./commands/docs.js";
import type { OutputOptions } from "./output.js";
import { showSkill, outputSkillsJson, runSkillsCommand, installSkill } from "./commands/skills.js";
import { showStatus, showDoctor } from "./commands/doctor.js";
import { runConfigCommand } from "./commands/config.js";
import {
  resolveCollectionFilter,
  search,
  vectorSearch,
  querySearch,
} from "./commands/search.js";
import {
  updateCollections,
  parseEmbedBatchOption,
  parseChunkStrategy,
  parseEmbedTimeoutOption,
  vectorIndex,
} from "./commands/indexing.js";
import {
  initLocalIndex,
  contextAdd,
  contextList,
  contextRemove,
  collectionList,
  collectionShowMetadata,
  collectionGlobFromCli,
  collectionAdd,
  collectionRemove,
  collectionRename,
  collectionMetadata,
  parseCliMetadataOptions,
} from "./commands/collections.js";
import { resolveEmbedModel, resolveGenerateModel, resolveRerankModel, isRemoteEmbedModel } from "../core/model-presets.js";
import {
  getPwd,
  getRealPath,
  resolve,
  handelize,
} from "../core/paths.js";
import {
  enableProductionMode,
} from "../storage/schema.js";
import {
  insertEmbedding,
} from "../storage/vectors.js";
import {
  toVirtualPath,
} from "../storage/collections.js";
import {
  findActiveDocument,
} from "../storage/documents.js";
import {
  previewCleanup,
  runCleanup,
  type VectorTableLayout,
} from "../storage/maintenance.js";
import {
  getStatus,
} from "../storage/health.js";
import {
  type ReindexResult,
} from "../indexing/write-batch.js";
import {
  clearAllEmbeddings,
} from "../indexing/embed.js";
import {
  findSimilarFiles,
  DEFAULT_MULTI_GET_MAX_BYTES,
} from "../retrieval/lookup.js";
import {
  parseCliMetadataFilter,
} from "./filters.js";
import {
  getCacheKey,
  getCachedResult,
  setCachedResult,
} from "../storage/cache.js";
import {
  getCollectionsWithoutContext,
  getTopLevelPathsWithoutContext,
} from "../storage/contexts.js";
export { parseStructuredQuery } from "./commands/search.js";
export { checkEmbeddingVectorSamples } from "./commands/doctor.js";
export { buildEditorUri, termLink } from "./output.js";
export { resolveEmbedModelForCli, resolveGenerateModelForCli, resolveRerankModelForCli } from "./context.js";

// NOTE: enableProductionMode() is intentionally NOT called at module scope here.
// Importing this module for its exports (e.g. buildEditorUri, termLink from
// test/cli.test.ts) must not flip the global production flag, as that leaks
// into unrelated tests that rely on the default (development) database path
// resolution. The flag is flipped inside the CLI's main-module guard below so
// it only fires when qmd is actually invoked as a script.

type CliLifecycleWritable = {
  write(chunk: string | Uint8Array, callback?: (error?: Error | null) => void): boolean;
};

type FinishSuccessfulCliCommandOptions = {
  command: string;
  format?: OutputFormat;
  cleanup?: () => Promise<void>;
  exit?: (code: number) => void;
  stdout?: CliLifecycleWritable;
  stderr?: CliLifecycleWritable;
};

async function flushWritable(stream: CliLifecycleWritable): Promise<void> {
  await new Promise<void>((resolve) => {
    stream.write("", () => resolve());
  });
}

/**
 * Finish a successful CLI command after output has been flushed.
 *
 * We deliberately do NOT call `process.exit(0)`. `process.exit()` skips
 * Node's `beforeExit` event, and node-llama-cpp registers a `beforeExit` hook
 * that auto-disposes its native handles. On darwin, without that hook firing,
 * libggml-metal's static `ggml_metal_device` destructor asserts on a
 * non-empty residency-set collection during `__cxa_finalize_ranges` and
 * dumps a multi-kB backtrace (upstream ggml-org/llama.cpp#22593, fix open as
 * PR #22595). Empirically, even with explicit `disposeDefaultLlamaCpp()` the
 * direct `process.exit(0)` path still trips the assertion — letting the
 * event loop drain naturally is what actually clears the rsets.
 *
 * So: set `process.exitCode = 0` and return. The main module finishes, the
 * event loop drains, `beforeExit` fires, native resources tear down in
 * order, and the process exits cleanly. The `GGML_METAL_NO_RESIDENCY=1` env
 * var that `bin/qmd` exports is a defense-in-depth safety net for paths
 * that still call `process.exit()` after loading the native binding
 * (signal handlers, error paths, `bun test`).
 *
 * If the caller passes an explicit `exit` for testability, we honor it —
 * the lifecycle tests verify the legacy flush → cleanup → exit ordering.
 * Production callers must not pass `exit`.
 */
export async function finishSuccessfulCliCommand(options: FinishSuccessfulCliCommandOptions): Promise<void> {
  const stderr = options.stderr ?? process.stderr;

  await flushWritable(options.stdout ?? process.stdout);

  try {
    await (options.cleanup ?? disposeDefaultLlamaCpp)();
  } catch (error) {
    stderr.write(
      `QMD Warning: cleanup after successful output failed (${error instanceof Error ? error.message : String(error)}); exiting 0 because command output completed.\n`
    );
  }
  await flushWritable(stderr);

  if (options.exit) {
    options.exit(0);
    return;
  }

  process.exitCode = 0;
}

function describeVectorLayout(layout: VectorTableLayout): string {
  return `${layout.chunks} chunks for ${layout.neededChunks} needed, ${Math.round(layout.occupancy * 100)}% useful`;
}

// Parse CLI arguments using util.parseArgs
function parseCLI() {
  const { values, positionals } = parseArgs({
    args: process.argv.slice(2), // Skip node and script path
    options: {
      // Global options
      index: {
        type: "string",
      },
      context: {
        type: "string",
      },
      help: { type: "boolean", short: "h" },
      version: { type: "boolean", short: "v" },
      skill: { type: "boolean" },
      global: { type: "boolean" },
      yes: { type: "boolean" },
      // Search options
      n: { type: "string" },
      "min-score": { type: "string" },
      all: { type: "boolean" },
      full: { type: "boolean" },
      format: { type: "string" },          // preferred: --format cli|json|csv|md|xml|files
      // Legacy boolean format aliases. Kept working for back-compat but
      // omitted from the documented help; prefer `--format <kind>`.
      csv: { type: "boolean" },
      md: { type: "boolean" },
      xml: { type: "boolean" },
      files: { type: "boolean" },
      json: { type: "boolean" },
      explain: { type: "boolean" },
      collection: { type: "string", short: "c", multiple: true },  // Filter by collection(s)
      filter: { type: "string" },  // Metadata filter (JSON AST) for search/vsearch/query/collection metadata
      // Metadata discovery options (collection metadata)
      match: { type: "string" },  // Metadata match (JSON AST) over the entries reported
      "key-limit": { type: "string" },  // keys reported (default 50)
      "key-offset": { type: "string" },  // keys skipped before the window
      "all-keys": { type: "boolean" },  // remove the key window
      "value-limit": { type: "string" },  // values reported per key (default 10)
      "value-offset": { type: "string" },  // values skipped per key before the window
      "all-values": { type: "boolean" },  // remove the value window
      sort: { type: "string" },  // count (default) | value
      "min-count": { type: "string" },  // drop values held by fewer documents
      // Collection options
      name: { type: "string" },  // collection name
      mask: { type: "string" },  // glob pattern
      glob: { type: "string" },  // alias for --mask (OpenClaw / #536)
      // Embed options
      force: { type: "boolean", short: "f" },
      "max-docs-per-batch": { type: "string" },
      "max-batch-mb": { type: "string" },
      timeout: { type: "string" },  // embed session cap in minutes (0 = no limit; default 30)
      // Update options
      pull: { type: "boolean" },  // git pull before update
      refresh: { type: "boolean" },
      progress: { type: "boolean" },  // qmde pull: show node-llama-cpp download progress bar
      "dry-run": { type: "boolean" },  // cleanup: report what would be removed
      // Get options
      l: { type: "string" },  // max lines
      from: { type: "string" },  // start line
      "max-bytes": { type: "string" },  // max bytes for multi-get
      "line-numbers": { type: "boolean" },  // add line numbers to output (search; default on for get/multi-get)
      "no-line-numbers": { type: "boolean" },  // disable line numbers for get/multi-get
      "full-path": { type: "boolean" },  // show on-disk paths instead of qmd:// (get/multi-get/search/query)
      // Query options
      "candidate-limit": { type: "string", short: "C" },
      "no-rerank": { type: "boolean", default: false },
      "no-gpu": { type: "boolean", default: false },
      intent: { type: "string" },
      // Benchmark v2 options
      run: { type: "string" },
      model: { type: "string" },
      only: { type: "string" },
      "check-index": { type: "boolean" },
      // Chunking options
      "chunk-strategy": { type: "string" },  // "regex" (default) or "auto" (AST for code files)
      // Language preset option (init --lang en|zh|multi)
      lang: { type: "string" },
      // MCP HTTP transport options
      http: { type: "boolean" },
      daemon: { type: "boolean" },
      port: { type: "string" },
      host: { type: "string" },
    },
    allowPositionals: true,
    strict: false, // Allow unknown options to pass through
  });

  if (values["no-gpu"]) {
    process.env.QMD_FORCE_CPU = "1";
  }

  // Select index name (default: "index"). If no explicit --index is supplied,
  // a project-local .qmd/index.yaml overrides the global config/cache paths.
  const indexName = values.index as string | undefined;
  if (indexName) {
    setIndexName(indexName);
    setConfigIndexName(indexName);
    setConfigSource();
  } else {
    const localConfigPath = findLocalConfigPath();
    if (localConfigPath) {
      setConfigSource({ configPath: localConfigPath });
      setStoreDbPathOverride(getLocalDbPath(localConfigPath));
      closeDb();
    } else {
      setConfigSource();
    }
  }

  // Determine output format. Prefer --format <kind>; fall back to the
  // legacy boolean aliases (--csv/--md/--xml/--files/--json) which remain
  // wired up for back-compat but are no longer documented.
  let format: OutputFormat = "cli";
  const rawFormat = typeof values.format === "string" ? values.format.toLowerCase().trim() : "";
  const VALID_FORMATS: ReadonlyArray<OutputFormat> = ["cli", "json", "csv", "md", "xml", "files"];
  if (rawFormat) {
    if ((VALID_FORMATS as ReadonlyArray<string>).includes(rawFormat)) {
      format = rawFormat as OutputFormat;
    } else {
      console.error(`Unknown --format value: ${values.format}`);
      console.error(`Valid: ${VALID_FORMATS.join(", ")}`);
      process.exit(1);
    }
  } else if (values.csv) format = "csv";
  else if (values.md) format = "md";
  else if (values.xml) format = "xml";
  else if (values.files) format = "files";
  else if (values.json) format = "json";

  // Default limit: 20 for --files/--json, 5 otherwise
  // --all means return all results (use very large limit)
  const defaultLimit = (format === "files" || format === "json") ? 20 : 5;
  const isAll = !!values.all;

  const opts: OutputOptions = {
    format,
    full: !!values.full,
    limit: isAll ? 100000 : (values.n ? parseInt(String(values.n), 10) || defaultLimit : defaultLimit),
    minScore: values["min-score"] ? parseFloat(String(values["min-score"])) || 0 : 0,
    all: isAll,
    collection: values.collection as string[] | undefined,
    lineNumbers: !!values["line-numbers"],
    candidateLimit: values["candidate-limit"] ? parseInt(String(values["candidate-limit"]), 10) : undefined,
    skipRerank: !!values["no-rerank"],
    explain: !!values.explain,
    intent: values.intent as string | undefined,
    chunkStrategy: parseChunkStrategy(values["chunk-strategy"]),
    fullPath: !!values["full-path"],
  };

  return {
    command: positionals[0] || "",
    args: positionals.slice(1),
    query: positionals.slice(1).join(" "),
    opts,
    values,
  };
}

function exitWithError(error: unknown, code = 1): never {
  console.error(error instanceof Error ? error.message : String(error));
  printDoctorHint();
  process.exit(code);
}

// Main CLI - only run if this is the main module
const __filename = fileURLToPath(import.meta.url);
const argv1 = process.argv[1];
const isMain = argv1 === __filename
  || argv1?.endsWith("/qmd.ts")
  || argv1?.endsWith("/qmd.js")
  || (argv1 != null && realpathSync(argv1) === __filename);
if (isMain) {
  // Flip to production mode only when this module is executed as the CLI
  // entrypoint, not when imported for its exports. Tests must set INDEX_PATH
  // or use createStore() with an explicit path.
  enableProductionMode();

  const cli = parseCLI();

  if (cli.values.version) {
    showVersion();
    process.exit(0);
  }

  if (cli.values.skill) {
    showSkill();
    process.exit(0);
  }

  if (cli.values.help && cli.command === "skill") {
    console.log("Usage: qmde skill <show|install> [options]");
    console.log("");
    console.log("Commands:");
    console.log("  show                 Print the QMD skill");
    console.log("  install              Install QMD skill into ./.agents/skills/qmd");
    console.log("");
    console.log("Options:");
    console.log("  --global             Install into ~/.agents/skills/qmd");
    console.log("  --yes                Also create the .claude/skills/qmd symlink");
    console.log("  -f, --force          Replace existing install or symlink");
    process.exit(0);
  }

  if (!cli.command || cli.values.help) {
    showHelp();
    process.exit(cli.values.help ? 0 : 1);
  }

  switch (cli.command) {
    case "context": {
      const subcommand = cli.args[0];
      if (!subcommand) {
        console.error("Usage: qmde context <add|list|rm>");
        console.error("");
        console.error("Commands:");
        console.error("  qmde context add [path] \"text\"  - Add context (defaults to current dir)");
        console.error("  qmde context add / \"text\"       - Add global context to all collections");
        console.error("  qmde context list                - List all contexts");
        console.error("  qmde context rm <path>           - Remove context");
        process.exit(1);
      }

      switch (subcommand) {
        case "add": {
          if (cli.args.length < 2) {
            console.error("Usage: qmde context add [path] \"text\"");
            console.error("");
            console.error("Examples:");
            console.error("  qmde context add \"Context for current directory\"");
            console.error("  qmde context add . \"Context for current directory\"");
            console.error("  qmde context add /subfolder \"Context for subfolder\"");
            console.error("  qmde context add / \"Global context for all collections\"");
            console.error("");
            console.error("  Using virtual paths:");
            console.error("  qmde context add qmd://journals/ \"Context for entire journals collection\"");
            console.error("  qmde context add qmd://journals/2024 \"Context for 2024 journals\"");
            process.exit(1);
          }

          let pathArg: string | undefined;
          let contextText: string;

          // Check if first arg looks like a path or if it's the context text
          const firstArg = cli.args[1] || '';
          const secondArg = cli.args[2];

          if (secondArg) {
            // Two args: path + context
            pathArg = firstArg;
            contextText = cli.args.slice(2).join(" ");
          } else {
            // One arg: context only (use current directory)
            pathArg = undefined;
            contextText = firstArg;
          }

          await contextAdd(pathArg, contextText);
          break;
        }

        case "list": {
          contextList();
          break;
        }

        case "rm":
        case "remove": {
          if (cli.args.length < 2 || !cli.args[1]) {
            console.error("Usage: qmde context rm <path>");
            console.error("Examples:");
            console.error("  qmde context rm /");
            console.error("  qmde context rm qmd://journals/2024");
            process.exit(1);
          }
          contextRemove(cli.args[1]);
          break;
        }

        default:
          console.error(`Unknown subcommand: ${subcommand}`);
          console.error("Available: add, list, rm");
          process.exit(1);
      }
      break;
    }

    case "get": {
      if (!cli.args[0]) {
        console.error("Usage: qmde get <filepath>[:from[:count]] [--from <line>] [-l <lines>] [--no-line-numbers] [--full-path]");
        process.exit(1);
      }
      const fromLine = cli.values.from ? parseInt(cli.values.from as string, 10) : undefined;
      const maxLines = cli.values.l ? parseInt(cli.values.l as string, 10) : undefined;
      // Line numbers default ON for get; opt out with --no-line-numbers.
      const getLineNumbers = !cli.values["no-line-numbers"];
      getDocument(cli.args[0], fromLine, maxLines, getLineNumbers, !!cli.values["full-path"]);
      break;
    }

    case "multi-get": {
      if (!cli.args[0]) {
        console.error("Usage: qmde multi-get <pattern> [-l <lines>] [--max-bytes <bytes>] [--no-line-numbers] [--full-path] [--format json|csv|md|xml|files]");
        console.error("  pattern: glob (e.g., 'journals/2025-05*.md') or comma-separated list");
        process.exit(1);
      }
      const maxLinesMulti = cli.values.l ? parseInt(cli.values.l as string, 10) : undefined;
      const maxBytes = cli.values["max-bytes"] ? parseInt(cli.values["max-bytes"] as string, 10) : DEFAULT_MULTI_GET_MAX_BYTES;
      // Line numbers default ON for multi-get; opt out with --no-line-numbers.
      const mgLineNumbers = !cli.values["no-line-numbers"];
      multiGet(cli.args[0], maxLinesMulti, maxBytes, cli.opts.format, mgLineNumbers, !!cli.values["full-path"]);
      break;
    }

    case "ls": {
      listFiles(cli.args[0]);
      break;
    }

    case "collection": {
      const subcommand = cli.args[0];
      switch (subcommand) {
        case "list": {
          collectionList();
          break;
        }

        case "add": {
          const pwd = cli.args[1];
          if (!pwd) {
            console.error("Usage: qmde collection add <path> [--name NAME] [--mask GLOB]");
            console.error("  Pass '.' to index the current directory.");
            console.error("  --mask / --glob: glob (default **/*.md), brace group, or comma-separated list");
            process.exit(1);
          }
          const resolvedPwd = pwd === '.' ? getPwd() : getRealPath(resolve(pwd));
          const globPattern = collectionGlobFromCli(cli.values);
          const name = cli.values.name as string | undefined;

          if (!existsSync(resolvedPwd)) {
            console.error(`${c.yellow}Collection path does not exist.${c.reset}`);
            console.error(`  Received: ${pwd}`);
            console.error(`  Resolved: ${resolvedPwd}`);
            console.error("Provide an existing directory and run 'qmde collection add <path>' again.");
            process.exit(1);
          }

          if (!statSync(resolvedPwd).isDirectory()) {
            console.error(`${c.yellow}Collection path is not a directory.${c.reset}`);
            console.error(`  Received: ${pwd}`);
            console.error(`  Resolved: ${resolvedPwd}`);
            console.error("Choose a directory and run 'qmde collection add <path>' again.");
            process.exit(1);
          }

          await collectionAdd(resolvedPwd, globPattern, name);
          break;
        }

        case "remove":
        case "rm": {
          if (!cli.args[1]) {
            console.error("Usage: qmde collection remove <name>");
            console.error("  Use 'qmde collection list' to see available collections");
            process.exit(1);
          }
          collectionRemove(cli.args[1]);
          break;
        }

        case "rename":
        case "mv": {
          if (!cli.args[1] || !cli.args[2]) {
            console.error("Usage: qmde collection rename <old-name> <new-name>");
            console.error("  Use 'qmde collection list' to see available collections");
            process.exit(1);
          }
          collectionRename(cli.args[1], cli.args[2]);
          break;
        }

        case "set-update":
        case "update-cmd": {
          const name = cli.args[1];
          const cmd = cli.args.slice(2).join(' ') || null;
          if (!name) {
            console.error("Usage: qmde collection update-cmd <name> [command]");
            console.error("  Set the command to run before indexing (e.g., 'git pull')");
            console.error("  Omit command to clear it");
            process.exit(1);
          }
          const { updateCollectionSettings, getCollection } = await import("../config/collections.js");
          const col = getCollection(name);
          if (!col) {
            console.error(`Collection not found: ${name}`);
            process.exit(1);
          }
          const snap = collectSensitiveSnapshot();
          const mayRefreshTrust = (!snap.processors?.length && !snap.zhDict) || localConfigIsFullyTrusted();
          updateCollectionSettings(name, { update: cmd });
          // The user just typed this command, so it needs no separate approval;
          // re-record so the digest covers the new hook set (#886).
          if (mayRefreshTrust) trustCurrentConfig();
          if (cmd) {
            console.log(`✓ Set update command for '${name}': ${cmd}`);
          } else {
            console.log(`✓ Cleared update command for '${name}'`);
          }
          break;
        }

        case "include":
        case "exclude": {
          const name = cli.args[1];
          if (!name) {
            console.error(`Usage: qmde collection ${subcommand} <name>`);
            console.error(`  ${subcommand === 'include' ? 'Include' : 'Exclude'} collection in default queries`);
            process.exit(1);
          }
          const { updateCollectionSettings, getCollection } = await import("../config/collections.js");
          const col = getCollection(name);
          if (!col) {
            console.error(`Collection not found: ${name}`);
            process.exit(1);
          }
          const include = subcommand === 'include';
          updateCollectionSettings(name, { includeByDefault: include });
          console.log(`✓ Collection '${name}' ${include ? 'included in' : 'excluded from'} default queries`);
          break;
        }

        case "show":
        case "info": {
          const name = cli.args[1];
          if (!name) {
            console.error("Usage: qmde collection show <name>");
            process.exit(1);
          }
          const { getCollection } = await import("../config/collections.js");
          const col = getCollection(name);
          if (!col) {
            console.error(`Collection not found: ${name}`);
            process.exit(1);
          }
          console.log(`Collection: ${name}`);
          console.log(`  Path:     ${col.path}`);
          console.log(`  Pattern:  ${col.pattern}`);
          console.log(`  Include:  ${col.includeByDefault !== false ? 'yes (default)' : 'no'}`);
          if (col.update) {
            console.log(`  Update:   ${col.update}`);
          }
          if (col.context) {
            const ctxCount = Object.keys(col.context).length;
            console.log(`  Contexts: ${ctxCount}`);
          }
          collectionShowMetadata(name);
          break;
        }

        case "metadata": {
          // Positional names are optional; omitted means the default
          // collections, as an unscoped search does.
          const rawNames = cli.args.length > 1 ? cli.args.slice(1) : undefined;
          const collectionNames = resolveCollectionFilter(rawNames, true);
          collectionMetadata(collectionNames, parseCliMetadataOptions(cli.values));
          break;
        }

        case "help":
        case undefined: {
          console.log("Usage: qmde collection <command> [options]");
          console.log("");
          console.log("Commands:");
          console.log("  list                      List all collections");
          console.log("  add <path> [--name NAME] [--mask|--glob GLOB]  Add a collection");
          console.log("  remove <name>             Remove a collection");
          console.log("  rename <old> <new>        Rename a collection");
          console.log("  show <name>               Show collection details");
          console.log("  metadata [name...]        Discover metadata keys, types, and value counts");
          console.log("    --match <json>          Report only metadata entries matching this condition");
          console.log("                            (same AST as --filter; 'field' is the entry's key or value)");
          console.log("    --filter <json>         Count only documents matching a metadata filter");
          console.log("    --key-limit <n>         Keys reported (default 50), --key-offset <n> pages, --all-keys removes the window");
          console.log("    --value-limit <n>       Values per key (default 10), --value-offset <n> pages, --all-values removes the window");
          console.log("    --sort count|value      Value order (default count), --min-count <n> drops the tail");
          console.log("  update-cmd <name> [cmd]   Set pre-update command (e.g., 'git pull')");
          console.log("  include <name>            Include in default queries");
          console.log("  exclude <name>            Exclude from default queries");
          console.log("");
          console.log("Examples:");
          console.log("  qmde collection add ~/notes --name notes");
          console.log("  qmde collection add ~/notes --name notes --mask 'a.md,journals/*.md'");
          console.log("  qmde collection update-cmd brain 'git pull'");
          console.log("  qmde collection exclude archive");
          console.log("  qmde collection metadata notes --match '{\"field\":\"key\",\"operator\":\"eq\",\"value\":\"topics\"}'");
          console.log("  qmde collection metadata notes --match '{\"field\":\"value\",\"operator\":\"eq\",\"value\":\"docs-team\"}'");
          console.log("  qmde collection metadata notes --match '{\"field\":\"key\",\"operator\":\"eq\",\"value\":\"topics\"}' --filter '{\"field\":\"status\",\"operator\":\"eq\",\"value\":\"published\"}'");
          process.exit(0);
        }

        default:
          console.error(`Unknown subcommand: ${subcommand}`);
          console.error("Run 'qmde collection help' for usage");
          printDoctorHint();
          process.exit(1);
      }
      break;
    }

    case "init":
      try {
        initLocalIndex(typeof cli.values.lang === "string" ? cli.values.lang : undefined);
      } catch (error) {
        exitWithError(error);
      }
      break;

    case "config":
      try {
        runConfigCommand(cli.args);
      } catch (error) {
        exitWithError(error);
      }
      break;

    case "status":
      await showStatus();
      break;

    case "doctor":
      await showDoctor();
      break;

    case "update":
      await updateCollections();
      break;

    case "trust":
      manageTrust(cli.args[0]);
      break;

    case "embed":
      try {
        await resolveLocalConfigTrust();
        const maxDocsPerBatch = parseEmbedBatchOption("maxDocsPerBatch", cli.values["max-docs-per-batch"]);
        const maxBatchMb = parseEmbedBatchOption("maxBatchBytes", cli.values["max-batch-mb"]);
        const embedChunkStrategy = parseChunkStrategy(cli.values["chunk-strategy"]);
        const embedMaxDurationMs = parseEmbedTimeoutOption(cli.values["timeout"]);
        // Validate -c against configured collections before dispatching, so a
        // typo errors with "Collection not found: X" instead of silently
        // reporting success because no pending docs match a nonexistent name.
        // embed operates on a single collection; only the first value is used.
        const embedValidatedCollections = resolveCollectionFilter(cli.opts.collection, false);
        const embedCollection = embedValidatedCollections[0];
        await vectorIndex(resolveModelsForRuntime().embed, !!cli.values.force, {
          maxDocsPerBatch,
          maxBatchBytes: maxBatchMb === undefined ? undefined : maxBatchMb * 1024 * 1024,
          chunkStrategy: embedChunkStrategy,
          collection: embedCollection,
          maxDurationMs: embedMaxDurationMs,
        });
      } catch (error) {
        exitWithError(error);
      }
      break;

    case "pull": {
      await resolveLocalConfigTrust();
      const refresh = cli.values.refresh === undefined ? false : Boolean(cli.values.refresh);
      const activeModels = resolveModelsForRuntime();
      const models = [
        activeModels.embed,
        activeModels.generate,
        activeModels.rerank,
      ];
      if (isRemoteEmbedModel(activeModels.embed)) console.log("Embedding: configured remote; no local download (not probed)");
      if (isJevModel(activeModels.rerank)) console.log(activeModels.rerank.startsWith("typesafe:") ? "Reranking: configured remote TypeSafe; no local download (not probed)" : "Reranking: configured remote decision model; no local download (not probed)");
      console.log(`${c.bold}Pulling models${c.reset}`);
      const results = await pullModels(models, {
        refresh,
        cacheDir: DEFAULT_MODEL_CACHE_DIR,
        cli: Boolean(cli.values.progress),
      });
      for (const result of results) {
        const size = formatBytes(result.sizeBytes);
        const note = result.refreshed ? "refreshed" : "cached/checked";
        console.log(`- ${result.model} -> ${result.path} (${size}, ${note})`);
      }
      break;
    }

    case "search":
      if (!cli.query) {
        console.error("Usage: qmde search [options] <query>");
        process.exit(1);
      }
      cli.opts.filter = parseCliMetadataFilter(cli.values.filter);
      search(cli.query, cli.opts);
      break;

    case "vsearch":
    case "vector-search": // undocumented alias
      if (!cli.query) {
        console.error("Usage: qmde vsearch [options] <query>");
        process.exit(1);
      }
      // Default min-score for vector search is 0.3
      if (!cli.values["min-score"]) {
        cli.opts.minScore = 0.3;
      }
      cli.opts.filter = parseCliMetadataFilter(cli.values.filter);
      await resolveLocalConfigTrust();
      await vectorSearch(cli.query, cli.opts);
      break;

    case "query":
    case "deep-search": // undocumented alias
      if (!cli.query) {
        console.error("Usage: qmde query [options] <query>");
        process.exit(1);
      }
      cli.opts.filter = parseCliMetadataFilter(cli.values.filter);
      await resolveLocalConfigTrust();
      await querySearch(cli.query, cli.opts);
      break;

    case "bench": {
      const fixturePath = cli.args[0];
      if (!fixturePath) {
        console.error("Usage: qmde bench <fixture.json> [--json] [-c collection]");
        console.error("       qmde bench <benchmark-dir> --run <name> [--model ID] [--only lex|vec|hyde]");
        console.error("       qmde bench <benchmark-dir> --check-index");
        console.error("");
        console.error("Run legacy fixture or canonical qrels benchmarks.");
        console.error("See src/bench/fixtures/example.json for the fixture format.");
        process.exit(1);
      }
      const runValue = typeof cli.values.run === "string"
        ? cli.values.run
        : undefined;
      if (runValue !== undefined) {
        const { validateBenchmarkRunName } = await import("../bench/run-name.js");
        try {
          validateBenchmarkRunName(runValue);
        } catch (error) {
          console.error(error instanceof Error ? error.message : String(error));
          process.exit(1);
        }
      }
      const onlyValue = cli.values.only;
      if (
        onlyValue !== undefined
        && onlyValue !== "lex"
        && onlyValue !== "vec"
        && onlyValue !== "hyde"
      ) {
        console.error("--only must be lex, vec, or hyde");
        process.exit(1);
      }
      const modelValue = typeof cli.values.model === "string"
        ? cli.values.model
        : undefined;
      const { runBenchmarkCommand, writeBenchmarkIndexManifest } = await import("../bench/bench.js");
      const benchCollection = cli.opts.collection;
      const common = {
        dbPath: getDbPath(),
        configPath: configExists() ? getConfigPath() : undefined,
      };
      if (cli.values["check-index"]) {
        if (runValue || modelValue || onlyValue) {
          console.error("--check-index cannot be combined with --run, --model, or --only");
          process.exit(1);
        }
        const manifest = await writeBenchmarkIndexManifest(fixturePath, common);
        console.log(JSON.stringify(manifest, null, 2));
      } else {
        await runBenchmarkCommand(fixturePath, {
          json: !!cli.values.json,
          collection: Array.isArray(benchCollection) ? benchCollection[0] : benchCollection,
          ...common,
          run: runValue,
          model: modelValue,
          only: onlyValue,
        });
      }
      break;
    }

    case "mcp": {
      const sub = cli.args[0]; // stop | status | undefined

      // Cache dir for PID/log files — scoped per --index so named daemons
      // do not collide with the default index (#772).
      const { cacheDir, pidPath, logPath } = mcpDaemonPaths();

      // Subcommands take priority over flags
      if (sub === "stop") {
        // The pidfile's identity state drives the transition: only a live,
        // identity-matched daemon is signalled, and it keeps its pidfile until
        // its PID is actually gone.
        const stopped = await stopMcpDaemon(pidPath);
        let exitCode = 0;
        switch (stopped.outcome) {
          case "not-running":
            console.log("Not running (no PID file).");
            break;
          case "unreadable":
            console.error(`Cannot read PID file ${pidPath} (${stopped.error}); leaving it untouched.`);
            exitCode = 1;
            break;
          case "cleaned-stale":
            console.log("Cleaned up stale PID file (server was not running).");
            break;
          case "stopped":
            console.log(`Stopped QMD MCP server (PID ${stopped.pid}).`);
            break;
          case "timeout":
            console.error(`PID ${stopped.pid} is still alive after SIGTERM; keeping PID file (retry 'qmde mcp stop').`);
            exitCode = 1;
            break;
          case "unsignalable":
            console.error(`Cannot signal PID ${stopped.pid} (${stopped.error}); keeping PID file.`);
            exitCode = 1;
            break;
          case "busy":
            console.error(`PID file ${pidPath} is being updated by another qmd process (${stopped.error}); retry 'qmde mcp stop'.`);
            exitCode = 1;
            break;
        }
        process.exit(exitCode);
      }

      if (cli.values.http) {
        const port = Number(cli.values.port) || 8181;
        // --host overrides the default localhost bind; QMD_HOST env is the
        // fallback (resolved in startMcpHttpServer). Use "0.0.0.0" to accept
        // off-host connections, e.g. a container liveness probe.
        const host = cli.values.host ? String(cli.values.host) : undefined;

        if (cli.values.daemon) {
          // Guard: only a pidfile whose identity is "running" blocks a start —
          // recycled PIDs and dead processes are stale (#806). An unreadable
          // pidfile fails safe: it may name a live daemon we cannot inspect.
          const existing = readMcpDaemonPidState(pidPath);
          if (existing.status === "running") {
            console.error(`Already running (PID ${existing.pid}). Run 'qmde mcp stop' first.`);
            process.exit(1);
          }
          if (existing.status === "unreadable") {
            console.error(`Cannot read PID file ${pidPath} (${existing.error}); refusing to start.`);
            process.exit(1);
          }

          mkdirSync(cacheDir, { recursive: true });
          const logFd = openSync(logPath, "w"); // truncate — fresh log per daemon run
          const selfPath = fileURLToPath(import.meta.url);
          const indexArgs = cli.values.index ? ["--index", String(cli.values.index)] : [];
          const hostArgs = host ? ["--host", host] : [];
          const spawnArgs = selfPath.endsWith(".ts")
            ? ["--import", pathJoin(dirname(selfPath), "..", "..", "node_modules", "tsx", "dist", "esm", "index.mjs"), selfPath, ...indexArgs, "mcp", "--http", "--port", String(port), ...hostArgs]
            : [selfPath, ...indexArgs, "mcp", "--http", "--port", String(port), ...hostArgs];
          const child = nodeSpawn(process.execPath, spawnArgs, {
            stdio: ["ignore", logFd, logFd],
            detached: true,
            env: {
              ...process.env,
              // Explicit resolved DB path so the child does not depend on
              // re-parsing --index (and cannot inherit a stale INDEX_PATH).
              INDEX_PATH: getDbPath(),
              // Tells the child it is a managed daemon: it serves only once
              // this PID file names it (see the foreground HTTP path below).
              QMD_MCP_DAEMON_CHILD: "1",
            },
          });
          child.unref();
          closeSync(logFd); // parent's copy; child inherited the fd

          const childPid = child.pid;
          if (childPid === undefined) {
            console.error(`Failed to start QMD MCP server. See log: ${logPath}`);
            process.exit(1);
          }

          // `spawn` returns before the child execs, so for a few milliseconds
          // it still reports the parent's command line (or none at all).
          // Publishing that PID would hand a concurrent start/stop/status a
          // pidfile that classifies as `not-qmd` while this daemon owns it, and
          // the live daemon would be treated as stale. Wait for the child's own
          // cmdline first; a child that died in the meantime is reported as a
          // failure instead of being published.
          const readiness = await waitForDaemonChildIdentity(childPid, {
            hasExited: () => child.exitCode !== null || child.signalCode !== null,
          });
          if (readiness.status !== "running") {
            if (readiness.status === "timeout") {
              // Hung before exec: it can never become the daemon we promised.
              try { child.kill("SIGKILL"); } catch { /* ignore */ }
            }
            const owner = readMcpDaemonPidState(pidPath);
            if (owner.status === "running" && owner.pid !== childPid) {
              console.error(`Already running (PID ${owner.pid}). Run 'qmde mcp stop' first.`);
            } else if (readiness.status === "timeout") {
              console.error(`Failed to start QMD MCP server (it did not identify itself within the startup window). See log: ${logPath}`);
            } else {
              console.error(`Failed to start QMD MCP server. See log: ${logPath}`);
            }
            process.exit(1);
          }

          // Claim the pidfile inside the cross-process critical section: if
          // another start won the race while this child was starting, that
          // daemon owns the file and this child must not be left running
          // untracked.
          const claim = claimMcpDaemonPidfile(pidPath, childPid);
          if (!claim.claimed) {
            try { child.kill("SIGTERM"); } catch { /* ignore */ }
            if (claim.reason === "running") {
              console.error(`Already running (PID ${claim.runningPid}). Run 'qmde mcp stop' first.`);
            } else {
              console.error(`Could not claim PID file ${pidPath} (${claim.error}). See log: ${logPath}`);
            }
            process.exit(1);
          }

          console.log(`Started on http://${host ?? "localhost"}:${port}/mcp (PID ${childPid})`);
          console.log(`Logs: ${logPath}`);
          process.exit(0);
        }

        // Foreground HTTP mode — remove top-level cursor handlers so this
        // process's own shutdown sequence runs instead.
        process.removeAllListeners("SIGTERM");
        process.removeAllListeners("SIGINT");
        // Best-effort: if this process owns the daemon pidfile, unlink on exit
        // (covers the SIGTERM/SIGINT path below). The
        // cheap file check skips unmanaged foreground servers, and the
        // check-and-unlink runs inside the pidfile critical section with a zero
        // budget, so it can neither delete a pidfile another daemon republished
        // nor block on — and deadlock against — the `stop` that is waiting for
        // this process to die.
        const unlinkOwnPidfile = () => {
          if (!pidfileRecordsPid(pidPath, process.pid)) return;
          removeMcpDaemonPidfileIfRecords(pidPath, process.pid, { budgetMs: MCP_DAEMON_EXIT_SECTION_BUDGET_MS });
        };
        process.on("exit", unlinkOwnPidfile);

        // A daemon spawned by `qmd mcp --http --daemon` serves only once the
        // parent has published this PID. The pidfile is the ownership token:
        // of two concurrent starts exactly one child is named, so only that one
        // binds the port (the loser exits instead of racing the winner), and a
        // child whose parent died before publishing never serves untracked.
        if (process.env.QMD_MCP_DAEMON_CHILD === "1") {
          const ownership = await waitForDaemonPidfileOwnership(pidPath, process.pid);
          if (ownership !== "owned") {
            console.error(
              ownership === "taken"
                ? `Another daemon owns ${pidPath}; this one will not start.`
                : `No PID file was published for this daemon (${pidPath}); not starting untracked.`,
            );
            process.exit(1);
          }
        }

        // Deliberately lazy: the MCP SDK is a heavy import that the rest of the
        // CLI must not pay for (see test/cli-lazy-llm-import.test.ts).
        const { startMcpHttpServer, terminateMcpServer } = await import("../mcp/server.js");
        let handle: HttpServerHandle;
        try {
          handle = await startMcpHttpServer(port, { dbPath: getDbPath(), host });
        } catch (e: unknown) {
          if (typeof e === "object" && e !== null && "code" in e && e.code === "EADDRINUSE") {
            console.error(`Port ${port} already in use. Try a different port with --port.`);
            process.exit(1);
          }
          throw e;
        }

        // Termination belongs to this entry point, not to startMcpHttpServer:
        // an embedded host must not have its process exited by signal handlers
        // it never asked for. A standalone server has nobody else to do it, and
        // a deadline that expired with work still running must be visible as a
        // non-zero exit — the abandoned cleanup cannot finish here.
        const terminate = async (signal: NodeJS.Signals): Promise<void> => {
          console.error(`Shutting down (${signal})...`);
          await terminateMcpServer(handle.stop, {
            exit: (code) => process.exit(code),
            log: (message) => console.error(message),
          });
        };
        process.on("SIGTERM", () => { void terminate("SIGTERM"); });
        process.on("SIGINT", () => { void terminate("SIGINT"); });
      } else {
        // Default: stdio transport. This is the process-serving entry, so it
        // owns termination: EOF timeouts record the exit code and exit non-zero.
        const { startMcpServer } = await import("../mcp/server.js");
        await startMcpServer({ dbPath: getDbPath(), standalone: true });
      }
      break;
    }

    case "skills": {
      try {
        if (cli.values.help || cli.args[0] === "help") {
          showSkillsHelp();
        } else {
          runSkillsCommand(cli.args, Boolean(cli.values.json), Boolean(cli.values.full), Boolean(cli.values.all));
        }
      } catch (error) {
        if (cli.values.json) {
          outputSkillsJson({ success: false, error: error instanceof Error ? error.message : String(error) });
        } else {
          console.error(error instanceof Error ? error.message : String(error));
        }
        process.exit(1);
      }
      break;
    }

    case "skill": {
      const subcommand = cli.args[0];
      switch (subcommand) {
        case "show": {
          showSkill();
          break;
        }

        case "install": {
          try {
            await installSkill(Boolean(cli.values.global), Boolean(cli.values.force), Boolean(cli.values.yes));
          } catch (error) {
            exitWithError(error);
          }
          break;
        }

        case "help":
        case undefined: {
          console.log("Usage: qmde skill <show|install> [options]");
          console.log("");
          console.log("Commands:");
          console.log("  show                 Print the QMD skill");
          console.log("  install              Install QMD skill into ./.agents/skills/qmd");
          console.log("");
          console.log("Options:");
          console.log("  --global             Install into ~/.agents/skills/qmd");
          console.log("  --yes                Also create the .claude/skills/qmd symlink");
          console.log("  -f, --force          Replace existing install or symlink");
          process.exit(0);
        }

        default:
          console.error(`Unknown subcommand: ${subcommand}`);
          console.error("Run 'qmde skill help' for usage");
          printDoctorHint();
          process.exit(1);
      }
      break;
    }

    case "cleanup": {
      const db = getDb();
      const dryRun = Boolean(cli.values["dry-run"]);

      if (dryRun) {
        const stats = previewCleanup(db);
        console.log("Dry run — no changes made.\n");
        console.log(`Would clear ${stats.cacheCount} cached API responses`);
        if (stats.orphanedVectors > 0) {
          console.log(`Would remove ${stats.orphanedVectors} orphaned embedding chunks`);
        } else {
          console.log(`${c.dim}No orphaned embeddings to remove${c.reset}`);
        }
        if (stats.inactiveDocs > 0) {
          console.log(`Would remove ${stats.inactiveDocs} inactive document records`);
        }
        if (stats.orphanedContent > 0) {
          console.log(`Would remove ${stats.orphanedContent} orphaned content hashes`);
        }
        if (stats.vectorLayout) {
          console.log(stats.vectorsRepacked
            ? `Would repack the vector table (${describeVectorLayout(stats.vectorLayout)})`
            : `${c.dim}Vector table is packed (${describeVectorLayout(stats.vectorLayout)})${c.reset}`);
        }
        console.log("Would compact FTS and vacuum the database");
        closeDb();
        break;
      }

      const stats = runCleanup(db, {
        onVectorRepack: (layout) => console.log(`Repacking the vector table (${describeVectorLayout(layout)})...`),
      });
      console.log(`${c.green}✓${c.reset} Cleared ${stats.cacheCount} cached API responses`);
      if (stats.orphanedVectors > 0) {
        console.log(`${c.green}✓${c.reset} Removed ${stats.orphanedVectors} orphaned embedding chunks`);
      } else {
        console.log(`${c.dim}No orphaned embeddings to remove${c.reset}`);
      }
      if (stats.inactiveDocs > 0) {
        console.log(`${c.green}✓${c.reset} Removed ${stats.inactiveDocs} inactive document records`);
      }
      if (stats.orphanedContent > 0) {
        console.log(`${c.green}✓${c.reset} Removed ${stats.orphanedContent} orphaned content hashes`);
      }
      if (stats.vectorLayout) {
        console.log(stats.vectorsRepacked
          ? `${c.green}✓${c.reset} Repacked the vector table (${describeVectorLayout(stats.vectorLayout)})`
          : `${c.dim}Vector table is packed (${describeVectorLayout(stats.vectorLayout)})${c.reset}`);
      }
      console.log(`${c.green}✓${c.reset} FTS compacted, database vacuumed`);

      closeDb();
      break;
    }

    default:
      console.error(`Unknown command: ${cli.command}`);
      console.error("Run 'qmde --help' for usage.");
      printDoctorHint();
      process.exit(1);
  }

  if (cli.command !== "mcp") {
    await finishSuccessfulCliCommand({
      command: cli.command,
      format: cli.opts.format,
    });
  }

} // end if (main module)
