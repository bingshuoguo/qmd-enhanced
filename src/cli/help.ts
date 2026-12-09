// Help text, version output, and the doctor hint.

import { fileURLToPath } from "url";
import { dirname, resolve as pathResolve } from "path";
import { readFileSync } from "fs";
import { resolveCommit } from "./version.js";
import { getDbPath } from "./context.js";
import { resolve } from "../core/paths.js";

export function showSkillsHelp(): void {
  console.log("Usage: qmde skills <list|get|path> [options]");
  console.log("");
  console.log("Commands:");
  console.log("  list                 List bundled runtime skills");
  console.log("  get <name>           Print a bundled runtime skill");
  console.log("  get <name> --full    Include references/templates/scripts");
  console.log("  get --all            Print all bundled runtime skills");
  console.log("  path [name]          Print runtime skill directory path(s)");
  console.log("");
  console.log("Options:");
  console.log("  --json               Print structured JSON");
}

export function showHelp(): void {
  console.log("qmde — QMD Enhanced (Quick Markdown Search)");
  console.log("");
  console.log("Usage:");
  console.log("  qmde <command> [options]");
  console.log("");
  console.log("Primary commands:");
  console.log("  qmde query <query>             - Hybrid search with auto expansion + reranking (recommended)");
  console.log("  qmde query 'lex:..\\nvec:...'   - Structured query document (you provide lex/vec/hyde lines)");
  console.log("  qmde search <query>            - Full-text BM25 keywords (no LLM)");
  console.log("  qmde vsearch <query>           - Vector similarity only");
  console.log("  qmde get <file>[:from[:count]] - Show a document (line-numbered; #docid in header)");
  console.log("  qmde multi-get <pattern>       - Batch fetch via glob or comma-separated list");
  console.log("  qmde skills list/get/path      - List and retrieve bundled runtime skills");
  console.log("  qmde skill show/install        - Show or install the QMD skill");
  console.log("  qmde mcp                       - Start the MCP server (stdio transport for AI agents)");
  console.log("  qmde bench <fixture.json>      - Run search quality benchmarks against a fixture file");
  console.log("");
  console.log("Collections & context:");
  console.log("  qmde collection add/list/remove/rename/show   - Manage indexed folders");
  console.log("  qmde collection metadata [name] [--match J]   - Discover metadata keys and values to filter on");
  console.log("  qmde context add/list/rm                      - Attach human-written summaries");
  console.log("  qmde ls [collection[/path]]                   - Inspect indexed files");
  console.log("");
  console.log("Maintenance:");
  console.log("  qmde init [--lang en|zh|multi] - Create a project-local .qmd index");
  console.log("  qmde config show|set|unset     - Manage language preset, embedding model alias, and zh-dict");
  console.log("  qmde status                    - View index + collection health");
  console.log("  qmde update [--pull]           - Re-index collections (optionally git pull first)");
  console.log("  qmde trust [list|revoke]       - Approve a checked-in .qmd config's hooks/paths/models");
  console.log("  qmde embed [-f] [-c <name>]    - Generate/refresh vector embeddings");
  console.log("    --max-docs-per-batch <n>    - Cap docs loaded into memory per embedding batch");
  console.log("    --max-batch-mb <n>          - Cap UTF-8 MB loaded into memory per embedding batch");
  console.log("    --timeout <minutes>         - Embed session cap in minutes (0 = no limit; default 30)");
  console.log("  qmde pull [--refresh] [--progress] - Download embedding/generation/rerank models");
  console.log("  qmde cleanup [--dry-run]       - Drop inactive docs/orphans, compact FTS, vacuum");
  console.log("");
  console.log("Query syntax (qmde query):");
  console.log("  QMD queries are either a single expand query (no prefix) or a multi-line");
  console.log("  document where every line is typed with lex:, vec:, or hyde:. This grammar");
  console.log("  matches the docs in docs/SYNTAX.md and is enforced in the CLI.");
  console.log("");
  const grammar = [
    `query          = expand_query | query_document ;`,
    `expand_query   = text | explicit_expand ;`,
    `explicit_expand= "expand:" text ;`,
    `query_document = [ intent_line ] { typed_line } ;`,
    `intent_line    = "intent:" text newline ;`,
    `typed_line     = type ":" text newline ;`,
    `type           = "lex" | "vec" | "hyde" ;`,
    `text           = quoted_phrase | plain_text ;`,
    `quoted_phrase  = '"' { character } '"' ;`,
    `plain_text     = { character } ;`,
    `newline        = "\\n" ;`,
  ];
  console.log("  Grammar:");
  for (const line of grammar) {
    console.log(`    ${line}`);
  }
  console.log("");
  console.log("  Examples:");
  console.log("    qmde query \"how does auth work\"                # single-line → implicit expand");
  console.log("    qmde query $'lex: CAP theorem\\nvec: consistency'  # typed query document");
  console.log("    qmde query $'lex: \"exact matches\" sports -baseball'  # phrase + negation lex search");
  console.log("    qmde query $'hyde: Hypothetical answer text'       # hyde-only document");
  console.log("");
  console.log("  Constraints:");
  console.log("    - Standalone expand queries cannot mix with typed lines.");
  console.log("    - Query documents allow only lex:, vec:, or hyde: prefixes.");
  console.log("    - Each typed line must be single-line text with balanced quotes.");
  console.log("");
  console.log("AI agents & integrations:");
  console.log("  - Run `qmde mcp` to expose the MCP server (stdio) to agents/IDEs.");
  console.log("  - Run `qmde skills get qmd --full` for version-matched agent instructions.");
  console.log("  - `qmde skill install` installs the QMD skill into ./.agents/skills/qmd.");
  console.log("  - Use `qmde skill install --global` for ~/.agents/skills/qmd.");
  console.log("  - `qmde --skill` is kept as an alias for `qmde skill show`.");
  console.log("  - Advanced: `qmde mcp --http ...` and `qmde mcp --http --daemon` are optional for custom transports.");
  console.log("");
  console.log("Global options:");
  console.log("  --index <name>             - Use a named index (default: index)");
  console.log("  QMD_EDITOR_URI             - Editor link template for clickable TTY search output");
  console.log("");
  console.log("Search options:");
  console.log("  -n <num>                   - Max results (default 5, or 20 for --format files|json)");
  console.log("  --all                      - Return all matches (pair with --min-score)");
  console.log("  --min-score <num>          - Minimum similarity score");
  console.log("  --full                     - Output full document instead of snippet");
  console.log("  -C, --candidate-limit <n>  - Max candidates to rerank (default 40, lower = faster)");
  console.log("  --no-rerank                - Skip LLM reranking (use RRF scores only, much faster on CPU)");
  console.log("  --no-gpu                   - Force CPU mode for llama.cpp operations (same as QMD_FORCE_CPU=1)");
  console.log("  --line-numbers             - Include line numbers (search; get/multi-get are on by default)");
  console.log("  --no-line-numbers          - Disable line numbers for get/multi-get");
  console.log("  --full-path                - Show on-disk paths instead of qmd:// + docid (get/multi-get/search/query)");
  console.log("                                Paths are ./-prefixed when under $PWD, absolute otherwise");
  console.log("                                Results whose file is gone keep qmd:// + docid and warn on stderr");
  console.log("  --explain                  - Include retrieval score traces (query, CLI/--format json)");
  console.log("  --format <kind>            - Output format: cli (default) | json | csv | md | xml | files");
  console.log("  -c, --collection <name>    - Filter by one or more collections");
  console.log("  --filter <json>            - Metadata filter (recursive JSON AST; search/vsearch/query)");
  console.log("                                e.g. '{\"field\":\"status\",\"operator\":\"eq\",\"value\":\"published\"}'");
  console.log("");
  console.log("Embed/query options:");
  console.log("  --chunk-strategy <auto|regex> - Chunking mode (default: regex; auto uses AST for code files)");
  console.log("  --timeout <minutes>          - Embed session cap in minutes (0 = no limit; default 30)");
  console.log("");
  console.log("Multi-get options:");
  console.log("  -l <num>                   - Maximum lines per file");
  console.log("  --max-bytes <num>          - Skip files larger than N bytes (default 65536)");
  console.log("  --format <kind>            - Same formats as search");
  console.log("");
  console.log(`Index: ${getDbPath()}`);
}

export function printDoctorHint(): void {
  console.error("If qmde still behaves unexpectedly, run 'qmde doctor' for diagnostics.");
}

type PackageJson = {
  version: string;
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
};

export function readPackageJson(): PackageJson {
  const scriptDir = dirname(fileURLToPath(import.meta.url));
  const pkgPath = resolve(scriptDir, "..", "..", "package.json");
  return JSON.parse(readFileSync(pkgPath, "utf-8"));
}

export function showVersion(): void {
  const scriptDir = dirname(fileURLToPath(import.meta.url));
  const pkg = readPackageJson();

  // Prefer the commit stamped in at build time; fall back to the checkout's
  // HEAD only when this really is qmd's own checkout. See src/cli/version.ts.
  const commit = resolveCommit(scriptDir, pathResolve(scriptDir, "..", ".."));

  const versionStr = commit ? `${pkg.version} (${commit})` : pkg.version;
  console.log(`qmde ${versionStr}`);
}
