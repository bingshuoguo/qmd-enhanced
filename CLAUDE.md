# QMD Enhanced (`qmde`)

Use Bun instead of Node.js (`bun` not `node`, `bun install` not `npm install`).

## Commands

```sh
qmde collection add . --name <n>   # Create/index collection
qmde collection list               # List all collections with details
qmde collection remove <name>      # Remove a collection by name
qmde collection rename <old> <new> # Rename a collection
qmde collection metadata [name...] # Discover metadata keys, types, and value counts (--match, --filter, --key-limit, --value-limit)
qmde init                          # Create a project-local .qmd index
qmde ls [collection[/path]]        # List collections or files in a collection
qmde context add [path] "text"     # Add context for path (defaults to current dir)
qmde context list                  # List all contexts
qmde context check                 # Check for collections/paths missing context
qmde context rm <path>             # Remove context
qmde get <file>[:from[:count]]     # Get by path or docid (#abc123); optional line range
qmde multi-get <pattern>           # Get multiple docs by glob or comma-separated list
qmde status                        # Show index status and collections
qmde doctor                        # Diagnose config, index, model, and device issues
qmde update                        # Re-index collections; configured update hooks run first
qmde cleanup                       # Vacuum caches/orphans and repack vector partitions
qmde trust [list|revoke]           # Approve a checked-in .qmd config's hooks/paths/models
qmde embed                         # Generate vector embeddings (uses node-llama-cpp)
qmde query <query>                 # Search with query expansion + reranking (recommended)
qmde search <query>                # Full-text keyword search (BM25, no LLM)
qmde vsearch <query>               # Vector similarity search (no reranking)
qmde bench <fixture.json>          # Run search-quality benchmarks
qmde mcp                           # Start MCP server (stdio transport)
qmde mcp --http [--port N]         # Start MCP server (HTTP, default port 8181)
qmde mcp --http --daemon           # Start as background daemon
qmde mcp stop                      # Stop background MCP daemon
```

## Collection Management

```sh
# List all collections
qmde collection list

# Create a collection with explicit name
qmde collection add ~/Documents/notes --name mynotes --mask '**/*.md'

# Remove a collection
qmde collection remove mynotes

# Rename a collection
qmde collection rename mynotes my-notes

# Show collection details, including the top metadata keys
qmde collection show mynotes

# Discover metadata keys and values to filter on
qmde collection metadata mynotes
qmde collection metadata mynotes --match '{"field":"key","operator":"eq","value":"topics"}'
qmde collection metadata mynotes --match '{"field":"value","operator":"eq","value":"docs-team"}'
qmde collection metadata mynotes --match '{"field":"key","operator":"eq","value":"topics"}' --filter '{"field":"status","operator":"eq","value":"published"}'
qmde collection metadata mynotes --key-limit 50 --key-offset 50   # next page of keys

# Set or clear the pre-update hook (runs before re-indexing on `qmde update`)
qmde collection update-cmd mynotes 'git pull --ff-only'
qmde collection update-cmd mynotes            # clear

# Include or exclude from default (unscoped) queries
qmde collection exclude mynotes
qmde collection include mynotes

# List all files in a collection
qmde ls mynotes

# List files with a path prefix
qmde ls journals/2025
qmde ls qmd://journals/2025
```

## Context Management

```sh
# Add context to current directory (auto-detects collection)
qmde context add "Description of these files"

# Add context to a specific path
qmde context add /subfolder "Description for subfolder"

# Add global context to all collections (system message)
qmde context add / "Always include this context"

# Add context using virtual paths
qmde context add qmd://journals/ "Context for entire journals collection"
qmde context add qmd://journals/2024 "Journal entries from 2024"

# List all contexts
qmde context list

# Check for collections or paths without context
qmde context check

# Remove context
qmde context rm qmd://journals/2024
qmde context rm /  # Remove global context
```

## Document IDs (docid)

Each document has a unique short ID (docid) - the first 6 characters of its content hash.
Docids are shown in search results as `#abc123` and can be used with `get` and `multi-get`:

```sh
# Search returns docid in results
qmde search "query" --json
# Output: [{"docid": "#abc123", "score": 0.85, "file": "docs/readme.md", ...}]

# Get document by docid
qmde get "#abc123"
qmde get abc123              # Leading # is optional

# Docids also work in multi-get comma-separated lists
qmde multi-get "#abc123, #def456"
```

## Options

```sh
# Search & retrieval
-c, --collection <name>  # Restrict search to collection(s) (repeatable)
-n <num>                 # Number of results
--all                    # Return all matches
--min-score <num>        # Minimum score threshold
--full                   # Show full document content
--intent <text>          # Describe what you're after to sharpen ranking (query)
--no-rerank              # Skip LLM reranking (faster, lower quality)
-C, --candidate-limit <n> # Override the Top-40 rerank candidate pool (query)
--filter <json>          # Metadata filter (JSON AST) for search/vsearch/query
--explain                # Show per-result RRF + rank-fusion score breakdown
--full-path              # Show on-disk paths instead of qmd:// URIs

# Get / multi-get
-l <num>                 # Maximum lines per file
--max-bytes <num>        # Skip files larger than this (default 10KB)
--no-line-numbers        # Disable line numbers (on by default for get/multi-get)

# Output format (search, query, multi-get)
--format <kind>          # cli (default) | json | csv | md | xml | files
                         # legacy --json/--csv/--md/--xml/--files still work as aliases
```

## Development

```sh
bun src/cli/qmd.ts <command>   # Run from source
bun link               # Install globally as 'qmde'
```

## Tests

All tests live in `test/`. Run everything:

```sh
npx vitest run --reporter=verbose test/
bun test --preload ./src/test-preload.ts ./test/
```

### Temporary test policy

Agent-generated unit tests are temporary verification artifacts. Run them while
implementing a change, then remove the added test files and test-only edits
before committing. Do not add generated unit tests to Git unless the user
explicitly asks to retain them.

## Architecture

- SQLite FTS5 for full-text search (BM25)
- sqlite-vec for vector similarity search
- node-llama-cpp for embeddings (embeddinggemma), reranking (qwen3-reranker), and query expansion (Qwen3)
- Reciprocal Rank Fusion (RRF) for combining results
- Smart chunking: 900 tokens/chunk with 15% overlap, prefers markdown headings as boundaries
- AST-aware chunking: use `--chunk-strategy auto` to chunk code files (.ts/.js/.py/.go/.rs) at function/class/import boundaries via tree-sitter. Default is `regex` (existing behavior). Markdown and unknown file types always use regex chunking.

## Important: Do NOT run automatically

- Never run `qmde collection add`, `qmde embed`, or `qmde update` automatically
- Never modify the SQLite database directly
- Write out example commands for the user to run manually
- Index is stored at `~/.cache/qmd/index.sqlite`

## Do NOT compile

- Never run `bun build --compile` - it overwrites the launcher and breaks sqlite-vec
- `bin/qmd` (the `qmde` bin) is a Node launcher that runs compiled JS from `dist/` - do not replace it
- `npm run build` runs `scripts/build.mjs`, which compiles TypeScript to `dist/` via `tsc -p tsconfig.build.json`

## README

`README.md` and `README.zh-CN.md` must stay in sync: whenever you change
`README.md`, update `README.zh-CN.md` in the same change.

## Releasing

Use `/release <version>` to cut a release. Full changelog standards,
release workflow, and git hook setup are documented in the
[release skill](skills/release/SKILL.md).

Key points:
- Add changelog entries under `## [Unreleased]` **as you make changes**
- The release script renames `[Unreleased]` → `[X.Y.Z] - date` at release time
- Credit external PRs with `#NNN (thanks @username)`
- GitHub releases roll up the full minor series (e.g. 1.2.0 through 1.2.3)
