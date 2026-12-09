/**
 * CLI flag parsing for metadata filters (--filter / --match), the collection
 * scope passed to store search, and the pending-metadata warning. Shared by
 * the search and collection commands.
 */

import {
  type MetadataFilter,
  parseMetadataFilter,
  type MetadataMatch,
  parseMetadataMatch,
} from "../core/metadata-filter.js";
import { type Database } from "../storage/db.js";
import { countDocumentsPendingMetadata } from "../storage/metadata-store.js";
import { c } from "./term.js";

// Pass 0/1/N collection names through to store search (search each, then merge).
export function collectionSearchFilter(names: string[]): string | string[] | undefined {
  if (names.length === 0) return undefined;
  if (names.length === 1) return names[0];
  return names;
}

// Parse and validate a --filter JSON string; exits with an actionable
// message on malformed JSON or an invalid filter AST.
export function parseCliMetadataFilter(rawFilter: unknown): MetadataFilter | undefined {
  return parseCliPredicateFlag(rawFilter, {
    flag: "--filter",
    example: `{"field":"status","operator":"eq","value":"published"}`,
    parse: parseMetadataFilter,
  });
}

// Same grammar as --filter, evaluated against metadata entries for discovery.
export function parseCliMetadataMatch(rawMatch: unknown): MetadataMatch | undefined {
  return parseCliPredicateFlag(rawMatch, {
    flag: "--match",
    example: `{"field":"key","operator":"eq","value":"topics"}`,
    parse: parseMetadataMatch,
  });
}

// Parse a JSON predicate flag with the parser for its record type.
function parseCliPredicateFlag<Predicate>(raw: unknown, predicateFlag: CliPredicateFlag<Predicate>): Predicate | undefined {
  if (raw === undefined) return undefined;

  let astJson: unknown;
  try {
    astJson = JSON.parse(String(raw));
  } catch (err) {
    console.error(`Invalid ${predicateFlag.flag} JSON: ${err instanceof Error ? err.message : String(err)}`);
    console.error(`Example: ${predicateFlag.flag} '${predicateFlag.example}'`);
    process.exit(1);
  }

  try {
    return predicateFlag.parse(astJson);
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }
}

// Filtered search and discovery exclude documents without current metadata
// extraction; tell the user when that makes results incomplete, scoped to
// the collections the command reads.
export function warnPendingMetadata(db: Database, collectionNames: string[]): void {
  const pendingMetadata = countDocumentsPendingMetadata(db, collectionNames.length > 0 ? collectionNames : undefined);
  if (pendingMetadata === 0) return;
  process.stderr.write(`${c.yellow}Warning: ${pendingMetadata} document(s) lack current metadata extraction and are excluded from filtered results. Run 'qmde update'.${c.reset}\n`);
}

interface CliPredicateFlag<Predicate> {
  flag: string;
  example: string;
  parse: (input: unknown) => Predicate;
}
