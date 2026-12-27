/**
 * QMD Metadata - Public metadata types and frontmatter extraction.
 *
 * Documents opt into metadata through a namespaced Markdown frontmatter block:
 *
 *   ---
 *   qmd:
 *     metadata:
 *       topics:
 *         - typescript
 *         - programming
 *       status: published
 *   ---
 *
 * Extraction is source-agnostic at the persistence boundary: this module
 * produces a canonical `MetadataExtractionResult`, and future non-frontmatter
 * sources can produce the same shape without touching storage or filtering.
 *
 * The raw document is never modified — frontmatter stays part of the stored,
 * indexed, chunked, and embedded content.
 */

import YAML from "yaml";
import { readFrontmatterBlock } from "./frontmatter.js";

// =============================================================================
// Public types
// =============================================================================

export type MetadataScalar = string | number | boolean;

/** The stored type of one metadata value. Arrays are homogeneous, so a key holds one type per document. */
export type MetadataValueType = "string" | "number" | "boolean";

export type MetadataScalarArray =
  | readonly string[]
  | readonly number[]
  | readonly boolean[];

export type MetadataValue = MetadataScalar | MetadataScalarArray;

export type DocumentMetadata = Record<string, MetadataValue>;

/**
 * Result of extracting metadata from one document.
 *
 * `error` is set when the document opted into `qmd.metadata` but the value was
 * invalid — the document still indexes normally, but it is excluded from
 * filtered search until the metadata is corrected and re-indexed.
 */
export interface MetadataExtractionResult {
  metadata: DocumentMetadata;
  error?: string;
  extractionVersion: number;
}

/** Input passed to a custom `MetadataExtractor`. */
export interface MetadataExtractorInput {
  /** Collection name containing this document */
  collection: string;
  /** Normalized POSIX path relative to the collection root */
  path: string;
  /** Full UTF-8 document content */
  content: string;
}

/**
 * Outcome returned by a custom `MetadataExtractor`:
 * - `{ skip: true }` excludes the document from indexing (and retires it if previously indexed).
 * - `{ metadata: ... }` validates and persists the returned metadata in place of `qmd.metadata`.
 */
export type MetadataExtractorResult =
  | { readonly skip: true }
  | { readonly metadata: DocumentMetadata; readonly skip?: false };

/**
 * Custom metadata extractor hook for SDK `createStore()` / `store.update()`.
 *
 * Allows callers to derive filterable metadata from arbitrary frontmatter
 * schemas or file paths — and optionally exclude inactive/stub documents —
 * without modifying source Markdown files on disk.
 */
export interface MetadataExtractor {
  /**
   * Stable version/fingerprint identifying this extractor's logic.
   * Change this value whenever extraction or skip rules change so `update()`
   * re-evaluates unchanged files instead of trusting the mtime+size fast path.
   * Defaults to `"default"`.
   */
  fingerprint?: string;
  /**
   * Extract metadata for a document, return `{ skip: true }` to exclude it, or
   * return `null` / `undefined` to fall back to default `qmd.metadata` parsing.
   */
  extract(input: MetadataExtractorInput): MetadataExtractorResult | null | undefined;
}

/** Validated, frozen snapshot of a custom `MetadataExtractor`. */
export interface SnapshotMetadataExtractor {
  readonly fingerprint: string;
  extract(input: MetadataExtractorInput): MetadataExtractorResult | null | undefined;
}

export type ResolvedDocumentMetadata =
  | { readonly kind: "skip" }
  | { readonly kind: "index"; readonly extraction: MetadataExtractionResult };

// =============================================================================
// Limits
// =============================================================================

/**
 * Bump when extraction or normalization semantics change so existing rows are
 * re-extracted on the next `qmd update`.
 */
export const METADATA_EXTRACTION_VERSION = 1;

/** Defensive limits for metadata from untrusted repositories. */
export const METADATA_LIMITS = {
  maxFrontmatterBytes: 64 * 1024,
  maxKeys: 64,
  maxKeyBytes: 128,
  maxStringLength: 1024,
  maxArrayLength: 128,
  maxYamlAliasCount: 100,
  maxErrorLength: 200,
} as const;

/** File extensions parsed for frontmatter metadata. */
const FRONTMATTER_FILE_EXTENSIONS = new Set([".md", ".markdown", ".mdx"]);

// =============================================================================
// Extraction
// =============================================================================

/**
 * Extract `qmd.metadata` from a document's leading YAML frontmatter.
 *
 * Never throws. A document without frontmatter, without a `qmd` namespace, or
 * with a non-frontmatter extension yields empty metadata with no error.
 * Invalid frontmatter or invalid metadata yields empty metadata plus a bounded
 * extraction error.
 */
export function extractDocumentMetadata(content: string, path: string): MetadataExtractionResult {
  const success = (metadata: DocumentMetadata): MetadataExtractionResult =>
    ({ metadata, extractionVersion: METADATA_EXTRACTION_VERSION });

  const failure = (message: string): MetadataExtractionResult => ({
    metadata: {},
    error: truncateErrorMessage(message),
    extractionVersion: METADATA_EXTRACTION_VERSION,
  });

  if (!hasFrontmatterFileExtension(path)) return success({});

  const frontmatterYaml = readFrontmatterBlock(content)?.yaml ?? null;
  if (frontmatterYaml === null) return success({});

  if (Buffer.byteLength(frontmatterYaml, "utf-8") > METADATA_LIMITS.maxFrontmatterBytes) {
    return failure(`frontmatter exceeds ${METADATA_LIMITS.maxFrontmatterBytes} bytes`);
  }

  let frontmatter: unknown;
  try {
    frontmatter = YAML.parse(frontmatterYaml, { maxAliasCount: METADATA_LIMITS.maxYamlAliasCount });
  } catch (err) {
    return failure(`invalid frontmatter YAML: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (!isPlainObject(frontmatter)) return success({});

  const qmdNamespace = frontmatter["qmd"];
  if (qmdNamespace === undefined) return success({});
  if (!isPlainObject(qmdNamespace)) {
    return failure("frontmatter 'qmd' must be a mapping");
  }

  const rawMetadata = qmdNamespace["metadata"];
  if (rawMetadata === undefined) return success({});
  if (!isPlainObject(rawMetadata)) {
    return failure("frontmatter 'qmd.metadata' must be a mapping");
  }

  try {
    return success(normalizeMetadata(rawMetadata));
  } catch (err) {
    return failure(err instanceof Error ? err.message : String(err));
  }
}

/**
 * Validate and freeze a caller-provided `MetadataExtractor` before indexing starts.
 */
export function snapshotMetadataExtractor(extractor: MetadataExtractor): SnapshotMetadataExtractor {
  if (!extractor || typeof extractor !== "object" || typeof extractor.extract !== "function") {
    throw new Error("Invalid metadataExtractor: expected an object with an extract() function");
  }
  const rawFingerprint = extractor.fingerprint ?? "default";
  // eslint-disable-next-line no-control-regex
  if (typeof rawFingerprint !== "string" || !rawFingerprint.trim() || rawFingerprint.length > 4096 || /[\u0000-\u001f\u007f]/.test(rawFingerprint)) {
    throw new Error("Invalid metadataExtractor.fingerprint: expected a non-empty string up to 4096 chars without control characters");
  }
  return Object.freeze({
    fingerprint: rawFingerprint,
    extract: extractor.extract.bind(extractor),
  });
}

/**
 * Evaluate document metadata through an optional custom extractor, falling back
 * to built-in `qmd.metadata` extraction when no extractor is supplied or when
 * the extractor returns `null` / `undefined`. Never throws.
 */
export function resolveDocumentMetadata(
  content: string,
  path: string,
  collection: string,
  extractor?: SnapshotMetadataExtractor,
): ResolvedDocumentMetadata {
  if (!extractor) {
    return { kind: "index", extraction: extractDocumentMetadata(content, path) };
  }

  const failure = (message: string): ResolvedDocumentMetadata => ({
    kind: "index",
    extraction: {
      metadata: {},
      error: truncateErrorMessage(message),
      extractionVersion: METADATA_EXTRACTION_VERSION,
    },
  });

  let rawResult: unknown;
  try {
    rawResult = extractor.extract({ collection, path, content });
  } catch (err) {
    return failure(`metadataExtractor failed: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (rawResult === null || rawResult === undefined) {
    return { kind: "index", extraction: extractDocumentMetadata(content, path) };
  }

  if (
    (typeof rawResult === "object" || typeof rawResult === "function")
    && "then" in rawResult
    && typeof rawResult.then === "function"
  ) {
    // Neutralize unhandled rejection so a misconfigured async extractor
    // never crashes the host process.
    Promise.resolve(rawResult).catch(() => {});
    return failure("metadataExtractor.extract() must be synchronous (returned a Promise)");
  }

  if (!isPlainObject(rawResult)) {
    return failure("metadataExtractor must return { metadata }, { skip: true }, or null/undefined");
  }

  if (rawResult["skip"] === true) {
    return { kind: "skip" };
  }

  if (rawResult["skip"] !== undefined && rawResult["skip"] !== false) {
    return failure("metadataExtractor 'skip' must be a boolean");
  }

  const rawMetadata = rawResult["metadata"];
  if (!isPlainObject(rawMetadata)) {
    return failure("metadataExtractor must return { metadata: object } or { skip: true }");
  }

  try {
    return {
      kind: "index",
      extraction: {
        metadata: normalizeMetadata(rawMetadata),
        extractionVersion: METADATA_EXTRACTION_VERSION,
      },
    };
  } catch (err) {
    return failure(err instanceof Error ? err.message : String(err));
  }
}

function hasFrontmatterFileExtension(path: string): boolean {
  const dotIndex = path.lastIndexOf(".");
  if (dotIndex < 0) return false;
  return FRONTMATTER_FILE_EXTENSIONS.has(path.slice(dotIndex).toLowerCase());
}

// =============================================================================
// Normalization
// =============================================================================

/**
 * Normalize raw `qmd.metadata` into canonical `DocumentMetadata`.
 * Throws on any unsupported key or value — extraction is all-or-nothing per
 * document so stale partial metadata can never persist.
 */
export function normalizeMetadata(rawMetadata: Record<string, unknown>): DocumentMetadata {
  const keys = Object.keys(rawMetadata);
  if (keys.length > METADATA_LIMITS.maxKeys) {
    throw new Error(`metadata has ${keys.length} keys (max ${METADATA_LIMITS.maxKeys})`);
  }

  const entries: [string, MetadataValue][] = [];
  for (const key of keys) {
    validateMetadataKey(key);
    entries.push([key, normalizeMetadataValue(key, rawMetadata[key])]);
  }
  // Object.fromEntries defines "__proto__" as ordinary data instead of
  // invoking Object.prototype's legacy setter. Metadata keys are unrestricted
  // user data, so prototype-shaped names must round-trip like every other key.
  return Object.fromEntries(entries);
}

function validateMetadataKey(key: string): void {
  if (key.length === 0) {
    throw new Error("metadata keys must be non-empty strings");
  }
  if (Buffer.byteLength(key, "utf-8") > METADATA_LIMITS.maxKeyBytes) {
    throw new Error(`metadata key exceeds ${METADATA_LIMITS.maxKeyBytes} bytes`);
  }
  // eslint-disable-next-line no-control-regex
  if (/[\u0000-\u001f\u007f]/.test(key)) {
    throw new Error("metadata keys must not contain control characters");
  }
}

function normalizeMetadataValue(key: string, rawValue: unknown): MetadataValue {
  if (Array.isArray(rawValue)) {
    return normalizeMetadataArray(key, rawValue);
  }
  return normalizeMetadataScalar(key, rawValue);
}

function normalizeMetadataScalar(key: string, rawValue: unknown): MetadataScalar {
  if (typeof rawValue === "string") {
    if (rawValue.length > METADATA_LIMITS.maxStringLength) {
      throw new Error(`metadata key "${key}": string exceeds ${METADATA_LIMITS.maxStringLength} characters`);
    }
    return rawValue;
  }
  if (typeof rawValue === "number") {
    if (!Number.isFinite(rawValue)) {
      throw new Error(`metadata key "${key}": numbers must be finite`);
    }
    return rawValue;
  }
  if (typeof rawValue === "boolean") return rawValue;
  if (rawValue === null) {
    throw new Error(`metadata key "${key}": null is not supported — omit the key instead`);
  }
  throw new Error(`metadata key "${key}": unsupported value type — use strings, numbers, booleans, or flat arrays of one of those`);
}

function normalizeMetadataArray(key: string, rawValues: unknown[]): MetadataScalarArray {
  if (rawValues.length === 0) {
    throw new Error(`metadata key "${key}": empty arrays are not supported — omit the key instead`);
  }
  if (rawValues.length > METADATA_LIMITS.maxArrayLength) {
    throw new Error(`metadata key "${key}": array exceeds ${METADATA_LIMITS.maxArrayLength} values`);
  }

  const scalars = rawValues.map(rawValue => {
    if (Array.isArray(rawValue)) {
      throw new Error(`metadata key "${key}": nested arrays are not supported`);
    }
    return normalizeMetadataScalar(key, rawValue);
  });

  // Narrow each homogeneous case explicitly so the public array union remains
  // precise without discarding type evidence through chained assertions.
  if (scalars.every((scalar): scalar is string => typeof scalar === "string")) {
    return Array.from(new Set(scalars));
  }
  if (scalars.every((scalar): scalar is number => typeof scalar === "number")) {
    return Array.from(new Set(scalars));
  }
  if (scalars.every((scalar): scalar is boolean => typeof scalar === "boolean")) {
    return Array.from(new Set(scalars));
  }
  throw new Error(`metadata key "${key}": mixed-type arrays are not supported`);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function truncateErrorMessage(message: string): string {
  const singleLine = message.replace(/\s+/g, " ").trim();
  if (singleLine.length <= METADATA_LIMITS.maxErrorLength) return singleLine;
  return singleLine.slice(0, METADATA_LIMITS.maxErrorLength - 3) + "...";
}
