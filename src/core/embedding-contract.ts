/**
 * The embedding contract: everything that decides what text gets embedded
 * and how, and therefore the embedding fingerprint. Changing anything here
 * changes getEmbeddingFingerprint() and forces `qmde embed -f`.
 */

import { createHash } from "node:crypto";
import { resolveEmbedModel, isRemoteEmbedModel, DEFAULT_EMBED_MODEL_URI } from "./model-presets.js";

/**
 * Detect if a model URI uses the Qwen3-Embedding format.
 * Qwen3-Embedding uses a different prompting style than nomic/embeddinggemma.
 */
export function isQwen3EmbeddingModel(modelUri: string): boolean {
  return /qwen.*embed/i.test(modelUri) || /embed.*qwen/i.test(modelUri);
}

/**
 * Format a query for embedding.
 * Uses nomic-style task prefix format for embeddinggemma (default).
 * Uses Qwen3-Embedding instruct format when a Qwen embedding model is active.
 */
export function formatQueryForEmbedding(query: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (uri.startsWith("remote-openai:") || isRemoteEmbedModel(uri)) return query;
  if (isQwen3EmbeddingModel(uri)) {
    return `Instruct: Retrieve relevant documents for the given query\nQuery: ${query}`;
  }
  return `task: search result | query: ${query}`;
}

/**
 * Format a document for embedding.
 * Uses nomic-style format with title and text fields (default).
 * Qwen3-Embedding encodes documents as raw text without special prefixes.
 */
export function formatDocForEmbedding(text: string, title?: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (uri.startsWith("remote-openai:") || isRemoteEmbedModel(uri)) return title ? `${title}\n${text}` : text;
  if (isQwen3EmbeddingModel(uri)) {
    // Qwen3-Embedding: documents are raw text, no task prefix
    return title ? `${title}\n${text}` : text;
  }
  return `title: ${title || "none"} | text: ${text}`;
}

export const CHUNKER_VERSION = "2";
export const CHUNK_HEADER_VERSION = "2";

const EMBED_FINGERPRINT_PROBE_QUERY = "__qmd_embedding_query_probe__";
const EMBED_FINGERPRINT_PROBE_TITLE = "__qmd_embedding_title_probe__";
const EMBED_FINGERPRINT_PROBE_DOC = "__qmd_embedding_document_probe__";

// Chunking: 900 tokens per chunk with 15% overlap
// Increased from 800 to accommodate smart chunking finding natural break points
export const CHUNK_SIZE_TOKENS = 900;
export const CHUNK_OVERLAP_TOKENS = Math.floor(CHUNK_SIZE_TOKENS * 0.15);  // 135 tokens (15% overlap)

// Fallback char-based approximation for sync chunking (~4 chars per token)
export const CHUNK_SIZE_CHARS = CHUNK_SIZE_TOKENS * 4;  // 3600 chars

export const CHUNK_OVERLAP_CHARS = CHUNK_OVERLAP_TOKENS * 4;  // 540 chars

// Search window for finding optimal break points (in tokens, ~200 tokens)
export const CHUNK_WINDOW_TOKENS = 200;
export const CHUNK_WINDOW_CHARS = CHUNK_WINDOW_TOKENS * 4;  // 800 chars

function embeddingContract(model: string): string[] {
  const isRemote = model.startsWith("remote-openai:");
  const parts = [
    `model:${model}`,
    `query:${formatQueryForEmbedding(EMBED_FINGERPRINT_PROBE_QUERY, model)}`,
    `doc:${formatDocForEmbedding(EMBED_FINGERPRINT_PROBE_DOC, EMBED_FINGERPRINT_PROBE_TITLE, model)}`,
    `chunk_tokens:${CHUNK_SIZE_TOKENS}`,
    `chunk_overlap_tokens:${CHUNK_OVERLAP_TOKENS}`,
  ];
  if (!isRemote) {
    parts.push(`chunker_v:${CHUNKER_VERSION}`);
    parts.push(`chunk_header_v:${CHUNK_HEADER_VERSION}`);
  }
  return parts;
}

export function getEmbeddingFingerprint(model: string = DEFAULT_EMBED_MODEL_URI): string {
  const digest = createHash("sha256").update(embeddingContract(model).join("\n")).digest("hex");
  return model.startsWith("remote-openai:") ? digest : digest.slice(0, 6);
}

export function vectorFingerprint(model: string, revision: string | undefined, dimensions: number, strategy: string): string {
  return createHash('sha256').update(JSON.stringify([
    'qmde-v2', embeddingContract(model), revision, dimensions, strategy,
    CHUNK_WINDOW_TOKENS, CHUNKER_VERSION, CHUNK_HEADER_VERSION,
  ])).digest('hex');
}
