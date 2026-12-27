import { IndexError } from '../core/index-error.js';
import { type DocumentMetadata, METADATA_EXTRACTION_VERSION, normalizeMetadata } from '../core/metadata.js';
import { directChanges, type Database } from '../storage/db.js';
import { assertExternalName, getStoreCollection, hasCollectionIndexState, isExternalCollection } from '../storage/collections.js';
import { extractTitle, hashContentSync, insertContent, insertDocument } from '../storage/documents.js';
import { replaceDocumentMetadata } from '../storage/metadata-store.js';
import { cleanupOrphanedContent, cleanupOrphanedVectors } from '../storage/maintenance.js';
import { acquireEmbedLockForDb } from './embed.js';
import { withExclusiveReindex } from './reindex.js';

export interface IndexDocument {
  path: string;
  content: string;
  title?: string;
  metadata?: DocumentMetadata;
}

export interface SyncDocumentsOptions {
  collection: string;
  documents: Iterable<IndexDocument> | AsyncIterable<IndexDocument>;
  indexMetadata?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface SyncDocumentsResult {
  added: number;
  updated: number;
  unchanged: number;
  removed: number;
  total: number;
}

function jsonObject(value: Record<string, unknown>): Record<string, unknown> {
  const ancestors = new Set<object>();
  function canonicalize(item: unknown): unknown {
    if (item === null || typeof item === 'string' || typeof item === 'boolean' || Number.isFinite(item)) return item;
    if (typeof item !== 'object' || ancestors.has(item)) throw new Error('Expected acyclic JSON values');
    const array = Array.isArray(item);
    const prototype = Object.getPrototypeOf(item);
    if (!array && prototype !== Object.prototype && prototype !== null) throw new Error('Expected plain JSON objects');
    const keys = Object.keys(item);
    if (Reflect.ownKeys(item).length !== keys.length + Number(array) || (array && (keys.length !== item.length || keys.some((key, index) => key !== String(index))))) {
      throw new Error('Expected enumerable JSON fields and dense arrays');
    }
    ancestors.add(item);
    const field = (key: string) => {
      const descriptor = Object.getOwnPropertyDescriptor(item, key);
      if (!descriptor || !('value' in descriptor)) throw new Error('Unexpected accessor');
      return canonicalize(descriptor.value);
    };
    const result = array ? keys.map(field) : Object.fromEntries(keys.sort().map(key => [key, field(key)]));
    ancestors.delete(item);
    return result;
  }
  try {
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Expected an object');
    return canonicalize(value) as Record<string, unknown>;
  } catch (cause) {
    throw new IndexError('INVALID_DOCUMENTS', 'Invalid JSON metadata', { cause });
  }
}

function stageDocument(db: Database, doc: IndexDocument): void {
  const { path, title, content, metadata = {} } = doc ?? {};
  if (typeof path !== 'string' || path !== path.trimEnd() || /[\\?\r\n\u0000\p{Cs}]|^[A-Za-z]:|:\d+$/u.test(path)
    || path.split('/').some(part => !part || part === '.' || part === '..')) {
    throw new IndexError('INVALID_DOCUMENTS', `Invalid document path: ${path}`);
  }
  if (typeof content !== 'string' || !content.trim() || /[\0\p{Cs}]/u.test(content)
    || (title !== undefined && (typeof title !== 'string' || /[\0\p{Cs}]/u.test(title)))) {
    throw new IndexError('INVALID_DOCUMENTS', `Invalid content or title: ${path}`);
  }
  let canonical: string;
  try {
    canonical = JSON.stringify(normalizeMetadata(jsonObject(metadata)));
  } catch (cause) {
    throw new IndexError('INVALID_DOCUMENTS', `Invalid metadata: ${path}`, { cause });
  }
  const result = db.prepare(`INSERT INTO temp.external_input(path, body, title, hash, metadata)
    VALUES (?, ?, ?, ?, ?) ON CONFLICT(path) DO NOTHING`)
    .run(path, content, title ?? extractTitle(content, path), hashContentSync(content), canonical);
  if (!result.changes) throw new IndexError('INVALID_DOCUMENTS', `Duplicate document path: ${path}`);
}

type StagedRow = {
  rowid: number; path: string; body: string; title: string; hash: string; metadata: string;
  id: number | null; previousHash: string | null; sameText: number; sameMetadata: number;
};

function publish(db: Database, name: string, metadata: string | null, signal?: AbortSignal): SyncDocumentsResult {
  if (getStoreCollection(db, name) || (!isExternalCollection(db, name) && hasCollectionIndexState(db, name))) {
    throw new IndexError('COLLECTION_CONFLICT', `Collection '${name}' already belongs to the file index`);
  }
  const result = { added: 0, updated: 0, unchanged: 0, removed: 0, total: 0 };
  const next = db.prepare(`SELECT input.rowid, input.*, doc.id, doc.hash AS previousHash,
      doc.hash = input.hash AND doc.title = input.title AS sameText,
      meta.metadata_json = input.metadata AND meta.extraction_version = ? AS sameMetadata
    FROM temp.external_input input
    LEFT JOIN documents doc ON doc.collection = ? AND doc.path = input.path AND doc.active = 1
    LEFT JOIN document_metadata meta ON meta.document_id = doc.id
    WHERE input.rowid > ? ORDER BY input.rowid LIMIT 1`);
  const now = new Date().toISOString();
  let cursor = 0;
  let replacedContent = false;
  for (;;) {
    signal?.throwIfAborted();
    const row = next.get<StagedRow>(METADATA_EXTRACTION_VERSION, name, cursor);
    if (!row) break;
    cursor = row.rowid;
    result.total++;
    if (row.sameText && row.sameMetadata) {
      result.unchanged++;
      continue;
    }
    if (row.id == null) result.added++;
    else result.updated++;
    if (row.previousHash !== null && row.previousHash !== row.hash) replacedContent = true;
    let id = row.id;
    if (!row.sameText || id == null) {
      insertContent(db, row.hash, row.body, now);
      id = insertDocument(db, name, row.path, row.title, row.hash, now, now);
    }
    if (!row.sameMetadata) replaceDocumentMetadata(db, id, {
      metadata: JSON.parse(row.metadata), extractionVersion: METADATA_EXTRACTION_VERSION,
    });
  }
  db.prepare(`UPDATE documents SET active = 0 WHERE collection = ? AND active = 1
    AND NOT EXISTS (SELECT 1 FROM temp.external_input input WHERE input.path = documents.path)`).run(name);
  result.removed = directChanges(db);
  if (replacedContent || result.removed) {
    cleanupOrphanedVectors(db);
    cleanupOrphanedContent(db);
  }
  db.prepare(`INSERT INTO external_collections(name, index_metadata) VALUES (?, ?)
    ON CONFLICT(name) DO UPDATE SET index_metadata = excluded.index_metadata
    WHERE excluded.index_metadata IS NOT NULL AND excluded.index_metadata IS NOT index_metadata`).run(name, metadata);
  signal?.throwIfAborted();
  return result;
}

export async function syncDocuments(db: Database, options: SyncDocumentsOptions): Promise<SyncDocumentsResult> {
  const { collection, documents, signal, indexMetadata } = options;
  assertExternalName(collection);
  signal?.throwIfAborted();
  const metadata = indexMetadata === undefined ? null : JSON.stringify(jsonObject(indexMetadata));
  if (!documents || typeof documents !== 'object' || (!(Symbol.iterator in documents) && !(Symbol.asyncIterator in documents))) {
    throw new IndexError('INVALID_DOCUMENTS', 'Expected an iterable snapshot');
  }
  return withExclusiveReindex(db, async () => {
    db.exec(`CREATE TEMP TABLE external_input(path TEXT PRIMARY KEY, body TEXT, title TEXT, hash TEXT, metadata TEXT)`);
    try {
      for await (const doc of documents) {
        signal?.throwIfAborted();
        stageDocument(db, doc);
      }
      signal?.throwIfAborted();
      const lock = acquireEmbedLockForDb(db);
      try {
        return db.transaction(() => publish(db, collection, metadata, signal)).immediate();
      } finally {
        lock?.release();
      }
    } finally {
      db.exec('DROP TABLE temp.external_input');
    }
  });
}
