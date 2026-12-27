import { getEmbeddingFingerprint, vectorFingerprint } from '../core/embedding-contract.js';
import { IndexError } from '../core/index-error.js';
import { filenameTitle } from './documents.js';
import type { ChunkStrategy } from '../indexing/chunker-legacy.js';
import type { LlamaCpp } from '../runtime/llm.js';
import type { Database, Statement } from './db.js';
import { resolveCollectionId, VEC_TABLE, vecInteger, vecLayout } from './vec-layout.js';

export interface VectorHealthOptions {
  collection?: string;
  model?: string;
  chunkStrategy?: ChunkStrategy;
}

export interface VectorHealth {
  activeDocuments: number;
  indexedDocuments: number;
  pendingDocuments: number;
  incompleteDocuments: number;
  expectedChunks: number | null;
  indexedChunks: number;
  modelFingerprint: string | null;
  readable: boolean;
  ready: boolean;
  reasons: string[];
}

export function vectorTarget(db: Database, llm: LlamaCpp, options?: VectorHealthOptions) {
  if (options?.chunkStrategy !== undefined && options.chunkStrategy !== 'regex' && options.chunkStrategy !== 'auto') {
    throw new IndexError('INVALID_DOCUMENTS', 'Expected chunkStrategy to be regex or auto');
  }
  if (options?.collection !== undefined && (typeof options.collection !== 'string' || !options.collection.trim())) {
    throw new IndexError('INVALID_DOCUMENTS', 'Expected a nonempty collection name');
  }
  const model = options?.model ?? llm.embedModelName;
  const layout = vecLayout(db);
  const dimensions = layout.kind === 'partitioned' ? layout.dimensions : null;
  const value = db.prepare("SELECT value FROM store_config WHERE key = 'vector_config'").get<{ value: string }>()?.value;
  const config = value && /^\d+:(regex|auto):[a-f0-9]{64}$/.test(value) ? value.split(':') : undefined;
  const strategy = options?.chunkStrategy ?? (config?.[1] === 'auto' ? 'auto' : 'regex');
  const fingerprint = model && strategy && dimensions && Number(config?.[0]) === dimensions
    ? vectorFingerprint(model, llm.embedModelRevision, dimensions, strategy) : null;
  const compatible = fingerprint !== null && fingerprint === config?.[2];
  const legacy = getEmbeddingFingerprint(model);
  function matchesInput(path: string, chunk: VectorInput): boolean {
    const prefix = `${fingerprint}:${chunk.total_chunks}:`;
    if (!compatible || chunk.model !== model || chunk.embed_fingerprint !== legacy ||
        !Number.isSafeInteger(chunk.total_chunks) || chunk.total_chunks < 1 || !chunk.vector_input?.startsWith(prefix)) return false;
    return matchesVectorPath(path, chunk.vector_input.slice(prefix.length));
  }
  return { model, dimensions, strategy, fingerprint, compatible, legacy, matchesInput };
}

export function vectorPathKey(path: string, hasContentTitle: boolean): string {
  const suffix = path.includes('.') ? path.slice(path.lastIndexOf('.')).toLowerCase() : '';
  return hasContentTitle ? `c:${suffix}` : `p:${suffix}:${filenameTitle(path)}`;
}

export function matchesVectorPath(path: string, key: string): boolean {
  return key === vectorPathKey(path, key.startsWith('c:'));
}

type Group = { hash: string; path: string; count: number; partition: number | null };
type VectorInput = { total_chunks: number; model: string; embed_fingerprint: string; vector_input: string | null };
type Chunk = VectorInput & { id: number | null; seq: number };

export async function prepareVectorCheck(db: Database, llm: LlamaCpp): Promise<void> {
  if (db.prepare("SELECT 1 FROM store_config WHERE key = 'vector_config'").get()) {
    await llm.locateCachedEmbedModel?.();
  }
}

export async function getVectorHealth(db: Database, llm: LlamaCpp, options?: VectorHealthOptions): Promise<VectorHealth> {
  await prepareVectorCheck(db, llm);
  return inspectCoverage(db, llm, options);
}

export function getPendingEmbeddingDocs(db: Database, llm: LlamaCpp, options: VectorHealthOptions) {
  const pending = new Map<string, { hash: string; path: string; bytes: number }>();
  const size = db.prepare('SELECT length(CAST(doc AS BLOB)) AS bytes FROM content WHERE hash = ?');
  inspectCoverage(db, llm, options, (hash, path) => {
    if (!pending.has(hash)) pending.set(hash, { hash, path, bytes: size.get<{ bytes: number }>(hash)!.bytes });
  });
  return Array.from(pending.values());
}

function inspectCoverage(db: Database, llm: LlamaCpp, options?: VectorHealthOptions, onPending?: (hash: string, path: string) => void): VectorHealth {
  return db.transaction(() => {
    const { dimensions, fingerprint, matchesInput } = vectorTarget(db, llm, options);
    const health: VectorHealth = {
      activeDocuments: 0, indexedDocuments: 0, pendingDocuments: 0, incompleteDocuments: 0,
      expectedChunks: 0, indexedChunks: 0, modelFingerprint: fingerprint, readable: false, ready: false, reasons: [],
    };
    const reasons = new Set<string>();
    let verifiedRows = 0;
    let probe: Statement | undefined;
    try {
      if (dimensions) {
        db.prepare(`SELECT vec_version(), length(embedding) FROM ${VEC_TABLE} LIMIT 1`).get();
        probe = db.prepare(`SELECT collection_id, length(embedding) AS bytes FROM ${VEC_TABLE} WHERE rowid = ?`);
        health.readable = true;
      }
    } catch {
      health.readable = false;
    }
    const groups = db.prepare(`SELECT d.hash, COUNT(*) AS count, ci.id AS partition,
        (SELECT MIN(path) FROM documents WHERE hash = d.hash AND active = 1) AS path
      FROM documents d LEFT JOIN vector_collection_ids ci ON ci.name = d.collection
      WHERE d.active = 1 AND (? IS NULL OR d.collection = ?) GROUP BY d.collection, d.hash ORDER BY path`);
    const chunks = db.prepare(`SELECT vr.id, cv.seq, cv.total_chunks, cv.model, cv.embed_fingerprint, cv.vector_input
      FROM content_vectors cv LEFT JOIN vector_rows vr ON vr.hash = cv.hash AND vr.seq = cv.seq AND vr.collection_id = ?
      WHERE cv.hash = ?`);
    const mapped = db.prepare('SELECT COUNT(*) AS count FROM vector_rows WHERE hash = ? AND collection_id = ?');
    for (const { hash, path, count, partition } of groups.iterate<Group>(options?.collection ?? null, options?.collection ?? null)) {
      health.activeDocuments += count;
      let expected: number | null = null;
      let valid = 0;
      let consistent = true;
      for (const chunk of chunks.iterate<Chunk>(partition, hash)) {
        const total = chunk.total_chunks;
        if (!matchesInput(path, chunk)) {
          reasons.add('incompatible');
          consistent = false;
          continue;
        }
        expected ??= total;
        if (expected !== total || !Number.isInteger(chunk.seq) || chunk.seq < 0 || chunk.seq >= total) {
          consistent = false;
          continue;
        }
        if (!probe || chunk.id == null) continue;
        try {
          const row = probe.get<{ collection_id: number; bytes: number }>(vecInteger(chunk.id));
          if (row && row.collection_id === partition && row.bytes === dimensions! * 4) valid++;
        } catch {
          health.readable = false;
        }
      }
      if (expected === null || !consistent) health.expectedChunks = null;
      else if (health.expectedChunks !== null) health.expectedChunks += count * expected;
      health.indexedChunks += count * valid;
      verifiedRows += valid;
      if (consistent && valid === expected && mapped.get<{ count: number }>(hash, partition)?.count === expected) {
        health.indexedDocuments += count;
      } else {
        onPending?.(hash, path);
        if (valid) health.incompleteDocuments += count;
        else health.pendingDocuments += count;
      }
    }
    if (!health.activeDocuments) reasons.add('empty');
    if (!health.readable) reasons.add('unreadable');
    if (health.expectedChunks === null) reasons.add('unknown_coverage');
    if (health.indexedDocuments !== health.activeDocuments) reasons.add('missing_chunks');
    if (!reasons.size) {
      const partition = options?.collection === undefined ? undefined : resolveCollectionId(db, options.collection);
      const scope = partition === undefined ? '' : ' WHERE collection_id = ?';
      const params = partition === undefined ? [] : [vecInteger(partition)];
      try {
        for (const table of ['vector_rows', VEC_TABLE]) {
          const rows = db.prepare(`SELECT COUNT(*) AS count FROM ${table}${scope}`).get<{ count: number }>(...params);
          if (rows?.count !== verifiedRows) reasons.add('inconsistent_rows');
        }
      } catch {
        health.readable = false;
        reasons.add('unreadable');
      }
    }
    health.reasons = [...reasons];
    health.ready = reasons.size === 0;
    return health;
  })();
}
