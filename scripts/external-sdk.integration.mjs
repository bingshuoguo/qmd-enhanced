import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { existsSync, mkdtempSync, rmSync, mkdirSync, readFileSync, renameSync, writeFileSync, statSync, chmodSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createLlm, createStore } from '@bingshuoguo/qmde';

const childRoot = process.argv[2] === '--crash-before-commit' ? process.argv[3] : undefined;
const root = childRoot ?? mkdtempSync(join(tmpdir(), 'qmde-external-'));
const dbPath = join(root, 'index.sqlite');
const collection = 'notes';
const generation = { version: 1, nested: ['a', null, true] };
const contentHash = 'af'.repeat(32);
const documents = ['build/readme.md', 'dist/.hidden.md', 'vendor/中文.md'].map((path, index) => ({
  path, content: 'durable transaction 数据库事务', metadata: { contentHash, index },
}));
const filter = { operator: 'and', operands: [
  { field: 'contentHash', operator: 'eq', value: contentHash },
  { field: 'index', operator: 'eq', value: 0 },
] };

async function ingestion() {
  const writer = await createStore({ dbPath });
  const sync = (input, indexMetadata, signal) => writer.syncDocuments({ collection, documents: input, indexMetadata, signal });
  try {
    assert.deepEqual(await sync(documents, generation), { added: 3, updated: 0, unchanged: 0, removed: 0, total: 3 });
    assert.equal((await writer.searchLex('数据库', { collection })).length, 3);
    assert.equal((await sync(documents)).unchanged, 3);
    const [hit] = await writer.searchLex('transaction', { collection, filter });
    assert.equal(hit.filepath, 'qmd://notes/build/readme.md');
    assert.equal(hit.metadata.contentHash, contentHash);
    assert.equal(await writer.getDocumentBody(hit.filepath), documents[0].content);
    const abort = new AbortController();
    async function* broken(cancel) {
      yield documents[0];
      if (cancel) abort.abort();
      else throw new Error('interrupted');
    }
    await assert.rejects(sync(broken(false), {}), /interrupted/);
    await assert.rejects(sync(broken(true), {}, abort.signal), { name: 'AbortError' });
    for (const invalid of [documents[0], { ...documents[0], path: '../bad' }, { ...documents[0], metadata: { bad: null } }]) {
      await assert.rejects(sync([documents[0], invalid], {}), { code: 'INVALID_DOCUMENTS' });
    }
    await assert.rejects(sync([], { bad: NaN }), { code: 'INVALID_DOCUMENTS' });
    assert.deepEqual(await writer.getIndexMetadata({ collection }), generation);
    assert.equal((await writer.getStatus()).totalDocuments, 3);
    assert.equal((await sync([{ ...documents[0], metadata: {} }, ...documents.slice(1)])).updated, 1);
    assert.equal((await writer.searchLex('transaction', { collection, filter })).length, 0);
    const changed = [{ ...documents[0], content: 'fresh text' }, documents[1], { path: 'new.md', content: 'new item' }];
    assert.deepEqual(await sync(changed), { added: 1, updated: 1, unchanged: 1, removed: 1, total: 3 });
    assert.equal((await sync([{ ...changed[0], title: 'platinum' }, ...changed.slice(1)])).updated, 1);
    assert.equal((await writer.searchLex('platinum')).length, 1);
    await writer.syncDocuments({ collection: 'other', documents });
    const path = join(root, 'files');
    mkdirSync(path);
    writeFileSync(join(path, 'ordinary.md'), 'ordinary');
    const config = join(root, 'config');
    mkdirSync(config);
    const yaml = join(config, 'index.yml');
    writeFileSync(yaml, 'collections: {}\n');
    const cli = (...args) => spawnSync(process.execPath, [fileURLToPath(new URL('../dist/cli/qmd.js', import.meta.url)), ...args], {
      cwd: root, encoding: 'utf8', timeout: 15000,
      env: { ...process.env, HOME: root, XDG_CACHE_HOME: join(root, 'cache'), QMD_CONFIG_DIR: config, INDEX_PATH: dbPath, CI: 'true' },
    });
    const conflict = cli('collection', 'add', path, '--name', collection);
    assert.equal(conflict.status, 1);
    assert.match(conflict.stderr, /externally managed/);
    assert.equal(readFileSync(yaml, 'utf8'), 'collections: {}\n');
    const status = cli('status');
    assert.equal(status.status, 0, status.stderr);
    const update = cli('update');
    assert.equal(update.status, 0, update.stderr);
    await writer.addCollection('files', { path });
    let queued;
    assert.equal((await writer.update({ onProgress: () => { queued ??= writer.update(); } })).collections, 1);
    assert.equal((await queued).unchanged, 1);
    assert.equal((await writer.searchLex('platinum')).length, 1);
    await assert.rejects(writer.update({ collections: [collection] }), { code: 'COLLECTION_CONFLICT' });
    await assert.rejects(writer.addCollection(collection, { path }), { code: 'COLLECTION_CONFLICT' });
    await assert.rejects(writer.syncDocuments({ collection: 'files', documents }), { code: 'COLLECTION_CONFLICT' });
    assert.equal((await sync([], { version: 2 })).removed, 3);
    assert.equal((await writer.searchLex('transaction', { collection })).length, 0);
    assert.equal((await writer.searchLex('transaction', { collection: 'other' })).length, 3);
    await writer.renameCollection(collection, 'empty');
    assert.deepEqual(await writer.getIndexMetadata({ collection: 'empty' }), { version: 2 });
    const removal = cli('collection', 'remove', 'files');
    assert.equal(removal.status, 0, removal.stderr);
    assert.match(removal.stdout, /Deleted 1 documents/);
    for (const name of ['empty', 'other']) assert.equal(await writer.removeCollection(name), true);
  } finally {
    await writer.close();
  }
}

async function readers() {
  const missing = join(root, 'missing.sqlite');
  await assert.rejects(createStore({ dbPath: missing, readOnly: true }), { code: 'INDEX_MISSING' });
  assert.equal(existsSync(missing), false);
  writeFileSync(missing, '');
  await assert.rejects(createStore({ dbPath: missing, readOnly: true }), { code: 'INDEX_INCOMPATIBLE' });
  assert.equal(statSync(missing).size, 0);
  const writer = await createStore({ dbPath });
  const llm = createLlm();
  let expansions = 0;
  llm.expandQuery = async () => {
    expansions++;
    return [{ type: 'lex', text: 'durable' }];
  };
  const options = { dbPath, readOnly: true, llm };
  const first = await createStore(options);
  const second = await createStore(options);
  try {
    for (const name of ['addCollection', 'removeCollection', 'renameCollection', 'addContext', 'removeContext', 'setGlobalContext', 'syncDocuments', 'update', 'embed']) {
      await assert.rejects(first[name](), { code: 'READ_ONLY' });
    }
    await writer.syncDocuments({ collection, documents, indexMetadata: generation });
    async function* paused() {
      yield documents[0];
      for (const reader of [first, second]) {
        assert.equal((await reader.searchLex('durable')).length, 3);
        assert.deepEqual(await reader.getIndexMetadata({ collection }), generation);
        assert.equal((await reader.getStatus()).totalDocuments, 3);
        assert.equal((await reader.getIndexHealth()).totalDocs, 3);
      }
    }
    const secondGeneration = { version: 2, nested: [{ one: 1, two: 2 }] };
    await writer.syncDocuments({ collection, documents: paused(), indexMetadata: secondGeneration });
    assert.equal(expansions, 0);
    for (const reader of [first, second]) {
      assert.equal((await reader.searchLex('durable')).length, 1);
      assert.deepEqual(await reader.getIndexMetadata({ collection }), secondGeneration);
      assert.equal((await reader.expandQuery('reliable')).length, 1);
    }
    assert.equal(expansions, 2);
    const concurrent = await createStore({ dbPath, llm });
    try {
      llm.rerank = async () => {
        await concurrent.expandQuery('unrelated cache miss');
        return { results: [{ index: 0, score: 1 }] };
      };
      assert.equal((await first.search({ query: 'transaction' })).length, 1);
      llm.rerank = async () => {
        await assert.rejects(concurrent.syncDocuments({ collection, documents: [{ path: '../bad', content: 'bad' }] }), { code: 'INVALID_DOCUMENTS' });
        await concurrent.syncDocuments({ collection, documents: [documents[0]], indexMetadata: { nested: [{ two: 2, one: 1 }], version: 2 } });
        return { results: [{ index: 0, score: 1 }] };
      };
      assert.equal((await concurrent.search({ query: 'durable transaction' })).length, 1);
    } finally { await concurrent.close(); }
    llm.rerank = async () => {
      await writer.syncDocuments({ collection, documents, indexMetadata: generation });
      return { results: [{ index: 0, score: 1 }] };
    };
    await assert.rejects(first.search({ query: 'durable' }), { code: 'INDEX_CHANGED' });
    chmodSync(root, 0o555);
    const restricted = await createStore(options);
    try {
      assert.equal((await restricted.searchLex('transaction')).length, 3);
    } finally {
      await restricted.close();
    }
  } finally {
    chmodSync(root, 0o755);
    await Promise.all([writer.close(), first.close(), first.close(), second.close()]);
    assert.notEqual(llm.lifecycleState, 'disposed');
    await llm.dispose();
  }
  const reopened = await createStore({ dbPath, readOnly: true });
  try {
    assert.deepEqual(await reopened.getIndexMetadata({ collection }), generation);
  } finally {
    await reopened.close();
  }
}

async function modelReopen(model, filename) {
  const path = join(root, filename);
  const options = { dbPath: `${path}.sqlite` };
  const config = { models: { embed: model }, modelCacheDir: root };
  writeFileSync(path, 'fixture');
  const llm = createLlm(config);
  llm.tokenize = async text => Array.from(text, symbol => symbol.codePointAt(0));
  llm.detokenize = async tokens => String.fromCodePoint(...tokens);
  llm.embed = async () => ({ model, embedding: [1, 0] });
  llm.embedBatch = async texts => Promise.all(texts.map(llm.embed));
  const writer = await createStore({ ...options, llm });
  try {
    await writer.syncDocuments({ collection, documents });
    await writer.embed();
    assert.equal((await writer.getVectorHealth()).ready, true);
  } finally { await writer.close(); await llm.dispose(); }
  const cold = createLlm(config);
  const reopened = await createStore({ ...options, llm: cold });
  const reader = await createStore({ ...options, llm: cold, readOnly: true });
  try {
    assert.equal((await reader.getVectorHealth()).ready, true);
    assert.equal((await reopened.embed()).nothingToDo, true);
    writeFileSync(path, 'replaced model fixture');
    assert.equal((await reader.getVectorHealth()).ready, false);
    await assert.rejects(reader.searchVector('query'), { code: 'INDEX_INCOMPATIBLE' });
  } finally { await reader.close(); await reopened.close(); await cold.dispose(); }
}

async function vectorLifecycle() {
  const model = 'fixture-v1';
  const llm = createLlm({ models: { embed: model } });
  let expansions = 0, reranks = 0, batches = 0;
  const embedding = text => ({ model, embedding: text.includes('garden') ? [0, 1] : [1, 0] });
  llm.tokenize = async text => Array.from(text, symbol => symbol.codePointAt(0));
  llm.detokenize = async tokens => String.fromCodePoint(...tokens);
  llm.embed = async text => embedding(text);
  const batch = async texts => {
    batches++;
    return texts.map(embedding);
  };
  llm.embedBatch = batch;
  llm.expandQuery = async () => {
    expansions++;
    return [{ type: 'vec', text: 'resilience' }];
  };
  llm.rerank = async (_query, candidates) => {
    reranks++;
    return { results: candidates.map((item, index) => ({ index, score: 0.95 })) };
  };
  const query = 'persistence';
  const options = { dbPath, llm };
  let writer = await createStore(options);
  let reader;
  try {
    await writer.syncDocuments({ collection, documents, indexMetadata: generation });
    assert.equal((await writer.searchLex('durable')).length, 3);
    const initial = await writer.getVectorHealth({ collection });
    assert.equal(initial.ready, false);
    assert.equal(initial.pendingDocuments, 3);
    assert.equal(initial.expectedChunks, null);
    assert.equal(batches, 0);
    assert.equal((await writer.embed({ collection })).chunksEmbedded, 1);
    const complete = await writer.getVectorHealth();
    assert.equal(complete.ready, true, JSON.stringify(complete));
    assert.equal(complete.indexedDocuments, 3);
    assert.equal(complete.expectedChunks, 3);
    assert.equal(complete.indexedChunks, 3);
    assert.equal((await writer.embed()).nothingToDo, true);
    await writer.syncDocuments({ collection, documents: documents.map(doc => ({ ...doc, title: 'Display only' })) });
    assert.equal((await writer.embed()).nothingToDo, true);
    assert.equal(batches, 1);
    await writer.close();
    reader = await createStore({ ...options, readOnly: true });
    assert.deepEqual(await reader.getIndexMetadata({ collection }), generation);
    assert.deepEqual(await reader.getVectorHealth(), complete);
    assert.equal((await reader.searchLex(query)).length, 0);
    assert.equal((await reader.searchVector(query, { collection })).length, 3);
    const hybrid = async () => {
      const hits = await reader.search({ query, collection, filter, explain: true });
      assert.equal(hits.length, 1);
      assert.equal(hits[0].file, 'qmd://notes/build/readme.md');
      assert.equal(hits[0].metadata.contentHash, contentHash);
      assert.ok(hits[0].explain.vectorScores.length > 0 && hits[0].score > 0);
    };
    await hybrid();
    await hybrid();
    assert.deepEqual([expansions, reranks], [2, 2]);
    for (const target of [{ model: 'different' }, { chunkStrategy: 'auto' }]) {
      assert.equal((await reader.getVectorHealth(target)).ready, false);
    }
    for (const embed of [model, 'different']) {
      const other = await createStore({ dbPath, readOnly: true, config: { collections: {}, models: { embed, rerank: 'changed' } } });
      try {
        assert.equal((await other.getVectorHealth()).ready, embed === model);
        if (embed !== model) {
          await assert.rejects(other.searchVector(query), { code: 'INDEX_INCOMPATIBLE' });
          await assert.rejects(other.search({ query }), { code: 'INDEX_INCOMPATIBLE' });
        }
      } finally { await other.close(); }
    }
    writer = await createStore(options);
    const long = { path: 'garden.md', content: 'garden plot. '.repeat(250) };
    const updated = [...documents, long];
    await writer.syncDocuments({ collection, documents: updated });
    const partial = await reader.getVectorHealth();
    assert.deepEqual([partial.ready, partial.indexedDocuments, partial.pendingDocuments], [false, 3, 1]);
    const abort = new AbortController();
    abort.abort();
    await assert.rejects(writer.embed({ signal: abort.signal }), { name: 'AbortError' });
    const midBatch = new AbortController();
    llm.embedBatch = async texts => {
      await assert.rejects(writer.syncDocuments({ collection, documents: [], indexMetadata: {} }), { name: 'EmbedLockBusyError' });
      midBatch.abort();
      return texts.map(embedding);
    };
    await assert.rejects(writer.embed({ signal: midBatch.signal }), { name: 'AbortError' });
    assert.deepEqual(await reader.getIndexMetadata({ collection }), generation);
    assert.equal((await reader.getVectorHealth()).pendingDocuments, 1);
    llm.embedBatch = batch;
    llm.embed = async () => null;
    await assert.rejects(writer.embed(), /dimensions/);
    llm.embed = async text => embedding(text);
    assert.equal((await reader.getVectorHealth()).ready, false);
    llm.embedBatch = async texts => texts.map((text, index) => index === 1 ? null : embedding(text));
    let probes = 0;
    llm.embed = async text => ++probes === 1 ? embedding(text) : null;
    assert.ok((await writer.embed()).errors > 0);
    assert.equal((await reader.getVectorHealth()).ready, false);
    llm.embed = async text => embedding(text);
    llm.embedBatch = batch;
    assert.equal((await writer.embed()).docsProcessed, 1);
    assert.equal((await reader.getVectorHealth()).ready, true);
    await hybrid();
    await writer.syncDocuments({ collection: 'second', documents: [documents[0]] });
    assert.equal((await reader.getVectorHealth({ collection: 'second' })).ready, false);
    assert.equal((await writer.embed({ collection: 'second' })).chunksCopied, 1);
    assert.equal((await reader.getVectorHealth()).indexedDocuments, 5);
    await writer.syncDocuments({ collection, documents: [long] });
    assert.equal((await reader.searchVector(query, { collection: 'second' })).length, 1);
    assert.ok((await reader.searchVector(query, { collection })).every(hit => hit.filepath.endsWith('/garden.md')));
    if (!('Bun' in globalThis)) await faults(writer, reader, long);
    await reader.close();
    reader = await createStore({ ...options, readOnly: true });
    const beforeSwitch = await reader.getVectorHealth();
    assert.equal(beforeSwitch.ready, true);
    const switchAbort = new AbortController();
    llm.embedBatch = async texts => {
      switchAbort.abort();
      return texts.map(embedding);
    };
    await assert.rejects(writer.embed({ chunkStrategy: 'auto', signal: switchAbort.signal }), { name: 'AbortError' });
    assert.equal((await reader.getVectorHealth()).modelFingerprint, beforeSwitch.modelFingerprint);
    llm.embedBatch = batch;
    await writer.embed({ chunkStrategy: 'auto' });
    assert.equal((await reader.getVectorHealth({ chunkStrategy: 'regex' })).ready, false);
    assert.equal((await reader.getVectorHealth()).ready, true);
    for (const invalid of ['', '  ', null, false]) {
      await assert.rejects(writer.embed({ collection: invalid, force: true }), { code: 'INVALID_DOCUMENTS' });
      await assert.rejects(reader.getVectorHealth({ collection: invalid }), { code: 'INVALID_DOCUMENTS' });
    }
    for (const chunkStrategy of ['typo', '', null, false]) {
      await assert.rejects(writer.embed({ chunkStrategy, force: true }), { code: 'INVALID_DOCUMENTS' });
      await assert.rejects(reader.getVectorHealth({ chunkStrategy }), { code: 'INVALID_DOCUMENTS' });
    }
    assert.equal((await writer.embed({ collection })).nothingToDo, true);
    await assert.rejects(writer.embed({ collection, chunkStrategy: 'regex', force: true }), { code: 'INDEX_INCOMPATIBLE' });
    const other = await createStore({ dbPath, config: { collections: {}, models: { embed: 'different' } } });
    try {
      await assert.rejects(other.embed({ collection, force: true }), { code: 'INDEX_INCOMPATIBLE' });
    } finally { await other.close(); }
    assert.equal((await reader.getVectorHealth({ chunkStrategy: 'auto' })).ready, true);
    assert.equal((await reader.searchVector(query, { collection: 'second' })).length, 1);
    const shared = '# Title\n\nShared body';
    const sync = (name, path, content = shared) => writer.syncDocuments({ collection: name, documents: path ? [{ path, content }] : [] });
    await sync('alpha', 'z.md');
    await writer.embed({ collection: 'alpha' });
    await sync('beta', 'a.md');
    assert.equal((await reader.getVectorHealth({ collection: 'alpha' })).ready, true);
    assert.equal((await reader.searchVector(query, { collection: 'alpha' })).length, 1);
    assert.equal((await writer.embed({ collection: 'beta' })).chunksEmbedded, 0);
    await sync('beta');
    assert.equal((await reader.getVectorHealth()).ready, true);
    await sync('alpha', 'a.md');
    assert.equal((await writer.embed()).nothingToDo, true);
    await sync('alpha', 'a.md', 'no title');
    await writer.embed({ collection: 'alpha' });
    const stable = { path: 'stable.md', content: 'stable text' };
    await writer.syncDocuments({ collection: 'alpha', documents: [stable, { path: 'a.md', content: 'no title' }] });
    await writer.embed({ collection: 'alpha' });
    await writer.syncDocuments({ collection: 'alpha', documents: [stable, { path: 'b.md', content: 'no title' }] });
    assert.equal((await reader.getVectorHealth({ collection: 'alpha' })).ready, false);
    assert.deepEqual((await reader.searchVector(query, { collection: 'alpha' })).map(hit => hit.filepath), ['qmd://alpha/stable.md']);
    const hits = await reader.search({ collection: 'alpha', queries: [{ type: 'lex', query }, { type: 'vec', query }], rerank: false });
    assert.deepEqual(hits.map(hit => hit.file), ['qmd://alpha/stable.md']);
    assert.equal((await writer.embed({ collection: 'alpha' })).docsProcessed, 1);
    assert.equal((await reader.searchVector(query, { collection: 'alpha' })).length, 2);
    await sync('beta', 'a.md', 'no title');
    assert.deepEqual((await reader.searchVector(query, { collection: 'alpha' })).map(hit => hit.filepath), ['qmd://alpha/stable.md']);
    await sync('beta');
    assert.equal((await reader.getVectorHealth({ collection: 'alpha' })).ready, true);
    const path = join(root, 'scan');
    mkdirSync(path);
    writeFileSync(join(path, 'one.md'), 'untitled text');
    writeFileSync(join(path, 'two.md'), '# two\n\ntext');
    await writer.addCollection('scan', { path });
    await writer.update();
    await writer.embed({ collection: 'scan' });
    renameSync(join(path, 'one.md'), join(path, 'renamed.md'));
    renameSync(join(path, 'two.md'), join(path, 'moved.md'));
    await writer.update();
    assert.deepEqual((await reader.searchVector(query, { collection: 'scan' })).map(hit => hit.filepath), ['qmd://scan/moved.md']);
    assert.equal((await writer.embed({ collection: 'scan' })).docsProcessed, 1);
    assert.equal((await reader.searchVector(query, { collection: 'scan' })).length, 2);
    const repaired = await reader.getVectorHealth();
    assert.equal(repaired.ready, true, JSON.stringify(repaired));
  } finally {
    await reader?.close();
    await writer.close();
    await llm.dispose();
  }
}

async function faults(writer, reader, document) {
  const { default: Database } = await import('better-sqlite3');
  const db = new Database(dbPath);
  try {
    (await import('sqlite-vec')).load(db);
    db.exec("INSERT INTO content(hash, doc, created_at) VALUES ('orphan', 'unused', 'now')");
    await writer.syncDocuments({ collection, documents: [{ ...document, metadata: { tag: 'new' } }] });
    await writer.syncDocuments({ collection, documents: [{ ...document, title: 'New display title', metadata: { tag: 'new' } }] });
    assert.ok(db.prepare("SELECT 1 FROM content WHERE hash = 'orphan'").get());
    db.exec("DELETE FROM content WHERE hash = 'orphan'");
    db.exec(`CREATE TRIGGER fail_publish BEFORE UPDATE ON external_collections BEGIN SELECT RAISE(ABORT, 'write failure'); END`);
    await assert.rejects(writer.syncDocuments({ collection, documents: [], indexMetadata: {} }), /write failure/);
    db.exec('DROP TRIGGER fail_publish');
    const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--crash-before-commit', root], { timeout: 15000 });
    assert.equal(child.signal, 'SIGKILL', child.stderr?.toString());
    assert.deepEqual(await reader.getIndexMetadata({ collection }), generation);
    assert.equal((await reader.searchLex('garden')).length, 1);
    assert.equal((await reader.getVectorHealth()).ready, true);
    db.exec(`INSERT INTO vectors_by_collection(rowid, collection_id, embedding)
      SELECT 99999, id, '[1,0]' FROM vector_collection_ids WHERE name = 'notes'`);
    assert.deepEqual((await reader.getVectorHealth({ collection })).reasons, ['inconsistent_rows']);
    assert.equal((await reader.getVectorHealth({ collection: 'second' })).ready, true);
    db.exec('DELETE FROM vectors_by_collection WHERE rowid = 99999');
    db.exec('DELETE FROM vectors_by_collection WHERE rowid = (SELECT id FROM vector_rows WHERE seq = 1 LIMIT 1)');
    const partial = await reader.getVectorHealth({ collection });
    assert.equal(partial.incompleteDocuments, 1);
    assert.equal(partial.indexedChunks, partial.expectedChunks - 1);
    assert.equal(partial.ready, false);
    assert.equal((await writer.embed()).docsProcessed, 1);
    assert.equal((await reader.getVectorHealth()).ready, true);
    db.exec("UPDATE store_config SET value = '4' || substr(value, 2) WHERE key = 'vector_config'");
    assert.equal((await reader.getVectorHealth()).ready, false);
    db.exec("UPDATE store_config SET value = '2' || substr(value, 2) WHERE key = 'vector_config'");
    db.exec('UPDATE content_vectors SET vector_input = NULL');
    assert.equal((await reader.getVectorHealth()).ready, false);
    await assert.rejects(reader.searchVector('garden'), /qmde embed/);
    assert.equal((await writer.embed()).docsProcessed, 2);
    const load = Database.prototype.loadExtension;
    Database.prototype.loadExtension = () => { throw new Error('unavailable'); };
    try {
      const limited = await createStore({ dbPath, readOnly: true });
      try {
        const health = await limited.getVectorHealth();
        assert.equal(health.readable || health.ready, false);
        assert.equal((await limited.searchLex('garden')).length, 1);
      } finally { await limited.close(); }
    } finally { Database.prototype.loadExtension = load; }
  } finally { db.close(); }
}

async function upgrade() {
  const { default: Database } = await import('better-sqlite3');
  const db = new Database(dbPath);
  db.exec(`DROP TABLE external_collections; DROP INDEX idx_content_vectors_model_fingerprint;
    ALTER TABLE content_vectors DROP COLUMN vector_input; ALTER TABLE content_vectors DROP COLUMN embed_fingerprint`);
  db.close();
  await assert.rejects(createStore({ dbPath, readOnly: true }), { code: 'INDEX_INCOMPATIBLE' });
  const old = new Database(dbPath, { readonly: true });
  assert.equal(old.prepare("SELECT 1 FROM sqlite_master WHERE name = 'external_collections'").get(), undefined);
  old.close();
  const migrated = await createStore({ dbPath });
  assert.equal((await migrated.getVectorHealth()).ready, false);
  await migrated.close();
  const reader = await createStore({ dbPath, readOnly: true });
  try {
    assert.equal((await reader.getVectorHealth()).ready, false);
    assert.equal((await reader.searchLex('garden')).length, 1);
  } finally { await reader.close(); }
}

if (childRoot) {
  const { default: Database } = await import('better-sqlite3');
  const prepare = Database.prototype.prepare;
  Database.prototype.prepare = function(sql) {
    if (this.inTransaction && sql.includes('INSERT INTO external_collections')) process.kill(process.pid, 'SIGKILL');
    return prepare.call(this, sql);
  };
  const writer = await createStore({ dbPath });
  await writer.syncDocuments({ collection, documents: [], indexMetadata: {} });
  throw new Error('Fault not injected');
}

try {
  await modelReopen('hf:acme/models/custom-embed.gguf', 'hf_acme_models_custom-embed.gguf');
  await modelReopen('hf:acme/embedder2-GGUF:Q8_0', 'hf_acme_embedder2.Q8_0.gguf');
  await ingestion();
  await readers();
  await vectorLifecycle();
  if (!('Bun' in globalThis)) await upgrade();
} finally {
  rmSync(root, { recursive: true, force: true });
}
