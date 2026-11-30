import {sourceRoot} from '../scripts/source-root.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {sourceExcerpts} from '../scripts/source-excerpts.mjs';

const hash = text => createHash('sha256').update(text).digest('hex');
const sourcePath = 'flash_kda_npu/csrc/example/kernel.cpp';
async function fixture(t) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'kda-source-excerpts-'));
  t.after(async () => {
    const absolute = path.resolve(directory), parent = path.resolve(os.tmpdir());
    assert.equal(path.dirname(absolute), parent);
    assert.ok(path.basename(absolute).startsWith('kda-source-excerpts-'));
    await fs.rm(absolute, {recursive: true, force: true});
  });
  const text = Array.from({length: 24}, (_, i) => `// exact source line ${i + 1}`).join('\r\n') + '\r\n';
  await fs.mkdir(path.dirname(path.join(directory, sourcePath)), {recursive: true});
  await fs.writeFile(path.join(directory, sourcePath), text);
  const spec = {id: 'example', metadata: {sourceSnapshots: [{path: sourcePath, sha256: hash(text)}]}, events: [
    {evidence: [{kind: 'source', path: sourcePath, line: 9}, {kind: 'source', path: sourcePath, line: 9}]}
  ]};
  return {directory, text, spec};
}

test('deduplicates source evidence, retains exact requested line, and hashes original CRLF bytes', async t => {
  const {directory, text, spec} = await fixture(t);
  const output = await sourceExcerpts([spec], directory);
  assert.equal(Object.keys(output.entries).length, 1);
  assert.deepEqual(output.warnings, []);
  const entry = output.entries[`${sourcePath}:9`];
  assert.equal(entry.startLine, 4); assert.equal(entry.endLine, 17);
  assert.equal(entry.text.split('\n')[9 - entry.startLine], '// exact source line 9');
  assert.equal(entry.text.split('\n').length, 14);
  assert.equal(entry.sha256, hash(text)); assert.equal(entry.status, 'verified');
});

test('warns on changed or absent snapshot and emits no unverified source text', async t => {
  const {directory, spec} = await fixture(t);
  spec.metadata.sourceSnapshots[0].sha256 = '0'.repeat(64);
  const changed = await sourceExcerpts(spec, directory);
  assert.equal(changed.entries[`${sourcePath}:9`].status, 'hash-mismatch');
  assert.ok(changed.warnings.some(item => item.code === 'hash-mismatch'));
  const changedEntry = Object.values(changed.entries)[0];
  assert.equal(changedEntry.text, '');
  assert.equal(changedEntry.startLine, null);
  assert.equal(changedEntry.endLine, null);
  delete spec.metadata;
  const unknown = await sourceExcerpts(spec, directory);
  assert.equal(unknown.entries[`${sourcePath}:9`].status, 'unverified');
  assert.equal(Object.values(unknown.entries)[0].text, '');
  assert.ok(unknown.warnings.some(item => item.code === 'missing-expected-hash'));
});

test('a missing or competing hash from another spec suppresses shared source text', async t => {
  const {directory, spec} = await fixture(t);
  const other = {...spec, id: 'second'};
  delete other.metadata;
  const mixed = await sourceExcerpts([spec, other], directory);
  assert.equal(Object.values(mixed.entries)[0].text, '');
  other.metadata = {sourceSnapshots: [{path: sourcePath, sha256: '0'.repeat(64)}]};
  const conflict = await sourceExcerpts([spec, other], directory);
  assert.equal(Object.values(conflict.entries)[0].text, '');
  assert.equal(Object.values(conflict.entries)[0].status, 'hash-mismatch');
});

test('refuses absolute, traversal, neighboring-directory, and non-source paths before reading', async t => {
  const {directory} = await fixture(t);
  const invalid = ['../secret.h', 'flash_kda_npu/csrc/../secret.h', '/tmp/secret.h', 'C:\\private\\secret.cpp',
    'flash_kda_npu/csrc2/secret.cpp', 'flash_kda_npu/csrc/secret.json', 'flash_kda_npu/csrc/kernel.cpp:secret.h'];
  const spec = {events: [{evidence: invalid.map(value => ({kind: 'source', path: value, line: 1}))}]};
  const output = await sourceExcerpts(spec, directory);
  assert.deepEqual(output.entries, {});
  assert.equal(output.warnings.length, invalid.length);
  assert.ok(output.warnings.every(item => item.code === 'path-not-allowed'));
});

test('symlinks or junctions cannot escape the approved source subtree', async t => {
  const {directory} = await fixture(t);
  const outside = path.join(directory, 'outside');
  await fs.mkdir(outside); await fs.writeFile(path.join(outside, 'secret.h'), 'not an approved source');
  try { await fs.symlink(outside, path.join(directory, 'flash_kda_npu/csrc/escape'), process.platform === 'win32' ? 'junction' : 'dir'); }
  catch (error) { if (['EPERM', 'EACCES', 'ENOTSUP'].includes(error.code)) { t.skip('Symlink creation unavailable'); return; } throw error; }
  const key = 'flash_kda_npu/csrc/escape/secret.h';
  const output = await sourceExcerpts({events: [{evidence: [{kind: 'source', path: key, line: 1}]}]}, directory);
  assert.equal(output.entries[`${key}:1`].text, '');
  assert.ok(output.warnings.some(item => item.code === 'path-outside-source'));
});

test('missing files and invalid lines never fabricate source text', async t => {
  const {directory, spec} = await fixture(t);
  spec.events[0].evidence = [{kind: 'source', path: sourcePath, line: 999},
    {kind: 'source', path: 'flash_kda_npu/csrc/missing.h', line: 1}, {kind: 'source', path: sourcePath, line: 0}];
  const output = await sourceExcerpts(spec, directory);
  assert.equal(output.entries[`${sourcePath}:999`].text, '');
  assert.equal(output.entries['flash_kda_npu/csrc/missing.h:1'].sha256, null);
  assert.deepEqual(new Set(output.warnings.map(item => item.code)), new Set(['invalid-line', 'line-out-of-range', 'missing-file']));
});

test('current KDA evidence resolves to its exact actual source positions with verified snapshots', async () => {
  const repository = fileURLToPath(sourceRoot);
  const specs = await Promise.all(['a3', '950'].map(async arch => JSON.parse(await fs.readFile(
    new URL(`../examples/executions/kda-${arch}-recurrence.json`, import.meta.url), 'utf8'))));
  const output = await sourceExcerpts(specs, repository);
  assert.deepEqual(output.warnings, []);
  assert.ok(Object.keys(output.entries).length > 25);
  for (const entry of Object.values(output.entries)) {
    const lines = (await fs.readFile(path.join(repository, entry.path), 'utf8')).split(/\r\n|\n|\r/);
    assert.equal(entry.status, 'verified');
    assert.equal(entry.text.split('\n')[entry.line - entry.startLine], lines[entry.line - 1]);
  }
  const exact = output.entries['flash_kda_npu/csrc/ascendc950/fwd_kernel2_cv.cpp:192'];
  assert.match(exact.text.split('\n')[exact.line - exact.startLine], /CAST_RINT/);
  assert.match(exact.text, /Cast\(/);
});

test('strict publication rejects missing or mismatched revision, snapshots, and edited source lines', async () => {
  const {checkSourceEvidence} = await import('../scripts/check-source-evidence.mjs');
  const spec = JSON.parse(await fs.readFile(new URL('../examples/executions/kda-cuda-prepare.json', import.meta.url), 'utf8'));
  for (const revision of [undefined, '0'.repeat(40)]) {
    const changed = structuredClone(spec);
    changed.metadata.sourceRevision = revision;
    await assert.rejects(checkSourceEvidence([changed]), /kda-cuda-prepare: sourceRevision/);
  }
  for (const snapshots of [[], [{...spec.metadata.sourceSnapshots[0], sha256: '0'.repeat(64)}]]) {
    const changed = structuredClone(spec);
    changed.metadata.sourceSnapshots = snapshots;
    await assert.rejects(checkSourceEvidence([changed]), /source snapshot/);
  }
  for (const [line, message] of [[234, /does not match its anchor/], [99999, /exceeds the actual/], [0, /positive safe integer/]]) {
    const changed = structuredClone(spec);
    changed.events[0].evidence[0].line = line;
    await assert.rejects(checkSourceEvidence([changed]), message);
  }
});
