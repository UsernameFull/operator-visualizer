import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {loadOperatorProject} from '../scripts/operator-project-model.mjs';

async function workspace(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'operator project '));
  t.after(() => fs.rm(root, {recursive: true, force: true}));
  async function write(name, value) {
    await fs.writeFile(path.join(root, name), JSON.stringify(value));
  }
  return {root, write, load: (...files) => loadOperatorProject(files.map(file => path.join(root, file)), {log() {}})};
}

function plan(id = 'input', input = 'x', output = 'y') {
  return {
    version: 3, kind: 'execution', id, title: id, hardware: 'ascend-a3',
    tensors: [{id: 'data', dtype: 'FP32', shape: [32]}],
    slots: [{id: 'gm-x', memory: 'gm', offsetBytes: 0, bytes: 128},
      {id: 'gm-y', memory: 'gm', offsetBytes: 128, bytes: 128},
      {id: 'local', memory: 'ub0', offsetBytes: 0, bytes: 128}],
    versions: [{id: 'input', tensor: 'data', slot: 'gm-x', initial: true},
      {id: 'local', tensor: 'data', slot: 'local'}, {id: 'output', tensor: 'data', slot: 'gm-y'}],
    events: [{id: 'load', kind: 'transfer', resource: 'aiv0-mte2', durationMs: 10,
      reads: [{version: 'input'}], writes: [{version: 'local'}]},
    {id: 'store', kind: 'transfer', resource: 'aiv0-mte3', durationMs: 10, after: ['load'],
      reads: [{version: 'local'}], writes: [{version: 'output'}]}],
    metadata: {stage: id,
      boundary: {inputs: [{key: input, version: 'input'}], outputs: [{key: output, version: 'output'}]}}
  };
}

test('project models coexist with built-in hardware and check local source without FlashKDA', async t => {
  const {root, load, write} = await workspace(t);
  await fs.writeFile(path.join(root, 'copy.c'), 'copy(x, y);\r\n');
  const sha256 = createHash('sha256').update('copy(x, y);\r\n').digest('hex');
  const spec = plan('kda-user-copy');
  spec.metadata.sourceSnapshots = [{path: 'copy.c', sha256}];
  spec.events[0].evidence = [{kind: 'source', label: 'Read source', path: 'copy.c', line: 1}];
  await write('copy.json', spec);
  const project = await load('copy.json');
  assert.equal(project.operatorGroups[0].variants[0].id, spec.id);
  assert.deepEqual([...project.hardware.keys()], ['ascend-a3']);
  await fs.writeFile(path.join(root, 'copy.c'), 'different();\n');
  await assert.rejects(load('copy.json'), /copy.json: load evidence: Source SHA-256 mismatch/);
});

test('direct execution input rejects escaping sources, duplicate ids, and unknown hardware or units', async t => {
  const {load, write} = await workspace(t);
  const spec = plan();
  await write('input.json', spec);
  await assert.rejects(load('input.json', 'input.json'), /id: Duplicate execution id/);
  spec.hardware = 'unknown-chip';
  await write('input.json', spec);
  await assert.rejects(load('input.json'), /Unknown hardware id "unknown-chip".*ascend-950, ascend-a3, cuda-sm100-b200, cuda-sm103-b300, cuda-sm90/);
  spec.hardware = 'ascend-a3';
  spec.events[0].evidence = [{kind: 'source', label: 'Read source', path: '../outside.c', line: 1}];
  await write('input.json', spec);
  await assert.rejects(load('input.json'), /Expected an evidence path relative/);
  delete spec.events[0].evidence;
  spec.events[0].resource = 'not-a-unit';
  await write('input.json', spec);
  await assert.rejects(load('input.json'), /events\[0\]\.resource: Unknown hardware unit/);
});

test('project registers workflow handoffs using inferred and explicit bytes', async t => {
  const {load, write} = await workspace(t);
  const first = plan('pre', 'x', 'temporary');
  const second = plan('post', 'temporary', 'y');
  second.tensors[0].bytes = 128;
  await write('pre.json', first);
  await write('post.json', second);
  const {operatorGroups: [group]} = await load('pre.json', 'post.json');
  assert.deepEqual(group.variants[0].incoming, {pre: [], post: ['temporary']});
  second.metadata.boundary.inputs[0].key = 'unknown';
  await write('post.json', second);
  await assert.rejects(load('pre.json', 'post.json'), /post: no producer for unknown/);
  await assert.rejects(load('post.json', 'pre.json'), /pre: no producer for x/);
});
