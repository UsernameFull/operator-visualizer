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
  return {root, write, load: () => loadOperatorProject(path.join(root, 'project.json'), () => {})};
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
  await write('project.json', {version: 1, title: 'External copy', sourceRoot: '.',
    plans: [{id: spec.id, path: 'copy.json'}]});
  const project = await load();
  assert.equal(project.operatorGroups[0].variants[0].id, spec.id);
  assert.deepEqual([...project.hardware.keys()], ['ascend-a3']);
  await fs.writeFile(path.join(root, 'copy.c'), 'different();\n');
  await assert.rejects(load(), /copy.json\/load evidence: Source SHA-256 mismatch/);
});

test('project rejects escaping paths, duplicate ids and unknown units', async t => {
  const {load, write} = await workspace(t);
  const entry = {id: 'input', path: 'input.json'};
  const config = {version: 1, title: 'Bounds', plans: [{...entry, path: '../input.json'}]};
  await write('project.json', config);
  await assert.rejects(load(), /plans\[0\]\.path: Expected a relative path/);

  const spec = plan();
  await write('input.json', spec);
  config.plans = [entry, entry];
  await write('project.json', config);
  await assert.rejects(load(), /plans\[1\]\.id: Duplicate id/);
  config.plans.pop();
  spec.events[0].resource = 'not-a-unit';
  await write('input.json', spec);
  await write('project.json', config);
  await assert.rejects(load(), /events\[0\]\.resource: Unknown hardware unit/);
});

test('project registers workflow handoffs using inferred and explicit bytes', async t => {
  const {load, write} = await workspace(t);
  const first = plan('pre', 'x', 'temporary');
  const second = plan('post', 'temporary', 'y');
  second.tensors[0].bytes = 128;
  await write('pre.json', first);
  await write('post.json', second);
  await write('project.json', {version: 1, title: 'External workflow',
    plans: [{id: 'pre', path: 'pre.json'}, {id: 'post', path: 'post.json'}],
    workflows: [{id: 'pipeline', label: 'Two stages', stages: ['pre', 'post']}]});
  const {operatorGroups: [group]} = await load();
  assert.deepEqual(group.variants[0].incoming, {pre: [], post: ['temporary']});
  second.metadata.boundary.inputs[0].key = 'unknown';
  await write('post.json', second);
  await assert.rejects(load(), /workflows\[0\]: post: no producer for unknown/);
});
