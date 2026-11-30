import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import test from 'node:test';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {viewForPlan} from '../observable/src/components/hardware-model.js';
import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';
import {hardware} from './helpers.mjs';

const load = async name => JSON.parse(await fs.readFile(new URL(`../examples/executions/${name}.json`, import.meta.url), 'utf8'));

test('CUDA SM90 stages compile on their own hardware and use the complete view', async () => {
  const hw = await hardware('cuda-sm90');
  for (const name of ['kda-cuda-prepare', 'kda-cuda-recurrence']) {
    const spec = await load(name);
    assert.equal(spec.hardware, 'cuda-sm90');
    const plan = compileExecution(spec, hw);
    assert(plan.tensors.length > 0);
    assert(plan.memories.some(memory => memory.id === 'smem'));
    assert(plan.memories.some(memory => memory.id === 'rf'));
    const view = viewForPlan(hw, plan);
    assert(view, `${name}: no view`);
    for (const unit of hw.units.filter(item => ['tensor','cuda','tma','lsu'].includes(item.id))) {
      if (unit.id === 'tma' || unit.id === 'lsu') continue;
      assert(view.resources[unit.id], `${name}: ${unit.id} card missing`);
    }
  }
});

test('kernel1 hands every workspace to kernel2', async () => {
  const prepare = await load('kda-cuda-prepare');
  const recurrence = await load('kda-cuda-recurrence');
  const manifest = executionWorkflowManifest([prepare, recurrence], await hardware('cuda-sm90'));
  assert.deepEqual(manifest.stages.map(stage => stage.stage), ['prepare', 'recurrence']);
  assert.equal(manifest.edges.length, 6);
  assert.deepEqual(manifest.edges.map(edge => edge.key).sort(), ['gt','inv','kd','kr','mqk','qd']);
});

test('CUDA stages keep tensors resident where the source keeps them', async () => {
  const prepare = await load('kda-cuda-prepare');
  const hw = await hardware('cuda-sm90');
  const plan = compileExecution(prepare, hw);
  const mma = plan.events.filter(event => event.metadata?.shape);
  assert.equal(mma.length, 2, 'kernel1 runs exactly two mma.sync shapes');
  for (const event of mma) assert.equal(event.resource, 'tensor');
  assert(plan.events.some(event => event.id === 'inverse' && event.resource === 'tensor'));
  assert(plan.events.filter(event => event.resource === 'tma').length > 20, 'TMA carries every input/output packet');
});

test('CUDA uses FP32 normalization scales and an FP32 state carry with a separate BF16 MMA projection', async () => {
  const prepare = await load('kda-cuda-prepare');
  const recurrence = await load('kda-cuda-recurrence');
  const event = (spec, id) => spec.events.find(item => item.id === id);
  assert.deepEqual(event(prepare, 'qk-norm').writes.map(ref => ref.bytes), [64, 64]);
  assert.equal(event(prepare, 'inverse').reads.length, 1);
  const packetBytes = (prefix, resource) => recurrence.events
    .filter(item => item.resource === resource && item.id.startsWith(prefix + '-p'))
    .reduce((bytes, item) => bytes + item.reads[0].bytes, 0);
  assert.equal(packetBytes('tma-state', 'tma'), 64 * 1024);
  assert.equal(packetBytes('lsu-state16', 'lsu'), 32 * 1024);
  assert.equal(packetBytes('tma-state-out', 'tma'), 64 * 1024);
  assert.deepEqual(event(recurrence, 'mma-out-q').reads.map(ref => ref.version), ['qd-rf', 'state16-rf']);
  assert.deepEqual(event(recurrence, 'mma-state').writes.map(ref => ref.version), ['state-rf']);
  assert.deepEqual(event(recurrence, 'round-state').writes.map(ref => ref.version), ['state16-rf']);
  for (const [before, after] of [['mma-ks','v-sub'], ['mma-U','round-U'], ['mma-out-mqk','round-out'],
    ['mma-state-delta','mma-state'], ['mma-state','round-state'], ['tma-out-wait','final-state-stage']]) {
    assert(recurrence.events.indexOf(event(recurrence, before)) < recurrence.events.indexOf(event(recurrence, after)));
  }
});
