import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {sampleExecution} from '../observable/src/components/execution-model.js';
import {deriveExecutionTopology} from '../observable/src/components/execution-topology.js';
import {compile, hardware} from './helpers.mjs';

const load = async id => compile(JSON.parse(await readFile(new URL('../examples/executions/'+id+'.json', import.meta.url))));

test('950 VF uses independent SIMD register files and reuses decay across two updates', async () => {
  const plan = await load('ascend-950-vf-reuse');
  const chip = await hardware('ascend-950');
  for (const lane of [0,1]) {
    const ub = 'ub'+lane, rf = 'simd-rf'+lane, aiv = 'aiv'+lane;
    assert.equal(chip.unitById[rf].capacityBytes, 8192);
    const local = plan.events.filter(event => event.resource.startsWith(aiv));
    const bytesTo = memory => local.filter(event => event.kind === 'transfer')
      .flatMap(event => event.writes).filter(ref => ref.memory === memory).reduce((sum, ref) => sum + ref.bytes, 0);
    assert.equal(bytesTo(rf), 1280);
    assert.equal(bytesTo(ub), 512);
    for (const event of local) {
      for (const ref of [...event.reads, ...event.writes]) assert([ub,rf].includes(ref.memory));
    }
    const decayLoads = local.filter(event => event.id.endsWith('load-decay'));
    assert.equal(decayLoads.length, 1);
    const factor = decayLoads[0].writes[0].version;
    const updates = local.filter(event => event.kind === 'compute' && event.reads.some(ref => ref.version === factor));
    assert.equal(updates.length, 2);
  }
  assert.equal(plan.metrics.gmReadBytes + plan.metrics.gmWriteBytes, 0);
});

test('H200 warp example uses only the LSU global paths and CUDA register arithmetic', async () => {
  const plan = await load('h200-lsu-vector-add');
  const {transfers, computes} = deriveExecutionTopology(plan);
  assert.deepEqual(transfers.map(({resource,from,to})=>[resource,from,to]), [
    ['lsu','hbm','rf'], ['lsu','rf','hbm']
  ]);
  assert.deepEqual(computes.map(({from,to})=>[from,to]), [['rf','cuda'], ['cuda','rf']]);
  assert.deepEqual([plan.metrics.gmReadBytes, plan.metrics.gmWriteBytes], [128,128]);
});

test('B200 replays the full A/B load and four MMA slices before a warp epilogue and TMEM release', async () => {
  const plan = await load('b200-tcgen05-mma');
  const events = new Map(plan.events.map(event => [event.id,event]));
  const tma = plan.events.filter(event => event.resource === 'tma');
  assert.equal(tma.reduce((sum,event) => sum + event.writes[0].bytes,0), 48*1024);
  assert.deepEqual(events.get('tma-wait').after, tma.map(event => event.id));
  for (const step of [0,1,2,3]) {
    const mma = events.get('mma-'+step);
    assert.deepEqual(mma.reads.map(ref=>ref.bytes), step ? [4096,8192,131072] : [4096,8192]);
    assert.deepEqual(mma.writes.map(ref=>[ref.memory,ref.bytes]), [['tmem',131072]]);
    assert.deepEqual(mma.after, [step ? 'mma-'+(step-1) : 'tma-wait']);
  }
  for (const id of ['lsu-c','tmem-load','lsu-d']) assert.equal(events.get(id).writes[0].bytes,128);
  assert.deepEqual(events.get('axpby').after, ['tmem-load-wait']);
  assert.deepEqual(events.get('tmem-free').after, ['cta-done']);
  const tmemAt = time => sampleExecution(plan,time).memories.find(memory => memory.id==='tmem');
  const live = tmemAt(events.get('mma-wait').endMs);
  assert.equal(live.allocatedBytes,262144);
  assert.equal(live.validBytes,131072);
  assert.equal(tmemAt(plan.durationMs).validBytes,0);
  assert.deepEqual([plan.metrics.gmReadBytes,plan.metrics.gmWriteBytes], [48*1024+128,128]);
});
