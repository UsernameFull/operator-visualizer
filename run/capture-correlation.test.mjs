import assert from 'node:assert/strict';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {capture} from './capture.mjs';
import {correlateRecord, validateCorrelation} from './correlation.mjs';
import {sha} from './hivm.mjs';
import {relativeTimeAxis} from './time-axis.mjs';

const fixture = path => fileURLToPath(new URL(path, import.meta.url));
const read = path => readFileSync(fixture(path));
const readJSON = path => JSON.parse(read(path));
const build = {file: 'kernel.o', sha256: sha(Buffer.from('built object'))};
const originalStart = '1796298079625889.790';
const actualKernel = {level: 'kernel', basis: 'Same session op_summary row'};
const simStage = {level: 'stage', stage: 'vadd', basis: 'DB instruction and vector arithmetic'};

function profilerFixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'run-correlation-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  writeFileSync(join(dir, build.file), 'built object');
  const header = 'Device_id,kernel_name,kernel_type,stream_id,task_id,task_time(us),task_start(us),task_stop(us)';
  const summaryHeader = 'Device_id,Op Name,Stream ID,Task ID,Task Duration(us),Task Start Time(us)';
  const coordinates = [
    [6, 47, 0, originalStart],
    [7, 47, 0, originalStart],
    [6, 48, 0, originalStart],
    [6, 47, 1, originalStart],
    [6, 47, 0, '1796298079625895.970'],
  ];
  const bytes = Buffer.from([header, ...coordinates.map(([device, stream, task, start]) =>
    [device, 'add', 'AI_VECTOR_CORE', stream, task, '6.180', start + '\t', start + '\t'].join(','))].join('\r\n'));
  const summary = Buffer.from([summaryHeader, '6,add,47,0,6.180,' + originalStart + '\t'].join('\n'));
  writeFileSync(join(dir, 'op_summary.csv'), summary);
  const identity = {build: build.sha256, target: 'Ascend910B3', launch: 'add/stream47/task0'};
  const meta = {kind: 'msprof', id: 'profile', hardware: 'ascend-a3', identity, sha256: sha(bytes)};
  meta.binding = {session: 'PROF-synthetic', target: identity.target, entry: 'add', captureDigest: meta.sha256, build,
    summary: {file: 'op_summary.csv', sha256: sha(summary)},
    launches: coordinates.map(([device, stream, task], index) => ({index, device, stream, task, summaryIndex: 0}))};
  return {bytes, meta, path: join(dir, 'capture.json'), graph: {name: 'add', identity}};
}

test('msprof attaches only the selected, summary-backed occurrence of the same kernel', t => {
  const {bytes, meta, path, graph} = profilerFixture(t);
  const timeline = capture(bytes, meta, path).timelines[0];
  assert.equal(timeline.records.length, 5);
  const [bound, ...others] = timeline.records;
  assert.equal(bound.launch.stream, 47);
  assert.equal(bound.launch.task, 0);
  assert.equal(bound.launch.device, 6);
  assert.equal(bound.launch.session, 'PROF-synthetic');
  assert.equal(others.at(-1).raw['task_stop(us)'], '1796298079625895.970\t');
  const link = correlateRecord(graph, timeline, bound, actualKernel);
  assert.deepEqual(link, {...actualKernel, timeline: 'profile', index: 0});
  for (const row of others) {
    assert.equal(row.name, 'add');
    assert.equal(correlateRecord(graph, timeline, row, actualKernel), null);
    assert.throws(() => validateCorrelation(graph, timeline, row, {...link, index: row.index}), /record-bound/);
    assert.throws(() => validateCorrelation(graph, timeline, {...row, launch: {...bound.launch, recordIndex: row.index}},
      {...link, index: row.index}), /launch coordinates/);
  }
});

test('msprof rechecks the device, stream, task, session, graph identity, and link level', t => {
  const {bytes, meta, path, graph} = profilerFixture(t);
  const timeline = capture(bytes, meta, path).timelines[0];
  const record = timeline.records[0];
  const link = correlateRecord(graph, timeline, record, actualKernel);
  for (const [field, value, coordinate] of [['Device_id', '7', 'device'], ['stream_id', '48', 'stream'], ['task_id', '1', 'task']]) {
    const changed = {...record, raw: {...record.raw, [field]: value}};
    assert.throws(() => validateCorrelation(graph, timeline, changed, link), new RegExp(coordinate));
  }
  for (const field of ['build', 'target', 'launch']) {
    const different = {...graph, identity: {...graph.identity, [field]: 'different'}};
    assert.throws(() => validateCorrelation(different, timeline, record, link), new RegExp(field));
  }
  assert.throws(() => validateCorrelation(graph, {...timeline, id: 'other'}, record, {...link, timeline: 'other', level: 'event'}), /granularity/);
  assert.throws(() => validateCorrelation(graph, timeline, record, {...link, level: 'stage', stage: 'load'}), /granularity/);
  assert.throws(() => validateCorrelation(graph, timeline, {...record, startExact: '0'}, link), /record clock/);
  assert.throws(() => validateCorrelation(graph, timeline, {...record, launch: {...record.launch, session: 'other'}}, link), /record-bound/);
  assert.throws(() => validateCorrelation(graph, {...timeline, sourceDigest: '0'.repeat(64)}, record, link), /record-bound/);
  assert.throws(() => validateCorrelation(graph, timeline, record, {...link, timeline: 'other'}), /endpoint/);
});

test('standalone profiler import keeps every raw row when provenance is absent', t => {
  const {bytes, meta, path, graph} = profilerFixture(t);
  const withEvidence = capture(bytes, meta, path).timelines[0];
  const bare = capture(bytes, {...meta, binding: undefined}, path);
  assert.equal(bare.graph, null);
  assert.deepEqual(bare.links, []);
  assert.deepEqual(bare.timelines[0].records.map(row => row.raw), withEvidence.records.map(row => row.raw));
  assert.equal(correlateRecord(graph, bare.timelines[0], bare.timelines[0].records[0], actualKernel), null);
  assert.equal(capture(bytes, meta).timelines[0].records[0].launch, undefined);
  assert.throws(() => capture(bytes, {...meta, binding: {...meta.binding, captureDigest: '0'.repeat(64)}}, path), /identity mismatch/);
  assert.throws(() => capture(bytes, {...meta, binding: {...meta.binding, summary: {...meta.binding.summary, sha256: '0'.repeat(64)}}}, path), /summary SHA-256/);
  writeFileSync(join(dirname(path), build.file), 'different object');
  assert.throws(() => capture(bytes, meta, path), /build SHA-256/);
});

test('archived msprof bytes bind device 6 stream 47 task 0 to the 6.180 us kernel', () => {
  const dir = 'evidence/profiler/';
  const meta = readJSON(dir + 'capture.json');
  const summary = 'op_summary_20261203114125.csv';
  meta.binding = {session: '20261203114125', captureDigest: meta.sha256, target: meta.identity.target, entry: 'add',
    build: {file: 'kernel.o', sha256: meta.identity.build}, summary: {file: summary, sha256: sha(read(dir + summary))},
    launches: [{index: 4, device: 6, stream: 47, task: 0, summaryIndex: 0}]};
  const timeline = capture(read(dir + 'task_time_20261203114125.csv'), meta, fixture(dir + 'capture.json')).timelines[0];
  const row = timeline.records[4];
  assert.deepEqual(timeline.records.filter(record => record.launch).map(record => record.index), [4]);
  assert.equal(row.start, originalStart);
  assert.equal(row.duration, '6.180');
  assert.equal(correlateRecord({name: 'add', identity: meta.identity}, timeline, row, actualKernel).level, 'kernel');
  const value = relativeTimeAxis(timeline.records, 'us').byIndex.get(row.index);
  assert.deepEqual(value, {start: 35462225.1, duration: 6.180, end: 35462231.28});
});

test('NPUSim verifies DB kernel, launch, core and original instruction before assigning a stage', () => {
  const dir = 'evidence/pto950/';
  const meta = readJSON(dir + 'capture.json');
  const graph = {name: 'TADD_f32_16x64', identity: meta.identity, nodes: ['load', 'vadd', 'store'].map(stage => ({stage}))};
  meta.binding = {session: 'npusim_20261203120519_tadd', captureDigest: meta.sha256, target: graph.identity.target,
    entry: graph.name, build: {file: 'kernel.o', sha256: graph.identity.build}, launches: [{launchId: 0, core: 0}]};
  const bytes = read(dir + 'trace_core0.json');
  const path = fixture(dir + 'capture.json');
  const timeline = capture(bytes, meta, path).timelines[0];
  const record = timeline.records.find(row => row.name === 'RV_VADD');
  const link = correlateRecord(graph, timeline, record, simStage);
  assert.equal(timeline.records.filter(row => row.name === 'RV_VADD' && row.launch).length, 16);
  const copies = timeline.records.filter(row => row.name === 'MOV_SRC_TO_DST_ALIGNv2');
  assert.equal(copies.length, 3);
  for (const row of copies) {
    const stage = row.lane.includes('MTE2') ? 'load' : 'store';
    assert.equal(correlateRecord(graph, timeline, row, {...simStage, stage}).stage, stage);
  }
  assert.equal(record.launch.launchId, 0);
  assert.equal(record.launch.core, 0);
  assert.deepEqual(record.raw, JSON.parse(bytes).traceEvents[record.index]);
  assert.equal(correlateRecord(graph, timeline, timeline.records[0], simStage), null);
  assert.throws(() => validateCorrelation({...graph, name: 'TADD_f32_32x32'}, timeline, record, link), /kernel mismatch/);
  assert.throws(() => validateCorrelation(graph, timeline, {...record, core: 1}, link), /launch or core/);
  assert.throws(() => validateCorrelation(graph, timeline, {...record, raw: {...record.raw, launch_id: 1}}, link), /raw launch/);
  assert.throws(() => validateCorrelation(graph, timeline, {...record, raw: {...record.raw, args: {...record.raw.args, pc: '0x80'}}}, link), /instruction evidence/);
  assert.throws(() => validateCorrelation(graph, timeline, record, {...link, level: 'event', node: 'n2'}), /granularity/);
  assert.throws(() => validateCorrelation(graph, timeline, record, {...link, stage: 'missing'}), /granularity/);
  const wrongLaunch = capture(bytes, {...meta, binding: {...meta.binding, launches: [{launchId: 1, core: 0}]}}, path).timelines[0];
  assert.equal(wrongLaunch.launchBinding, undefined);
  assert.deepEqual(wrongLaunch.records[record.index].raw, record.raw);
});

test('relative clocks subtract exact decimal origins before plot conversion and keep stable indices', () => {
  const rows = [
    {index: 8, start: '1796298079625895.970', duration: '2e-3'},
    {index: 17, start: originalStart, duration: '6.180'},
    {index: 4, start: null, duration: null},
    {index: 29, start: '1796298079625889.791', duration: '2e-3'},
  ];
  const axis = relativeTimeAxis(rows, 'us');
  assert.equal(axis.origin, originalStart);
  assert.equal(axis.unit, 'us');
  assert.deepEqual(axis.byIndex.get(17), {start: 0, duration: 6.18, end: 6.18});
  assert.deepEqual(axis.byIndex.get(8), {start: 6.18, duration: 0.002, end: 6.182});
  assert.deepEqual(axis.byIndex.get(29), {start: 0.001, duration: 0.002, end: 0.003});
  assert.equal(axis.byIndex.has(4), false);
  assert.deepEqual(rows.filter(row => row.index === 8).map(row => axis.byIndex.get(row.index).start), [6.18]);
  assert.deepEqual(relativeTimeAxis([{index: 5, start: 4, duration: 1}], 'step').byIndex.get(5), {start: 0, duration: 1, end: 1});
  assert.equal(relativeTimeAxis([], 'us').origin, null);
});

test('NPUSim keeps numeric clock tokens for exact coordinates even past double precision', () => {
  const bytes = Buffer.from('{"traceEvents":[{"name":"first","pid":0,"ph":"X","ts":1796298079625889.790,"dur":6.180},' +
    '{"name":"second","pid":0,"ph":"X","ts":1796298079625889.791,"dur":0.001}]}');
  const timeline = capture(bytes, {id: 'sim-independent', hardware: 'ascend-950', kind: 'npusim', sha256: sha(bytes)}).timelines[0];
  assert.equal(timeline.records[0].raw.ts, timeline.records[1].raw.ts);
  const axis = relativeTimeAxis(timeline.records, timeline.unit);
  assert.equal(axis.origin, originalStart);
  assert.deepEqual(axis.byIndex.get(1), {start: 0.001, duration: 0.001, end: 0.002});
});
