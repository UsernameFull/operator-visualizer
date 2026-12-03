import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {capture} from './capture.mjs';
import {correlateRecord, validateCorrelation} from './correlation.mjs';
import {sha} from './hivm.mjs';
import {validate} from './model.mjs';
import {captureRecordRole, relativeTimeAxis, validateRecordTime} from './time-axis.mjs';

const fixture = path => fileURLToPath(new URL(path, import.meta.url));
const read = path => readFileSync(fixture(path));
const readJSON = path => JSON.parse(read(path));
const build = {file: 'kernel.o', sha256: sha(Buffer.from('built object'))};
const originalStart = '1796298079625889.790';
const actualKernel = {level: 'kernel', basis: 'Same session op_summary row'};
const simStage = {level: 'stage', stage: 'vadd', basis: 'DB instruction and vector arithmetic'};

test('standalone NPUSim validation locates unsafe numeric PCs without links', () => {
  const run = readJSON('results/pto950-capture.json');
  const timeline = run.timelines[0];
  delete timeline.launchBinding;
  const record = timeline.records.find(row => row.raw.args?.pc != null);
  delete record.launch;
  timeline.records = [record];
  assert.equal(run.graph, null);
  assert.deepEqual(run.links, []);
  for (const pc of [0, Number.MAX_SAFE_INTEGER, '0x20000000000001', '18446744073709551615']) {
    record.raw.args.pc = pc;
    validate(run);
    assert.equal(record.raw.args.pc, pc);
  }
  delete record.raw.args.pc;
  validate(run);
  for (const pc of [-1, 0.5, 2 ** 53]) {
    record.raw.args.pc = pc;
    assert.throws(() => validate(run), {message: timeline.id + '[' + record.index +
      '] unsafe numeric PC; rebuild from the exact source with the PC as an exact integer string'});
  }
});

test('bound NPUSim records accept equivalent exact PCs and reject unsafe numbers', () => {
  const run = readJSON('results/pto950.json');
  const link = run.links.find(link => link.level === 'stage');
  const timeline = run.timelines.find(timeline => timeline.id === link.timeline);
  const record = timeline.records.find(record => record.index === link.index);
  const address = BigInt(record.raw.args.pc);
  for (const pc of [address.toString(), '0x' + address.toString(16)]) {
    record.raw.args.pc = pc;
    validate(run);
  }
  record.raw.args.pc = 2 ** 53;
  assert.throws(() => validate(run), error => error.message.startsWith(
    timeline.id + '[' + record.index + '] unsafe numeric PC; rebuild from the exact source'));
});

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
    [device, 'add', 'AI_VECTOR_CORE', stream, task, '6.180', start + '\t',
      (start === originalStart ? '1796298079625895.970' : '1796298079625902.150') + '\t'].join(','))].join('\r\n'));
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
  assert.equal(others.at(-1).raw['task_stop(us)'], '1796298079625902.150\t');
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
  assert.deepEqual(timeline.records.map(r => r.index), JSON.parse(bytes).traceEvents.map((_, i) => i));
  assert.equal(timeline.records.filter(r => captureRecordRole(timeline, r) === 'metadata').length, 89);
  assert.equal(captureRecordRole(timeline, timeline.records[58]), 'control');
  assert.equal(captureRecordRole(timeline, record), 'activity');
  assert.throws(() => validateCorrelation(graph, timeline, record, {...link, level: 'kernel', stage: undefined}), /granularity/);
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

test('all clock projections have located errors and CSV stop equals exact start plus duration', () => {
  const timeline = readJSON('results/tilelang-capture.json').timelines[0], row = timeline.records[4];
  assert.equal(captureRecordRole(timeline, timeline.records[0]), 'control');
  assert.equal(captureRecordRole(timeline, timeline.records[5]), 'control');
  const legacy = {...row, start: Number(row.start), startExact: row.start + '0'};
  validateRecordTime(timeline, legacy);
  assert.equal(relativeTimeAxis([legacy], 'us').byIndex.get(4).end, 6.18);
  for (const change of [
    ...['', ' ', '0x1', '1.0junk', '1e309', '1e-400', NaN, Infinity].map(start => ({start})),
    {startExact: '1796298079625889.791'}, {durationExact: ' '}, {duration: '-0.1'},
    {raw: {...row.raw, 'task_stop(us)': '1796298079625895.971'}},
    {start: null}, {raw: {...row.raw, 'task_time(us)': ''}},
  ]) assert.throws(() => validateRecordTime(timeline, {...row, ...change}), /msprof-6\[4\] record clock/);
  assert.throws(() => validateRecordTime({id: 'p', kind: 'program'}, {index: 5, durationExact: 'bad'}), /p\[5\]/);
});

test('only unique DB and trace observations bind at the printed precision, with lossless DB PCs', t => {
  const dir = mkdtempSync(join(tmpdir(), 'run-ticks-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  writeFileSync(join(dir, build.file), 'built object');
  const db = join(dir, 'ticks.db');
  execFileSync(process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3'), ['-c', [
    'import sqlite3, sys',
    'db = sqlite3.connect(sys.argv[1])',
    'db.execute("create table KernelInfo(KernelInfoAttr,KernelInfoVal)")',
    'db.executemany("insert into KernelInfo values (?,?)", [("name","L"),("launch_id",0),("frequency_ghz",1.65)])',
    'db.execute("create table ExecutedInstructions(ExecInstrCoreId,ExecInstrId,ExecInstrName,SourceInstrAddr,ExecInstrTickStart,ExecInstrTickEnd)")',
    'db.executemany("insert into ExecutedInstructions values (?,?,?,?,?,?)", [(0,1,"L",2**53+1,3825,4304),(0,2,"L","0xffffffffffffffff",3825,4304),(0,3,"D",1,3825,4304),(0,4,"D",1,3825,4304)])',
    'db.commit()',
  ].join('\n'), db]);
  const identity = {build: build.sha256, launch: 'L/0', target: 'Ascend950'};
  const database = {file: 'ticks.db', sha256: sha(readFileSync(db))};
  function ingest(events) {
    const bytes = Buffer.from(JSON.stringify({traceEvents: events}));
    const meta = {id: 'sim', core: 0, kind: 'npusim', hardware: 'ascend-950', sha256: sha(bytes), identity, database};
    meta.binding = {session: 'sim-test', captureDigest: meta.sha256, target: identity.target, entry: 'L', build,
      launches: [{launchId: 0, core: 0}]};
    return capture(bytes, meta, join(dir, 'capture.json')).timelines[0].records;
  }
  const row = {name: 'L', ph: 'X', pid: 0, ts: '2.31818', dur: '0.29030', args: {pc: '0x20000000000001'}};
  const differentPC = pc => ({...row, args: {pc}});
  const rows = ingest([row, differentPC('18446744073709551615'), differentPC('9007199254740992'),
    {...row, ts: '2.31879'}, {...row, ts: '2.31819'}, {...row, ts: '2.32'},
    {...row, ts: '2.318180000'}, {...row, name: 'D', args: {pc: 1}}]);
  assert.deepEqual(rows.map(r => r.launch?.instructionId), ['1', '2', undefined, undefined, undefined, undefined, undefined, undefined]);
  assert.equal(rows[0].launch.instructionKey, '["L","9007199254740993",3825,479]');
  assert.deepEqual(ingest([row, row]).map(r => r.launch), [undefined, undefined]);
  assert.throws(() => ingest([differentPC(2 ** 53)]), /sim\[0\] unsafe numeric PC/);
  const rounded = Buffer.from('{"traceEvents":[{"name":"L","ph":"X","args":{"pc":1.00000000000000001}}]}');
  assert.throws(() => capture(rounded, {id: 'sim', kind: 'npusim', hardware: 'ascend-950', sha256: sha(rounded)}),
    /sim\[0\] unsafe numeric PC/);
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
