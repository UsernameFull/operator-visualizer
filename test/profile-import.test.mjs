import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {importProfiler, parseCsv} from '../observable/src/components/profiler-import.js';

const sampleUrl = new URL('../examples/profiles/kda-h96-20261016.json', import.meta.url);
const provenanceUrl = new URL('../sources/profile-provenance/kda-h96-20261016.json', import.meta.url);

test('CSV handles quotes, embedded newlines, BOM, tabs, and epoch fractions without losing relative precision', () => {
  const csv = '\uFEFFName,Start Time(us),Duration(us),Step Id\r\n"kernel, ""A""",9007199254741000.826\t,1,1\r\n"kernel\nB",9007199254741001.951\t,2,1\r\n';
  const profile = importProfiler(csv);
  assert.equal(profile.events[0].name, 'kernel, "A"');
  assert.equal(profile.events[1].name, 'kernel\nB');
  assert.equal(profile.events[1].startMs, 0.001125);
  assert.equal(profile.events[1].durationMs, 0.002);
  assert.equal(profile.source.originStartUs, '9007199254741000.826');
});

test('Chrome adapter keeps only complete X intervals and honors selection', () => {
  const trace = {traceEvents: [
    {ph: 'M', name: 'process_name'}, {ph: 'B', name: 'begin', ts: 1},
    {ph: 'X', name: 'cpu', ts: 500, dur: 20, cat: 'cpu'},
    {ph: 'X', name: 'kda_k2', ts: 1000, dur: 2000, pid: 7, tid: 9, cat: 'kernel'},
    {ph: 'X', name: 'kda_pre', ts: 4000, dur: 500, cat: 'kernel'}
  ]};
  const profile = importProfiler(trace, {namePattern: '^kda_'});
  assert.equal(profile.events.length, 2);
  assert.equal(profile.events[0].startMs, 0);
  assert.equal(profile.events[0].durationMs, 2);
  assert.equal(profile.events[1].startMs, 3);
  assert.equal(profile.events[0].tid, 9);
  assert.equal(profile.events[0].scope, 'kernel');
});

test('measured summary computes interval union rather than summing overlapping streams', () => {
  const profile = importProfiler([
    {ph: 'X', name: 'a', ts: 0, dur: 4000},
    {ph: 'X', name: 'b', ts: 1000, dur: 4000},
    {ph: 'X', name: 'c', ts: 7000, dur: 1000}
  ]);
  assert.equal(profile.summary.sumDurationMs, 9);
  assert.equal(profile.summary.busyMs, 6);
  assert.equal(profile.summary.overlapMs, 3);
  assert.equal(profile.summary.spanMs, 8);
  assert.equal(profile.timeBasis, 'measured');
  assert.equal(profile.source.timestampUnit, 'us');
  assert.equal(profile.timeUnit, 'ms');
  assert.equal(profile.events.some(event => 'tensor' in event || 'bytes' in event), false);
});

test('invalid duration rows are reported; step filtering does not relabel historical hardware', () => {
  const csv = 'Name,Start Time(us),Duration(us),Step Id\na,100,3,1\nb,200,-1,1\nc,300,4,2\n';
  const profile = importProfiler(csv, {step: 1, metadata: {device: {soc: 'historical'}}});
  assert.equal(profile.events.length, 1);
  assert.equal(profile.warnings.length, 1);
  assert.equal(profile.source.device.soc, 'historical');
  assert.equal(profile.events[0].sourceRow, 2);
});

test('CSV call-window selection retains unassigned K2 rows without fabricating step labels', () => {
  const csv = 'Name,Start Time(us),Duration(us),Step Id\na,100,3,1\nk2,104,10,\nb,120,4,2\n';
  const window = importProfiler(csv, {stepWindow: '1'});
  assert.deepEqual(window.events.map(event => [event.name, event.step, event.sourceRow]), [['a', '1', 2], ['k2', '', 3]]);
  assert.equal(importProfiler(csv, {step: '1'}).events.length, 1);
  assert.throws(() => importProfiler([], {stepWindow: '1'}), /requires a kernel CSV/);
});

test('malformed inputs fail explicitly and empty selections remain usable', () => {
  assert.throws(() => parseCsv('Name\n"broken'), /Unclosed/);
  assert.throws(() => importProfiler('Name,Time\na,1'), /requires/);
  assert.throws(() => importProfiler({}), /traceEvents/);
  assert.deepEqual(importProfiler([], {format: 'chrome'}).summary,
    {count: 0, spanMs: 0, busyMs: 0, sumDurationMs: 0, overlapMs: 0});
});

test('bounded selection scans unsorted inputs and keeps input order at the timestamp boundary', () => {
  const records = Array.from({length: 120}, (_, index) => ({ph: 'X', name: 'later ' + index, ts: 100 + index, dur: 1}));
  records.push({ph: 'X', name: 'first tie', ts: 1, dur: 1}, {ph: 'X', name: 'second tie', ts: 1, dur: 1},
    {ph: 'X', name: 'third tie', ts: 1, dur: 1}, {ph: 'X', name: 'earliest', ts: 0, dur: 1});
  const profile = importProfiler(JSON.stringify({traceEvents: records}), {limit: 3});
  assert.deepEqual(profile.events.map(event => event.name), ['earliest', 'first tie', 'second tie']);
  assert.deepEqual(profile.warnings, ['Selection limited to 3 of 124 intervals']);
  assert.match(importProfiler(records, {limit: 0}).warnings[0], /limited to 0 of 124/);
});

test('browser import bounds warnings and the fields returned for display', () => {
  const input = '\uFEFF' + JSON.stringify([null, {ph: 'M'}, ...Array.from({length: 25}, () =>
    ({ph: 'X', name: 'x'.repeat(500), ts: 'not a number', dur: 1})),
    {ph: 'X', name: 'y'.repeat(500), cat: 'z'.repeat(500), ts: 1, dur: 1, pid: {unneeded: true}}]);
  const profile = importProfiler(input, {limit: 5000, warningLimit: 20, labelLimit: 160});
  assert.equal(profile.events.length, 1);
  assert.equal(profile.events[0].name.length, 160);
  assert.equal(profile.events[0].category.length, 160);
  assert.equal(profile.events[0].pid, undefined);
  assert.equal(profile.warnings.length, 21);
  assert.ok(profile.warnings[0].length < 300);
  assert.equal(profile.warnings.at(-1), 'Additional invalid intervals: 5');
});

test('public attachment keeps relative measurements and removes local-only profile metadata', async () => {
  const {publicProfile} = await import('../scripts/public-profile.mjs');
  const csv = 'Name,Start Time(us),Duration(us),Device Id,Stream Id\na,100,3,11,79\nb,105,4,11,80\n';
  const local = importProfiler(csv, {metadata: {
    originalAbsolutePath: 'C:/machine/private/trace.csv',
    repositoryRelativePath: 'bench/host_process_timestamp/kernel_details.csv',
    fileName: 'kernel_details.csv',
    captureTimestampFromDirectory: '20261016070753749',
    measuredCommit: 'historical-commit', device: {soc: 'Ascend910_9382', deviceId: 11},
    config: {case: 'h96-fixed', privatePath: 'C:/machine/private/data'},
    sourceHashes: [{path: 'flash_kda_npu/csrc/file.cpp', serial: 'machine-id', measuredSha256: 'hash'}]
  }});
  const attachment = publicProfile(local);
  assert.deepEqual(attachment.summary, local.summary);
  assert.deepEqual(attachment.events.map(event => [event.name, event.startMs, event.durationMs]),
    local.events.map(event => [event.name, event.startMs, event.durationMs]));
  assert.equal(attachment.source.measuredCommit, 'historical-commit');
  assert.equal(attachment.source.device.soc, 'Ascend910_9382');
  assert.equal(attachment.source.fileName, 'kernel_details.csv');
  const payload = JSON.stringify(attachment);
  assert.doesNotMatch(payload, /C:\/machine|host_process|deviceId|sourceStartUs|originStartUs|captureTimestampFromDirectory|machine-id|"device":"|"tid":/);
  assert.equal(local.events[0].device, '11');
  assert.equal(local.events[0].tid, '79');
});

test('the public A3 sample preserves 49 relative measurements and capture attribution', async () => {
  const published = JSON.parse(await readFile(sampleUrl, 'utf8'));
  const provenance = JSON.parse(await readFile(provenanceUrl, 'utf8'));
  const {validateKernelProfile} = await import('../scripts/check.mjs');
  assert.equal(validateKernelProfile(published).count, 49);
  assert.equal(published.events[0].startMs, 0);
  assert.equal(published.summary.spanMs, 7.304046);
  assert.deepEqual(published.events.filter(event => event.step !== '1').map(event => [event.step, event.sourceRow]), [['', 50]]);
  assert.equal(published.source.measuredCommit, '384c092c6bc2f1ee7c9b2be8073250326fa97738');
  assert.equal(published.source.measuredCommit, provenance.measuredCommit);
  assert.equal(published.source.sourceHashBasis, provenance.sourceHashBasis);
  assert.match(published.source.sourceHashBasis, /capture worktree.*bench_fwd\.py/);
  assert.equal(published.source.sha256, provenance.csvSha256);
  assert.deepEqual(Object.fromEntries(published.source.sourceHashes.map(item => [item.path, item.measuredSha256])),
    provenance.sourceHashes);
  assert.equal(published.source.executionModelAssociation, null);
  for (const key of ['provenancePath', 'sourceHashManifestPath']) {
    await readFile(new URL('../' + published.source[key], import.meta.url));
  }
  const {publicProfile} = await import('../scripts/public-profile.mjs');
  assert.deepEqual(publicProfile(published), published);
});

const archiveCsv = process.env.KDA_HISTORY_PROFILE_CSV;
test('optional archived A3 CSV reproduces the published intervals', {skip: !archiveCsv}, async () => {
  const archived = await readFile(archiveCsv);
  const published = JSON.parse(await readFile(sampleUrl, 'utf8'));
  assert.equal(createHash('sha256').update(archived).digest('hex'), published.source.sha256);
  const local = importProfiler(archived.toString('utf8'), {stepWindow: 1});
  const interval = ({name, startMs, durationMs, endMs, sourceRow, step}) => [name, startMs, durationMs, endMs, sourceRow, step];
  assert.deepEqual(published.events.map(interval), local.events.map(interval));
  assert.deepEqual(published.summary, local.summary);
});
