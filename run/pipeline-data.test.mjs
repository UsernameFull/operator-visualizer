import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {validate} from './model.mjs';
import {captureRecordRole, relativeTimeAxis} from './time-axis.mjs';
import {timelineView} from './viewer.js';
import {bufferState} from './replay.mjs';
import {projectPipeline} from './pipeline-data.mjs';

const archives = Object.fromEntries(['tilelang', 'triton', 'pto950'].map(name => [
  name, validate(JSON.parse(readFileSync(new URL('./results/' + name + '.json', import.meta.url))))
]));

for (const [name, run] of Object.entries(archives)) {
  test(name + ' preserves record identity, links, source and the full clock domain', () => {
    for (const timeline of run.timelines) {
      const {groups, events, domain, focus, unit, edges} = projectPipeline(run, timeline.id);
      const lanes = groups.flatMap(g => g.lanes.map(l => l.id));
      assert.equal(new Set(lanes).size, lanes.length);
      const axis = relativeTimeAxis(timeline.records, timeline.unit);
      const reference = timelineView(timeline, axis, run.links);
      assert.deepEqual(domain, {start: reference.all.lo, end: reference.all.hi});
      assert.deepEqual(focus, {start: reference.focus.lo, end: reference.focus.hi});
      assert.equal(unit, timeline.unit);
      assert.deepEqual(events.map(e => e.index), timeline.records
        .filter(r => captureRecordRole(timeline, r) !== 'metadata' && axis.byIndex.has(r.index))
        .map(r => r.index));
      for (const event of events) {
        const record = timeline.records.find(r => r.index === event.index);
        assert.equal(event.label, record.name);
        assert.equal(event.role, captureRecordRole(timeline, record));
        assert.ok(lanes.includes(event.laneId));
        assert.equal(event.start, axis.byIndex.get(record.index).start);
        assert.equal(event.end, axis.byIndex.get(record.index).end);
        assert.equal(event.link, run.links.find(l => l.timeline === timeline.id && l.index === event.index));
        if (event.nodeId) {
          const node = run.graph.nodes.find(n => n.id === event.nodeId);
          assert.deepEqual(event.source, {file: run.graph.sourceFile, line: node.line, column: node.column});
        }
      }
      assert.ok(edges.every(edge => [edge.fromIndex, edge.toIndex].every(i => events.some(e => e.index === i))));
    }
  });
}

test('TileLang exposes flag and barrier dependencies and kernel-level profiler focus', () => {
  const program = projectPipeline(archives.tilelang, 'program');
  assert.equal(program.groups.length, 16);
  assert.equal(program.events.length, 144);
  assert.deepEqual(program.edges.filter(e => e.kind === 'flag')[0], {fromIndex: 2, toIndex: 3, kind: 'flag'});
  assert.equal(program.edges.filter(e => e.kind === 'flag').length, 32);
  assert.equal(program.edges.filter(e => e.kind === 'barrier').length, 48);
  assert.equal(program.events[0].pipe, 'PIPE_MTE2');
  assert.equal(program.events[8].pipe, undefined);
  assert.match(program.groups[0].lanes.find(l => l.id === program.events[8].laneId).label, /Barrier/);
  assert.ok(program.events.every(e => e.loop === undefined));
  const capture = projectPipeline(archives.tilelang, 'msprof-6');
  assert.equal(capture.events.length, 6);
  assert.equal(capture.events[4].link.level, 'kernel');
  assert.deepEqual(capture.focus, {start: 35462225.1, end: 35462231.28});
  assert.equal(archives.tilelang.timelines[1].records[4].duration, '6.180');
  assert.ok(capture.events.every(e => !e.nodeId && !e.pipe && !e.source));
  assert.deepEqual(capture.edges, []);
});

test('Triton identifies executed scf.for body and reuses the exact UB replay node', () => {
  const run = archives.triton;
  const {events, edges} = projectPipeline(run, 'program');
  assert.equal(events.length, 352);
  assert.equal(events.filter(e => e.loop !== undefined).length, 208);
  assert.equal(events[0].loop, undefined);
  assert.equal(events[4].loop, 'scf.for L21 / 0');
  assert.equal(events[21].loop, undefined);
  assert.equal(edges.filter(e => e.kind === 'flag').length, 128);
  assert.equal(edges.filter(e => e.kind === 'barrier').length, 80);
  const selected = run.graph.nodes.find(node => node.id === events[6].nodeId);
  assert.ok(bufferState(run.graph, selected).some(range => range.space === 'ub'));
});

test('PTO and NPUSim retain logical stages, capture lanes and two explicit trace flows', () => {
  const program = projectPipeline(archives.pto950, 'program');
  assert.equal(program.events.length, 4);
  assert.ok(program.events.every(e => !e.pipe && e.loop === undefined));
  assert.deepEqual(program.edges, []);
  const {events, groups, edges} = projectPipeline(archives.pto950, 'npusim-0');
  assert.equal(archives.pto950.timelines[1].records.length, 257);
  assert.equal(events.length, 168);
  assert.equal(events.filter(e => e.link?.level === 'stage').length, 19);
  assert.ok(events.every(e => !e.nodeId && !e.source && e.loop === undefined));
  assert.equal(groups[0].label, 'Core 0');
  assert.equal(events.find(e => e.index === 62).pipe, 'AIV0_MTE2');
  assert.equal(events.find(e => e.index === 58).role, 'control');
  assert.deepEqual(edges, [
    {fromIndex: 63, toIndex: 225, kind: 'flag-flow'},
    {fromIndex: 69, toIndex: 229, kind: 'flag-flow'}
  ]);
});

test('independent captures preserve sparse IDs, explicit loops and precise sub-microsecond offsets', () => {
  const records = [
    {index: 501, name: 'one', start: '9007199254740992.010', duration: '0.001', iteration: 0},
    {index: 2, name: 'two', start: '9007199254740992.011', duration: null, lane: 'other'}
  ];
  const timeline = {id: 'capture', kind: 'npusim', unit: 'us', records};
  const run = validate({format: 'operator-run/1', hardware: '', graph: null, links: [], timelines: [timeline]});
  const first = projectPipeline(run, timeline.id);
  assert.deepEqual(first.domain, {start: 0, end: 0.001});
  assert.equal(first.events[0].loop, 0);
  assert.equal(first.events[1].loop, undefined);
  assert.deepEqual(first.edges, []);
  records.reverse();
  assert.deepEqual(projectPipeline(run, timeline.id).events, [...first.events].reverse());
  records.length = 0;
  assert.deepEqual(projectPipeline(run, timeline.id), {
    unit: 'us', domain: {start: 0, end: 0}, focus: {start: 0, end: 0}, groups: [], events: [], edges: []
  });
  assert.throws(() => projectPipeline(run, 'absent'), /Unknown timeline/);
});

test('missing or ambiguous flag flow endpoints cannot create synchronization', () => {
  const timeline = structuredClone(archives.pto950.timelines[1]);
  timeline.records = timeline.records.filter(r => r.index !== 225);
  const duplicate = structuredClone(timeline.records.find(r => r.index === 69));
  duplicate.index = 900;
  timeline.records.push(duplicate);
  const run = validate({format: 'operator-run/1', hardware: '', graph: null, timelines: [timeline], links: []});
  assert.deepEqual(projectPipeline(run, timeline.id).edges, []);
});
