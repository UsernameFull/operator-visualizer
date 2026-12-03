import test from 'node:test';
import assert from 'node:assert/strict';
import {createPipelineState, updatePipelineState, pipelineGeometry, hitPipelineEvent} from './pipeline-viewport.mjs';

const event = (index, start, end, laneId = 'kernel') =>
  ({index, laneId, start, end, label: 'event ' + index, role: 'activity'});
const capture = {
  unit: 'us', domain: {start: 0, end: 36_000_000}, focus: {start: 30_000_000, end: 30_000_006.180},
  groups: [{id: 'device', lanes: [{id: 'kernel'}]}], edges: [],
  events: [event(83, 30_000_000, 30_000_006.180), event(14, 0, 2), event(8, 36_000_000, 36_000_000)],
};
const layout = {width: 600, lanes: new Map([[capture.groups[0].lanes[0].id, {y: 8, height: 12}]])};
const initial = createPipelineState(capture);
const act = (state, action) => updatePipelineState(state, action, layout.width);
const render = (state, projection = capture) => pipelineGeometry(projection, state, layout);
function near(actual, expected, epsilon = 1e-8) {
  assert.ok(Math.abs(actual - expected) <= epsilon, actual + ' differs from ' + expected);
}

test('a 6.180 us kernel fills its focus inside a 36-second overview', () => {
  const {bars, ticks, xAt, timeAt, overview} = render(initial);
  assert.deepEqual(initial.viewport, {lo: capture.focus.start, hi: capture.focus.end});
  assert.deepEqual(bars.map(b => [b.index, b.x, b.width]), [[83, 0, 600]]);
  near(overview.x, 500);
  near(overview.width, 6.180 / 36_000_000 * 600);
  near(timeAt(300), 30_000_003.090);
  assert.ok(ticks.length >= 2);
  for (const tick of ticks) {
    assert.equal(tick.x, xAt(tick.value));
    near(timeAt(tick.x), tick.value);
  }
});

test('CSS-pixel bars, including both clipped edges, hit the original index at DPR 1 and 2', () => {
  const {bars} = render(act(initial, {type: 'reset'}));
  for (const dpr of [1, 2]) {
    for (const bar of bars) {
      assert.equal(bar.width, 1);
      const backingCenter = (bar.x + bar.width / 2) * dpr;
      assert.equal(hitPipelineEvent(bars, backingCenter / dpr, 14), bar.index);
    }
  }
  assert.equal(hitPipelineEvent(bars, 500, 20), null);
  assert.equal(hitPipelineEvent(bars, 501, 14), null);
});

test('same-pixel hits use paint order, shortest duration, then smallest original index', () => {
  const events = [event(99, 2, 30), event(37, 15, 15), event(12, 15, 15)];
  const state = act(initial, {type: 'reset'});
  for (const order of [events, [...events].reverse()]) {
    const {bars} = render(state, {...capture, events: order});
    assert.deepEqual(bars.map(b => b.index), [99, 37, 12]);
    assert.equal(hitPipelineEvent(bars, 0.5, 8), 12);
  }
});

test('zoom holds the pointer anchor for both directions and saturates at full domain', () => {
  for (const x of [0, 150, 600]) {
    const before = render(initial).timeAt(x);
    for (const factor of [0.25, 4]) {
      const after = act(initial, {type: 'zoom', x, factor});
      near(render(after).timeAt(x), before);
      near(after.viewport.hi - after.viewport.lo, (initial.viewport.hi - initial.viewport.lo) * factor);
    }
  }
  assert.deepEqual(act(initial, {type: 'zoom', x: -100, factor: 1e100}).viewport, initial.domain);
});

test('plot pan and overview translation use their respective scales and retain width at the edges', () => {
  const span = initial.viewport.hi - initial.viewport.lo;
  near(act(initial, {type: 'pan', dx: 300}).viewport.lo, initial.viewport.lo - span / 2);
  near(act(initial, {type: 'overview', part: 'body', dx: -300}).viewport.lo, initial.viewport.lo - 18_000_000);
  for (const direction of [-1, 1]) {
    const pan = act(initial, {type: 'pan', dx: direction * 1e12});
    const drag = act(initial, {type: 'overview', part: 'body', dx: -direction * 1e12});
    assert.deepEqual(pan.viewport, drag.viewport);
    assert.equal(direction > 0 ? pan.viewport.lo : pan.viewport.hi, direction > 0 ? 0 : 36_000_000);
    near(pan.viewport.hi - pan.viewport.lo, span);
  }
});

test('overview handles pin the opposite edge and stop when the handles meet', () => {
  for (const [part, other, sign] of [['lo', 'hi', -1], ['hi', 'lo', 1]]) {
    const drag = dx => act(initial, {type: 'overview', part, dx}).viewport;
    assert.equal(drag(sign * 900)[part], initial.domain[part]);
    assert.equal(drag(sign * 900)[other], initial.viewport[other]);
    assert.equal(drag(-sign * 900)[part], initial.viewport[other]);
  }
});

test('range sorts either drag direction, clips to the viewport, and survives independent selection and reset', () => {
  const state = act(initial, {type: 'select', index: 83});
  const range = act(state, {type: 'range', x0: 750, x1: 150});
  assert.deepEqual(range, act(state, {type: 'range', x0: 150, x1: 750}));
  assert.deepEqual(range.range, {lo: render(state).timeAt(150), hi: state.viewport.hi});
  const strip = render(range).range;
  near(strip.x, 150, 1e-6);
  near(strip.width, 450, 1e-6);
  const shifted = act(range, {type: 'pan', dx: 2400});
  assert.equal(render(shifted).range, null);
  const reset = act(shifted, {type: 'reset', focus: capture.focus});
  assert.deepEqual(reset, range);
  assert.equal(act(reset, {type: 'clearRange'}).selectedIndex, 83);
  assert.deepEqual(act(reset, {type: 'select', index: null}).range, range.range);
});

test('layout and filtered events retain raw identities, including a hidden selection', () => {
  const state = act(act(initial, {type: 'select', index: 83}), {type: 'reset'});
  const filtered = {...capture, events: [capture.events[2]]};
  assert.equal(render(state, filtered).bars[0].index, 8);
  const hidden = pipelineGeometry(filtered, state, {width: 600, lanes: new Map()});
  assert.deepEqual(hidden.bars, []);
  const moved = pipelineGeometry(capture, state, {width: 600, lanes: new Map([['kernel', {y: 102, height: 4}]])});
  assert.equal(hitPipelineEvent(moved.bars, 500, 103), state.selectedIndex);
  assert.equal(hitPipelineEvent(moved.bars, 500, 10), null);
  assert.equal(createPipelineState(filtered).selectedIndex, null);
});

test('PIPE-01 empty domain and point events have finite centered geometry', () => {
  const point = {start: 0, end: 0};
  const projection = {...capture, domain: point, focus: point, events: []};
  const state = createPipelineState(projection);
  const empty = render(state, projection);
  assert.deepEqual(empty.bars, []);
  assert.deepEqual(empty.ticks, [{value: 0, x: 300}]);
  assert.deepEqual(empty.overview, {x: 0, width: 600});
  assert.equal(empty.timeAt(600), 0);
  assert.deepEqual(act(state, {type: 'zoom', x: 200, factor: 2}), state);
  const {bars} = render(state, {...projection, events: [event(0, 0, 0)]});
  assert.equal(hitPipelineEvent(bars, 300, 14), 0);
  const collapsed = pipelineGeometry(projection, state, {...layout, width: 0});
  assert.deepEqual(collapsed.ticks, []);
  assert.deepEqual(collapsed.bars, []);
});

test('opens a point focus, resolves a sub-microsecond domain, and keeps step ticks integral', () => {
  const state = createPipelineState({...capture, focus: {start: 0, end: 0}});
  assert.ok(act(state, {type: 'zoom', x: 0, factor: 2}).viewport.hi > 0);
  const tiny = {...capture, domain: {start: -1e-12, end: 1e-12}, focus: null};
  const geometry = render(createPipelineState(tiny), tiny);
  assert.equal(geometry.xAt(0), 300);
  assert.ok(geometry.ticks.length >= 2);
  for (const tick of geometry.ticks) near(geometry.timeAt(tick.x), tick.value, 1e-25);
  const program = {...capture, unit: 'step', domain: {start: 0, end: 3}, focus: null};
  assert.deepEqual(render(createPipelineState(program), program).ticks.map(t => t.value), [0, 1, 2, 3]);
});
