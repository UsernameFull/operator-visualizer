import {sourceRoot} from '../scripts/source-root.mjs';
﻿import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {compile} from './helpers.mjs';
import {buildKdaRecurrence} from '../scripts/kda-full/recurrence.mjs';
import {sampleExecution} from '../observable/src/components/execution-model.js';

const KiB = 1024;
const fixtures = await Promise.all(['a3', '950'].map(async arch => {
  const spec = await buildKdaRecurrence(arch);
  return {arch, spec, plan: await compile(spec)};
}));
const find = (plan, id) => {
  const item = plan.events.find(event => event.id === id);
  assert(item, `Missing ${id}`); return item;
};
const packets = (plan, group) => plan.events.filter(event => event.metadata?.group === group);
const bytes = (plan, group) => packets(plan, group).reduce((sum, event) => sum + event.reads.reduce((n, ref) => n + ref.bytes, 0), 0);

test('both architectures cover the same complete two-slot, two-chunk boundary', () => {
  assert.equal(fixtures[0].spec.metadata.comparisonGroup, fixtures[1].spec.metadata.comparisonGroup);
  for (const {arch, spec, plan} of fixtures) {
    assert.equal(spec.id, `kda-${arch}-recurrence`);
    assert.equal(spec.comparisonGroup, 'kda-recurrence');
    assert.equal(spec.metadata.stage, 'recurrence');
    assert.deepEqual(spec.metadata.selection.chunks, [0, 1]);
    assert.deepEqual(spec.metadata.selection.residentHeadSlots, [0, 1]);
    assert.equal(spec.metadata.selection.actualHeadIds, null);
    assert.equal(spec.metadata.selection.initialState, 'FP32');
    assert.equal(spec.metadata.selection.finalState, 'FP32');
    assert.equal(spec.metadata.boundary.inputs.length, 28);
    assert.equal(spec.metadata.boundary.outputs.length, 12);
    for (const h of [0, 1]) for (const c of [0, 1]) {
      for (const tensor of ['W', 'U', 'Qg', 'Aqk', 'Kg', 'decay']) {
        const input = spec.metadata.boundary.inputs.find(input => input.key === `h${h}c${c}.${tensor}`);
        assert(input);
        assert.equal(spec.versions.find(version => version.id === input.version).origin, ['W', 'U'].includes(tensor) ? 'Solve stage output' : 'Pre stage output');
      }
      find(plan, `products-h${h}c${c}`); find(plan, `local-products-h${h}c${c}`);
      for (const iv of [0, 1]) {
        find(plan, `residual-sub-h${h}c${c}-iv${iv}`);
        find(plan, `output-add-h${h}c${c}-iv${iv}`);
        assert.equal(bytes(plan, `output-store-h${h}c${c}-iv${iv}`), 8 * KiB);
        find(plan, arch === 'a3' ? `state-update-h${h}c${c}-iv${iv}-q3` : `state-update-h${h}c${c}-iv${iv}`);
      }
    }
    for (const h of [0, 1]) for (const iv of [0, 1]) {
      const external = spec.metadata.boundary.inputs.find(input => input.key === `h${h}.initialState.iv${iv}`);
      assert.equal(external.external, true);
      assert.equal(bytes(plan, `final-store-h${h}-iv${iv}`), 32 * KiB);
    }
    assert.equal(plan.events.at(-1).id, 'recurrence-complete');
  }
});

test('upstream tensors retain complete shapes and U DMA selects non-overlapping strided value halves', () => {
  for (const {spec, plan} of fixtures) {
    for (const h of [0, 1]) for (const c of [0, 1]) {
      const input = spec.metadata.boundary.inputs.find(item => item.key === `h${h}c${c}.U`);
      const value = plan.versions.find(version => version.id === input.version);
      assert.deepEqual(value.shape, [64, 128]); assert.equal(value.bytes, 32 * KiB); assert.equal(value.initial, true);
      const coverage = new Uint8Array(32 * KiB);
      for (const iv of [0, 1]) for (const event of packets(plan, `u-load-h${h}c${c}-iv${iv}`)) {
        assert.equal(event.reads.length, 4);
        for (const ref of event.reads) {
          assert.equal(ref.offsetBytes % 512, iv * 256); assert.equal(ref.bytes, 256);
          for (let at = ref.offsetBytes; at < ref.offsetBytes + ref.bytes; at++) coverage[at]++;
        }
      }
      assert(coverage.every(count => count === 1), 'both value halves must cover U exactly once');
    }
  }
});

for (const {arch, spec, plan} of fixtures) {
  test(`${arch}: packets conserve bytes and independently reproduce complete-stage GM traffic`, () => {
    let gmRead = 0, gmWrite = 0;
    const offchip = new Set(plan.memories.filter(memory => memory.offchip).map(memory => memory.id));
    for (const event of plan.events) {
      assert.equal(event.timeBasis, 'demo');
      assert(event.evidence.some(e => e.kind === 'source' && e.path && Number.isInteger(e.line)), event.id);
      assert(event.evidence.some(e => e.kind === 'assumption' && /不是 profiler/.test(e.label)), event.id);
      if (event.kind !== 'transfer') continue;
      const read = event.reads.reduce((sum, ref) => sum + ref.bytes, 0);
      const write = event.writes.reduce((sum, ref) => sum + ref.bytes, 0);
      assert.equal(read, write, event.id); assert(read > 0 && read <= KiB, event.id);
      gmRead += event.reads.filter(ref => offchip.has(ref.memory)).reduce((sum, ref) => sum + ref.bytes, 0);
      gmWrite += event.writes.filter(ref => offchip.has(ref.memory)).reduce((sum, ref) => sum + ref.bytes, 0);
    }
    // Initial state128 + U128 + W/Qg128 + Aqk32 + Kg64 + duplicated Decay4 KiB.
    // A3 additionally reads S16(128), D1/D2(256), Vt twice(128), D3(128), D4(256).
    const expected = arch === 'a3' ? [1380, 1024] : [484, 192];
    assert.deepEqual([gmRead, gmWrite], expected.map(n => n * KiB));
    assert.deepEqual([plan.metrics.gmReadBytes, plan.metrics.gmWriteBytes], [gmRead, gmWrite]);
    assert.equal(spec.metadata.derivedSummary.events, plan.events.length);
  });

  test(`${arch}: final sampling contains every BF16 output and complete FP32 final state`, () => {
    const final = sampleExecution(plan, plan.durationMs);
    for (const output of spec.metadata.boundary.outputs) {
      const value = plan.versions.find(version => version.id === output.version);
      const resident = final.slotById[value.slot];
      assert.equal(resident.validBytes, value.bytes, output.key);
      assert(resident.segments.every(segment => segment.version === value.id), output.key);
      assert.equal(value.dtype, output.key.includes('finalState') ? 'FP32' : 'BF16');
    }
    for (const h of [0, 1]) for (const iv of [0, 1]) {
      const state = final.slotById[`ub${iv}-state-h${h}`];
      assert.equal(state.validBytes, 32 * KiB);
      assert(state.segments.every(segment => segment.version === `h${h}c1-iv${iv}-state-next`));
      const update = find(plan, arch === 'a3' ? `state-update-h${h}c1-iv${iv}-q0` : `state-update-h${h}c1-iv${iv}`);
      const during = sampleExecution(plan, update.startMs + update.durationMs / 2).slotById[`ub${iv}-state-h${h}`];
      assert.equal(during.validBytes, 32 * KiB, 'FP32 state stays resident during in-place updates');
      assert.equal(during.reading, true); assert.equal(during.writing, true);
    }
  });

  test(`${arch}: declared reservations fit source capacities and unused resident state slots stay empty`, () => {
    const final = sampleExecution(plan, plan.durationMs);
    const ubBytes = (arch === 'a3' ? 184.5 : 240) * KiB;
    for (const iv of [0, 1]) {
      assert.equal(plan.metrics.memoryPeaks[`ub${iv}`].peakAllocatedBytes, ubBytes);
      for (const h of [2, 3]) assert.equal(final.slotById[`ub${iv}-state-h${h}`].validBytes, 0);
    }
    assert.equal(plan.metrics.memoryPeaks.l1.peakAllocatedBytes, (arch === 'a3' ? 120 : 312) * KiB);
    assert.equal(plan.metrics.memoryPeaks.l0c.peakAllocatedBytes, (arch === 'a3' ? 96 : 224) * KiB);
    for (const memory of plan.memories.filter(memory => memory.capacityBytes)) {
      for (const slot of plan.slots.filter(slot => slot.memory === memory.id)) assert(slot.offsetBytes + slot.bytes <= memory.capacityBytes, slot.id);
    }
    assert.equal(spec.metadata.measuredProfile, null);
    assert(spec.checkpoints.length >= 8);
    assert(spec.checkpoints.some(checkpoint => /chunk0/.test(checkpoint.label)));
    assert(spec.checkpoints.some(checkpoint => /chunk1/.test(checkpoint.label)));
    assert.equal(spec.checkpoints.at(-1).timeMs, plan.durationMs);
  });

  test(`${arch}: source fingerprints match every referenced local source`, async () => {
    for (const source of spec.metadata.sourceSnapshots) {
      const data = await fs.readFile(new URL(source.path, sourceRoot));
      assert.equal(createHash('sha256').update(data).digest('hex'), source.sha256);
    }
  });
}

test('A3 reuses per-head GM handoffs across chunks and skips last-chunk BF16 publication', () => {
  const {plan} = fixtures.find(fixture => fixture.arch === 'a3');
  for (const h of [0, 1]) for (const iv of [0, 1]) {
    for (const tag of ['d1', 'd2']) {
      const a = plan.versions.find(v => v.id === `h${h}c0-${tag}-gm-iv${iv}`);
      const b = plan.versions.find(v => v.id === `h${h}c1-${tag}-gm-iv${iv}`);
      assert.equal(a.slot, b.slot);
    }
    const ready = find(plan, `state-ready-h${h}c1`), next = find(plan, `state-wait-h${h}c1`);
    assert(next.startMs >= ready.endMs);
    assert.equal([0, 1, 2, 3].reduce((n, q) => n + bytes(plan, `state-publish-next-h${h}c0-iv${iv}-q${q}`), 0), 16 * KiB);
    assert(!plan.events.some(event => event.id.startsWith(`state-publish-next-h${h}c1-iv${iv}`)));
  }
  assert(!plan.events.some(event => event.id.startsWith('update-free-')));
});

test('950 protects shared receive aliases with drained UPDATE_FREE credits and fixed modulo-four RX borrowing', () => {
  const {plan, spec} = fixtures.find(fixture => fixture.arch === '950');
  assert.match(spec.metadata.buildVariant, /STATE_PACK_VF=0/);
  assert(!plan.events.some(event => /state-update-pack/.test(event.id)));
  for (const c of [0, 1]) {
    const initial = find(plan, `update-free-initial-c${c}`);
    for (const h of [0, 1]) {
      const cube = find(plan, `local-products-h${h}c${c}`);
      const credit = find(plan, h === 0 ? `update-free-initial-c${c}` : `update-free-h0c${c}`);
      const fix = find(plan, `d2-fix-h${h}c${c}-iv0-p0`);
      assert(fix.after.includes(credit.id)); assert(fix.startMs >= credit.endMs); assert(fix.startMs >= cube.endMs);
      for (const iv of [0, 1]) {
        assert(initial.startMs >= find(plan, `residual-reuse-h${h}c${c}-iv${iv}`).endMs);
        const update = find(plan, `state-update-h${h}c${c}-iv${iv}`);
        assert(update.evidence.some(e => /UpdateStateVF/.test(e.label)));
        const high = packets(plan, `d4-high-fix-h${h}c${c}-iv${iv}`);
        assert(high.every(event => event.writes[0].slot === `ub${iv}-rx-h${h + 1}`));
        const drain = find(plan, `update-drain-h${h}c${c}-iv${iv}`);
        assert(drain.after.includes(update.id)); assert(find(plan, `update-free-h${h}c${c}`).after.includes(drain.id));
        assert(drain.startMs >= packets(plan, `output-store-h${h}c${c}-iv${iv}`).at(-1).endMs);
      }
    }
    const tail = find(plan, `chunk-tail-c${c}`);
    assert(tail.after.includes(`update-free-h1c${c}`));
    const cube = find(plan, `local-products-h1c${c}`), vector = find(plan, `state-update-h0c${c}-iv0`);
    assert(Math.min(cube.endMs, vector.endMs) > Math.max(cube.startMs, vector.startMs), 'next head Cube work may overlap current head VF');
  }
  // Four 32-row NZ slices cover the full D4 once, without inventing ND-contiguous offsets.
  const seen = new Uint8Array(64 * KiB);
  for (const iv of [0, 1]) for (const half of ['low', 'high']) {
    for (const packet of packets(plan, `d4-${half}-fix-h0c0-iv${iv}`)) for (const ref of packet.reads) {
      for (let at = ref.offsetBytes; at < ref.offsetBytes + ref.bytes; at++) seen[at]++;
    }
  }
  assert(seen.every(n => n === 1));
  const firstD4 = find(plan, 'd4-low-fix-h0c0-iv0-p0');
  assert.equal(firstD4.reads.length, 16, 'an ND 1 KiB packet reads sixteen 64 B NZ segments');
  assert.deepEqual(firstD4.reads.slice(0, 3).map(ref => ref.offsetBytes), [0, 8 * KiB, 16 * KiB]);
  assert.equal(firstD4.reads[8].offsetBytes, 64, 'the second ND row starts at the next NZ row');
  assert(!plan.versions.some(version => /(?:d[1-4]|s16|vt)-gm/.test(version.id)), '950 intermediate products stay on chip');
});
