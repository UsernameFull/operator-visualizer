import {sourceRoot} from '../scripts/source-root.mjs';
﻿import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {compile} from './helpers.mjs';
import {buildKdaPregram} from '../scripts/kda-full/pregram.mjs';
import {sampleExecution} from '../observable/src/components/execution-model.js';

const KiB = 1024;
const fixtures = await Promise.all(['a3', '950'].map(async arch => {
  const spec = await buildKdaPregram(arch);
  return {arch, spec, plan: await compile(spec)};
}));
const event = (plan, id) => {
  const value = plan.events.find(e => e.id === id);
  assert(value, `Missing ${id}`);
  return value;
};
const outputShapes = {Qg: ['BF16', [64, 128]], Kg: ['BF16', [64, 128]],
  Rk: ['BF16', [64, 128]], Rv: ['BF16', [64, 128]], decay: ['FP32', [128]],
  L: ['FP32', [64, 64]], Aqk: ['BF16', [64, 64]]};

for (const {arch, spec, plan} of fixtures) {
  test(`${arch} complete Pre-Gram has four produced downstream tile boundaries`, () => {
    assert.equal(spec.id, `kda-${arch}-pregram`);
    assert.equal(spec.metadata.stage, 'pregram');
    assert.equal(spec.metadata.boundary.outputs.length, 28);
    const end = sampleExecution(plan, plan.durationMs);
    for (const h of [0, 1]) for (const c of [0, 1]) for (const [name, [dtype, shape]] of Object.entries(outputShapes)) {
      const output = spec.metadata.boundary.outputs.find(x => x.key === `h${h}c${c}.${name}`);
      assert(output, name);
      const v = plan.versions.find(v => v.id === output.version);
      assert.equal(v.initial, false);
      assert.equal(v.memory, 'gm');
      assert.equal(v.dtype, dtype);
      assert.deepEqual(v.shape, shape);
      assert.equal(end.slotById[v.slot].segments.filter(s => s.version === v.id).reduce((n, s) => n + s.end - s.start, 0), v.bytes);
    }
    for (const input of spec.metadata.boundary.inputs) assert.equal(plan.versions.find(v => v.id === input.version).initial, true, input.key);
    assert.equal(plan.events.at(-1).id, 'pregram-complete');
    assert.match(spec.metadata.selection.aivOwnership, /完整 D128/);
    assert.match(spec.metadata.computation.crossBand, /reference48/);
  });

  test(`${arch} every 16-row pass keeps normalization rounding and stable operand references`, () => {
    for (const h of [0, 1]) for (const c of [0, 1]) {
      const key = `h${h}c${c}`;
      assert(event(plan, `${key}-gate-activation`));
      assert(event(plan, `${key}-beta-sigmoid`));
      const upcast = event(plan, `${key}-gate-upcast`);
      assert.equal(upcast.reads[0].bytes, 16 * KiB);
      assert.equal(upcast.writes[0].bytes, 32 * KiB);
      assert.equal(spec.metadata.selection.inputGateDtype, 'BF16');
      assert(event(plan, `${key}-prefix`));
      for (let p = 0; p < 4; p++) {
        for (const name of ['q', 'k']) {
          const norm = event(plan, `${key}-p${p}-${name}-normalize`);
          const round = event(plan, `${key}-p${p}-${name}-round`);
          const upcast = event(plan, `${key}-p${p}-${name}-upcast`);
          assert(round.startMs >= norm.endMs);
          assert(upcast.startMs >= round.endMs);
          assert.equal(round.writes[0].bytes, 4 * KiB);
          assert.equal(upcast.writes[0].bytes, 8 * KiB);
        }
        const operands = event(plan, `${key}-p${p}-gram-rows`);
        assert.match(operands.label, p < 2 ? /ref16/ : /ref48/);
        assert.equal(operands.writes.length, 3);
        assert(operands.writes.every(ref => ref.bytes === 4 * KiB));
        if (p < 2) {
          const cross = event(plan, `${key}-p${p}-crossband-keys`);
          assert.match(cross.label, /ref48/);
          assert(cross.startMs >= event(plan, `${key}-p${p}-Rv-store-p3`).endMs, 'Rv store must drain before reusing rvo');
        } else assert(!plan.events.some(e => e.id === `${key}-p${p}-crossband-keys`));
      }
      const full = event(plan, `${key}-full-gram`), cross = event(plan, `${key}-crossband-gram`);
      assert(cross.startMs >= full.endMs);
      assert.equal(full.writes[0].bytes, 16 * KiB);
      assert.equal(cross.writes[0].bytes, 4 * KiB);
      const writes = plan.events.filter(e => e.id.startsWith(`${key}-cross-Aqk32-row`));
      assert.equal(writes.length, 64);
      assert.deepEqual(writes.map(e => e.writes[0].offsetBytes), Array.from({length: 32}, (_, row) =>
        [0, 1].map(nb => ((32 + row) * 64 + nb * 16) * 4)).flat());
      assert.deepEqual(writes.map(e => e.reads[0].offsetBytes), Array.from({length: 32}, (_, row) =>
        [0, 1].map(nb => nb * 2048 + row * 64)).flat());
      assert(writes.every(e => e.writes[0].bytes === 64 && e.reads[0].bytes === 64));
      assert.deepEqual(writes.map(e => e.reads[0].offsetBytes).sort((a, b) => a - b),
        Array.from({length: 64}, (_, i) => i * 64), 'the complete cross accumulator is read once without holes or duplicate bytes');
      assert.match(plan.versions.find(v => v.id === cross.writes[0].version).layout, /NZ.*N\/16,M,16/);
      const lWrites = plan.events.filter(e => e.id.startsWith(`${key}-cross-L32-row`));
      assert.deepEqual(lWrites.map(e => [e.reads[0].offsetBytes, e.writes[0].offsetBytes, e.writes[0].bytes]),
        writes.map(e => [e.reads[0].offsetBytes, e.writes[0].offsetBytes, e.writes[0].bytes]));
    }
  });

  test(`${arch} repeated flag levels cannot be published before the preceding post completes`, () => {
    const ready0 = event(plan, 'h0-ready8'), done0 = event(plan, 'h0-done9'), ready1 = event(plan, 'h1-ready8');
    assert(done0.startMs >= ready0.endMs);
    for (const c of [0, 1]) {
      const post0 = event(plan, `h0c${c}-post-p3-queue-free`);
      assert(post0.endMs <= ready1.startMs);
      assert(event(plan, `h0c${c}-post-p0-aq-load-p0`).startMs >= done0.endMs);
      assert(event(plan, `h0c${c}-post-wait`).startMs >= event(plan, `h1c${c}-producer-done`).endMs,
        'shared source prepares the next tile before post(cprev)');
    }
    for (const c of [0, 1]) {
      const maskLoads = plan.events.filter(e => e.kind === 'transfer' && e.id.includes(`h0c${c}-post-`) && /-mask[01]-load/.test(e.id));
      assert.equal(maskLoads.reduce((n, e) => n + e.reads[0].bytes, 0), 32 * KiB);
      assert(!plan.events.some(e => e.id.includes(`h1c${c}-post-`) && /-mask[01]-load/.test(e.id)), 'mask bits stay cached across tiles');
    }
  });

  test(`${arch} retains all fixed scratch and queue reservations without claiming TPipe physical offsets`, () => {
    for (const iv of [0, 1]) {
      const bytes = plan.slots.filter(s => s.memory === `ub${iv}`).reduce((n, s) => n + s.bytes, 0);
      assert.equal(bytes, 190048);
      assert.equal(spec.metadata[`ub${iv}ReservedBytes`], bytes);
      assert.equal(plan.metrics.memoryPeaks[`ub${iv}`].peakAllocatedBytes, bytes);
      assert(plan.slots.filter(s => s.memory === `ub${iv}`).every(s => s.allocation === 'logical'));
    }
    const reserved = id => plan.slots.filter(s => s.memory === id).reduce((n, s) => n + s.bytes, 0);
    assert.equal(reserved('l1'), (arch === '950' ? 48 : 144) * KiB);
    assert.equal(reserved('l0a'), (arch === '950' ? 32 : 64) * KiB);
    assert.equal(reserved('l0b'), (arch === '950' ? 16 : 48) * KiB);
    assert.equal(reserved('l0c'), 32 * KiB);
    for (const memory of plan.memories.filter(m => m.capacityBytes)) for (const s of plan.slots.filter(s => s.memory === memory.id))
      assert(s.offsetBytes + s.bytes <= memory.capacityBytes, s.id);
  });

  test(`${arch} source snapshots, GM route, bounded packets and replay are consistent`, async () => {
    assert.equal(spec.timeBasis, 'demo');
    for (const snapshot of spec.metadata.sourceSnapshots) {
      const bytes = await fs.readFile(new URL(snapshot.path, sourceRoot));
      assert.equal(createHash('sha256').update(bytes).digest('hex'), snapshot.sha256);
    }
    for (const e of plan.events) {
      assert(e.evidence.some(x => x.kind === 'source' && x.path && Number.isInteger(x.line)), e.id);
      assert(e.evidence.some(x => x.kind === 'assumption' && /不是 profiler/.test(x.label)), e.id);
      if (e.kind !== 'transfer') continue;
      const reads = e.reads.reduce((n, r) => n + r.bytes, 0), writes = e.writes.reduce((n, r) => n + r.bytes, 0);
      assert(reads > 0 && reads <= KiB);
      assert.equal(reads, writes);
      assert.equal(e.metadata.packetBytes, reads);
      assert(!((e.route.from.startsWith('ub') && e.route.to === 'l1') || (e.route.from === 'l0c' && e.route.to.startsWith('ub'))),
        'default Pre-Gram does not use the optional PRE_CV handoff');
    }
    const moments = ['h0c0-prefix', 'h0c1-prefix', 'h0c0-full-gram', 'h0c0-crossband-gram', 'h0c0-post-p0-round', 'pregram-complete']
      .map(id => {const e = event(plan, id); return (e.startMs + e.endMs) / 2;});
    const forward = moments.map(time => sampleExecution(plan, time));
    for (let i = moments.length - 1; i >= 0; i--) assert.deepEqual(sampleExecution(plan, moments[i]), forward[i]);
    const prefix0 = event(plan, 'h0c0-prefix'), prefix1 = event(plan, 'h0c1-prefix');
    assert(Math.min(prefix0.endMs, prefix1.endMs) > Math.max(prefix0.startMs, prefix1.startMs), 'both independent AIVs should progress together');
  });
}

test('950 default row/prefix helpers and A3 conventional vector branches remain distinct', () => {
  const a3 = fixtures.find(f => f.arch === 'a3'), n950 = fixtures.find(f => f.arch === '950');
  assert.match(n950.spec.metadata.buildVariant, /PREFIX_VF=1.*ROW_VF=1.*PRE_CV=0/);
  const sources950 = n950.spec.metadata.sourceSnapshots.map(s => s.path);
  assert(sources950.some(path => path.endsWith('ascendc950/pre_gram.h')));
  assert.deepEqual(a3.spec.metadata.sourceSnapshots.map(s => s.path), ['flash_kda_npu/csrc/ascendc/fwd_kernel1_pre_gram.cpp']);
  assert.equal(a3.spec.comparisonGroup, n950.spec.comparisonGroup);
  assert(n950.plan.metrics.gmReadBytes > a3.plan.metrics.gmReadBytes, '950 baseline reloads cross-band operands from GM while A3 retains both item operands');
  assert.equal(n950.plan.metrics.gmWriteBytes, a3.plan.metrics.gmWriteBytes);
});
