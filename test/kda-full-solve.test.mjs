import {sourceRoot} from '../scripts/source-root.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {compile} from './helpers.mjs';
import {buildKdaSolve} from '../scripts/kda-full/solve.mjs';
import {sampleExecution} from '../observable/src/components/execution-model.js';

const KiB = 1024;
const tiles = ['h0c0', 'h0c1', 'h1c0', 'h1c1'];
const fixtures = await Promise.all(['a3', '950'].map(async arch => {
  const spec = await buildKdaSolve(arch);
  return {arch, spec, plan: await compile(spec)};
}));
function event(plan, id) {
  const result = plan.events.find(e => e.id === id);
  assert(result, `Missing event ${id}`);
  return result;
}
function version(plan, id) {
  const result = plan.versions.find(v => v.id === id);
  assert(result, `Missing version ${id}`);
  return result;
}
function validVersionBytes(frame, value) {
  return frame.slotById[value.slot].segments.filter(s => s.version === value.id)
    .reduce((sum, s) => sum + s.end - s.start, 0);
}
function dependsOn(plan, descendant, ancestor) {
  const byId = new Map(plan.events.map(e => [e.id, e]));
  const pending = [...byId.get(descendant).after], visited = new Set();
  while (pending.length) {
    const id = pending.pop();
    if (id === ancestor) return true;
    if (visited.has(id)) continue;
    visited.add(id); pending.push(...byId.get(id).after);
  }
  return false;
}

for (const {arch, spec, plan} of fixtures) {
  test(`${arch} Solve exposes four complete M64/D128 tile boundaries and an external eye constant`, () => {
    assert.equal(spec.id, `kda-${arch}-solve`);
    assert.equal(spec.metadata.stage, 'solve');
    assert.equal(spec.metadata.boundary.inputs.length, 13);
    assert.equal(spec.metadata.boundary.outputs.length, 8);
    assert.deepEqual(spec.metadata.boundary.inputs.find(x => x.key === 'eye'),
      {key: 'eye', version: 'eye-gm', external: true});
    const end = sampleExecution(plan, plan.durationMs);
    for (const tile of tiles) {
      for (const [key, dtype, shape] of [['L', 'FP32', [64, 64]], ['Rk', 'BF16', [64, 128]], ['Rv', 'BF16', [64, 128]]]) {
        const input = spec.metadata.boundary.inputs.find(x => x.key === `${tile}.${key}`);
        assert(input, `${tile}.${key}`);
        const v = version(plan, input.version);
        assert.equal(v.initial, true); assert.equal(v.memory, 'gm');
        assert.equal(v.dtype, dtype); assert.deepEqual(v.shape, shape);
      }
      for (const [key, dtype] of [['W', 'BF16'], ['U', 'FP32']]) {
        const output = spec.metadata.boundary.outputs.find(x => x.key === `${tile}.${key}`);
        assert(output, `${tile}.${key}`);
        const v = version(plan, output.version);
        assert.equal(v.initial, false); assert.equal(v.memory, 'gm');
        assert.equal(v.dtype, dtype); assert.deepEqual(v.shape, [64, 128]);
        assert.equal(validVersionBytes(end, v), v.bytes);
        const writers = plan.events.filter(e => e.writes.some(r => r.version === v.id));
        assert(writers.length > 0);
        assert(writers.every(e => dependsOn(plan, 'solve-stage-join', e.id)), 'caller join must depend on every output write');
      }
    }
    assert.equal(plan.events.at(-1).id, 'solve-stage-join');
  });

  test(`${arch} diagonal row substitution only reads completed prior rows and preserves BF16 boundaries`, () => {
    const rows = plan.events.filter(e => e.metadata.operation === 'diagonal-row');
    assert.equal(rows.length, 4 * 2 * 32);
    assert.equal(plan.events.filter(e => e.id.startsWith('broadcast-')).length, arch === '950' ? 0 : 256);
    for (const tile of tiles) for (const diag of [0, 1]) {
      for (let row = 0; row < 32; row++) {
        const current = event(plan, `solve-${tile}-d${diag}-r${row}`);
        assert.equal(current.metadata.vf, arch === '950');
        assert.deepEqual(current.writes.map(r => [r.version, r.offsetBytes, r.bytes]),
          [[`inverse32-${tile}-d${diag}`, row * 128, 128]]);
        const eye = current.reads.find(r => r.version === 'eye-ub');
        assert.equal(eye.offsetBytes, row * 128); assert.equal(eye.bytes, 128);
        const previousRows = current.reads.find(r => r.version === `inverse32-${tile}-d${diag}`);
        if (row) {
          assert.equal(previousRows.offsetBytes, 0); assert.equal(previousRows.bytes, row * 128);
          const previous = event(plan, `solve-${tile}-d${diag}-r${row - 1}`);
          assert(current.startMs >= previous.endMs);
          assert(dependsOn(plan, current.id, previous.id));
        } else assert.equal(previousRows, undefined);
        assert(current.evidence.some(e => e.kind === 'source' && e.path.endsWith(arch === '950' ? 'ascendc950/solve.h' : 'fwd_kernel1_solve_wide.cpp')));
      }
      const round = event(plan, `round-${tile}-d${diag}`);
      assert.equal(round.reads[0].bytes, 4 * KiB); assert.equal(round.writes[0].bytes, 2 * KiB);
      assert(round.startMs >= event(plan, `solve-${tile}-d${diag}-r31`).endMs);
    }
    assert.equal(spec.metadata.formulas.negatedCoupling, 'Lneg21=BF16_RINT(-L21)');
    assert.equal(spec.metadata.formulas.firstPass, 'P16=BF16_RINT(Lneg21 @ X11)');
    assert.equal(spec.metadata.formulas.secondPass, 'X21=BF16_RINT(X22 @ P16)');
  });

  test(`${arch} two coupling MMADs complete the entire inverse before its single W/U GM load`, () => {
    const coupling = plan.events.filter(e => e.metadata.operation === 'coupling-mmad');
    assert.equal(coupling.length, 8);
    for (const tile of tiles) {
      const first = event(plan, `coupling-mmad-${tile}-p0`), second = event(plan, `coupling-mmad-${tile}-p1`);
      assert.equal(first.metadata.formula, 'Lneg21 @ X11'); assert.equal(second.metadata.formula, 'X22 @ P16');
      assert.deepEqual(first.metadata.shape, [32, 32, 32]); assert.deepEqual(second.metadata.shape, [32, 32, 32]);
      const firstRound = event(plan, `coupling-round-${tile}-p0`), secondRound = event(plan, `coupling-round-${tile}-p1`);
      assert.equal(firstRound.metadata.intermediate, arch === '950' ? 'gm' : 'l1');
      assert(firstRound.startMs >= first.endMs); assert(second.startMs >= firstRound.endMs);
      assert(secondRound.startMs >= second.endMs);
      assert.equal(firstRound.reads.reduce((n, r) => n + r.bytes, 0), 4 * KiB);
      assert.equal(firstRound.writes.reduce((n, r) => n + r.bytes, 0), 2 * KiB);
      assert(secondRound.writes.every(r => r.version === `inverse-${tile}` && r.bytes === 64));
      assert.deepEqual(secondRound.writes.map(r => r.offsetBytes), Array.from({length: 32}, (_, row) => (row + 32) * 128));
      const inverseLoad = plan.events.filter(e => e.metadata.group === `wu-inverse-load-${tile}`);
      assert.equal(inverseLoad.length, 8, 'A16 is loaded once and retained for W and U');
      assert(inverseLoad[0].startMs >= secondRound.endMs);
      const beforeLoad = sampleExecution(plan, inverseLoad[0].startMs);
      assert.equal(validVersionBytes(beforeLoad, version(plan, `inverse-${tile}`)), 8 * KiB);
      if (arch === '950') {
        const intermediate = version(plan, `coupling-p16-gm-${tile}`);
        assert.equal(intermediate.slot, version(plan, `inverse-${tile}`).slot);
        assert.equal(intermediate.offsetBytes, 4 * KiB);
        const reloads = plan.events.filter(e => e.metadata.group?.startsWith(`coupling-p-reload-${tile}-r`));
        assert.equal(reloads.length, 32);
        assert(reloads.every(e => e.reads[0].bytes === 64));
        assert.deepEqual(reloads.map(e => e.reads[0].offsetBytes), Array.from({length: 32}, (_, row) => row * 128));
        assert(reloads.every(e => e.startMs >= firstRound.endMs && e.endMs <= second.startMs));
      } else assert(!plan.events.some(e => e.id.startsWith(`coupling-p-reload-${tile}`)));
    }
  });

  test(`${arch} W and U each use one full 64×128×64 MMAD with exact cast and NoQuant write coverage`, () => {
    assert.equal(plan.events.filter(e => e.metadata.operation === 'wu-mmad').length, 8);
    for (const tile of tiles) for (const pass of [0, 1]) {
      const mm = event(plan, `wu-mmad-${tile}-p${pass}`);
      assert.deepEqual(mm.metadata.shape, [64, 128, 64]);
      assert.equal(mm.reads[0].bytes, 8 * KiB); assert.equal(mm.reads[1].bytes, 16 * KiB);
      assert.equal(mm.writes[0].bytes, 32 * KiB); assert.equal(version(plan, mm.writes[0].version).dtype, 'FP32');
      if (!pass) {
        const stores = [0, 1].map(half => event(plan, `wu-W-store-${tile}-half${half}`));
        assert(stores.every(e => e.kind === 'compute' && e.resource === 'fixpipe-cast' && e.metadata.dataMovement));
        assert.equal(stores.reduce((n, e) => n + e.writes.reduce((n, r) => n + r.bytes, 0), 0), 16 * KiB);
        for (const [half, store] of stores.entries()) {
          assert.deepEqual(store.metadata.valueRange, [half * 64, half * 64 + 64]);
          assert.deepEqual(store.reads.map(r => [r.offsetBytes,r.bytes]),
            Array.from({length:64},(_,row)=>Array.from({length:4},(_,nb)=>[(half*4+nb)*4096+row*64,64])).flat());
          assert.deepEqual(store.writes.map(r => r.offsetBytes), Array.from({length: 64}, (_, row) => row * 256 + half * 128));
          assert(store.writes.every(r => r.bytes === 128));
        }
      } else {
        const stores = plan.events.filter(e => e.id.startsWith(`wu-U-store-${tile}-`));
        assert.equal(stores.length, 128);
        assert(stores.every(e => e.kind === 'transfer' && e.resource === 'fixpipe' && e.reads.length === 4 && e.reads.every(r=>r.bytes===64)));
        assert.equal(stores.reduce((n, e) => n + e.writes[0].bytes, 0), 32 * KiB);
        const offsets = stores.map(e => e.writes[0].offsetBytes).sort((a, b) => a - b);
        assert.deepEqual(offsets, Array.from({length: 128}, (_, i) => i * 256));
        for(const store of stores){
          const destination=store.writes[0].offsetBytes,row=Math.floor(destination/512),half=(destination%512)/256;
          assert.deepEqual(store.reads.map(r=>r.offsetBytes),Array.from({length:4},(_,nb)=>(half*4+nb)*4096+row*64));
        }
        const sourceOffsets=stores.flatMap(e=>e.reads.map(r=>r.offsetBytes)).sort((a,b)=>a-b);
        assert.deepEqual(sourceOffsets,Array.from({length:512},(_,i)=>i*64),'true NZ source is read once with no gaps or repeated columns');
      }
    }
  });

  test(`${arch} fixed default reservations stay within capacities and distinguish logical UB projection`, () => {
    const reserved = memory => plan.slots.filter(s => s.memory === memory).reduce((n, s) => n + s.bytes, 0);
    assert.equal(reserved('ub0'), 178 * KiB + (arch === '950' ? 512 : 0));
    assert.equal(spec.metadata.wideUbReservedBytes, reserved('ub0'));
    assert.equal(reserved('ub1'), 0, 'AIV_ONLY wide does not invent work on a second AIV');
    assert.equal(reserved('l1'), 48 * KiB);
    assert.equal(reserved('l0a'), 32 * KiB); assert.equal(reserved('l0b'), 64 * KiB); assert.equal(reserved('l0c'), 128 * KiB);
    assert(plan.slots.every(s => s.allocation === 'logical'));
    for (const memory of plan.memories.filter(m => m.capacityBytes)) for (const slot of plan.slots.filter(s => s.memory === memory.id))
      assert(slot.offsetBytes + slot.bytes <= memory.capacityBytes, slot.id);
    assert(spec.notes.some(x => /\[row, instance, lane\]/.test(x)));
    assert(event(plan, 'wide-slice-done').evidence.some(e => e.kind === 'assumption' && /不代表向量指令/.test(e.label)));
    assert.equal(spec.metadata.configuration.wideBatch, 12);
    assert.equal(spec.metadata.configuration.wideParentChunks, 6);
    assert.equal(spec.metadata.configuration.selectedParentChunks, 4);
  });

  test(`${arch} packets conserve bytes, quantization counts separate widths, sources are hashed and rewind is deterministic`, async () => {
    for (const e of plan.events) {
      assert(e.evidence.some(x => x.kind === 'source' && x.path && Number.isInteger(x.line)), e.id);
      assert(e.evidence.some(x => x.kind === 'assumption' && /不是 profiler/.test(x.label)), e.id);
      const reads = e.reads.reduce((n, r) => n + r.bytes, 0), writes = e.writes.reduce((n, r) => n + r.bytes, 0);
      if (e.kind === 'transfer') {
        assert(reads >= 1 && reads <= KiB); assert.equal(reads, writes); assert.equal(e.metadata.packetBytes, reads);
      } else if (e.metadata.dataMovement) {
        assert.equal(e.resource, 'fixpipe-cast'); assert.equal(reads, writes * 2);
        assert(e.reads.every(r => version(plan, r.version).dtype === 'FP32'));
        assert(e.writes.every(r => version(plan, r.version).dtype === 'BF16'));
      }
    }
    for (const snapshot of spec.metadata.sourceSnapshots) {
      const bytes = await fs.readFile(new URL(snapshot.path, sourceRoot));
      assert.equal(createHash('sha256').update(bytes).digest('hex'), snapshot.sha256);
    }
    const moments = ['solve-h0c0-d0-r16', 'wide-slice-done', 'coupling-round-h0c0-p0', 'wu-mmad-h0c0-p1', 'solve-stage-join']
      .map(id => {const e = event(plan, id); return (e.startMs + e.endMs) / 2;});
    const forward = moments.map(t => sampleExecution(plan, t));
    for (let i = moments.length - 1; i >= 0; i--) assert.deepEqual(sampleExecution(plan, moments[i]), forward[i]);
  });
}

test('A3 retains rounded coupling P16 in L1 while 950 adds exactly its GM store/reload traffic', () => {
  const a3 = fixtures.find(f => f.arch === 'a3'), n950 = fixtures.find(f => f.arch === '950');
  assert.equal(a3.spec.comparisonGroup, n950.spec.comparisonGroup);
  assert.equal(n950.plan.metrics.gmReadBytes - a3.plan.metrics.gmReadBytes, tiles.length * 2 * KiB);
  assert.equal(n950.plan.metrics.gmWriteBytes - a3.plan.metrics.gmWriteBytes, tiles.length * 2 * KiB);
  assert(n950.spec.metadata.sourceSnapshots.some(s => s.path.endsWith('ascendc950/solve.h')));
  assert(!a3.spec.metadata.sourceSnapshots.some(s => s.path.endsWith('ascendc950/solve.h')));
});

test('layout gathers keep one tensor identity so the packet and cell share a color', () => {
  for (const {arch, spec} of fixtures) {
    const versions = new Map(spec.versions.map(version => [version.id, version]));
    for (const event of spec.events) {
      if (!/^(gather-|lower-gather-)/.test(event.id)) continue;
      assert.equal(versions.get(event.reads[0].version).tensor, versions.get(event.writes[0].version).tensor, event.id);
    }
    const broadcasts = spec.events.filter(event => event.id.startsWith('broadcast-'));
    if (arch === '950') assert.equal(broadcasts.length, 0);
    for (const event of broadcasts) assert.equal(versions.get(event.reads[0].version).tensor, versions.get(event.writes[0].version).tensor, event.id);
  }
});

test('assembly packet and compute evidence highlights the matching source operation for every tile', async () => {
  const solve950 = 'flash_kda_npu/csrc/ascendc950/solve.h';
  const common950 = 'flash_kda_npu/csrc/ascendc950/common.h';
  const assembleA3 = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_solve_assemble.cpp';
  const files = new Map(await Promise.all([solve950, common950, assembleA3].map(async path =>
    [path, (await fs.readFile(new URL(path, sourceRoot), 'utf8')).split(/\r\n|\n|\r/)])));
  for (const {arch, plan} of fixtures) for (const tile of tiles) {
    const is950 = arch === '950';
    const path = is950 ? solve950 : assembleA3;
    const operations = is950 ? [
      ['assembly-neg-load-#', 34, /DataCopy\(a1,neg\[/],
      ['assembly-x11-load-#', 35, /DataCopy\(b1,x\[base\],/],
      ['coupling-a-load-#-p0', 37, /LoadNz<Sub,Sub>\(a2,a1\)/],
      ['coupling-b-load-#-p0', 37, /LoadTransposeNz<Sub,Sub>\(b2,b1\)/],
      ['coupling-mmad-#-p0', 39, /Mmad\(c,a2,b2,/],
      ['coupling-round-#-p0', 43, /StoreNd<Sub,Sub>\(x\[base\+Sub\*Chunk\],/],
      ['assembly-x22-load-#', 45, /DataCopy\(a1,x\[base\+Sub\*Chunk\+Sub\],/],
      ['coupling-p-reload-#', 46, /DataCopy\(b1,x\[base\+Sub\*Chunk\],/],
      ['coupling-a-load-#-p1', 48, /LoadNz<Sub,Sub>\(a2,a1\)/],
      ['coupling-b-load-#-p1', 48, /LoadTransposeNz<Sub,Sub>\(b2,b1\)/],
      ['coupling-mmad-#-p1', 50, /Mmad\(c,a2,b2,/],
      ['coupling-round-#-p1', 52, /StoreNd<Sub,Sub>\(x\[base\+Sub\*Chunk\],/]
    ] : [
      ['assembly-neg-load-#', 104, /DataCopy\(laAll, Lneg\[/],
      ['assembly-x11-load-#', 108, /DataCopy\(lxAll\[/],
      ['assembly-x22-load-#', 108, /DataCopy\(lxAll\[/],
      ['coupling-a-load-#-p0', 38, /LoadData\(a\[/],
      ['coupling-b-load-#-p0', 44, /LoadDataWithTranspose\(b, lb,/],
      ['coupling-mmad-#-p0', 60, /Mmad\(cf, a, b,/],
      ['coupling-round-#-p0', 68, /Fixpipe<bfloat16_t, float, CFG_NZ>/],
      ['coupling-a-load-#-p1', 34, /LoadData\(a, la,/],
      ['coupling-b-load-#-p1', 49, /LoadDataWithTranspose\(b, lp\[src\],/],
      ['coupling-mmad-#-p1', 60, /Mmad\(cf, a, b,/],
      ['coupling-round-#-p1', 132, /Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>/]
    ];
    for (const [pattern, line, operation] of operations) {
      const id = pattern.replace('#', tile);
      const selected = plan.events.filter(event => event.id === id || event.id.startsWith(id + '-'));
      assert(selected.length > 0, arch + '/' + id);
      for (const event of selected) {
        const citation = event.evidence.find(item => item.kind === 'source' && item.path === path);
        assert.equal(citation?.line, line, arch + '/' + event.id);
        assert.match(files.get(path)[citation.line - 1], operation, arch + '/' + event.id);
        if (is950 && id.startsWith('coupling-round-')) {
          const quantization = event.evidence.find(item => item.kind === 'source' && item.path === common950);
          assert.equal(quantization?.line, 45);
          assert.match(files.get(common950)[quantization.line - 1], /sizeof\(T\)==2 \? QuantMode_t::F322BF16/);
        }
      }
    }
  }
});

test('950 loads X22 after its own P16 GM store, while A3 loads each pair before the two passes', () => {
  for (const {arch, plan, spec} of fixtures) {
    const process = spec.metadata.process.find(step => step.title.startsWith('assembly')).detail;
    for (const tile of tiles) {
      const x22 = plan.events.filter(event => event.id.startsWith('assembly-x22-load-' + tile + '-'));
      const firstMmad = event(plan, 'coupling-mmad-' + tile + '-p0');
      const firstStore = event(plan, 'coupling-round-' + tile + '-p0');
      const secondMmad = event(plan, 'coupling-mmad-' + tile + '-p1');
      if (arch === '950') {
        const reload = plan.events.filter(event => event.id.startsWith('coupling-p-reload-' + tile + '-'));
        assert(x22.every(load => load.startMs >= firstStore.endMs));
        assert(reload.every(load => load.startMs >= x22.at(-1).endMs && load.endMs <= secondMmad.startMs));
        assert(process.indexOf('MMAD') < process.indexOf('X22'));
      } else {
        const group = tile.slice(0, 2);
        const pairedLoads = plan.events.filter(event => event.id.startsWith('assembly-x22-load-' + group));
        assert(pairedLoads.every(load => load.endMs <= firstMmad.startMs));
        const secondPass = event(plan, 'coupling-mmad-' + group + 'c1-p1');
        const firstWrite = event(plan, 'coupling-round-' + group + 'c0-p1');
        assert(firstWrite.startMs >= secondPass.endMs, 'A3 writes both X21 blocks after the second pass');
        assert(process.indexOf('X22') < process.indexOf('MMAD'));
        assert.match(process, /P16.*L1/);
      }
    }
  }
});
