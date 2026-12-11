import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { STREAM_COLORS, streamColor, UB_ACCESS_COLORS, vectorUbAccess } from '../src/data/chipGeometry.ts';
import { ASCEND_A3_DATASET_PRESETS, CANN_DATASET_PRESETS } from '../src/data/cannDatasets.ts';
import { activeGmPage, chipMemorySlots, slotBar, transferColor, unlocatedTransfers, vfRouteOperands } from '../src/engine/ChipDatapathRenderer.ts';
import { transferAddresses } from '../src/engine/TransferAddresses.ts';
import { accessSegments, addressLifetimes, addressSlotFill, moduleAccessLabel } from '../src/engine/AddressMemory.ts';
import { evaluateGmTransfers, gmAddressRuns, gmInstructionLabel, gmRoute, indexGmTransfers, gmCoveredBytes, gmTransferTotals } from '../src/engine/GmTransfers.ts';
import { LANE_HEIGHT, TimelineStore } from '../src/engine/TimelineStore.ts';
import { ubTensorLifetimes } from '../src/engine/UbTensorPlan.ts';
import { resolveTensorColors, tensorColorAt } from '../src/engine/TensorColors.ts';
import { deriveMemoryDependencies } from '../src/engine/MemoryDependencyAnalyzer.ts';
import { analyzeSingleBuffer, combinedMemoryPeaks } from '../src/engine/MemoryLifetimeAnalyzer.ts';
import { importCapture } from '../src/data/importBundle.ts';
import { vfSpans, loopLabel, relocateLegacyVf } from '../src/engine/VfAccessCapture.ts';

const archiveDir = process.env.TILELANG_TEST_CAPTURE_DIR;
const archiveOnly = { skip: !archiveDir && 'Requires TILELANG_TEST_CAPTURE_DIR' };
const tileLangExample = new URL('../examples/tilelang_flash_attention/profiles/profile.json', import.meta.url);

test('VF readback preserves independent block, subblock and loop coordinates including strided writes', () => {
  const raw = JSON.parse(readFileSync(tileLangExample));
  const capture = importCapture(raw, '').stages[0].profile.vfAccessCapture;
  assert.equal(capture.sites.length, 78);
  assert.equal(capture.sites.reduce((n,s) => n+s.hits,0), 2148480);
  assert.equal(capture.skipped.length, 0);
  const scatter = capture.sites.find(s => s.line === 2370);
  assert.equal(scatter.groups.length, 1);
  assert.deepEqual(scatter.groups[0].blocks, Array.from({length:32}, (_,i) => i));
  assert.equal(scatter.groups[0].lane, 0);
  const sample = scatter.samples[scatter.groups[0].iterations[0]];
  assert.deepEqual(sample.slice(0,3), [163840,163904,163968]);
  assert.deepEqual(vfSpans(scatter, [sample[0]]), Array.from({length:8}, (_,i) => ({lo:163840+i*2080, hi:163872+i*2080})));
  assert.notEqual(scatter.groups[0].iterations[0], scatter.groups[0].iterations[1]);
  assert.equal(capture.sites.find(s => s.line === 3571).groups[0].lane, 1);
  const broadcast = capture.sites.find(s => s.line === 1506);
  assert.equal(vfSpans(broadcast, [0])[0].hi, 4);
  assert.equal(loopLabel([[0,1,64], [0,1,2]], 3), '1, 1');
  assert.equal(raw.addressReplay, undefined);
  assert.equal(raw.vfSource, undefined);
  assert.equal(raw.captureSource.baselineBinarySha256, undefined);
  assert.equal(capture.baselineBinarySha256, undefined);
  assert.equal(capture.mlirSha256, undefined);
  assert.throws(() => importCapture({...raw, vfAccessCapture:{...capture,sites:[{...scatter,line:1967}]}}, ''));
  const bad = structuredClone(scatter);
  bad.samples[0][0] = 262143;
  assert.throws(() => importCapture({...raw, vfAccessCapture:{...capture,sites:[bad]}}, ''));
});
import { computeWindowHeatmap, laneActivityPercent } from '../src/engine/WindowHeatmapAnalyzer.ts';
import { computeBusThroughput } from '../src/engine/DataLineageAnalyzer.ts';
import { createTimeDisplay } from '../src/engine/TimeDisplay.ts';
import { diagnoseStage, diagnosticMarkdown } from '../src/engine/DiagnosticReport.ts';

const bundle = JSON.parse(readFileSync(new URL('../attn_fwd_a3_bundle.json', import.meta.url), 'utf8'));

function readUbBytes(store, bank, t) {
  const {modStats, bufStates} = store.evaluateAtTime(t);
  const m = modStats[bank], pitch = store.hardwareProfile.bufferCaps[bank]*1024 / m.addressSlots.length;
  const slots = m.addressSlots.flat();
  const bytes = slots.filter(s => s.filled).reduce((n,s) => n+(s.end-s.start)*pitch, 0);
  const bands = [...bufStates.values()].filter(s => s.buf.mem === bank).flatMap(s => s.physicalBands ?? []);
  assert.equal(bands.filter(s => s.filled).reduce((n,s) => n+s.bytes,0), bytes);
  assert.equal(m.writtenKiB*1024, bytes);
  assert.equal(store.occupancy[bank].at(t)*1024, slots.filter(s => s.filled || s.readOnly || s.tensorReserved)
    .reduce((n,s) => n+(s.end-s.start)*pitch,0));
  return bytes;
}

test('950 VF writes follow the legacy capture clock', archiveOnly, () => {
  const raw = JSON.parse(readFileSync(tileLangExample));
  const profile = importCapture(raw, '').stages[0].profile;
  const original = tileLangCapture('profile.json');
  original.vfAccessCapture = relocateLegacyVf(profile.vfAccessCapture, profile.compilerDump.irTextLines, original.compilerDump.irTextLines);
  const store = new TimelineStore(original);
  const first = store.events.find(e => e.mnemonic === 'VF' && e.irLine === 1398);
  assert.equal(first.start, 2644);
  assert.equal(store.events.filter(e => e.vfWrites?.length).length, 104);
  assert.ok(!first.vfWrites.some(r => r.bufId.includes('P_nz') || r.bufId.includes('S_ub')));
  for (const [t, bytes] of [[2644,0],[2767,328],[3000,472],[3410,1024],[4995,1024],[5250,1024],[2767,328]]) {
    assert.equal(readUbBytes(store, 'UB0',t),bytes);
  }
  store.loadMode('step');
  const step = store.eventMap.get(first.id);
  assert.equal(readUbBytes(store, 'UB0',step.start+(step.end-step.start)*(2767-2644)/(3410-2644)),328);
});

test('950 address-only export replays VF writes on its own clock', () => {
  const raw = JSON.parse(readFileSync(tileLangExample, 'utf8'));
  const store = new TimelineStore(importCapture(raw, '').stages[0].profile);
  const init = store.events.find(e => e.mnemonic === 'VF');
  assert.equal(store.events.filter(e => e.vfWrites?.length).length,118);
  assert.equal(init.vfWrites.length,3);
  assert.equal(readUbBytes(store, 'UB0',init.start+(init.end-init.start)*0.5),65*256);
  assert.equal(readUbBytes(store, 'UB1',init.start+(init.end-init.start)*0.5),0);
  assert.equal(readUbBytes(store, 'UB0',init.end),32768+2*256);
  store.loadArtifactBundle(importCapture({...raw,vfAccessCapture:undefined},'').stages[0].profile);
  assert.ok(store.events.every(e => e.vfWrites === undefined));
});

function tileLangCapture(file) {
  const json = JSON.parse(readFileSync(join(archiveDir, file), 'utf8'));
  return importCapture(json, '').stages[0].profile;
}

test('950 DMA keeps tensor identity across GM, rotating SRAM slots, split FixPipe and writeback', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  for (const e of store.events.filter(e => e.mnemonic === 'VF')) {
    const b = e.computeUnit.slice(-1);
    for (const [direction, route] of [['read', `ub${b}_to_vec${b}`], ['write', `vec${b}_to_ub${b}`]]) {
      const expected = e.localAccessHints.filter(h => h.direction === direction).map(h => h.buffer);
      const shown = vfRouteOperands(e, [route], store.hardwareProfile) ?? [];
      assert.deepEqual(new Set(shown.map(op => op.buffer)), new Set(expected));
      for (const op of shown) assert.ok(op.stream.startsWith('tensor/'));
    }
  }
  const tensor = name => ({
    qk_b_l0: 'K_shared', pv_b_l0: 'V_shared', qk_a_l0: 'Q_shared',
    P_shared: 'P_nz_ub', pv_a_l0: 'P_nz_ub',
    S_ub: 'qk_acc_l0c', O_tmp_ub: 'pv_acc_l0c',
  }[name] ?? name);
  const transfers = store.events.filter(e => !e.syncInstruction && ['MTE1','MTE2','MTE3','FixP'].includes(e.pipe));
  assert.equal(transfers.length, 159);
  for (const ev of transfers) {
    const hints = ev.localAccessHints;
    assert.ok(hints?.length && ev.copyColors?.length, ev.pc);
    const expected = tensor(hints[0].buffer);
    assert.ok(hints.every(h => tensor(h.buffer) === expected), ev.pc);
    assert.ok(ev.copyColors.every(s => streamColor(s.stream).name === expected), ev.pc);
    const hue = streamColor(ev.copyColors[0].stream).hex;
    for (const f of [0.25, 0.5, 0.9]) {
      const t = ev.start + Math.floor((ev.end - ev.start) * f);
      if (t <= ev.start) continue;
      const progress = (t - ev.start) / (ev.end - ev.start);
      const frame = store.evaluateAtTime(t);
      for (const key of ev.routes) assert.equal(transferColor(ev, [key], store.hardwareProfile, progress), hue, ev.pc);
      for (const h of hints) {
        if (h.offsetBytes == null || !h.accessBytes) continue;
        const moved = Math.floor(h.accessBytes * (h.burstCount ?? 1) * progress);
        if (!moved) continue;
        const i = moved - 1;
        const byte = h.offsetBytes + Math.floor(i / h.accessBytes) * (h.strideBytes ?? h.accessBytes) + i % h.accessBytes;
        const cells = frame.modStats[h.mem].addressSlots;
        const pos = (byte + 0.5) * cells.length / (1024 * store.hardwareProfile.memModules[h.mem].capKiB);
        const cell = Math.floor(pos);
        const segment = cells[cell].find(s => s.start <= pos - cell && pos - cell < s.end);
        assert.ok(segment?.filled || segment?.readOnly, `${ev.pc} ${h.mem} ${t}`);
        assert.equal(streamColor(segment.region.stream).hex, hue, `${ev.pc} ${h.mem} ${t}`);
      }
    }
  }
  // A stalled/idle K tile keeps its identity between the end of the load and the first read.
  const load = transfers.find(e => e.gmOperandName === 'K');
  const read = transfers.find(e => e.routes.includes('l1_to_l0b') && e.memoryOperands.reads.includes(load.dstBuf));
  const expected = load.copyColors[0].stream;
  for (const t of [load.end, read.start - 1, read.start + 1, load.end]) {
    const slots = store.evaluateAtTime(t).modStats.L1.addressSlots.flat().filter(s => s.region.id === load.dstBuf && s.filled);
    assert.ok(slots.length && slots.every(s => s.region.stream === expected));
  }
});

test('on-device TileLang diagnostic replay binds each K load to its measured L1 slot', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  const loads = store.events.filter(e => e.routes.includes('l1_to_l0b') &&
    e.localAccessHints?.some(h => h.buffer === 'K_shared' && h.offsetBytes != null));
  const offsets = new Set();
  for (const e of loads) {
    const k = e.localAccessHints.find(h => h.buffer === 'K_shared');
    offsets.add(k.offsetBytes);
    assert.equal(k.accessBytes, 32768);
    assert.equal(k.candidateOffsetsBytes, undefined);
    assert.deepEqual(e.memoryOperands.reads, [`L1/K_shared[${k.offsetBytes / 32768}]`]);
    assert.match(e.routeStreams.l1_to_l0b, /K_shared$/);
  }
  assert.equal(loads.length, 22);
  assert.deepEqual([...offsets].sort((a,b) => a-b), [0, 32768, 65536]);
  const at = store.evaluateAtTime(4685);
  assert.equal(at.modStats.L0B.writtenKiB, 16);
  const slots = chipMemorySlots(store.hardwareProfile.memModules.L1, at.modStats.L1, at.bufStates);
  assert.ok(slots.flat().some(s => s.region.id === 'L1/K_shared[1]' && s.filled));
});

test('TileLang launch allocations show concurrent named GM reads and writeback without inventing offsets', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  const tensors = Object.fromEntries(Object.values(store.gmStats).flatMap(stat =>
    stat.gmGroup.allocations.map(t => [t.name, t])));
  assert.deepEqual(Object.fromEntries(Object.entries(tensors).map(([name, t]) => [name, t.sizeKiB])),
    {Q: 1024, K: 1024, V: 1024, O: 2048});
  assert.notEqual(tensors.K.stream, tensors.V.stream);
  for (const time of [24740, 75609, 24740, 0]) {
    const frame = store.evaluateAtTime(time);
    if (!time) assert.equal(frame.gmTransfers.size, 0);
    if (time === 75609) assert.equal(frame.gmTransfers.get(tensors.O).writeBytes, 65536);
    if (time !== 24740) continue;
    for (const name of ['K', 'V']) {
      const tensor = tensors[name], state = frame.gmTransfers.get(tensor);
      const sample = frame.activeEvents.find(({ev}) => ev.gmOperandName === name);
      assert.equal(sample.ev.gmTensor, tensor);
      assert.equal(transferColor(sample.ev, sample.ev.routes, store.hardwareProfile), streamColor(tensor.stream).hex);
      assert.deepEqual(state.unlocatedActive, [{direction: 'read', progress: sample.payloadProgress, stream: tensor.stream}]);
      assert.ok(state.readBytes > 0);
      assert.deepEqual(state.covered, []);
      assert.equal(tensor.baseAddress, undefined);
    }
    assert.equal(frame.gmTransfers.has(tensors.Q), false);
    assert.match(tensors.Q.stream, /Q_shared$/);
  }
});

test('a shared V load PC fills its inferred L1 slot and preserves ambiguous executions', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  for (const cycle of [2715, 24740, 2715]) {
    const frame = store.evaluateAtTime(cycle);
    const v = frame.activeEvents.find(a => a.ev.gmOperandName === 'V');
    const color = transferColor(v.ev, v.ev.routes, store.hardwareProfile, v.payloadProgress);
    assert.equal(color, streamColor(v.ev.gmTensor.stream).hex);
    if (cycle === 24740) {
      const k = frame.activeEvents.find(a => a.ev.gmOperandName === 'K');
      assert.match(transferAddresses(k.ev, k.ev.routes, store.hardwareProfile, store.bufferPlanMap).destination[0], /L1\/K_shared/);
      continue;
    }
    assert.deepEqual(transferAddresses(v.ev, v.ev.routes, store.hardwareProfile, store.bufferPlanMap), {
      source: ['GM[V] · 地址未知'], destination: ['L1/V_shared[0] · [0x18000, 0x20000)'],
    });
    assert.match(v.ev.memoryInference, /槽位推算/);
    const slots = frame.modStats.L1.addressSlots.flat();
    const q = slots.find(s => s.region.id === 'L1/Q_shared' && s.readOnly);
    assert.notEqual(streamColor(q.region.stream).hex, color);
    assert.equal(q.filled, false);
    const writes = slots.filter(s => s.region.id.startsWith('L1/V_shared') && s.filled);
    assert.ok(writes.length && writes.every(s => s.region.id === 'L1/V_shared[0]' &&
      streamColor(s.region.stream).hex === color));
  }
  for (const [cycle, bytes] of [[3275, 32768], [2068, 0], [2715, 17564]]) {
    const slots = store.evaluateAtTime(cycle).modStats.L1.addressSlots;
    const pitch = store.hardwareProfile.memModules.L1.capKiB * 1024 / slots.length;
    assert.equal(Math.round(slots.flat().filter(s => s.region.id === 'L1/V_shared[0]' && s.filled)
      .reduce((v, s) => v + (s.end - s.start) * pitch, 0)), bytes);
  }
  const first = store.events.find(e => e.gmOperandName === 'V');
  const other = store.events.find(e => e.pc === first.pc && e.start === 6612);
  assert.deepEqual(other.localAccessHints[0].candidateOffsetsBytes, [0x18000, 0x28000]);
  assert.deepEqual(other.memoryOperands.writes, []);
  assert.deepEqual(other.localRanges, []);
  assert.match(transferAddresses(other, other.routes, store.hardwareProfile, store.bufferPlanMap).destination[0],
    /2 个候选槽 0x18000 \/ 0x28000/);
});

test('transfer tooltips follow the hovered MTE1 and split FixPipe legs and retain strided GM geometry', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  const describe = (ev, route) => transferAddresses(ev, [route], store.hardwareProfile, store.bufferPlanMap);
  const active = store.evaluateAtTime(3231).activeEvents.map(a => a.ev);
  const load = active.find(e => e.routes.includes('l1_to_l0b'));
  assert.deepEqual(describe(load, 'l1_to_l0b'), {
    source: ['L1/K_shared[0] · [0x0, 0x8000)'], destination: ['L0B/qk_b_l0 · [0x0, 0x8000)'],
  });
  const split = store.events.find(e => e.routes?.includes('fixp_to_ub1'));
  const input = describe(split, 'l0c_to_fixp');
  assert.equal(input.destination.length, 2);
  const second = describe(split, 'fixp_to_ub1');
  assert.deepEqual(second.source, input.source);
  assert.deepEqual(second.destination, input.destination.filter(label => label.startsWith('UB1/')));
  const out = store.events.find(e => e.routes?.includes('ub1_to_gm'));
  assert.deepEqual(describe({...out, gmAccess: {direction: 'write', address: 0, bytes: 256, rowBytes: 32, rowStrideBytes: 64}}, 'ub1_to_gm'),
    {source: ['UB1/O_ub · [0x30200, 0x38200)'], destination: ['GM[O] · 0x0 · 8 段 × 32 B，步长 64 B']});
  const a3 = new TimelineStore(bundle);
  const k = a3.events.find(e => e.gmAccess?.direction === 'read' && e.routes?.includes('gm_to_l1_b'));
  const addresses = transferAddresses(k, k.routes, a3.hardwareProfile, a3.bufferPlanMap);
  assert.ok(addresses.source[0].includes(`[0x${k.gmAccess.address.toString(16)}, 0x${(k.gmAccess.address + k.gmAccess.bytes).toString(16)})`));
  assert.deepEqual(addresses.destination, ['L1 · 绑定范围 [0x2000, 0xa000)']);
});

test('every captured TileLang GM interval has the right tensor, route, payload and playback progress', archiveOnly, () => {
  for (const [file, count, expected] of [
    ['address-run/profile.json', 1195, {K: 19, V: 19, O: 2}],
    ['profile.json', 872, {K: 7, V: 5, O: 2}],
    ['mte2-recheck.json', 186, {Q: 1, K: 30, V: 30}],
    ['l1-k-read/profile.json', 10, {}],
  ]) {
    const capture = tileLangCapture(file);
    const store = new TimelineStore(capture);
    assert.equal(store.events.length, count);
    const seen = {};
    const bySequence = new Map(capture.simTrace.map(r => [r.seq, r]));
    for (const ev of store.events) {
      const raw = bySequence.get(ev.rawSeqRange[0]);
      assert.deepEqual([store.tracks[ev.trackIdx].group, ev.pc, ev.cycleStart, ev.cycleEnd, ev.mnemonic],
        [raw.coreId, raw.pc, raw.startCycle, raw.endCycle, raw.mnemonic]);
      const read = /^MOV_OUT_TO_L1_/.test(raw.mnemonic);
      const write = /^MOV_UB_TO_OUT_/.test(raw.mnemonic);
      const route = gmRoute(ev, store.hardwareProfile);
      assert.equal(Boolean(route), read || write);
      if (!route) { assert.equal(ev.gmTensor, undefined); continue; }
      const tensor = ev.gmTensor, name = raw.gmOperandName;
      assert.equal(tensor.name, name);
      assert.deepEqual(ev.routes, [write ? `ub${raw.coreId.slice(-1)}_to_gm` : name === 'Q' ? 'gm_to_l1_a' : 'gm_to_l1_b']);
      assert.equal(tensor.baseAddress, undefined);
      assert.equal(Boolean(tensor.operandOnly), !capture.compilerDump.gmAllocations);
      assert.match(gmInstructionLabel(ev, store.hardwareProfile), /32768 B/);
      seen[name] = (seen[name] ?? 0) + 1;
      const time = (ev.start + ev.end) / 2;
      const frame = store.evaluateAtTime(time);
      const sample = frame.activeEvents.find(s => s.ev.id === ev.id);
      assert.equal(sample.payloadProgress, 0.5);
      assert.equal(transferColor(ev, ev.routes, store.hardwareProfile, sample.payloadProgress), streamColor(tensor.stream).hex);
      const state = frame.gmTransfers.get(tensor);
      assert.ok(state.unlocatedActive.some(s => s.direction === (read ? 'read' : 'write') && s.progress === 0.5));
      assert.deepEqual(state.covered, []);
    }
    assert.deepEqual(seen, expected);
    if (!capture.compilerDump.gmAllocations) assert.ok(Object.values(store.gmStats).every(s => s.usedKiB === 0));
  }
});

test('fused vector initialization fills only UB0 and has no aggregate UB read at cycle 1207', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('address-run/profile.json'));
  const init = store.events.find(e => e.pc === '0x1200408083f0');
  assert.deepEqual(init.routes, ['vec0_to_ub0']);
  assert.deepEqual(init.memoryOperands.writes, ['UB0/O_ub', 'UB0/l_ub', 'UB0/m_ub']);
  for (const [cycle, bytes] of [[623, 0], [624, 0], [1207, 23952], [1434, 33280], [1207, 23952]]) {
    const {UB0, UB1} = store.evaluateAtTime(cycle).modStats;
    assert.equal(UB0.usedKiB * 1024, bytes);
    assert.equal(UB0.writtenKiB * 1024, bytes);
    assert.equal(store.occupancy.UB0.at(cycle) * 1024, bytes);
    assert.equal(UB1.writtenKiB, 0);
    const cellBytes = store.hardwareProfile.memModules.UB0.capKiB * 1024 / UB0.addressSlots.length;
    assert.equal(Math.round(UB0.addressSlots.flat().filter(s => s.filled)
      .reduce((sum, s) => sum + (s.end - s.start) * cellBytes, 0)), bytes);
  }
});

test('address-only capture draws verified endpoints', () => {
  const raw = JSON.parse(readFileSync(tileLangExample));
  const {profile: probe} = importCapture(raw, '').stages[0];
  const store = new TimelineStore(probe);
  assert.equal(probe.simTrace.length, 1206);
  const measured = store.events.filter(ev => ev.localAccessHints?.some(h => h.addressEvidence === 'probe'));
  assert.equal(measured.length, probe.captureSource.addressProbe.resolvedIntervals);
  assert.deepEqual(new Set(measured.map(ev => ev.pipe)), new Set(['MTE1', 'MTE2', 'MTE3', 'FixP', 'Cube']));
  for (const ev of measured) {
    const frame = store.evaluateAtTime(ev.start + .55 * (ev.end - ev.start));
    for (const hint of ev.localAccessHints.filter(h => h.addressEvidence === 'probe')) {
      const mod = store.hardwareProfile.memModules[hint.mem];
      const slots = frame.modStats[hint.mem].addressSlots;
      const pos = (hint.offsetBytes + .5) * slots.length / (mod.capKiB * 1024);
      const segment = slots[Math.floor(pos)].find(s => s.start <= pos % 1 && pos % 1 < s.end);
      const routes = ev.routes.filter(k => store.hardwareProfile.busRoutes[k][hint.direction === 'read' ? 'srcLabel' : 'dstLabel'].split('/')[0] === hint.mem);
      assert.ok(routes.length && (segment?.filled || segment?.readOnly || segment?.tensorReserved), ev.pc);
      assert.equal(streamColor(segment.region.stream).hex, transferColor(ev, routes, store.hardwareProfile, .55), ev.pc);
    }
  }
  assert.ok(store.events.filter(ev => ev.mnemonic === 'VF').every(ev =>
    ev.localAccessHints?.every(h => h.scopeFootprint && !h.addressEvidence)));
});

test('migrates legacy single and multi-stage packages', archiveOnly, () => {
  const raw = JSON.parse(readFileSync(tileLangExample, 'utf8'));
  const {profile: probe} = importCapture(raw, '').stages[0];
  const original = tileLangCapture('profile.json');
  assert.equal(original.simTrace.length, 872);
  assert.ok(original.onChipPmu && !probe.onChipPmu && original.captureSource.cycleOrigin !== probe.captureSource.cycleOrigin);
  const {vfAccessCapture, ...diagnostic} = raw;
  const vfSource = {irTextLines: original.compilerDump.irTextLines, lineTableSource: original.compilerDump.lineTableSource};
  const oldSites = relocateLegacyVf(vfAccessCapture, diagnostic.compilerDump.irTextLines, vfSource.irTextLines);
  assert.ok(oldSites.sites.some(s => s.line === 1967));
  const oldReport = {...oldSites, baselineBinarySha256: vfSource.lineTableSource.profiledBinarySha256,
    mlirSha256: vfSource.lineTableSource.mlirSha256};
  diagnostic.captureSource = {...diagnostic.captureSource, baselineBinarySha256: oldReport.baselineBinarySha256};
  const legacy = {...original, vfAccessCapture: oldReport, addressReplay: diagnostic};
  for (const pkg of [legacy, {...diagnostic, vfSource, vfAccessCapture: oldReport},
    {label: 'batch', stages: [{id: 'tilelang', profile: legacy}]}]) {
    const active = importCapture(pkg, '').stages[0].profile;
    assert.deepEqual(active, probe);
    assert.equal(active.addressReplay, undefined);
  }
  diagnostic.kernelName = 'unrelated';
  assert.throws(() => importCapture(legacy, ''), /不匹配/);
});

test('original board trace identifies unlocated DMA endpoints without painting candidate slots', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('profile.json'));
  const profile = store.hardwareProfile;
  for (const cycle of [1900, 3470, 2335, 3470]) {
    const {activeEvents, modStats} = store.evaluateAtTime(cycle);
    const pending = unlocatedTransfers(activeEvents, profile);
    const l1 = pending.get('L1') ?? [];
    if (cycle === 2335) {
      assert.deepEqual(l1, []);
      continue;
    }
    if (cycle === 1900) {
      assert.deepEqual(l1.map(({hint}) => [hint.direction, hint.buffer]).sort(), [
        ['read', 'K_shared'], ['write', 'K_shared'], ['write', 'V_shared'],
      ]);
      const load = l1.find(t => t.ev.gmOperandName === 'K');
      assert.deepEqual([load.ev.start, load.ev.end], [1057, 2323]);
      assert.equal(load.color, streamColor(load.ev.gmTensor.stream).hex);
      continue;
    }
    assert.equal(l1.length, 1);
    const [{ev, hint, color}] = l1;
    assert.deepEqual([ev.pc, ev.start, ev.end, hint.direction, hint.buffer, hint.accessBytes],
      ['0x120040803440', 2493, 4414, 'read', 'K_shared', 32768]);
    assert.deepEqual(hint.candidateOffsetsBytes, [0, 0x8000, 0x10000]);
    assert.equal(color, transferColor(ev, ['l1_to_l0b'], profile));
    const kSlots = modStats.L1.addressSlots.flat().filter(s => s.region.id.startsWith('L1/K_shared'));
    assert.ok(kSlots.length && kSlots.every(s => !s.filled && !s.readOnly && !s.tensorReserved));
    const written = modStats.L0B.addressSlots.flat().filter(s => s.filled);
    assert.ok(written.length && written.every(s => streamColor(s.region.stream).hex === color));
    assert.equal(pending.has('L0B'), false);
    const ub = pending.get('UB0').find(t => t.ev.pc === '0x120040803e50');
    assert.equal(ub.hint.buffer, 'P_nz_ub');
    assert.notEqual(ub.color, color);
    assert.ok(modStats.L1.activeAccessHints.some(h => h.buffer === 'P_shared' && h.direction === 'write' && h.offsetBytes != null));
  }
});

test('board cycle 48 shows one K tile read across three possible L1 slots and only the L0B bus', archiveOnly, () => {
  const trace = tileLangCapture('profile.json');
  const store = new TimelineStore(trace);
  for (const t of [48, 2335, 32, 48]) {
    const {modStats, activeEvents, bufStates} = store.evaluateAtTime(t);
    const k = modStats.L1.activeAccessHints?.find(h => h.buffer === 'K_shared' && h.direction === 'read');
    if (t !== 48) {
      assert.equal(k, undefined);
      continue;
    }
    assert.equal(k.accessBytes, 32768);
    assert.deepEqual(k.candidateOffsetsBytes, [0, 32768, 65536]);
    assert.equal(modStats.L1.accessCells.size, 36);
    const l1Slots = chipMemorySlots(store.hardwareProfile.memModules.L1, modStats.L1, bufStates);
    assert.ok(l1Slots.flat().every(s => !s.filled && !s.readOnly && !s.tensorReserved));
    assert.equal(modStats.L1.writtenKiB, 0);
    assert.deepEqual(activeEvents.flatMap(a => a.ev.routes), ['l1_to_l0b']);
    const copy = activeEvents.find(a => a.ev.routes.includes('l1_to_l0b')).ev;
    const solid = modStats.L0B.addressSlots.flat().filter(segment => segment.filled);
    assert.ok(solid.length && solid.every(segment => segment.region.stream === copy.routeStreams.l1_to_l0b));
    assert.match(copy.routeStreams.l1_to_l0b, /K_shared$/);
    assert.equal(modStats.L0B.activeAccessHints[0].offsetBytes, 0);
    assert.equal(modStats.L0B.writtenKiB * 1024, 213); // floor(32768 * 15 / 2302), an interpolated prefix
  }
  assert.ok(store.rawEvents.filter(e => e.mnemonic === 'MOV_UB_TO_L1').every(e => e.routes.every(r => /^ub[01]_to_l1$/.test(r))));
  assert.ok(store.rawEvents.filter(e => e.mnemonic === 'FIX_L0C_TO_UB').every(e => e.routes.includes('fixp_to_ub0') && !e.routes.includes('fixp_to_gm')));
  assert.ok(store.rawEvents.filter(e => e.syncInstruction).every(e => e.routes.length === 0));
  const l1 = store.getMemoryDatasets('compact').L1;
  const kAt48 = l1.accessRanges.filter(r => r.start <= 48 && r.end > 48);
  assert.deepEqual(kAt48.map(r => r.offsetBytes), [0, 0x8000, 0x10000]);
  assert.equal(new Set(kAt48.map(r => r.eventId)).size, 1);
  assert.ok(!l1.allocations.some(a => a.bufId.startsWith('L1/K_shared')));
  assert.equal(store.edges.length, 0); // this board trace supplies no flag IDs
});

test('MTE2 recapture locates the Q write while retaining K/V rotation candidates', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('mte2-recheck.json'));
  const {L1} = store.evaluateAtTime(270).modStats;
  assert.equal(L1.activeAccessHints[0].buffer, 'Q_shared');
  assert.equal(L1.activeAccessHints[0].offsetBytes, 0x30000);
  assert.equal(L1.activeAccessHints[0].accessBytes, 32768);
  assert.equal(L1.writtenKiB * 1024, Math.floor(32768 * 270 / 539));
  for (const name of ['K_shared', 'V_shared']) {
    const writes = store.rawEvents.filter(e => e.localAccessHints?.some(h => h.buffer === name && h.direction === 'write'));
    assert.equal(writes.length, 30);
    assert.ok(writes.every(e => e.localAccessHints[0].candidateOffsetsBytes.length === 3));
  }
});

test('opposite AIV bursts retain byte ownership after completion and on reverse seeks', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('profile.json'));
  const id = 'L1/P_shared';
  for (const [cycle, expected] of [[3440, 15192], [3584, 32768], [4300, 32768], [3440, 15192], [48, 0]]) {
    const replay = store.evaluateAtTime(cycle);
    const bank = replay.modStats.L1;
    const sizePerCell = 512 * 1024 / bank.addressSlots.length;
    const filled = bank.addressSlots.flat().filter(s => s.region.id === id && s.filled);
    assert.equal(Math.round(filled.reduce((sum, s) => sum + (s.end - s.start) * sizePerCell, 0)), expected);
    if (expected) assert.ok(bank.usedKiB >= bank.writtenKiB);
    if (cycle === 3584) {
      for (const s of filled) {
        const start = s.region.addressKiB[0] * 1024;
        const core = Math.floor((start - 0x38000) / 2048) % 2;
        assert.equal(s.state.irLine, core === 0 ? 1351 : 2519);
      }
    }
  }
  const clear = store.events.find(e => e.mnemonic === 'VF' &&
    e.localRanges?.some(r => r.bufId === 'UB0/O_ub' && r.direction === 'write'));
  assert.ok(clear);
  assert.equal(store.evaluateAtTime(clear.end).bufStates.get('UB0/O_ub').committedVersion, clear.version);
});

test('TileLang tensor replay preserves bank, direction, split and strided DMA geometry', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('profile.json'));
  const data = store.getMemoryDatasets('compact');
  const events = store.events.filter(e => !e.syncInstruction);
  assert.equal(events.length, 211);
  for (const e of events) {
    assert.ok(e.localAccessHints?.length);
    for (const h of e.localAccessHints) {
      const starts = accessSegments(h);
      assert.ok(starts.length);
      const regions = [...store.bufferMap.values()].filter(r => r.mem === h.mem &&
        (r.id === h.mem + '/' + h.buffer || r.id.startsWith(h.mem + '/' + h.buffer + '[')));
      const begin = Math.min(...regions.map(r => r.addressKiB[0])) * 1024;
      const end = Math.max(...regions.map(r => r.addressKiB[1])) * 1024;
      for (const start of starts) {
        assert.ok(start >= begin && start + (h.allocation?.bytes ?? h.accessBytes) <= end);
        assert.ok(data[h.mem].accessRanges.some(r => r.eventId === e.id && r.offsetBytes === start && r.hint === h));
      }
    }
    if (e.mnemonic === 'MOV_UB_TO_L1') {
      const dst = e.localAccessHints.find(h => h.mem === 'L1');
      const bank = e.localAccessHints.find(h => h.direction === 'read').mem;
      assert.deepEqual(e.routes, [bank.toLowerCase() + '_to_l1']);
      const base = bank === 'UB0' ? 0x38000 : 0x38800;
      assert.deepEqual(accessSegments(dst), Array.from({length: 8}, (_, i) => base + 4096 * i));
      assert.equal(dst.accessBytes, 2048);
    } else if (e.mnemonic === 'MOV_UB_TO_OUT_ALIGN_V2') {
      const [src] = e.localAccessHints;
      assert.deepEqual([src.buffer, src.offsetBytes, src.accessBytes], ['O_ub', 0x30200, 32768]);
      assert.deepEqual(e.routes, [src.mem.toLowerCase() + '_to_gm']);
    } else if (e.mnemonic === 'FIX_L0C_TO_UB') {
      assert.deepEqual(e.localAccessHints.filter(h => h.direction === 'write').map(h => [h.mem, h.accessBytes]),
        [['UB0', 32768], ['UB1', 32768]]);
    } else if (e.mnemonic === 'VF') {
      assert.ok(e.localAccessHints.every(h => h.scopeFootprint && h.accessBytes > 0));
      const nz = e.localAccessHints.find(h => h.buffer === 'P_nz_ub');
      if (nz) {
        assert.deepEqual([nz.direction, nz.burstCount, nz.accessBytes, nz.strideBytes], ['write', 8, 2048, 2080]);
        assert.deepEqual(nz.candidateOffsetsBytes, [0x28000, 0x2c100]);
      }
    }
  }
});

test('cycle 2767 separates the VF footprint from the simultaneous FixPipe UB write', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('profile.json'));
  const {UB1} = store.evaluateAtTime(2767).modStats;
  const scopes = UB1.activeAccessHints.filter(h => h.scopeFootprint);
  const direct = UB1.activeAccessHints.filter(h => !h.scopeFootprint);
  assert.equal(scopes.length, 12);
  assert.equal(new Set(scopes.map(h => h.buffer)).size, 7);
  assert.equal(scopes.filter(h => h.offsetBytes != null).length, 8);
  assert.deepEqual(direct.map(h => [h.buffer, h.direction, h.accessBytes]), [['S_ub', 'write', 32768]]);
  assert.match(moduleAccessLabel(UB1.activeAccessHints), /写入中.*VF 覆盖 7 个缓冲区/);
});

test('attention diagnosis preserves board scope and distinguishes WAIT duration from counter evidence', () => {
  const store = new TimelineStore(bundle);
  const before = diagnoseStage('_attn_fwd', bundle, store.tracks);
  const wait = before.findings.find(f => f.title.includes('同步等待'));
  assert.match(wait.evidence, /0x10d0f3fc/);
  assert.match(wait.evidence, /4445 cyc/);
  assert.match(before.observations.join(' '), /Block 0.*27.54%/);
  store.loadMode('step');
  assert.deepEqual(diagnoseStage('_attn_fwd', bundle, store.tracks), before);
  const other = { ...bundle, onChipPmu: {...bundle.onChipPmu, blockId: 999} };
  assert.doesNotMatch(diagnoseStage('other', other, store.tracks).observations.join(' '), /27.54%/);
});

test('diagnosis does not create timed hotspots from point traces or static IR', () => {
  const store = new TimelineStore(bundle);
  const point = {...bundle.simTrace[0], endCycle: 0, timestampOnly: true};
  for (const records of [[point], []]) {
    const r = diagnoseStage('point', {...bundle, simTrace: records, onChipPmu: undefined}, store.tracks);
    assert.deepEqual(r.findings.map(f => f.title), ['补充可验证的性能基线']);
    assert.doesNotMatch(r.observations.join(' '), /最长单条指令|板端总周期/);
    const md = diagnosticMarkdown('example', [r]);
    assert.match(md, /补充可验证的性能基线/);
    assert.doesNotMatch(md, /NaN|undefined/);
  }
});

test('bank conflicts suggest a layout experiment only for the reported PMU block', () => {
  const store = new TimelineStore(bundle);
  const pmu = {blockId: 1, pipeMetrics: [], totalCycles: 0, l2CacheHitRatePct: 0,
    resourceConflict: {0: {vector1: {aiv_vec_bank_cflt_ratio: 0.9}}, 1: {vector0: {aiv_vec_bankgroup_cflt_ratio: 0.1}}}};
  const r = diagnoseStage('bank', {...bundle, simTrace: [], onChipPmu: pmu}, store.tracks);
  assert.match(r.observations.join(' '), /总周期 0 cyc，L2 命中率 0%/);
  assert.equal(r.findings.length, 1);
  assert.match(r.findings[0].evidence, /Block 1.*vector0.*10%/);
});

test('captured zero-cycle instructions and timestamp-only records have pickable markers on separate rows', () => {
  const base = bundle.simTrace.find(r => r.pc === '0x10d0f0a8' && r.startCycle === 393);
  const records = [base, {...base, seq: base.seq + 1, timestampOnly: true}, {...base, seq: base.seq + 2, endCycle: 402}];
  const store = new TimelineStore(importCapture({simTrace: records}, bundle.socVersion).stages[0].profile);
  const lane = store.events[0].trackIdx;
  store.expandedTracks.add(lane);
  assert.equal(store.trackDepths[lane], 3);
  for (const event of store.events) {
    assert.equal(store.hitTest(lane, 393.4, event.subrow, 0.8), event);
    assert.equal(store.isCycleMarker(event), event.cycleEnd === 393);
  }
  assert.equal(store.events.filter(e => e.timestampOnly).length, 1);
  assert.equal(store.hasTimedWindow, true);
  store.loadMode('step');
  assert.equal(store.hasTimedWindow, false);
  assert.ok(store.events.every(e => !store.isCycleMarker(e)));
});

test('imported clock and time display use valid profile or PMU evidence', () => {
  for (const [top, board, expected] of [[2.5, 1.8, 2.5], [0, 1.85, 1.85], [undefined, -2, undefined]]) {
    const data = {simTrace: bundle.simTrace.slice(0, 1), freqGHz: top, onChipPmu: {freqGHz: board, pipeMetrics: []}};
    const profile = importCapture(data, bundle.socVersion).stages[0].profile;
    assert.equal(profile.freqGHz, expected);
    const display = createTimeDisplay('cycle', profile.freqGHz, true);
    assert.equal(display.unit, expected ? 'µs' : 'cyc');
    assert.equal(display.format(expected ? expected * 1000 : 1800), expected ? '1' : '1800');
  }
});

test('step windows have no physical utilization and can still show independent board counters', () => {
  const store = new TimelineStore(CANN_DATASET_PRESETS.sim_full);
  assert.equal(store.hasTimedWindow, true);
  store.loadMode('step');
  assert.equal(store.hasTimedWindow, false);
  store.loadArtifactBundle({...store.bundle, onChipPmu: bundle.onChipPmu}, {preferredMode: 'step'});
  assert.equal(computeWindowHeatmap(store, 1, 8, 'range').windowSource, 'pmu');
});

test('folded selections resolve only to their original trace members on the same lane', () => {
  const base = {coreId: 'AIC-0', pipe: 'Scalar', mnemonic: 'MOV', waitCycle: 0};
  const rec = (seq, pc, startCycle) => ({...base, seq, pc, startCycle, endCycle: startCycle + 2});
  const simTrace = [rec(10, '0x10', 5), {...rec(11, '0x10', 7), coreId: 'AIV-0'}, rec(12, '0x14', 9)];
  const pcToIrMap = simTrace.map(e => ({...e, irLine: 1, opSymbol: 'op'}));
  const profile = importCapture({simTrace, compilerDump: {pcToIrMap, irTextLines: ['op']}}, bundle.socVersion).stages[0].profile;
  const store = new TimelineStore(profile);
  const folded = store.events.find(e => e.microOpCount === 2);
  assert.deepEqual(folded.foldedSequences, [10, 12]);
  store.setFoldMicroOps(false);
  const last = store.correspondingEvent(folded, 10);
  assert.equal(last.rawSeqRange[0], 12);
  store.setFoldMicroOps(true);
  assert.deepEqual(store.correspondingEvent(last, 10).foldedSequences, [10, 12]);
});

test('partially symbolized captures load and malformed stages are rejected before switching', () => {
  const profile = {simTrace: bundle.simTrace.slice(0, 3), compilerDump: {irTextLines: ['func @partial']}};
  const capture = importCapture(profile, bundle.socVersion);
  const store = new TimelineStore(capture.stages[0].profile);
  assert.equal(store.irLines.length, 1);
  assert.equal(store.audit.capabilities.hasStaticMemoryPlan, false);
  for (const invalid of [{simTrace: [null]}, {compilerDump: {pcToIrMap: [{}]}},
    {simTrace: [{...bundle.simTrace[0], memoryOperands: {writes: []}}]},
    {onChipPmu: {pipeMetrics: {}}}, {onChipPmu: {resourceConflict: {0: {vector0: null}}}}]) {
    assert.throws(() => importCapture({stages: [{id: 'ok', profile}, {id: 'bad', profile: invalid}]}, ''), /bad/);
  }
});

test('simulated bottlenecks include Scalar from every subcore and clear the navigation target in idle windows', () => {
  for (const [coreId, lane] of [['AIC-0', 0], ['AIV-0', 5], ['AIV-1', 10]]) {
    const simTrace = [{...bundle.simTrace[0], coreId, pipe: 'Scalar', mnemonic: 'MOV',
      startCycle: 5, endCycle: 25, waitCycle: 0, syncOp: undefined}];
    const store = new TimelineStore(importCapture({simTrace}, bundle.socVersion).stages[0].profile);
    const busy = computeWindowHeatmap(store, 8, 20, 'range');
    assert.equal(busy.bottleneckTarget?.trackIdx, lane);
    assert.equal(busy.peakCompute?.pct, 100);
    assert.equal(computeWindowHeatmap(store, 26, 30, 'range').bottleneckTarget, null);
  }
});

test('attention L1 and L0 playback counters follow the live byte ranges during DMA', () => {
  const store = new TimelineStore(bundle);
  for (const [bank, tick, bytes] of [['L1', 521, 446], ['L0A', 912, 2570], ['L0B', 1172, 348], ['L0C', 1465, 1319]]) {
    const stat = store.evaluateAtTime(tick).modStats[bank];
    assert.equal(stat.writtenKiB * 1024, bytes);
    const ranges = stat.addressSlots.flat().filter(p => p.filled || p.readOnly);
    const m = store.hardwareProfile.memModules[bank];
    const occupied = ranges.reduce((n, p) => n + (p.end - p.start) * m.capKiB / (m.rows * m.cols), 0);
    assert.ok(Math.abs(store.occupancy[bank].at(tick) - occupied) < 1e-9);
    assert.equal(store.occupancy[bank].at(tick), stat.usedKiB);
  }
});

test('a custom static PC map does not imply eight executed iterations or a sample sync schedule', () => {
  const symbols = ['LD_GM_A', 'L0A', 'SYNC_SET'];
  const compilerDump = {irTextLines: symbols, pcToIrMap: symbols.map((opSymbol, i) => ({
    opSymbol, coreId: 'AIC-0', pipe: 'MTE2', pc: '0x' + (4 * i).toString(16), irLine: i + 1,
  }))};
  const store = new TimelineStore(importCapture({compilerDump}, bundle.socVersion).stages[0].profile);
  assert.equal(store.mode, 'step');
  assert.equal(store.events.length, symbols.length);
  assert.equal(store.edges.length, 0);
  assert.equal(store.audit.inferredIterations, 0);
});

test('a compiler buffer name does not widen a strided operand into its unused bytes', () => {
  const regions = new Map([['L1/P', {id: 'L1/P', mem: 'L1', addressKiB: [0, 16 / 1024]}]]);
  const event = (id, direction, spans) => ({
    id, start: id, end: id + 1, pipe: 'MTE1',
    memoryOperands: {reads: direction === 'read' ? ['L1/P'] : [], writes: direction === 'write' ? ['L1/P'] : []},
    localRanges: spans.map(([start, end]) => ({bufId: 'L1/P', direction, start, end})),
  });
  const write = event(1, 'write', [[0, 4], [8, 12]]);
  const read = event(4, 'read', [[8, 12]]);
  const lives = addressLifetimes([write, read], regions, 10);
  assert.deepEqual(lives.map(l => [l.region.addressKiB.map(k => k * 1024), l.start, l.end, l.readers.length]),
    [[[0, 4], 1, 2, 0], [[8, 12], 1, 5, 1]]);
  assert.deepEqual(lives.map(l => l.writePart), [{offset: 0, length: 4, total: 8}, {offset: 4, length: 4, total: 8}]);
});

test('physical buffer reuse keeps one residence across overlapping writes and reports a distinct overlapping owner', () => {
  const alloc = (id, bufId, lo, hi, birth, death) => ({id, bufId, tensorName: bufId, kind: 'tensor',
    addrStartKiB: lo / 1024, addrEndKiB: hi / 1024, birth, death});
  const records = [
    alloc('a1', 'A', 0, 16, 0, 5), alloc('a2', 'A', 0, 16, 3, 12), alloc('a3', 'A', 0, 16, 4, 7),
    alloc('b', 'B', 15, 20, 6, 8), alloc('adjacent', 'C', 20, 24, 6, 8),
    alloc('after', 'D', 0, 16, 12, 13), alloc('a4', 'A', 0, 16, 13, 15),
  ];
  const d = analyzeSingleBuffer('UB0', records, [], 15, 256, 'physical-buffer');
  assert.deepEqual(d.conflicts.map(c => [c.allocAId, c.allocBId, c.tStart, c.tEnd, c.overlapKiB * 1024]),
    [['a2', 'b', 6, 8, 1]]);
  assert.deepEqual(records.filter(a => a.hasConflict).map(a => a.id), ['a2', 'a3', 'b']);
  assert.equal(d.stats.minReuseGap, 1);
  assert.equal(records.find(a => a.id === 'a4').prevAllocId, 'a2');
  const versions = analyzeSingleBuffer('UB0', records, [], 15, 256, 'logical-version');
  assert.ok(versions.conflicts.some(c => c.allocAId === 'a1' && c.allocBId === 'a2'));
});

test('950 original capture has no overlapping distinct buffer allocations in any on-chip bank', archiveOnly, () => {
  const store = new TimelineStore(tileLangCapture('profile.json'));
  assert.equal(store.events.length, 872);
  for (const dataset of Object.values(store.getMemoryDatasets('compact'))) {
    assert.ok(dataset.accessRanges.length > 0, dataset.memId);
    if (dataset.memId === 'L0C') assert.equal(dataset.allocations.length, 0); // Only candidate slots in this run.
    else assert.ok(dataset.allocations.length > 0, dataset.memId);
    assert.equal(dataset.conflicts.length, 0, dataset.memId);
    assert.ok(dataset.stats.minReuseGap === null || dataset.stats.minReuseGap >= 0, dataset.memId);
  }
});

test('memory overview measures simultaneous peaks and preserves single-byte conflicts and gaps', () => {
  const region = (bufId, lo, hi, birth, death) => ({bufId, id: bufId, kind: 'tensor', birth, death,
    addrStartKiB: lo / 1024, addrEndKiB: hi / 1024, consumerEventIds: []});
  const a = analyzeSingleBuffer('UB0', [region('a', 0, 9, 0, 1), region('b', 8, 12, 0, 1),
    region('c', 13, 16, 0, 1)], [], 2, 192);
  assert.equal(a.conflicts[0].overlapKiB * 1024, 1);
  assert.equal(a.stats.peakUsedKiB * 1024, 15);
  const b = analyzeSingleBuffer('UB1', [region('other', 0, 64, 1, 2)], [], 2, 192);
  assert.equal(combinedMemoryPeaks([a, b]).peakWatermarkKiB * 1024, 64);
});

test('interleaved GM tiles advance by payload bytes while leaving inter-row gaps untouched', () => {
  const baseAddress = 0x1134a800;
  const tensor = {baseAddress, sizeKiB: 31.625, name: 'out', stream: 'Out'};
  const dma = (offset, start, end) => ({start, end, gmTensor: tensor,
    gmAccess: {address: baseAddress + offset, direction: 'write', bytes: 4096, rowBytes: 64, rowStrideBytes: 512}});
  const bursts = indexGmTransfers([dma(64, 4113, 4578), dma(0, 4476, 4943)], [tensor], () => 0);
  for (const [t, bytes] of [[4113, 0], [4751, 6507], [4943, 8192], [4751, 6507]]) {
    const state = evaluateGmTransfers(bursts, t).get(tensor);
    assert.equal(state.writeBytes, bytes);
    assert.equal(state.coveredBytes, bytes);
    assert.ok(state.covered.every(([a, b]) => a % 512 < 128 && (b - 1) % 512 < 128 && b - a <= 128));
  }
});

test('UB tensor occupancy uses observed banks and counts physical aliases once', () => {
  const allocations = [
    {offsetBytes: 2048, sizeBytes: 4096, names: ['input']},
    {offsetBytes: 6144, sizeBytes: 4096, names: ['output', 'alias']},
    {offsetBytes: 12288, sizeBytes: 4096, names: ['output', 'alias']},
  ];
  const read = offsetBytes => ({mem: 'UB1', direction: 'read', offsetBytes});
  const events = [{start: 10, end: 20, stream: 'Tmp', localAccessHints: [read(5056), read(9088), read(9152)]}];
  const result = ubTensorLifetimes({kernelName: 'k', compilerDump: {ubTensorPlan: {kernel: 'k', allocations}}},
    events, new Map(), {UB0: {capKiB: 192}, UB1: {capKiB: 192}}, () => 2);
  assert.equal(result.UB0.length, 0);
  assert.deepEqual(result.UB1.map(a => [a.offsetBytes, a.sizeBytes, a.start, a.end]),
    [[2048, 4096, 12, 20], [6144, 4096, 12, 20]]);
});

test('address-only vector accesses follow execution without fabricating occupied bytes', () => {
  const mask = {mem: 'UB1', direction: 'read', offsetBytes: 16};
  const accesses = [
    {mem: 'UB1', direction: 'write', offsetBytes: 0x23c0},
    {mem: 'UB1', direction: 'read', offsetBytes: 0x2380},
    {mem: 'UB1', direction: 'read', offsetBytes: 0x13c0},
  ];
  const vector = {coreId: 'AIV-1', pipe: 'Vector', traceLane: 'VECTOR', waitCycle: 0};
  const store = new TimelineStore({...bundle, compilerDump: undefined, simTrace: [
    {...vector, seq: 1, pc: '0x10', mnemonic: 'MOVEMASK', startCycle: 3647, endCycle: 3663, localAccessHints: [mask]},
    {...vector, seq: 2, pc: '0x14', mnemonic: 'VADD', startCycle: 3648, endCycle: 3670, localAccessHints: accesses},
  ]});
  for (const [t, expected] of [[3647, []], [3659, accesses], [3670, []], [3659, accesses]]) {
    const {UB0, UB1} = store.evaluateAtTime(t).modStats;
    assert.deepEqual(UB1.activeAccessHints ?? [], expected);
    assert.equal(UB0.activeAccessHints, undefined);
    assert.equal(UB1.writtenKiB, 0);
  }
  assert.deepEqual(store.events.find(ev => ev.mnemonic === 'MOVEMASK').routes, []);
  assert.deepEqual(store.events.find(ev => ev.mnemonic === 'VADD').routes, ['ub1_to_vec1', 'vec1_to_ub1']);
});

test('register writes and pipe barriers keep their lane without driving DMA or consuming tensor operands', () => {
  const coreId = 'AIV-1';
  const pipe = 'MTE2';
  const rec = (seq, mnemonic, startCycle, endCycle) => ({seq, coreId, pipe, traceLane: pipe, mnemonic,
    pc: '0x' + seq, startCycle, endCycle, waitCycle: 0});
  const simTrace = [rec(1, 'MOV_SPR_XN', 3560, 3564), rec(2, 'MOV_SRC_TO_DST_ALIGN', 3565, 3575),
    rec(3, 'BAR', 3576, 3578)];
  const bufId = 'UB1/tile';
  const compilerDump = {irFileName: 'kernel.mlir', irTextLines: ['load'], memoryPlan: [
    {bufId, mem: 'UB1', offsetKiB: 0, sizeKiB: 1, stream: 'Tmp'}],
    pcToIrMap: simTrace.map(r => ({coreId, pipe, pc: r.pc, irLine: 1, opSymbol: 'load', dstBufId: bufId, transferKiB: 1}))};
  const store = new TimelineStore({...bundle, id: 'custom', kernelName: 'k', onChipPmu: undefined, compilerDump, simTrace});
  for (const fold of [true, false]) {
    store.setFoldMicroOps(fold);
    const [reg, dma, barrier] = store.events;
    assert.deepEqual([reg.start, reg.end, reg.trackIdx, reg.irLine, reg.controlOperation], [3560, 3564, 11, 1, '写特殊寄存器']);
    for (const e of [reg, barrier]) {
      assert.deepEqual(e.routes, []);
      assert.equal(e.dstBuf, undefined);
      assert.equal(e.transferKiB, undefined);
      assert.equal(e.stream, 'Scalar');
    }
    assert.equal(dma.dstBuf, bufId);
    assert.deepEqual(dma.routes, ['gm_to_ub1']);
    const at = t => store.evaluateAtTime(t);
    assert.equal(at(3562).modStats.UB1.writtenKiB, 0);
    assert.equal(at(3570).modStats.UB1.writtenKiB, 0.5);
    assert.equal(computeWindowHeatmap(store, 3560, 3564, 'range').busStats.gm_to_ub1.dutyPct, 0);
  }
});

test('UB colors persist across waits and writeback while DMA tooltips follow the active subrange', () => {
  const memoryPlan = ['UB0', 'UB1'].flatMap(mem => [
    {mem, bufId: mem + '/burst', offsetKiB: 0.25, sizeKiB: 0.5, stream: 'Tmp'},
    {mem, bufId: mem + '/alias', offsetKiB: 0, sizeKiB: 1, stream: 'Tmp'},
  ]);
  const tensor = {name: 'output', sizeKiB: 1, baseAddress: 0x1000, stream: 'Out'};
  const dma = {coreId: 'AIV-1', pipe: 'MTE3', traceLane: 'MTE3', mnemonic: 'MOV_SRC_TO_DST_ALIGN',
    pc: '0x14', seq: 2, startCycle: 20, endCycle: 40, waitCycle: 0,
    gmAccess: {direction: 'write', address: 0x1040, bytes: 512}, memoryOperands: {reads: ['UB1/burst'], writes: []}};
  const store = new TimelineStore({...bundle, id: 'custom', kernelName: 'k', simTrace: [
    {coreId: 'AIV-1', pipe: 'Vector', traceLane: 'VECTOR', mnemonic: 'VADD', seq: 1, pc: '0x10',
      startCycle: 5, endCycle: 15, waitCycle: 0, localAccessHints: [{mem: 'UB1', offsetBytes: 256, direction: 'write'}]}, dma],
    compilerDump: {memoryPlan, pcToIrMap: [], irTextLines: [], gmAllocations: {GM_Out: {title: 'GM', allocations: [tensor]}},
      ubTensorPlan: {kernel: 'k', allocations: [{offsetBytes: 0, sizeBytes: 1024, names: ['tile']}]}}});
  for (const [t, active] of [[19, false], [20, true], [39, true], [40, false], [25, true], [10, false]]) {
    const {UB0, UB1} = store.evaluateAtTime(t).modStats;
    const spans = UB1.addressSlots[0].filter(s => s.dma);
    assert.deepEqual(spans.map(s => [s.start, s.end, s.dma.gmTensor.stream, s.filled]), active ? [[0.25, 0.75, 'Out', false]] : []);
    assert.equal(UB0.addressSlots.flat().some(s => s.dma), false);
    assert.equal(UB1.writtenKiB, 0);
    if (UB1.liveTensors.length) {
      assert.equal(UB1.liveTensors[0].sizeBytes, 1024);
      assert.equal(tensorColorAt(UB1.liveTensors[0], 256), 'Out');
      assert.equal(tensorColorAt(UB1.liveTensors[0], 0), 'Tmp');
    }
  }
});

test('a register-only result replaces the solid input hue before, during and after a DMA', () => {
  const tile = 'UB0/tile', addr = 256, bytes = 1536;
  const op = (seq, pipe, mnemonic, startCycle, endCycle, fields) => ({
    seq, coreId: 'AIV-0', pipe, mnemonic, traceLane: pipe.toUpperCase(), pc: '0x' + seq,
    startCycle, endCycle, waitCycle: 0, ...fields,
  });
  const dma = (direction, address) => ({direction, address, bytes});
  const hints = ['read', 'write'].map(direction => ({mem: 'UB0', offsetBytes: addr, direction}));
  const allocation = (name, stream, baseAddress) => ({name, stream, baseAddress, sizeKiB: bytes / 1024});
  const store = new TimelineStore({...bundle, id: 'custom', kernelName: 'in_place', simTrace: [
    op(1, 'MTE2', 'MOV_SRC_TO_DST_ALIGN', 10, 20, {gmAccess: dma('read', 4096), memoryOperands: {reads: [], writes: [tile]}}),
    op(2, 'Vector', 'VADD', 30, 40, {localAccessHints: hints}),
    op(3, 'MTE3', 'MOV_SRC_TO_DST_ALIGN', 50, 60, {gmAccess: dma('write', 8192), memoryOperands: {reads: [tile], writes: []}}),
  ], compilerDump: {pcToIrMap: [], irTextLines: [],
    memoryPlan: [{bufId: tile, mem: 'UB0', offsetKiB: addr / 1024, sizeKiB: bytes / 1024, stream: 'A'}],
    gmAllocations: {GM_A: {title: 'inputs', allocations: [allocation('input', 'A', 4096)]},
      GM_Out: {title: 'outputs', allocations: [allocation('output', 'Out', 8192)]}},
    ubTensorPlan: {kernel: 'in_place', allocations: [{names: ['accumulator'], offsetBytes: addr, sizeBytes: bytes}]},
  }});
  for (const t of [20, 39, 40, 49, 50, 55, 59, 61, 55, 39]) {
    const frame = store.evaluateAtTime(t);
    const hue = t < 40 ? 'A' : 'Out';
    if (t < 60) {
      const ub = frame.modStats.UB0;
      const solid = ub.addressSlots.flat().filter(s => s.filled);
      assert.deepEqual(solid.map(s => [s.start, s.end, s.region.stream]), [[0.25, 1, hue], [0, 0.75, hue]]);
      assert.equal(ub.writtenKiB * 1024, bytes);
      assert.deepEqual(ub.liveTensors[0].colors, [{lo: addr, hi: addr + bytes, stream: hue}]);
    }
    const out = store.events.find(e => e.gmAccess?.direction === 'write');
    if (t >= out.start) {
      assert.equal(transferColor(out, out.routes, store.hardwareProfile), STREAM_COLORS.Out.hex);
      const state = frame.gmTransfers.get(out.gmTensor);
      const moved = Math.floor(bytes * Math.min(1, (t - out.start) / (out.end - out.start)));
      assert.equal(state.writeBytes, moved);
      if (moved) assert.deepEqual(state.colors, [{lo: 0, hi: moved, stream: 'Out'}]);
    }
  }
});

const gdnPackage = JSON.parse(readFileSync(new URL('../examples/gdn2/profile.json', import.meta.url), 'utf8'));

function gdnProfile(id) {
  return structuredClone(gdnPackage.stages.find(stage => stage.id === id).profile);
}

test('all GDN2 stages agree on the solid UB bytes at instruction boundaries and backward seeks',
  () => {
    const batch = gdnPackage;
    assert.equal(batch.stages.length, 8);
    let checked = 0;
    for (const {id, profile} of batch.stages) {
      const store = new TimelineStore(profile);
      for (const e of store.events.filter(e => e.pipe === 'Vector' && e.cycleEnd > e.cycleStart)) {
        const dst = e.localAccessHints?.find(h => h.direction === 'write');
        if (!dst) continue;
        const size = dst.bytes ?? e.inferredUbBytes?.write;
        assert.ok(size > 0 && dst.offsetBytes + size <= store.hardwareProfile.memModules[dst.mem].capKiB * 1024, id + '/' + e.pc);
        checked++;
      }
      if (id === 'gdn2_diag_solve') for (const unit of ['Vec0','Vec1']) {
        const short = store.events.filter(e => e.computeUnit === unit && e.pc === '0x10ddd860');
        assert.deepEqual(short.map(e => e.localAccessHints.find(h => h.direction === 'write').bytes),
          [8, 12, 16, 20, 24, 28, 36, 40, 44, 48, 52, 56, 60]);
      }
      const writes = store.events.filter(e => e.localAccessHints?.some(h => h.direction === 'write' && h.bytes));
      assert.ok(writes.length, id);
      const times = new Set([0, store.maxTime]);
      for (const e of writes.filter((_, i) => i % Math.ceil(writes.length / 12) === 0)) {
        times.add(e.start).add((e.start + e.end) / 2).add(e.end);
      }
      for (const t of [...times].reverse()) {
        const frame = store.evaluateAtTime(t);
        for (const mem of ['UB0', 'UB1']) {
          const bank = frame.modStats[mem];
          const bytesPerCell = store.hardwareProfile.memModules[mem].capKiB * 1024 / bank.addressSlots.length;
          const solid = bank.addressSlots.flat().filter(r => r.filled).reduce((n,r) => n + (r.end-r.start)*bytesPerCell, 0);
          const inspector = [...frame.bufStates.values()].filter(s => s.buf.mem === mem)
            .flatMap(s => s.physicalBands ?? []).filter(b => b.filled).reduce((n,b) => n+b.bytes, 0);
          assert.equal(inspector, solid, id + '/' + mem + '/' + t);
          assert.equal(solid, bank.writtenKiB * 1024);
          assert.equal(bank.usedKiB, store.occupancy[mem].at(t));
          if (solid) assert.ok(solid <= bank.usedKiB * 1024);
        }
      }
    }
    assert.equal(checked, 1486);
  });

test('grouped GDN2 UB fill agrees with per-operand widths, live slots and backward seeks', () => {
  const profile = gdnProfile('gdn2_intra_grouped');
  const store = new TimelineStore(profile);
  for (const n of [0, 1]) {
    const bank = 'UB' + n, unit = 'Vec' + n;
    const frame = store.evaluateAtTime(9271), stat = frame.modStats[bank];
    const slots = stat.addressSlots.flat();
    const slotSize = store.hardwareProfile.memModules[bank].capKiB * 1024 / stat.addressSlots.length;
    const filled = slots.filter(s => s.filled).reduce((v,s) => v + (s.end - s.start) * slotSize, 0);
    assert.equal(filled, n === 0 ? 14529 : 14519);
    assert.equal(filled, stat.writtenKiB * 1024);
    assert.equal(filled, [...frame.bufStates.values()].filter(s => s.buf.mem === bank)
      .flatMap(s => s.physicalBands ?? []).reduce((v,b) => v + (b.filled ? b.bytes : 0), 0));
    const event = op => store.events.find(e => e.computeUnit === unit && e.mnemonic === op);
    assert.deepEqual(event('MOVEV').routes, ['vec' + n + '_to_ub' + n]);
    assert.deepEqual(event('VCONV').inferredUbBytes, {read: 1024, write: 2048});
    const sub = event('VSUB');
    assert.deepEqual(sub.inferredUbBytes.readAt, {0x1a20: 2048, 0x2fe0: 256});
    for (const [progress, bytes] of [[0,0], [0.5,1024], [1,2048], [0.5,1024]]) {
      const f = store.evaluateAtTime(sub.start + (sub.end - sub.start) * progress);
      const bands = f.bufStates.get(bank + '/0x30e0+2048').physicalBands;
      assert.equal(bands.filter(b => b.filled).reduce((v,b) => v + b.bytes, 0), bytes);
    }
    assert.deepEqual(event('VCADD').inferredUbBytes, {read: 2048, write: 32});
    assert.equal(event('VCMPV').localAccessHints.find(h => h.direction === 'write').bytes, 8);
    assert.ok(frame.bufStates.get(bank + '/0x41a0+1').physicalBands.every(b => b.filled));
  }
});

test('cumsum UB slots and inspector rows share the incoming tensor hue and byte counts', () => {
  const store = new TimelineStore(gdnProfile('gdn2_cumsum'));
  const id = 'UB0/0x0+2048';
  const dma = store.events.find(e => e.dstBuf === id);
  const hue = dma.copyColors[0].stream;
  for (const [t, written] of [[dma.start, 0], [2195.6, 961], [2196, 962], [dma.end, 2048], [dma.end + 1, 2048], [2195.6, 961]]) {
    const frame = store.evaluateAtTime(t);
    const ub = frame.modStats.UB0;
    const bands = frame.bufStates.get(id).physicalBands;
    assert.equal(ub.usedKiB, 2);
    assert.equal(ub.writtenKiB * 1024, written);
    assert.deepEqual(bands, [
      {offsetBytes: 0, bytes: written, stream: hue, filled: true},
      {offsetBytes: written, bytes: 2048 - written, stream: hue, filled: false},
    ].filter(b => b.bytes));
    const slots = ub.addressSlots.flat().filter(s => s.region.id === id);
    assert.ok(slots.every(s => s.region.stream === hue && (s.filled || s.tensorReserved)));
    assert.equal(slots.filter(s => s.filled).reduce((n, s) => n + (s.end - s.start) * 1024, 0), written);
  }
  const later = store.evaluateAtTime(3596);
  const inferred = later.bufStates.get('UB0/0x800+4096').physicalBands;
  assert.equal(inferred.reduce((sum, b) => sum + b.bytes, 0), 4096);
  assert.ok(inferred.every(b => b.filled && b.stream === later.modStats.UB0.liveTensors.find(a => a.offsetBytes === 2048).colors[0].stream));
});

test('UB conversion, copy and scan fill successive bytes during each instruction on the executing subcore', () => {
  const profile = gdnProfile('gdn2_cumsum');
  const store = new TimelineStore(profile), src = 'UB1/0x800+4096', dst = 'UB1/0x1800+4096';
  for (const [t, converted, prefix] of [[2442, 0, 0], [2443, 113, 0], [2451, 1024, 0], [2460, 2048, 0],
    [2477, 3982, 0], [2478, 4096, 0], [2479, 4096, 0], [2484, 4096, 20], [2495, 4096, 64], [2497, 4096, 64],
    [2936, 4096, 1189], [2944, 4096, 1213], [2945, 4096, 1216], [4071, 0, 4096], [2936, 4096, 1189], [2443, 113, 0]]) {
    const frame = store.evaluateAtTime(t), ub = frame.modStats.UB1;
    const slotBytes = store.hardwareProfile.memModules.UB1.capKiB * 1024 / ub.addressSlots.length;
    for (const [id, bytes] of [[src, converted], [dst, prefix]]) {
      const slots = ub.addressSlots.flat().filter(s => s.region.id === id && s.filled);
      const bands = frame.bufStates.get(id)?.physicalBands ?? [];
      assert.equal(slots.reduce((n, s) => n + (s.end - s.start) * slotBytes, 0), bytes);
      assert.equal(bands.reduce((n, b) => n + (b.filled ? b.bytes : 0), 0), bytes);
    }
    if (t === 2443) {
      const slots = ub.addressSlots.flat().filter(s => s.region.id === src && s.filled);
      assert.deepEqual(slots.map(s => [s.start, s.end]), [[0, 113 / slotBytes]]);
    }
    if (t === 2936) {
      assert.equal(ub.usedKiB, 8);
      assert.equal(ub.writtenKiB * 1024, 5285);
      const inputHue = frame.bufStates.get(src).physicalBands[0].stream;
      const [copied, added, pending] = frame.bufStates.get(dst).physicalBands;
      assert.equal(copied.stream, inputHue);
      assert.notEqual(added.stream, inputHue);
      assert.equal(pending.stream, added.stream);
      assert.deepEqual([copied.bytes, added.bytes, pending.bytes], [64, 1125, 2907]);
    }
  }
  assert.equal(store.evaluateAtTime(2478).bufStates.has('UB0/0x800+4096'), false);
  // Legacy traces contain only register addresses. An incomplete scan cannot establish their widths.
  const incomplete = profile.simTrace.filter(e => !(e.coreId === 'AIV-1' && e.mnemonic === 'VADD' && e.startCycle === 2923))
    .map(e => ({...e, localAccessHints: e.localAccessHints?.map(({bytes, ...address}) => address)}));
  const partial = new TimelineStore({...profile, simTrace: incomplete}).evaluateAtTime(2936);
  assert.equal(partial.modStats.UB1.writtenKiB, 4);
  assert.ok(partial.bufStates.get(dst).physicalBands.every(b => !b.filled));

  const withWait = new TimelineStore({...profile, simTrace: profile.simTrace.map(e =>
    e.coreId === 'AIV-1' && ['VADD', 'VCONV'].includes(e.mnemonic) ? {...e, waitCycle: 4} : e)});
  for (const [id, t, expected] of [[src, 2445, 0], [src, 2446, 0], [src, 2462, 2048],
    [src, 2478, 4096], [dst, 2501, 64], [dst, 2511, 96], [dst, 2520, 128]]) {
    const bands = withWait.evaluateAtTime(t).bufStates.get(id)?.physicalBands ?? [];
    assert.equal(bands.reduce((n, b) => n + (b.filled ? b.bytes : 0), 0), expected);
  }
});

test('UB legend and curve include live compiler tensors and count overlapping DMA bytes once', () => {
  const store = new TimelineStore(gdnProfile('gdn2_cumsum'));
  for (const [t, ub0, ub1] of [[1800, 2, 2], [3596, 8, 8], [4100, 8, 4], [4982, 0, 0], [3596, 8, 8]]) {
    const {modStats} = store.evaluateAtTime(t);
    for (const [bank, expected] of [['UB0', ub0], ['UB1', ub1]]) {
      const stat = modStats[bank];
      assert.equal(stat.usedKiB, expected);
      assert.equal(store.occupancy[bank].at(t), expected);
      const series = store.occupancy[bank].curve;
      const left = series.filter(p => p.t <= t).at(-1);
      const right = series.find(p => p.t >= t);
      const y = left.t === right.t ? left.val : left.val + (right.val - left.val) * (t - left.t) / (right.t - left.t);
      assert.equal(y, expected);
      if (t === 1800) assert.ok(stat.writtenKiB > 0 && stat.writtenKiB < expected);
      if (t === 3596) {
        const dataset = store.getMemoryDatasets('compact')[bank];
        const allocations = dataset.allocations.filter(a => a.kind === 'inferred' && a.birth <= t && t < a.death);
        assert.equal(allocations.reduce((sum, a) => sum + a.sizeKiB, 0), 8);
        assert.equal(dataset.watermarkCurve.filter(p => p.t <= t).at(-1).usedKiB, 8);
      }
    }
  }
});

function checkL1Copy(store, ev, tick, role) {
  const frame = store.evaluateAtTime(tick);
  const src = store.bufferMap.get(ev.srcBuf), dst = store.bufferMap.get(ev.dstBuf);
  assert.equal(src.mem, 'L1');
  assert.ok(['L0A', 'L0B'].includes(dst.mem));
  const srcColor = ev.readStreams[src.id];
  assert.equal(streamColor(srcColor).name, role);
  assert.equal(ev.writeStreams[dst.id], srcColor);
  assert.equal(transferColor(ev, ev.routes, store.hardwareProfile), streamColor(srcColor).hex);
  for (const buf of [src, dst]) {
    const parts = frame.modStats[buf.mem].addressSlots.flat().filter(s => s.region.id === buf.id && s.filled);
    assert.ok(parts.length, buf.id + ' at ' + tick);
    assert.ok(parts.every(s => s.region.stream === srcColor));
  }
}

test('GM, L1 and both L0 operands carry Q, K, P and V through slot reuse', () => {
  const store = new TimelineStore(bundle);
  const copies = store.events.filter(e => e.trackIdx === 2 && e.srcBuf && e.dstBuf);
  const roles = ['Q', 'K', 'P', 'V'];
  assert.equal(copies.length, roles.length);
  for (const i of [0, 1, 2, 3, 0]) {
    const ev = copies[i];
    const load = store.events.find(e => e.dstBuf === ev.srcBuf && e.gmAccess?.direction === 'read');
    assert.equal(load.gmTensor.name, roles[i]);
    assert.equal(load.gmTensor.stream, ev.readStreams[ev.srcBuf]);
    checkL1Copy(store, ev, (ev.start + ev.end) / 2, roles[i]);
  }
});

test('anonymous GM workspaces preserve distinct SSA results through L1 to L0', () => {
  const store = new TimelineStore(gdnProfile('gdn2_inter_products'));
  for (const tick of [3480, 3880, 3480]) {
    const copies = store.evaluateAtTime(tick).activeEvents.map(a => a.ev).filter(e => e.pipe === 'MTE1');
    assert.equal(copies.length, 2);
    for (const ev of copies) {
      const role = ev.routes.includes('l1_to_l0b') ? '乘积 %58' : tick === 3480 ? '乘积 %60' : '乘积 %63';
      checkL1Copy(store, ev, tick, role);
      const load = store.events.find(e => e.dstBuf === ev.srcBuf && e.gmAccess?.direction === 'read');
      const write = store.events.find(e => e.gmAccess?.direction === 'write' && e.gmAccess.address === load.gmAccess.address);
      assert.equal(write.stream, load.stream);
      assert.equal(load.stream, ev.stream);
    }
  }
});
test('UB identifies the converted input and prefix sum, including the copied first row', () => {
  const store = new TimelineStore(gdnProfile('gdn2_cumsum'));
  const input = store.events.find(e => e.mnemonic === 'VCONV').stream;
  const sum = store.events.find(e => e.mnemonic === 'VADD').stream;
  assert.ok(input && sum);
  assert.notEqual(streamColor(input).hex, streamColor(sum).hex);
  const initialCopy = store.events.find(e => e.mnemonic === 'MOV_UB_TO_UB');
  assert.equal(initialCopy.stream, input);
  for (const t of [3596, 3750, 3596]) {
    const {modStats} = store.evaluateAtTime(t);
    for (const bank of [modStats.UB0, modStats.UB1]) {
      const converted = bank.liveTensors.find(a => a.offsetBytes === 2048);
      const partial = bank.liveTensors.find(a => a.offsetBytes === 6144);
      assert.equal(tensorColorAt(converted, 2048), input);
      assert.equal(tensorColorAt(partial, 6144), input);
      assert.equal(tensorColorAt(partial, 6208), sum);
    }
  }
  for (const mode of ['step', 'cycle']) {
    store.loadMode(mode);
    assert.equal(streamColor(store.events.find(e => e.mnemonic === 'VCONV').stream).name, '浮点升精度 %59');
    assert.equal(streamColor(store.events.find(e => e.mnemonic === 'VADD').stream).name, '前缀和 %60');
  }
});

test('cumsum scalar multiplication recolors only the processed UB bytes on each AIV', () => {
  const profile = gdnProfile('gdn2_cumsum');
  const store = new TimelineStore(profile);
  for (const n of [1, 0]) {
    const mem = 'UB' + n, id = mem + '/0x1800+4096', unit = 'Vec' + n;
    const event = mnemonic => store.events.find(e => e.computeUnit === unit && e.mnemonic === mnemonic);
    const mul = event('VMULS'), first = event('VCONV').stream, sum = event('VADD').stream, out = mul.stream;
    assert.equal(new Set([first, sum, out]).size, 3);
    assert.deepEqual(mul.inferredUbBytes, {read: 4096, write: 4096});
    for (const [elapsed, written] of [[0, 0], [0.5, 53], [5.26, 566], [19, 2048], [38, 4096], [5.26, 566]]) {
      const frame = store.evaluateAtTime(mul.start + elapsed);
      const bands = [[out, written], [first, Math.max(0, 64 - written)], [sum, 4096 - Math.max(64, written)]]
        .filter(([, bytes]) => bytes > 0);
      const state = frame.bufStates.get(id), bank = frame.modStats[mem];
      assert.deepEqual(state.physicalBands.map(b => [b.stream, b.bytes, b.filled]), bands.map(b => [...b, true]));
      assert.equal(bank.writtenKiB, 4);
      const slots = bank.addressSlots.flat().filter(s => s.region.id === id);
      const slotBytes = store.hardwareProfile.memModules[mem].capKiB * 1024 / bank.addressSlots.length;
      assert.equal(slots.filter(s => s.filled && s.region.stream === out)
        .reduce((bytes, s) => bytes + (s.end - s.start) * slotBytes, 0), written);
      const progress = elapsed / (mul.end - mul.start);
      assert.equal(transferColor(mul, ['ub' + n + '_to_vec' + n], store.hardwareProfile, progress),
        streamColor(written < 64 ? first : sum).hex);
      assert.equal(transferColor(mul, ['vec' + n + '_to_ub' + n], store.hardwareProfile, progress), streamColor(out).hex);
    }
    const dma = store.events.find(e => e.srcBuf === id && e.gmAccess?.direction === 'write');
    const frame = store.evaluateAtTime((dma.start + dma.end) / 2);
    assert.ok(frame.bufStates.get(id).physicalBands.every(b => b.stream === out && b.filled));
    assert.equal(transferColor(dma, dma.routes, store.hardwareProfile, 0.5), streamColor(out).hex);
    const gm = frame.gmTransfers.get(dma.gmTensor);
    assert.ok(gm.colors.length && gm.colors.every(c => c.stream === out));
  }
  const short = new TimelineStore({...profile, simTrace: profile.simTrace.map(e =>
    e.coreId === 'AIV-1' && e.gmAccess?.direction === 'write'
      ? {...e, gmAccess: {...e.gmAccess, bytes: 2048}} : e)});
  assert.equal(short.events.find(e => e.computeUnit === 'Vec1' && e.mnemonic === 'VMULS').inferredUbBytes, undefined);
});

test('both GDN2 single-slab writebacks match the rendered UB spans and GM bytes at 12262 cycles',
  () => {
    const store = new TimelineStore(gdnProfile('gdn2_h_single_slab'));
    for (const t of [12262, 12223, 12262]) {
      const frame = store.evaluateAtTime(t);
      for (const [n, address] of [[0, 0x1138b000], [1, 0x1138d000]]) {
        const ub = frame.modStats['UB' + n];
        const solid = ub.addressSlots.slice(33, 42).flat().filter(s => s.filled && s.region.addressKiB[0] * 1024 === 0x8480);
        assert.equal(solid.reduce((sum, s) => sum + (s.end - s.start) * 1024, 0), 8192);
        const bytesByColor = {};
        for (const slot of solid) {
          const key = streamColor(slot.region.stream).name;
          bytesByColor[key] = (bytesByColor[key] ?? 0) + (slot.end - slot.start) * 1024;
        }
        assert.deepEqual(bytesByColor, n && t === 12223
          ? {'张量参数 %arg9': 7912, 'scf.for %25': 280} : {'张量参数 %arg9': 8192});
        if (t !== 12262) continue;
        const active = frame.activeEvents.find(a => a.ev.gmAccess?.address === address);
        const line = transferColor(active.ev, active.ev.routes, store.hardwareProfile, active.payloadProgress);
        assert.equal(line, streamColor(solid[0].region.stream).hex);
        const gm = frame.gmTransfers.get(active.ev.gmTensor);
        assert.equal(gm.writeBytes, Math.floor(8192 * active.payloadProgress));
        assert.ok(gm.colors.length && gm.colors.every(c => streamColor(c.stream).hex === line));
      }
    }
  });

test('pure copies preserve both inputs across subranges, GM reuse and reverse seeks', () => {
  const buffers = new Map([['low', 0, 1], ['high', 1, 2], ['both', 0, 2], ['copy', 2, 4]]
    .map(([id, lo, hi]) => [id, {id, mem: 'UB1', addressKiB: [lo, hi], stream: 'Tmp'}]));
  const tensor = (name, baseAddress, stream) => ({name, baseAddress, sizeKiB: 2, stream});
  const a = tensor('A', 0, 'A'), b = tensor('B', 4096, 'B'), out = tensor('out', 8192, 'Out');
  const dma = (gmTensor, direction, bytes) => ({gmTensor, gmAccess: {address: gmTensor.baseAddress, direction, bytes}});
  const event = (id, pipe, reads, writes, extra) => ({id, pipe, stream: 'Tmp', cycleStart: id * 10, start: id * 10,
    end: id * 10 + 5, memoryOperands: {reads, writes}, ...extra});
  const events = [event(1, 'MTE2', [], ['low'], dma(a, 'read', 1024)), event(2, 'MTE2', [], ['high'], dma(b, 'read', 1024)),
    event(3, 'Vector', ['both'], ['copy'], {mnemonic: 'MOV_UB_TO_UB'}), event(4, 'MTE3', ['copy'], [], dma(out, 'write', 2048)),
    event(5, 'MTE3', ['high'], [], dma(out, 'write', 1024)), event(6, 'MTE2', [], ['low'], dma(out, 'read', 1024))];
  resolveTensorColors(events, buffers, {}, () => 0);
  for (const ev of events.slice(2, 4)) {
    assert.deepEqual(ev.copyColors, [{lo: 0, hi: 1024, stream: 'A'}, {lo: 1024, hi: 2048, stream: 'B'}]);
    for (const fraction of [0, 0.49, 0.5, 1, 0.25]) {
      assert.equal(transferColor(ev, [], undefined, fraction), STREAM_COLORS[fraction < 0.5 ? 'A' : 'B'].hex);
    }
  }
  assert.equal(events[5].writeStreams.low, 'B');
  const bursts = indexGmTransfers(events, [a, b, out], () => 0);
  for (const [t, expected] of [[46, 'A'], [56, 'B'], [46, 'A']]) {
    const colors = evaluateGmTransfers(bursts, t).get(out).colors;
    assert.equal(colors.filter(c => c.lo <= 0 && c.hi > 0).at(-1).stream, expected);
    assert.equal(colors.filter(c => c.lo <= 1024 && c.hi > 1024).at(-1).stream, 'B');
  }
});

test('VCOPY preserves mixed tensor colors for repeated rows and for repeated blocks', () => {
  for (const byBlock of [false, true]) {
    const buffers = new Map([['a', 0, 32], ['b', 32, 64], ['row', 0, 64], ['out', 64, 192]]
      .map(([id, lo, hi]) => [id, {id, mem: 'UB0', addressKiB: [lo / 1024, hi / 1024], stream: 'Tmp'}]));
    const inputs = ['A', 'B'].map((name, i) => ({
      id: i, pipe: 'MTE2', cycleStart: i * 10, start: i * 10, end: i * 10 + 5,
      gmTensor: {name, baseAddress: i * 32, sizeKiB: 32 / 1024, stream: name},
      gmAccess: {direction: 'read', address: i * 32, bytes: 32},
      memoryOperands: {reads: [], writes: [name.toLowerCase()]},
    }));
    const copy = {id: 2, mnemonic: 'VCOPY', pipe: 'Vector', cycleStart: 20, start: 20, end: 25,
      memoryOperands: {reads: ['row'], writes: ['out']}, localAccessHints: [
        {mem: 'UB0', direction: 'read', offsetBytes: 0, bytes: 64, ...(byBlock ? {copyBlockBytes: 32} : {})},
        {mem: 'UB0', direction: 'write', offsetBytes: 64, bytes: 128},
      ]};
    const sample = resolveTensorColors([...inputs, copy], buffers, {}, () => 0);
    const hues = byBlock ? ['A', 'A', 'B', 'B'] : ['A', 'B', 'A', 'B'];
    const destination = sample('UB0', 25);
    for (const [block, hue] of hues.entries()) {
      const byte = block * 32;
      assert.equal(copy.copyColors.find(c => c.lo <= byte && byte < c.hi)?.stream, hue);
      assert.equal(destination.find(c => c.lo <= 64 + byte && 64 + byte < c.hi)?.stream, hue);
    }
  }
});

test('captured GM copies agree with visible physical slots at the beginning, middle and end of transfer', () => {
  const profiles = [bundle, ...gdnPackage.stages.map(stage => stage.profile)];
  for (const profile of profiles) {
    const store = new TimelineStore(profile);
    for (const ev of store.events) {
      const gm = ev.gmAccess;
      if (!gm || !ev.gmTensor) continue;
      const read = gm.direction === 'read';
      const route = ev.routes?.find(r => read ? r.startsWith('gm_to_') : r.endsWith('_to_gm'));
      const ids = read ? ev.memoryOperands?.writes : ev.memoryOperands?.reads;
      const local = store.bufferMap.get(ids?.[0] ?? (read ? ev.dstBuf : ev.srcBuf));
      if (!local?.addressKiB || ids?.length > 1 || !route) continue;
      const [lo, hi] = local.addressKiB.map(x => x * 1024);
      if (hi - lo !== gm.bytes) continue;
      const module = store.hardwareProfile.memModules[local.mem];
      const slotSize = module.capKiB * 1024 / (module.rows * module.cols);
      const begin = ev.start + store.getEventStallSpan(ev);
      for (const fraction of [0.02, 0.5, 0.98]) {
        const t = begin + fraction * (ev.end - begin);
        if (t >= ev.end) continue;
        const frame = store.evaluateAtTime(t);
        const active = frame.activeEvents.find(a => a.ev === ev);
        const offset = Math.floor(gm.bytes * active.payloadProgress) - 1;
        if (offset < 0) continue;
        const byte = lo + offset, slot = Math.floor(byte / slotSize), x = byte / slotSize - slot;
        const stat = frame.modStats[local.mem];
        const segment = stat.addressSlots[slot].find(s => s.start <= x && x < s.end);
        const plan = stat.liveTensors?.find(a => a.offsetBytes <= byte && byte < a.offsetBytes + a.sizeBytes);
        const hue = segment?.filled || segment?.readOnly ? segment.region.stream : plan && tensorColorAt(plan, byte);
        const where = store.bundle.kernelName + ' ' + route + ' at ' + t + ' cyc, byte ' + offset;
        assert.ok(hue, where);
        assert.equal(transferColor(ev, [route], store.hardwareProfile, (offset + 0.5) / gm.bytes), streamColor(hue).hex, where);
        let remaining = offset;
        for (const [start, end] of gmAddressRuns(gm)) {
          if (remaining < end - start) {
            const at = start + remaining - ev.gmTensor.baseAddress;
            const colors = frame.gmTransfers.get(ev.gmTensor).colors;
            assert.equal(colors.filter(c => c.lo <= at && at < c.hi).at(-1)?.stream, hue, where);
            break;
          }
          remaining -= end - start;
        }
      }
    }
  }
});

test('a DMA overtaking an in-place writer copies the new prefix and old suffix on both slot layouts', () => {
  for (const physical of [true, false]) {
    const id = 'source', bytes = 16;
    const buffers = new Map([[id, {id, mem: 'UB0', stream: 'Tmp', addressKiB: physical ? [0, bytes / 1024] : undefined}]]);
    const input = {name: 'input', stream: 'A', baseAddress: 1024, sizeKiB: bytes / 1024};
    const output = {name: 'output', stream: 'Out', baseAddress: 2048, sizeKiB: bytes / 1024};
    const access = (tensor, direction) => ({gmTensor: tensor, gmAccess: {direction, bytes, address: tensor.baseAddress}});
    const event = (id, pipe, start, end, extra) => ({id, pipe, stream: 'Tmp', start, end, cycleStart: start, ...extra});
    const load = event(1, 'MTE2', 0, 4, {dstBuf: id, ...access(input, 'read')});
    const update = event(2, 'Vector', 10, 26, {mnemonic: 'VADD', srcBuf: id, dstBuf: id});
    const copy = event(3, 'MTE3', 14, 22, {srcBuf: id, ...access(output, 'write')});
    const colorsAt = resolveTensorColors([load, update, copy], buffers, {}, () => 0, () => bytes);
    // The writer updates one byte/cycle, the DMA moves two. They meet after 8 bytes.
    const expected = [{lo: 0, hi: 8, stream: 'Out'}, {lo: 8, hi: 16, stream: 'A'}];
    assert.deepEqual(copy.copyColors, expected);
    const bursts = indexGmTransfers([copy], [output], () => 0);
    for (const t of [16, 20, 22, 16]) {
      const moved = (t - copy.start) * 2;
      const hue = expected.find(c => c.lo <= moved - 1 && moved - 1 < c.hi).stream;
      const source = colorsAt(physical ? 'UB0' : id, t);
      assert.equal(source.find(c => c.lo <= moved - 1 && moved - 1 < c.hi).stream, hue);
      assert.equal(transferColor(copy, [], undefined, (moved - 0.5) / bytes), STREAM_COLORS[hue].hex);
      assert.equal(evaluateGmTransfers(bursts, t).get(output).colors.at(-1).stream, hue);
    }
  }
});

test('loading a custom trace without an address plan clears all sample reservations', () => {
  const store = new TimelineStore(bundle);
  store.loadArtifactBundle({...bundle, id: 'custom', kernelName: 'new_operator', compilerDump: undefined});
  assert.equal(store.bufferMap.size, 0);
  for (const stat of Object.values(store.evaluateAtTime(10).modStats)) {
    assert.equal(stat.reservedKiB, 0);
    assert.equal(stat.addressMapped, true);
    assert.equal(stat.gmGroup, undefined);
  }
});

test('expanded tracks separate concurrent instructions for display and picking', () => {
  const store = new TimelineStore(bundle);
  const vector = 7;
  const lane = () => store.getLayoutRows().rows.find(r => r.type === 'lane' && r.trackIdx === vector);
  assert.equal(lane().h, LANE_HEIGHT);
  store.expandedTracks.add(vector);
  assert.equal(lane().h, 3 * LANE_HEIGHT);
  assert.equal(store.hitTest(vector, 3084, 0)?.pc, '0x10d0fb80');
  assert.equal(store.hitTest(vector, 3084, 1)?.pc, '0x10d0fbdc');
  assert.equal(store.hitTest(vector, 3084, 2), null);
  for (const events of store.trackEvents) {
    const ends = new Map();
    for (const e of events.filter(e => e.end > e.start)) {
      assert.ok((ends.get(e.subrow) ?? -Infinity) <= e.start);
      ends.set(e.subrow, e.end);
    }
  }
  store.tracks[vector].pinned = true;
  assert.equal(lane().pinned, true);
  assert.equal(lane().h, 3 * LANE_HEIGHT);
  store.loadMode('step');
  assert.equal(lane().h, LANE_HEIGHT);
  store.loadMode('cycle');
  assert.equal(lane().h, 3 * LANE_HEIGHT);
  store.expandedTracks.delete(vector);
  assert.equal(lane().h, LANE_HEIGHT);
  assert.equal(store.hitTest(vector, 3084)?.pc, '0x10d0fbdc');
});

test('memory hazards respect partial overwrites, concurrent executions and separate memory spaces', () => {
  const plan = new Map([
    ['whole', {mem: 'UB0', offsetKiB: 0, sizeKiB: 8}],
    ['half', {mem: 'UB0', offsetKiB: 0, sizeKiB: 4}],
    ['alias', {mem: 'UB0', offsetKiB: 0, sizeKiB: 4}],
    ['other', {mem: 'UB1', offsetKiB: 0, sizeKiB: 8}],
  ]);
  const event = (id, start, end, reads, writes) => ({
    id, cycleStart: start, cycleEnd: end, memoryOperands: {reads, writes},
  });
  const edges = deriveMemoryDependencies([
    event(1, 0, 2, [], ['whole']), event(2, 2, 5, ['alias'], []),
    event(3, 5, 8, [], ['half']), event(4, 9, 10, ['whole'], []),
    event(5, 6, 7, ['other'], []), event(6, 6, 7, ['alias'], []),
    event(7, 10, 11, ['half'], []),
  ], plan);
  const links = edges.flatMap(e => e.reasons.map(r => [e.fromEventId, e.toEventId, r.kind].join(':'))).sort();
  assert.deepEqual(links, ['1:2:RAW', '1:3:WAW', '1:4:RAW', '1:6:RAW', '2:3:WAR', '3:4:RAW', '3:7:RAW']);
});

test('attention data edges connect compute and DMA operations in both time modes', () => {
  const store = new TimelineStore(bundle);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    const edges = store.memoryDependencies;
    const paired = (from, to, memory) => edges.some(e =>
      store.eventMap.get(e.fromEventId).mnemonic === from && store.eventMap.get(e.toEventId).mnemonic === to &&
      e.reasons.some(r => r.kind === 'RAW' && r.memory === memory));
    assert.ok(paired('VEXP', 'VCONV', 'UB0'));
    assert.ok(paired('FIX_L0C_TO_DST', 'MOV_SRC_TO_DST_ALIGN', 'GM'));
    assert.ok(paired('MOV_SRC_TO_DST_ALIGN', 'MOV_OUT_TO_L1_MULTI_ND2NZ', 'GM'));
    assert.ok(edges.every(e => {
      const a = store.eventMap.get(e.fromEventId), b = store.eventMap.get(e.toEventId);
      return !a.syncInstruction && !b.syncInstruction && a.end <= b.start && a.id !== b.id;
    }));
    assert.equal(store.edges.length, 115);
  }
});

test('GM reports launch allocations through the whole replay and clears them on capture change', () => {
  const store = new TimelineStore(bundle);
  const expected = {GM_A: {Q: 32}, GM_B: {K: 32, V: 32}, GM_Y: {workspace: 160, acc: 64}, GM_Out: {Out: 32, M: 0.5}};
  for (const mode of ['step', 'cycle']) {
    store.loadMode(mode);
    for (const t of [0, store.maxTime / 2, store.maxTime]) {
      const {modStats} = store.evaluateAtTime(t);
      for (const [id, tensors] of Object.entries(expected)) {
        const stat = modStats[id];
        assert.equal(stat.usedKiB, Object.values(tensors).reduce((a, b) => a + b, 0));
        assert.deepEqual(Object.fromEntries(stat.gmGroup.allocations.map(a => [a.name, a.sizeKiB])), tensors);
      }
    }
  }
  const {gmAllocations, ...legacyDump} = bundle.compilerDump;
  store.loadArtifactBundle({...bundle, compilerDump: legacyDump});
  const legacy = store.evaluateAtTime(0).modStats.GM_A;
  assert.equal(legacy.gmGroup, undefined);
  assert.equal(legacy.regions.length, 0);
});

test('attention GM outputs match the UB writeback color in current and legacy imports', () => {
  const output = bundle.compilerDump.gmAllocations.GM_Out;
  assert.deepEqual(output.allocations.map(a => [a.name, a.stream]), [['Out', 'Out'], ['M', 'Out']]);
  const legacy = structuredClone(bundle);
  for (const a of legacy.compilerDump.gmAllocations.GM_Out.allocations) a.stream = 'Tmp';
  const oldWorkspace = legacy.compilerDump.gmAllocations.GM_Y.allocations[0];
  delete oldWorkspace.parts;
  oldWorkspace.stream = 'FixP';
  for (const group of Object.values(legacy.compilerDump.gmAllocations)) {
    for (const a of group.allocations) delete a.baseAddress;
  }
  for (const input of [bundle, legacy]) {
    const store = new TimelineStore(input);
    const write = store.events.find(e => e.pipe === 'MTE3' && e.gmTensor?.name === 'Out');
    assert.equal(store.events.find(e => e.pipe === 'FixP' && e.gmAccess)?.gmTensor?.name, 'QK');
    const { allocations } = store.evaluateAtTime(write.start).modStats.GM_Out.gmGroup;
    const busColor = transferColor(write, ['ub0_to_gm'], store.hardwareProfile);
    assert.equal(busColor, STREAM_COLORS.Out.hex);
    assert.equal(new Set(allocations.map(a => streamColor(a.stream).hex)).size, 2);
    for (const a of allocations) {
      const dma = store.events.find(e => e.gmTensor === a && e.gmAccess?.direction === 'write');
      assert.equal(transferColor(dma, dma.routes), streamColor(a.stream).hex);
    }
  }
});

test('GM replay fills actual DMA byte ranges and preserves them through repeated reads and seeks', () => {
  const store = new TimelineStore(bundle);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    const load = store.events.find(e => e.gmTensor?.name === 'K');
    const coverage = (a, t) => gmCoveredBytes(a, store.evaluateAtTime(t).gmTransfers);
    for (const frac of [0, 0.5, 1, 0.25, 0]) {
      const actual = coverage(load.gmTensor, load.start + (load.end - load.start) * frac);
      assert.ok(Math.abs(actual - Math.floor(32768 * frac)) <= 1);
    }
    const out = store.events.filter(e => e.gmTensor?.name === 'Out');
    assert.equal(coverage(out[0].gmTensor, out[0].end), 4096);
    assert.equal(coverage(out[1].gmTensor, store.maxTime), 8192);
    const work = store.evaluateAtTime(0).modStats.GM_Y.gmGroup.allocations;
    assert.equal(coverage(work[0], store.maxTime), 16384 + 8192 + 16384);
    assert.equal(coverage(work[1], store.maxTime), 0);
    const qkRead = store.events.find(e => e.gmTensor?.name === 'QK' && e.gmAccess.direction === 'read');
    const end = store.evaluateAtTime(store.maxTime).gmTransfers;
    assert.deepEqual(gmTransferTotals([qkRead.gmTensor], end), {coveredBytes: 16384, readBytes: 32768, writeBytes: 16384});
    assert.deepEqual(gmTransferTotals(work, end), {coveredBytes: 40960, readBytes: 73728, writeBytes: 40960});
    const mid = store.evaluateAtTime((qkRead.start + qkRead.end) / 2).gmTransfers;
    const replay = mid.get(qkRead.gmTensor);
    assert.ok(replay.active.some(a => a.start < a.filledEnd && a.filledEnd < a.end));
    assert.ok(replay.readBytes > 0 && replay.readBytes < 32768);
    assert.deepEqual(gmTransferTotals(work, store.evaluateAtTime(0).gmTransfers), {coveredBytes: 0, readBytes: 0, writeBytes: 0});
  }
});

test('GM partial bursts respect stall time, tensor boundaries, holes and subpixel sizes', () => {
  const a = { baseAddress: 1000, sizeKiB: 64 / 1024 }, b = { baseAddress: 1064, sizeKiB: 32 / 1024 };
  const burst = (direction, address, bytes, start, end, stallDur) => ({ start, end, stallDur, gmAccess: {direction, address, bytes} });
  const index = indexGmTransfers([burst('read', 1056, 16, 0, 20, 4), burst('write', 1001, 3, 1, 4, 0)], [a, b], e => e.stallDur);
  const ranges = (tensor, t) => evaluateGmTransfers(index, t).get(tensor)?.covered ?? [];
  assert.deepEqual(ranges(a, 4), [[1, 4]]);
  assert.deepEqual(ranges(a, 9), [[1, 4], [56, 61]]);
  assert.deepEqual(ranges(b, 12), []);
  assert.deepEqual(ranges(b, 13), [[0, 1]]);
  assert.deepEqual(ranges(b, 20), [[0, 8]]);
  assert.deepEqual(ranges(a, 2), [[1, 2]]);
  const partial = evaluateGmTransfers(index, 13);
  assert.deepEqual(gmTransferTotals([a], partial), {coveredBytes: 11, readBytes: 8, writeBytes: 3});
  assert.deepEqual(gmTransferTotals([b], partial), {coveredBytes: 1, readBytes: 1, writeBytes: 0});
});

test('GM paging follows the active DMA span, including nested parts and concurrent reads and writes', () => {
  const tensors = Array.from({ length: 7 }, (_, i) => ({ baseAddress: i * 64, sizeKiB: 64 / 1024 }));
  const rows = [...tensors.slice(0, 6), { parts: [tensors[6]] }];
  const burst = (direction, address, bytes, start, end, stall) => ({ start, end, stall, gmAccess: { direction, address, bytes } });
  const bursts = indexGmTransfers([
    burst('read', 160, 64, 0, 12, 4), // Row 2, then row 3 on the next page.
    burst('write', 384, 64, 6, 11, 0),
  ], tensors, e => e.stall);
  const pageAt = (t, page) => activeGmPage(102, rows, evaluateGmTransfers(bursts, t), page);
  assert.equal(pageAt(2, 1), 1); // Stall.
  assert.equal(pageAt(5, 1), 0);
  assert.equal(pageAt(7, 2), 2); // The current page has an active write.
  assert.equal(pageAt(8, 0), 1); // The read just crossed the page boundary.
  assert.equal(pageAt(11, 2), 1);
  assert.equal(pageAt(13, 2), 2); // Completed transfers do not move the page.
  assert.equal(pageAt(5, 2), 0); // Seek backwards.
});

test('attn_fwd PMU retains Block and sub-core scoped ratios including measured zero and missing columns', () => {
  const blocks = bundle.onChipPmu.resourceConflict;
  assert.equal(Object.keys(blocks).length, 20);
  for (const block of Object.values(blocks)) {
    assert.deepEqual(Object.keys(block).sort(), ['cube0', 'vector0', 'vector1']);
  }
  assert.equal(blocks[0].cube0.aic_cube_wait_ratio, 0.275370);
  assert.equal(blocks[1].cube0.aic_cube_wait_ratio, 0.223000);
  assert.equal(blocks[0].vector0.aiv_vec_wait_ratio, 0.049778);
  assert.equal(blocks[0].vector1.aiv_vec_wait_ratio, 0.037000);
  assert.equal(blocks[0].vector0.aiv_vec_resc_cflt_ratio, 0);
  assert.equal(blocks[0].cube0.aiv_vec_resc_cflt_ratio, undefined);
});

test('attn_fwd simulator overhead matches PC and core across every event, including repeated executions', () => {
  const profile = bundle.instructionProfile;
  assert.equal(profile.binarySha256, bundle.compilerDump.memorySource.profiledBinarySha256);
  const store = new TimelineStore(bundle);
  for (const ev of store.events) {
    const counts = profile.byCore[store.tracks[ev.trackIdx].group][ev.pc];
    assert.ok(counts.executions > 0);
    assert.ok([counts.CcuCycles, counts.ICacheCycles, counts.ScalarCycles].every(n => Number.isInteger(n) && n >= 0));
  }
  assert.deepEqual(profile.byCore['AIV-0']['0x10d0fb5c'], {executions: 2, CcuCycles: 234, ICacheCycles: 138, ScalarCycles: 372});
  assert.equal(profile.byCore['AIC-0']['0x10d0f000'].CcuCycles, 0);
  assert.equal(profile.byCore['AIV-0']['0x10d0f8b8'].CcuCycles, 960);
  assert.equal(profile.byCore['AIV-1']['0x10d0f8b8'].CcuCycles, 974);
  assert.equal(profile.byCore['AIV-1']['0x10d0f000'], undefined);
});

test('attn_fwd keeps ordinary Scalar instructions on all three cores, including zero-cycle records', () => {
  const store = new TimelineStore(bundle);
  assert.equal(store.events.length, 2080);
  for (const [idx, totals] of [[0, [10, 242, 15]], [5, [108, 598, 31]], [10, [108, 564, 28]]]) {
    const ordinary = store.trackEvents[idx].filter(e => !e.syncInstruction);
    assert.deepEqual(['SCALAR', 'SCALARLDST', 'FLOWCTRL'].map(lane => ordinary.filter(e => e.traceLane === lane).length), totals);
    assert.ok(ordinary.every(e => !e.routes.length && !e.gmAccess));
  }
  assert.equal(store.trackEvents[10].length, 715);
  assert.equal(store.trackEvents[0][0].pc, '0x10d0f000');
  assert.equal(store.trackEvents[0][0].start, 0);
  assert.ok(store.events.some(e => !e.syncInstruction && e.pipe === 'Scalar' && e.end === e.start));
});

test('captured WAIT duration is independent of absent, zero and positive hardware stall counters', () => {
  const waits = new TimelineStore(bundle).events.filter(e => e.waitDurationCycles !== undefined);
  assert.equal(waits.length, 104);
  assert.equal(waits.filter(e => e.waitDurationCycles > 0).length, 55);
  assert.ok(waits.every(e => e.realStallCycles === undefined && !e.stallReason && e.stallDur === 0));
  const modified = structuredClone(bundle);
  const counters = [undefined, 0, 2];
  const samples = modified.simTrace.filter(r => r.mnemonic.startsWith('WAIT') && r.endCycle - r.startCycle > 2).slice(0, counters.length);
  for (const [i, rec] of samples.entries()) {
    rec.waitCycle = rec.endCycle - rec.startCycle; // Older exports copied WAIT duration here.
    rec.realStallCycles = counters[i];
  }
  const store = new TimelineStore(modified);
  for (const [i, rec] of samples.entries()) {
    const e = store.events.find(e => e.rawSeqRange[0] === rec.seq);
    assert.equal(e.waitDurationCycles, rec.waitCycle);
    assert.equal(e.realStallCycles, counters[i]);
    assert.equal(e.stallDur, counters[i] ?? 0);
    assert.equal(e.stallAttribution, i === 0 ? 'none' : 'hardware_counter');
  }
});

test('captured instructions retain their compiler source lines, including symbolized flags', () => {
  const store = new TimelineStore(bundle);
  const { irTextLines, pcToIrMap, tritonSource, lineTableSource } = bundle.compilerDump;
  assert.equal(tritonSource.irSha256, lineTableSource.irSha256);
  assert.equal(tritonSource.binarySha256, lineTableSource.binarySha256);
  const lines = new Map(pcToIrMap.map(b => [`${b.coreId}:${b.pc}`, b.irLine]));
  assert.equal(store.audit.capabilities.hasIrMapping, true);
  assert.equal(store.events.length, bundle.simTrace.length);
  for (const event of store.events) {
    const core = store.tracks[event.trackIdx].group;
    assert.equal(event.irLine, lines.get(`${core}:${event.pc}`) ?? 0);
    if ((event.syncInstruction || event.pipe === 'Scalar') && !event.irLine) continue;
    assert.ok(event.irLine >= 1 && event.irLine <= irTextLines.length);
  }
  for (const [pc, line, pythonLine, code] of [
    ['0x10d0fb5c', 51, 50, 'p = tl.math.exp(qk)'],
    ['0x10d0fc20', 63, 60, 'alpha = tl.math.exp(m_i - m_ij)'],
  ]) {
    const exp = store.events.find(e => e.pc === pc);
    assert.equal(exp.mnemonic, 'VEXP');
    assert.equal(exp.irLine, line);
    assert.match(irTextLines[line - 1], /math\.exp/);
    assert.equal(tritonSource.irToSource[line], pythonLine);
    assert.equal(tritonSource.lines[pythonLine - 1].trim(), code);
  }
});

test('recorded flags pair by core, direction and ID at wait completion in both time modes', () => {
  const store = new TimelineStore(bundle);
  const recBySeq = new Map(bundle.simTrace.map(r => [r.seq, r]));
  assert.equal(store.audit.syncInstructionCount, 212);
  assert.equal(store.audit.pairedIntraCoreEdges, 79);
  assert.equal(store.audit.pairedCrossCoreEdges, 36);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    const consumed = new Set();
    for (const edge of store.edges) {
      const send = store.eventMap.get(edge.fromEventId), wait = store.eventMap.get(edge.toEventId);
      const s = recBySeq.get(send.rawSeqRange[0]), w = recBySeq.get(wait.rawSeqRange[0]);
      assert.equal(edge.toWaitEnd, true);
      assert.ok(send.end <= wait.end);
      assert.equal(wait.waitDurationCycles, w.endCycle - w.startCycle);
      assert.equal(wait.stallDur, 0);
      assert.equal(wait.realStallCycles, undefined);
      assert.deepEqual(send.routes, []);
      assert.deepEqual(wait.routes, []);
      const token = `${send.id}:${w.coreId}`;
      assert.ok(!consumed.has(token));
      consumed.add(token);
      if (edge.syncType === 'EVENT_FLAG') {
        assert.deepEqual([s.coreId, s.pipe, w.pipe, s.syncOp.eventId],
          [w.coreId, w.syncOp.srcPipe, s.syncOp.dstPipe, w.syncOp.eventId]);
      } else {
        assert.ok(w.syncOp.peerCores.includes(s.coreId));
        assert.equal(s.syncOp.flagId, w.syncOp.flagId);
      }
    }
    const join = store.events.find(e => e.name === 'WAIT_FLAG_DEVI FLAG_8');
    const senders = store.upstreamMap.get(join.id).map(e => store.tracks[store.eventMap.get(e.fromEventId).trackIdx].group);
    assert.deepEqual(senders.sort(), ['AIV-0', 'AIV-1']);
  }
});

test('a bundle with source but no line table keeps its source available', () => {
  const compilerDump = { ...bundle.compilerDump, pcToIrMap: [] };
  const store = new TimelineStore({ ...bundle, compilerDump });
  assert.equal(store.audit.capabilities.hasIrMapping, false);
  assert.deepEqual(store.irLines.map(line => line.tokens.map(t => t.text).join('')), compilerDump.irTextLines);
  assert.ok(store.events.every(event => event.irLine === 0));
});

test('replay events without cached route colors still use the correct operand', () => {
  const store = new TimelineStore();
  const { routeStreams, ...legacy } = store.events.find(e => e.trackIdx === 7 && e.srcBuf && e.dstBuf);
  const read = STREAM_COLORS[legacy.readStreams[legacy.srcBuf]].hex;
  const write = STREAM_COLORS[legacy.writeStreams[legacy.dstBuf]].hex;
  assert.notEqual(read, write);
  assert.equal(transferColor(legacy, ['ub0_to_vec0'], store.hardwareProfile), read);
  assert.equal(transferColor(legacy, ['vec0_to_ub0'], store.hardwareProfile), write);
  const partial = { ...legacy, routeStreams: { vec0_to_ub0: routeStreams.vec0_to_ub0 } };
  assert.equal(transferColor(partial, ['ub0_to_vec0', 'vec0_to_ub0'], store.hardwareProfile), read);
  assert.equal(transferColor(legacy, ['unknown'], store.hardwareProfile), STREAM_COLORS[legacy.stream].hex);
});

test('direct Vector routes follow the captured read and write operands on both AIVs', () => {
  const store = new TimelineStore(bundle);
  for (const n of [0, 1]) {
    const seen = new Set();
    for (const ev of store.events.filter(e => e.computeUnit === `Vec${n}` && e.memoryOperands)) {
      const { reads, writes } = ev.memoryOperands;
      const directions = ev.routes.map(key => vectorUbAccess(store.hardwareProfile.busRoutes[key]));
      const expected = [...(reads.length ? ['read'] : []), ...(writes.length ? ['write'] : [])];
      assert.deepEqual(directions, expected);
      seen.add(directions.join('+'));
      if (reads.includes(writes[0]) && ev.routeStreams[ev.routes[0]] === ev.routeStreams[ev.routes[1]]) {
        assert.notEqual(UB_ACCESS_COLORS[directions[0]], UB_ACCESS_COLORS[directions[1]]);
        assert.equal(transferColor(ev, [ev.routes[0]]), transferColor(ev, [ev.routes[1]]));
        seen.add('in-place');
      }
    }
    for (const kind of ['read', 'write', 'read+write', 'in-place']) assert.ok(seen.has(kind), kind);
  }
});

test('transfer paths take their stream from the memory operand on that path', () => {
  const store = new TimelineStore(bundle);
  const cube = store.events.find(e => e.mnemonic === 'MMAD');
  assert.deepEqual(Object.fromEntries(Object.entries(cube.routeStreams).map(([route, stream]) => [route, streamColor(stream).name])),
    {l0a_to_cube: 'Q', l0b_to_cube: 'K', cube_to_l0c: 'QK'});
  for (const event of store.events.filter(e => e.memoryOperands && (e.pipe === 'MTE2' || e.pipe === 'MTE3'))) {
    const id = event.pipe === 'MTE2' ? event.dstBuf : event.srcBuf;
    assert.deepEqual(Object.values(event.routeStreams), [event.gmTensor.stream]);
    if (event.trackIdx === 1) assert.deepEqual(event.routes, [store.bufferMap.get(id).stream === 'B' ? 'gm_to_l1_b' : 'gm_to_l1_a']);
  }
  const preset = new TimelineStore();
  const vector = preset.events.find(e => e.trackIdx === 7 && e.srcBuf && e.dstBuf);
  assert.equal(vector.routeStreams.ub0_to_vec0, vector.readStreams[vector.srcBuf]);
  assert.equal(vector.routeStreams.vec0_to_ub0, vector.writeStreams[vector.dstBuf]);
});

test('UB slots, routes and memory allocations follow each value when a buffer is reused', () => {
  const store = new TimelineStore(bundle);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    for (const n of [0, 1]) {
      const mem = `UB${n}`;
      const id = `${mem}/0x480+8192`;
      const allocations = store.getMemoryDatasets('compact')[mem].allocations;
      const lives = store.addressLives.filter(l => l.region.id === id);
      const load = lives.find(l => l.producer?.pipe === 'MTE2');
      const overwrite = lives.find(l => load.readers.includes(l.producer));
      assert.equal(streamColor(load.region.stream).name, 'QK');
      assert.equal(streamColor(overwrite.region.stream).name, '乘积 %21');
      assert.equal(overwrite.producer.routeStreams[`ub${n}_to_vec${n}`], load.region.stream);
      assert.equal(overwrite.producer.routeStreams[`vec${n}_to_ub${n}`], overwrite.region.stream);
      for (const life of [load, overwrite]) {
        const mid = (life.producer.start + life.producer.end) / 2;
        const chip = store.evaluateAtTime(mid);
        assert.equal(chip.bufStates.get(id).buf.stream, life.region.stream);
        const spans = chip.modStats[mem].addressSlots.flat().filter(s => s.region.id === id && s.filled);
        assert.ok(spans.length > 0);
        assert.ok(spans.some(s => s.region.stream === life.region.stream));
        if (life === overwrite) {
          assert.ok(spans.some(s => s.region.stream === load.region.stream && s.state.activeReaders > 0));
          assert.ok(spans.some(s => s.region.stream === overwrite.region.stream && s.state.activeEvent?.id === overwrite.producer.id));
        }
        assert.equal(allocations.find(a => a.producerEventId === life.producer.id && a.bufId === id).stream, life.region.stream);
      }
    }
    const output = store.addressLives.find(l => l.producer?.pipe === 'Vector' && l.readers.some(e => e.gmTensor?.name === 'M'));
    const reader = output.readers.find(e => e.pipe === 'MTE3');
    assert.equal(streamColor(output.region.stream).name, 'M');
    assert.equal(output.producer.routeStreams.vec0_to_ub0, output.region.stream);
    assert.equal(reader.routeStreams.ub0_to_gm, output.region.stream);
    assert.equal(store.evaluateAtTime(reader.start).bufStates.get(output.region.id).buf.stream, output.region.stream);
  }
});

test('GM DMA colors follow the same tensor across the workspace, UB, L1 and timeline', () => {
  const store = new TimelineStore(bundle);
  const expected = new Map([
    [0x11311a00, ['Q', 'A']], [0x11319c00, ['K', 'B']], [0x11321e00, ['V', 'B']],
    [0x11511a00, ['QK', 'Y_in']], [0x11513a00, ['QK', 'Y_in']],
    [0x11521a00, ['P', 'A']], [0x11522a00, ['P', 'A']],
    [0x11529a00, ['PV', 'Y_in']], [0x1152ba00, ['PV', 'Y_in']],
    [0x11342400, ['M', 'Out']], [0x11342440, ['M', 'Out']],
    [0x1132a000, ['Out', 'Out']], [0x1132b000, ['Out', 'Out']],
  ]);
  const { parts } = store.evaluateAtTime(0).modStats.GM_Y.gmGroup.allocations[0];
  assert.deepEqual(parts.map(p => [p.name, p.sizeKiB]), [['QK', 64], ['P', 32], ['PV', 64]]);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    const dma = store.events.filter(e => e.gmAccess);
    assert.equal(dma.length, 20);
    for (const e of dma) {
      const [name] = expected.get(e.gmAccess.address);
      const stream = e.gmTensor.stream;
      assert.equal(e.gmTensor.name, name);
      assert.equal(streamColor(stream).name, name);
      assert.equal(e.stream, stream);
      const route = e.routes.find(r => r.startsWith('gm_') || r.endsWith('_gm'));
      assert.equal(transferColor(e, [route], store.hardwareProfile), streamColor(stream).hex);
      if (e.pipe === 'FixP') {
        assert.equal(e.routeStreams.l0c_to_fixp, stream);
      } else {
        const state = store.evaluateAtTime((e.start + e.end) / 2).bufStates.get(e.dstBuf ?? e.srcBuf);
        assert.equal(state.buf.stream, stream);
      }
    }
    assert.equal(new Set(dma.map(e => streamColor(e.stream).hex)).size, new Set(dma.map(e => e.gmTensor.name)).size);
    assert.equal(store.routeStream.get('fixp_to_gm'), null);
    assert.equal(store.routeStream.get('ub0_to_gm'), null);
  }
});

test('attention replay uses the recorded SoC, imported addresses and hardware capacities', () => {
  const store = new TimelineStore(bundle);
  assert.equal(store.hardwareProfile.socVersion, 'Ascend910B3');
  const datasets = store.getMemoryDatasets('compact');
  for (const [memId, dataset] of Object.entries(datasets)) {
    const entries = bundle.compilerDump.memoryPlan.filter((entry) => entry.mem === memId);
    assert.deepEqual(new Set(dataset.allocations.map((a) => a.bufId)), new Set(entries.map((e) => e.bufId)));
    assert.equal(dataset.capKiB, store.hardwareProfile.bufferCaps[memId]);
    for (const alloc of dataset.allocations) {
      assert.match(streamColor(alloc.stream).hex, /^#[\da-f]{6}$/i, alloc.bufId);
    }
  }
  assert.equal(datasets.L1.stats.peakWatermarkKiB, 80);
  for (const mode of ['cycle', 'step']) {
    store.loadMode(mode);
    const firstExp = store.events.find((e) => e.mnemonic === 'VEXP');
    const t = (firstExp.start + firstExp.end) / 2;
    const chip = store.evaluateAtTime(t);
    assert.ok(chip.modStats.UB0.usedKiB + chip.modStats.UB1.usedKiB > 0);
    for (const [id, {at, curve: series}] of Object.entries(store.occupancy)) {
      assert.equal(chip.modStats[id].usedKiB, at(t));
      for (const pt of series) assert.equal(store.evaluateAtTime(pt.t).modStats[id].usedKiB, pt.val);
    }
  }
});

test('A3 writes keep byte-level progress up to the final cycle, including on backward seeks', () => {
  const store = new TimelineStore(bundle);
  const id = 'L1/0x2000+32768';
  const module = store.hardwareProfile.memModules.L1;
  const slotBytes = module.capKiB * 1024 / (module.rows * module.cols);
  for (const t of [517, 524, 842, 1166.99, 1167, 842, 517]) {
    const spans = store.evaluateAtTime(t).modStats.L1.addressSlots.flat().filter(s => s.filled && s.region.id === id);
    const bytes = spans.reduce((sum, span) => sum + (span.end - span.start) * slotBytes, 0);
    assert.equal(Math.round(bytes), Math.floor(32768 * ((t - 517) / 650)));
  }
  const smallWrite = store.addressLives.find(l => l.producer && l.end === l.producer.end &&
    l.region.mem === 'UB0' && l.region.addressKiB[1] - l.region.addressKiB[0] < 0.1);
  assert.ok(smallWrite);
  assert.equal(store.evaluateAtTime(smallWrite.end).bufStates.get(smallWrite.region.id).progress, 1);
});

test('first writes in each bank fill only the executed fraction in either memory layout', () => {
  for (const store of [new TimelineStore(bundle), new TimelineStore(CANN_DATASET_PRESETS.sim_full)]) {
    const banks = store.addressLives ? ['L1', 'L0A', 'L0B', 'L0C', 'UB0', 'UB1']
      : ['L1', 'L0A', 'L0B', 'L0C', 'UB0', 'UB1', 'RF0', 'RF1', 'GM_Y', 'GM_Out'];
    for (const bank of banks) {
      const e = store.events.find(e => store.bufferMap.get(e.dstBuf)?.mem === bank);
      const id = e.dstBuf, region = store.bufferMap.get(id), m = store.hardwareProfile.memModules[bank];
      const slotBytes = m.capKiB * 1024 / (m.rows * m.cols);
      const capacity = region.addressKiB ? (region.addressKiB[1] - region.addressKiB[0]) * 1024
        : (region.r1 - region.r0 + 1) * (region.c1 - region.c0 + 1) * slotBytes;
      const bytes = Math.min(capacity, e.gmAccess?.bytes ?? Math.round((e.transferKiB ?? Infinity) * 1024));
      const begin = e.start + e.stallDur;
      for (const fraction of [0, 0.25, 0.5, 0.75, 1, 0.25]) {
        const frame = store.evaluateAtTime(begin + fraction * (e.end - begin));
        const state = frame.bufStates.get(id);
        const expected = Math.floor(bytes * fraction);
        const parts = chipMemorySlots(m, frame.modStats[bank], frame.bufStates).flat().filter(s => s.region.id === id && s.filled);
        assert.equal(Math.round(parts.reduce((n, s) => n + (s.end - s.start) * slotBytes, 0)), expected, bank);
        if (region.addressKiB) {
          assert.equal(state.physicalBands.reduce((n, b) => n + (b.filled ? b.bytes : 0), 0), expected, bank);
        } else {
          assert.equal(state.logicalFilledBytes, expected, bank);
          assert.equal(state.logicalColors.reduce((n, c) => n + c.hi - c.lo, 0), expected, bank);
        }
      }
    }
  }
});

test('point markers and DMA intervals spent entirely waiting cannot paint a full destination', () => {
  const dma = bundle.simTrace.find(r => r.gmAccess?.direction === 'read' && r.memoryOperands?.writes.length);
  const id = dma.memoryOperands.writes[0];
  for (const rec of [{...dma, endCycle: dma.startCycle, timestampOnly: true},
    {...dma, endCycle: dma.startCycle}, {...dma, waitCycle: dma.endCycle - dma.startCycle}]) {
    const store = new TimelineStore({...bundle, simTrace: [rec]});
    for (const mode of ['cycle', 'step']) {
      store.loadMode(mode);
      assert.equal(store.events.length, 1);
      const frame = store.evaluateAtTime(store.events[0].end);
      assert.equal(frame.modStats.L1.writtenKiB, 0);
      assert.equal(frame.bufStates.get(id).physicalBands.some(b => b.filled), false);
      assert.equal(frame.gmTransfers.size, 0);
    }
  }
});

test('GM slot gutters preserve fractional bytes and pointer positions across slots', () => {
  const bar = slotBar(10, 100, 4), spans = [];
  const ctx = {fillRect(x, y, width) { spans.push([x, width]); }};
  bar.fill(ctx, 0, 10, 0.125, 0.375);
  assert.equal(spans.length, 2);
  for (const [i, [x, width]] of spans.entries()) {
    assert.equal(bar.fractionAt(x + width / 2), i ? 0.3125 : 0.1875);
  }
  assert.equal(bar.fractionAt(spans[0][0] + spans[0][1] + 0.5), undefined);
  bar.fill(ctx, 0, 10, 0.6, 0.6);
  assert.equal(spans.length, 2);
});

test('AIV-0 reads QK from UB while VMULS progressively replaces it in place', () => {
  const store = new TimelineStore(bundle);
  const id = 'UB0/0x480+8192';
  const product = store.events.find(e => streamColor(e.stream).name === '乘积 %21').stream;
  const qk = store.events.find(e => e.gmTensor?.name === 'QK').stream;
  for (const t of [2412, 2417, 2421, 2424, 2476, 2424, 2421, 2412]) {
    const {modStats, activeEvents} = store.evaluateAtTime(t);
    const {addressSlots, writtenKiB} = modStats.UB0;
    const module = store.hardwareProfile.memModules.UB0;
    const slotBytes = module.capKiB * 1024 / (module.rows * module.cols);
    const spans = addressSlots.flat().filter(s => s.filled && s.region.id === id);
    const bytes = stream => spans.filter(s => s.region.stream === stream)
      .reduce((sum, s) => sum + (s.end - s.start) * slotBytes, 0);
    const loaded = Math.min(8192, Math.floor(8192 * (t - 2010) / 407));
    const replaced = Math.max(0, Math.floor(8192 * (t - 2421) / 55));
    assert.equal(bytes(qk), loaded - replaced);
    assert.equal(bytes(product), replaced);
    if (t === 2424) {
      assert.equal(writtenKiB * 1024, 8320);
      assert.ok(!activeEvents.some(({ev}) => ev.routes.includes('gm_to_ub0')));
      const {ev} = activeEvents.find(({ev}) => ev.mnemonic === 'VMULS' && ev.srcBuf === id);
      assert.deepEqual(ev.routeStreams, {ub0_to_vec0: qk, vec0_to_ub0: product});
    }
  }
});

test('logical slots retain their filled bytes through buffer reuse on both chip profiles', () => {
  for (const presets of [ASCEND_A3_DATASET_PRESETS, CANN_DATASET_PRESETS]) {
    for (const bundle of [presets.sim_full, presets.onchip_pmu]) {
      const store = new TimelineStore(bundle);
      const times = new Set([0]);
      for (const e of store.events) {
        times.add(e.start);
        times.add((e.start + e.end) / 2);
        times.add(e.end);
      }
      const previous = new Map();
      for (const t of [...times].sort((a, b) => a - b)) {
        const {bufStates, modStats} = store.evaluateAtTime(t);
        for (const m of Object.values(modStats)) {
          let bytes = 0;
          for (const r of m.regions) {
            const filled = bufStates.get(r.id).logicalFilledBytes;
            assert.ok(filled >= (previous.get(r.id) ?? 0), `${r.id} at ${t}`);
            previous.set(r.id, filled);
            bytes += filled;
          }
          assert.equal(m.usedKiB * 1024, bytes);
        }
      }
      const rewind = store.evaluateAtTime(0);
      assert.equal(rewind.modStats.L0A.usedKiB, 0);
      assert.equal(rewind.modStats.GM_Out.usedKiB, 0);
    }
  }
});

test('logical in-place writes retain old bytes through stalls, short writes and overlapping writers', () => {
  const store = new TimelineStore();
  const id = 'L0A/0', aux = 'L0B/0';
  const e = store.events.find(e => e.dstBuf === id);
  const write = (start, end, bytes, stallDur = 0) => ({...e, start, end, cycleStart: start, cycleEnd: end,
    stallDur, transferKiB: bytes / 1024, srcBuf: id, dstBuf: id, auxBuf: aux, memoryOperands: {reads: [id, aux], writes: [id]}});
  store.events = [write(10, 20, 512), write(21, 31, 200, 2), write(24, 44, 1024)];
  for (const [t, expected] of [[10, 0], [15, 256], [20, 512], [22, 512], [25, 512], [31, 512],
    [34, 512], [39, 768], [44, 1024], [25, 512], [15, 256]]) {
    const {bufStates, modStats} = store.evaluateAtTime(t);
    assert.equal(bufStates.get(id).logicalFilledBytes, expected);
    assert.equal(modStats.L0A.usedKiB * 1024, expected);
    assert.equal(modStats.L0B.usedKiB, 0);
  }
  assert.equal(store.evaluateAtTime(25).bufStates.get(aux).activeReaders, 2);
});

test('sub-slot buffers retain their address offsets, tails, and shared-cell gaps', () => {
  const a = { id: 'small', addressKiB: [0.125, 0.375] };
  const b = { id: 'split', addressKiB: [0.75, 1.25] };
  const alias = { id: 'alias', addressKiB: [0.25, 0.375] };
  const states = new Map([[a.id, { buf: a, progress: 1 }], [b.id, { buf: b, progress: 0.5 }], [alias.id, { buf: alias, progress: 0 }]]);
  const stats = () => addressSlotFill({ rows: 1, cols: 2, capKiB: 2 }, [a, b, alias],
    Array.from(states.values(), state => ({state, live: true})));
  const { addressSlots, writtenKiB } = stats();
  assert.deepEqual(addressSlots[0].map(s => [s.region.id, s.start, s.end, s.filled]),
    [['small', 0.125, 0.375, true], ['split', 0.75, 1, true]]);
  assert.deepEqual(addressSlots[1], [{ region: b, start: 0, end: 0.25, filled: false, state: undefined }]);
  assert.equal(writtenKiB, 0.5);
  states.get(b.id).progress = 1;
  states.get(alias.id).progress = 1;
  assert.equal(stats().addressSlots[1][0].filled, true);
  assert.equal(stats().writtenKiB, 0.75);
  assert.deepEqual(stats().addressSlots[0].filter(s => s.filled).map(s => [s.region.id, s.start, s.end]),
    [['small', 0.125, 0.25], ['alias', 0.25, 0.375], ['split', 0.75, 1]]);
  const retired = addressSlotFill({ rows: 1, cols: 2, capKiB: 2 }, [a, b, alias],
    Array.from(states.values(), state => ({state, live: state.buf !== alias})));
  assert.equal(retired.writtenKiB, 0.625);
});

test('short transfers color only the written bytes at the real offset in a larger buffer', () => {
  const region = { id: 'dst', addressKiB: [37 / 1024, 549 / 1024] };
  const state = { buf: region, writeBytes: 113, progress: 0 };
  for (const p of [0.2, 1, 0.07, 0]) {
    state.progress = p;
    const {addressSlots, writtenKiB} = addressSlotFill({rows: 1, cols: 1, capKiB: 1}, [region], [{state, live: true}]);
    const bytes = Math.floor(113 * p);
    assert.equal(writtenKiB * 1024, bytes);
    const filled = addressSlots[0].filter(s => s.filled).map(s => [s.start * 1024, s.end * 1024]);
    assert.deepEqual(filled, bytes ? [[37, 37 + bytes]] : []);
  }
});

test('PMU heatmaps use whole-kernel cycles while simulator heatmaps use the requested range', () => {
  const store = new TimelineStore();
  const range = computeWindowHeatmap(store, 20, 40, 'range');
  assert.deepEqual([range.windowSource, range.winStart, range.winEnd], ['range', 20, 40]);

  store.loadArtifactBundle(bundle);
  const pmu = computeWindowHeatmap(store, 20, 40, 'range');
  assert.equal(store.mode, 'cycle');
  assert.equal(pmu.windowSource, 'pmu');
  assert.equal(pmu.totalCycles, bundle.onChipPmu.totalCycles);
  store.loadArtifactBundle({ ...bundle, simTrace: [] });
  assert.equal(store.mode, 'step');
});

test('PMU ranking and navigation follow measured pipeline activity across cores and MTE levels', () => {
  const store = new TimelineStore(bundle);
  const heat = () => computeWindowHeatmap(store, 20, 40, 'range');
  assert.deepEqual(heat().bottleneckTarget, {label: 'AIV-1 Scalar', trackIdx: 10, pct: 50.5, kind: 'compute'});
  assert.match(heat().verdictDetail, /Block 0/);
  assert.equal(heat().peakMte.pct, 23.1);
  const summary = structuredClone(bundle.onChipPmu);
  store.loadArtifactBundle({...bundle, onChipPmu: summary});
  for (const trackIdx of [0, 5, 10, 1, 2, 6, 9, 11, 14, 3, 4, 7, 12]) {
    summary.pipeMetrics = [{trackIdx, activePct: 42.25}, {trackIdx: 8, activePct: 99}];
    const stats = heat();
    assert.equal(stats.bottleneckTarget.trackIdx, trackIdx);
    const mte = store.tracks[trackIdx].pipe.startsWith('MTE');
    assert.equal(stats.verdict, mte ? 'mte-bound' : 'compute-bound');
    assert.equal((mte ? stats.peakMte : stats.peakCompute).pct, 42.25);
    for (const stat of Object.values(stats.portStats)) {
      assert.equal(stat.isBottleneck, stat.trackIdx === trackIdx);
    }
  }
  summary.pipeMetrics = [{trackIdx: 10, activePct: 30}, {trackIdx: 2, activePct: 30}];
  assert.match(heat().verdictTitle, /并列/);
  assert.match(heat().verdictDetail, /AIC-0 MTE1、AIV-1 Scalar/);
});

test('attention DMA rates use the captured payload, clock and instruction duration', () => {
  const store = new TimelineStore({...bundle, onChipPmu: undefined});
  const ev = store.events.find(e => e.start === 2010 && e.routes.includes('gm_to_ub0'));
  const route = store.hardwareProfile.busRoutes.gm_to_ub0;
  assert.deepEqual([ev.gmAccess.bytes, ev.cycleStart, ev.cycleEnd], [8192, 2010, 2417]);
  const rate = computeBusThroughput(route, ev, bundle.freqGHz);
  assert.equal(rate.bytesPerCyc, 8192 / 407);
  assert.equal(rate.throughputGBs.toFixed(2), '36.23');
  assert.equal(computeBusThroughput(route, {...ev, stallDur: 80}, 2).throughputGBs, 8192 / 407 * 2);
  assert.equal(computeBusThroughput(route, {...ev, cycleEnd: ev.cycleStart}, 2), null);
  const hm = computeWindowHeatmap(store, 2010, 2417, 'range');
  for (const stat of [hm.busStats.gm_to_ub0, hm.portStats.aiv0_mte2]) {
    assert.equal(stat.avgGBs.toFixed(2), '36.23');
    assert.equal(stat.totalKiB, 8);
  }
  assert.equal(computeWindowHeatmap(store, 2010, 2213.5, 'range').busStats.gm_to_ub0.totalKiB, 4);
  const fix = store.events.find(e => e.pipe === 'FixP' && e.gmAccess);
  assert.equal(computeBusThroughput(store.hardwareProfile.busRoutes.l0c_to_fixp, fix, 1.8), null);
});

test('attention FixPipe counters stay on the pipeline unless a path has its own sample', () => {
  const store = new TimelineStore(bundle);
  const hm = computeWindowHeatmap(store, 0, store.maxTime, 'viewport');
  assert.equal(hm.computeStats.FixPipe.measuredGBs, 72.7);
  for (const key of ['l0c_to_fixp', 'fixp_to_gm']) {
    const stat = hm.busStats[key];
    assert.deepEqual([stat.avgGBs, stat.dutyPct, stat.totalKiB, stat.heatPct, stat.isBottleneck],
      [null, null, null, 0, false]);
  }
  store.loadArtifactBundle({...bundle, onChipPmu: {...bundle.onChipPmu,
    pathMetrics: [{routeKey: 'fixp_to_gm', realizedGBs: 0}]}});
  const measured = computeWindowHeatmap(store, 0, store.maxTime, 'viewport');
  assert.equal(measured.busStats.fixp_to_gm.avgGBs, 0);
  assert.equal(measured.busStats.fixp_to_gm.avgBandwidthMeasured, true);
  assert.equal(measured.busStats.l0c_to_fixp.avgGBs, null);
});

test('attention Vector lane counts overlapping instructions once inside the visible window', () => {
  const store = new TimelineStore({...bundle, onChipPmu: undefined});
  const events = store.queryTrackVisible(7, 2379, 2879);
  assert.equal(laneActivityPercent(events, 2379, 2879), 88.8);
  assert.equal(computeWindowHeatmap(store, 2379, 2879, 'range').computeStats.Vec0.activePct, 88.8);
  assert.equal(laneActivityPercent([], 2379, 2879), 0);
});

test('PMU distinguishes measured zero, inferred bandwidth, and unavailable counters', () => {
  const stats = rows => {
    const store = new TimelineStore({...bundle, onChipPmu: {pipeMetrics: rows, gmReadGBs: 0}});
    return computeWindowHeatmap(store, 0, 10, 'range');
  };
  const partial = stats([{trackIdx: 1, activePct: 25}, {trackIdx: 9, activePct: 10, stallPct: 0, realizedGBs: 0}]);
  const mte2 = partial.portStats.aic_mte2, mte3 = partial.portStats.aiv0_mte3;
  assert.equal(mte2.avgGBs, mte2.peakGBs / 4);
  assert.equal(mte2.avgBandwidthMeasured, false);
  assert.equal(mte2.execPct, null);
  assert.equal(mte2.totalKiB, null);
  assert.equal(mte3.avgGBs, 0);
  assert.equal(mte3.avgBandwidthMeasured, true);
  assert.equal(mte3.execPct, 10);
  assert.equal(partial.aggregateGmGBs, null);
  assert.equal(partial.scalarStat.activePct, null);
  assert.equal(partial.portStats.aiv1_mte3.avgGBs, null);
  assert.equal(partial.peakCompute, null);
  for (const rows of [[], [{trackIdx: 0, activePct: 0}], [{trackIdx: 2, activePct: 200}]]) {
    assert.equal(stats(rows).bottleneckTarget, null);
  }
});
