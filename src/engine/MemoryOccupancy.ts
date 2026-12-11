import type { BufferRegionDef, MemorySample, PipelineEvent, UbTensorRange, WatermarkBufferId } from '../types/pipeline';
import { addressWriteProgress, unionKiB, visibleAddressRanges, type AddressLifetime } from './AddressMemory';
import { destinationBytes } from './TensorColors';
import { executionProgress } from './ReplayProgress';
import { ubTensorLiveAt } from './UbTensorPlan';

type Interval = { start: number; end: number };

export function formatOccupancy(kib: number): string {
  if (!Number.isFinite(kib)) return '未知';
  return kib < 1 ? `${Math.round(kib * 1024)} B` : `${Number(kib.toFixed(2))} KiB`;
}

/** The curve and the chip label both count the union of tinted and solid bytes on the chip. */
export function buildMemoryOccupancy(bank: WatermarkBufferId, regions: BufferRegionDef[], lives: AddressLifetime[] | null,
    tensors: UbTensorRange[], events: PipelineEvent[], hasPlan: boolean, maxTime: number,
    stall: (ev: PipelineEvent) => number, capacity: (b: BufferRegionDef) => number) {
  const boundaries = new Set([0, maxTime]);
  function remember(start: number, end: number) {
    boundaries.add(start);
    boundaries.add(end);
  }
  const regionById = new Map(regions.map(r => [r.id, r]));
  const writes = lives === null ? events.flatMap(event => {
    const ids = event.memoryOperands?.writes ?? [event.dstBuf, event.pipe === 'RF' ? event.auxBuf : undefined];
    return [...new Set(ids)].flatMap(id => {
      const region = id && regionById.get(id);
      if (!region || region.alwaysCommitted) return [];
      const start = event.start + stall(event);
      remember(start, event.end);
      const bytes = Math.min(capacity(region), id === event.dstBuf ? destinationBytes(event) ?? Infinity : Infinity);
      return [{region, start, end: event.end, bytes}];
    });
  }) : [];
  const initialBytes = new Map(regions.filter(r => r.alwaysCommitted && hasPlan).map(r => [r, Math.floor(capacity(r))]));
  const allocations = (lives ?? []).filter(l => l.region.mem === bank).map(life => {
    const writer = life.producer;
    const begin = writer ? writer.start + stall(writer) : life.start;
    remember(life.start, life.end);
    if (writer) remember(begin, writer.end);
    return {life, writer, begin, writeBytes: writer?.dstBuf === life.region.id ? destinationBytes(writer) : undefined};
  });
  for (const tensor of tensors) remember(tensor.start, tensor.end);
  const hints: Interval[] = [];
  if (lives !== null) {
    for (const ev of events) {
      if (ev.syncInstruction || !ev.localAccessHints?.some(h => h.mem === bank &&
          (h.offsetBytes == null || !h.accessBytes || !ev.localRanges?.some(r =>
            r.direction === h.direction && r.start <= h.offsetBytes! && r.end > h.offsetBytes!)))) continue;
      const start = ev.start + stall(ev);
      if (start < ev.end) hints.push({start, end: ev.end});
    }
    hints.sort((a, b) => a.start - b.start);
  }
  const hintWindows: Interval[] = [];
  for (const interval of hints) {
    const last = hintWindows.at(-1);
    if (last && last.end >= interval.start) last.end = Math.max(last.end, interval.end);
    else hintWindows.push(interval);
  }
  for (const {start, end} of hintWindows) remember(start, end);

  function at(t: number): number {
    if (lives === null) {
      const filled = new Map(initialBytes);
      for (const {region, start, end, bytes} of writes) {
        if (t < start) continue;
        const progress = executionProgress(t, start, end);
        filled.set(region, Math.max(filled.get(region) ?? 0, Math.floor(bytes * progress)));
      }
      return [...filled.values()].reduce((sum, bytes) => sum + bytes, 0) / 1024;
    }
    const versions = allocations.flatMap(({life, writer, begin, writeBytes}) => {
      if (t < life.start) return [];
      const live = t < life.end || t === writer?.end;
      const readOnly = !writer && !life.region.alwaysCommitted;
      if (readOnly && !live) return [];
      const progress = addressWriteProgress(life, t, begin);
      return [{state: {buf: life.region, writeBytes, progress}, live: live || !!life.retainedWrite, readOnly}];
    });
    const spans: [number, number][] = visibleAddressRanges(regions, versions)
      .filter(r => r.state || r.readOnly).map(r => [r.lo, r.hi]);
    for (const a of tensors) {
      if (ubTensorLiveAt(a, t)) spans.push([a.offsetBytes / 1024, (a.offsetBytes + a.sizeBytes) / 1024]);
    }
    if (!spans.length && ((!regions.length && !tensors.length) || hintWindows.some(h => h.start <= t && t < h.end))) {
      return NaN;
    }
    return unionKiB(spans);
  }

  // Sample both sides of lifetime boundaries, including the instant a final write completes.
  const times = new Set<number>();
  for (const t of boundaries) {
    const delta = Math.max(1, Math.abs(t)) * Number.EPSILON;
    for (const x of [t - delta, t, t + delta]) if (x >= 0 && x <= maxTime) times.add(x);
  }
  for (let i = 1; i < 300; i++) times.add(maxTime * i / 300);
  const curve: MemorySample[] = [];
  for (const t of [...times].sort((a, b) => a - b)) {
    const pt = {t, val: at(t)};
    if (curve.length >= 2 && Object.is(curve.at(-1)!.val, pt.val) && Object.is(curve.at(-2)!.val, pt.val)) {
      curve[curve.length - 1] = pt;
    } else curve.push(pt);
  }
  return {at, curve};
}
