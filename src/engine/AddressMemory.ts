import { STREAM_COLORS } from '../data/chipGeometry';
import { rangeColors } from './TensorColors';
import { executionProgress } from './ReplayProgress';
import { vfWrittenEnd, type VfWriteRun } from './VfReplay';
import type { ChipHardwareProfile } from '../data/hardwareProfiles';
import type { CannStaticBufferPlan } from '../types/cann';
import type { BufferLiveState, BufferRegionDef, ByteColor, LocalAccessHint, RawPipelineEvent, MemModuleDef, MemoryAllocation, ModuleStat, PipelineEvent, UbTensorRange } from '../types/pipeline';
export function addressEvidenceLabel(h: LocalAccessHint) {
  if (h.scopeFootprint) return 'VF 静态覆盖';
  if (h.addressEvidence === 'probe') return '地址实测';
  if (h.addressEvidence === 'inferred') return '槽位推算';
  return h.buffer && h.offsetBytes != null ? '已定位' : '';
}
export function accessLabel(h: LocalAccessHint) {
  const bytes = h.accessBytes == null ? undefined : h.accessBytes * (h.burstCount ?? 1);
  const size = bytes == null ? '字节数未知' : bytes % 1024 === 0 ? `${bytes / 1024} KiB` : `${bytes} B`;
  const slots = h.candidateOffsetsBytes;
  return [h.direction === 'read' ? '读' : '写', h.buffer, h.allocation ? `${size} · 分配范围内偏移未知` : size,
    addressEvidenceLabel(h),
    h.burstCount ? `（${h.burstCount} 段）` : '', slots?.length ? `（${slots.length} 个候选槽）` : ''].filter(Boolean).join(' ');
}

export function moduleAccessLabel(hints: LocalAccessHint[]) {
  const direct = hints.filter(h => !h.scopeFootprint);
  const scopes = hints.filter(h => h.scopeFootprint);
  const parts = [];
  if (direct.length) {
    const reading = direct.some(h => h.direction === 'read');
    const writing = direct.some(h => h.direction === 'write');
    parts.push(reading && writing ? '读写中' : reading ? '读取中' : '写入中');
    if (direct.some(h => h.addressEvidence === 'probe')) parts.push('含实测地址');
    if (direct.some(h => h.addressEvidence === 'inferred')) parts.push('含槽位推算');
  }
  if (scopes.length) {
    const buffers = new Set(scopes.map(h => h.buffer));
    parts.push(buffers.has(undefined) ? 'VF 静态覆盖范围' : `VF 覆盖 ${buffers.size} 个缓冲区`);
    if (scopes.some(h => h.direction === 'write' && h.offsetBytes != null && h.accessBytes)) parts.push('写入进度推算');
  }
  return parts.join(' · ');
}

export function accessSegments(h: LocalAccessHint) {
  if (h.allocation) return [h.allocation.start];
  const starts = h.offsetBytes == null ? h.candidateOffsetsBytes ?? [] : [h.offsetBytes];
  if (!h.burstCount) return starts;
  if (!Number.isSafeInteger(h.burstCount) || h.burstCount < 1 || h.burstCount > 4095 || !Number.isSafeInteger(h.strideBytes)) return [];
  return starts.flatMap(start => Array.from({length: h.burstCount!}, (_, n) => start + n * h.strideBytes!));
}

export function resolveLocalRanges(hints: LocalAccessHint[], plan: Map<string, CannStaticBufferPlan>) {
  const ids = new Set<string>();
  const ranges: NonNullable<RawPipelineEvent['localRanges']> = [];
  for (const h of hints) {
    if (!h.buffer) continue;
    const name = `${h.mem}/${h.buffer}`;
    const starts = accessSegments(h);
    for (const buf of plan.values()) {
      if (buf.mem !== h.mem || (buf.bufId !== name && !buf.bufId.startsWith(name + '['))) continue;
      const lo = buf.offsetKiB * 1024, hi = lo + buf.sizeKiB * 1024;
      for (const start of starts) {
        const begin = Math.max(start, lo);
        const end = Math.min(start + (h.allocation?.bytes ?? h.accessBytes ?? 1), hi);
        if (begin >= end) continue;
        ids.add(buf.bufId);
        if (h.offsetBytes !== undefined && !h.allocation && !h.candidateOffsetsBytes && h.accessBytes) {
          ranges.push({bufId: buf.bufId, direction: h.direction, start: begin, end});
        }
      }
    }
  }
  return {localRanges: ranges, localBufferIds: [...ids]};
}

export function touchesBuffer(ev: RawPipelineEvent, id: string) {
  return ev.srcBuf === id || ev.dstBuf === id || ev.auxBuf === id || !!ev.localBufferIds?.includes(id)
    || !!ev.memoryOperands?.reads.includes(id) || !!ev.memoryOperands?.writes.includes(id);
}

/** Project each possible footprint separately. These cells never contribute to the written-byte counter. */
export function projectAccessCells(module: MemModuleDef, hints: LocalAccessHint[]) {
  const cells: NonNullable<ModuleStat['accessCells']> = new Map();
  const capacity = module.capKiB * 1024;
  const pitch = capacity / (module.cols * module.rows);
  for (const hint of hints) {
    for (const start of accessSegments(hint)) {
      if (!Number.isSafeInteger(start) || start < 0 || start >= capacity) continue;
      const end = start + (hint.allocation?.bytes ?? hint.accessBytes ?? 1);
      if (!Number.isSafeInteger(end) || end <= start || end > capacity) continue;
      for (let i = Math.floor(start / pitch); i < Math.ceil(end / pitch); i++) {
        const spans = cells.get(i) ?? [];
        spans.push({hint, from: Math.max(0, start / pitch - i), to: Math.min(1, end / pitch - i)});
        cells.set(i, spans);
      }
    }
  }
  return cells;
}

export function importedRegions(profile: ChipHardwareProfile, plan: CannStaticBufferPlan[]): BufferRegionDef[] {
  return plan.flatMap((p) => {
    const module = profile.memModules[p.mem];
    if (!module || !Number.isFinite(p.offsetKiB) || !Number.isFinite(p.sizeKiB) ||
        p.offsetKiB < 0 || p.sizeKiB <= 0 || p.offsetKiB + p.sizeKiB > module.capKiB) return [];
    return [{
      id: p.bufId, mem: p.mem, group: p.mem.startsWith('GM') ? 'gm' : p.mem === 'UB0' ? 'aiv0' : p.mem === 'UB1' ? 'aiv1' : 'aic',
      stream: Object.hasOwn(STREAM_COLORS, p.stream) ? p.stream : 'Tmp',
      addressKiB: [p.offsetKiB, p.offsetKiB + p.sizeKiB], bytesStr: `${p.sizeKiB} KiB`,
      r0: 0, r1: module.rows - 1, c0: 0, c1: module.cols - 1,
      alwaysCommitted: p.alwaysCommitted, reservedOnly: p.reservedOnly,
    } satisfies BufferRegionDef];
  });
}

export interface AddressLifetime {
  region: BufferRegionDef;
  start: number;
  end: number;
  producer?: PipelineEvent;
  writePart?: {offset: number; length: number; total: number};
  vfRun?: VfWriteRun;
  retainedWrite?: boolean;
  readers: PipelineEvent[];
}

export function addressWriteProgress(life: AddressLifetime, time: number, begin: number) {
  const writer = life.producer;
  if (!writer) return Number(life.region.alwaysCommitted ?? false);
  const progress = executionProgress(time, begin, writer.end);
  if (time >= writer.end) return progress;
  if (life.vfRun) {
    const [lo, hi] = life.region.addressKiB!;
    return Math.max(0, Math.min(1, (vfWrittenEnd(life.vfRun, progress) - lo*1024) / ((hi-lo)*1024)));
  }
  if (!life.writePart) return progress;
  const {offset, length, total} = life.writePart;
  return Math.max(0, Math.min(1, (Math.floor(progress * total) - offset) / length));
}

export function addressLifetimes(events: PipelineEvent[], regions: Map<string, BufferRegionDef>, maxTime: number,
    plans: Record<string, UbTensorRange[]> = {}) {
  const result: AddressLifetime[] = [];
  // Split a tensor only at observed, exact access boundaries. Two cores can own
  // disjoint bursts of one tensor while the inspector still displays its public ID.
  const cuts = new Map<string, Set<number>>();
  for (const ev of events) for (const range of ev.localRanges ?? []) {
    const region = regions.get(range.bufId);
    if (!region?.addressKiB) continue;
    const [lo, hi] = region.addressKiB;
    if (range.start === lo * 1024 && range.end === hi * 1024) continue;
    const points = cuts.get(region.id) ?? new Set([lo, hi]);
    points.add(range.start / 1024).add(range.end / 1024);
    cuts.set(region.id, points);
  }
  const pieces = new Map<string, BufferRegionDef[]>();
  for (const [id, points] of cuts) {
    const sorted = [...points].sort((a, b) => a - b);
    pieces.set(id, sorted.slice(1).map((end, i) => ({...regions.get(id)!, addressKiB: [sorted[i], end]})));
  }
  function accessed(ev: PipelineEvent, ids: (string | undefined)[], direction: 'read' | 'write') {
    const found = new Set<BufferRegionDef>();
    const rangedIds = new Set<string>();
    for (const range of ev.localRanges ?? []) {
      const region = regions.get(range.bufId);
      if (range.direction !== direction || !region) continue;
      rangedIds.add(region.id);
      for (const piece of pieces.get(region.id) ?? [region]) {
        const [lo, hi] = piece.addressKiB!;
        if (lo * 1024 >= range.start && hi * 1024 <= range.end) found.add(piece);
      }
    }
    // A named operand identifies the allocation; an exact range selects the bytes within it.
    for (const id of ids) {
      const region = id && regions.get(id);
      if (region && !rangedIds.has(region.id)) for (const piece of pieces.get(region.id) ?? [region]) found.add(piece);
    }
    return found;
  }
  const current = new Map<BufferRegionDef, AddressLifetime>();
  function open(region: BufferRegionDef, start: number, end: number, producer?: PipelineEvent): AddressLifetime {
    const life: AddressLifetime = { region, start, end, producer, readers: [] };
    current.set(region, life);
    result.push(life);
    return life;
  }
  for (const r of regions.values()) if (r.alwaysCommitted) for (const piece of pieces.get(r.id) ?? [r]) open(piece, 0, maxTime);
  for (const ev of [...events].sort((a, b) => a.start - b.start || a.id - b.id)) {
    const reads = ev.memoryOperands?.reads ?? [ev.srcBuf, ev.pipe === 'RF' ? undefined : ev.auxBuf];
    const writes = ev.memoryOperands?.writes ?? [ev.dstBuf, ev.pipe === 'RF' ? ev.auxBuf : undefined];
    for (const region of accessed(ev, reads, 'read')) {
      // A VF can consume a value it created earlier in the same invocation.
      // That read cannot establish a live input at VF entry.
      if (ev.vfWrites?.some(r => !r.input && r.bufId === region.id &&
          r.lo <= region.addressKiB![0]*1024 && region.addressKiB![1]*1024 <= r.hi)) continue;
      const life = current.get(region) ?? open(region, ev.start, ev.end);
      life.end = Math.max(life.end, ev.end);
      life.readers.push(ev);
    }
    // Vector instructions may encode only an address. Match the current writer of the
    // same compiler allocation so its known bytes survive the gap before the read.
    for (const hint of ev.localAccessHints ?? []) {
      if (ev.timestampOnly || hint.direction !== 'read' || hint.offsetBytes == null) continue;
      const at = hint.offsetBytes;
      const plan = plans[hint.mem]?.find(a => a.offsetBytes <= at && at < a.offsetBytes + a.sizeBytes);
      if (!plan) continue;
      const matches = [...current.values()].filter(l => l.producer && l.region.mem === hint.mem &&
        l.region.addressKiB?.[0] === plan.offsetBytes / 1024 && l.region.addressKiB[1] === (plan.offsetBytes + plan.sizeBytes) / 1024);
      if (matches.length === 1 && !matches[0].readers.includes(ev)) {
        matches[0].end = Math.max(matches[0].end, ev.end);
        matches[0].readers.push(ev);
      }
    }
    const writeRegions = [...accessed(ev, writes, 'write')];
    for (const region of writeRegions) {
      if (region.alwaysCommitted) continue;
      const life = open(region, ev.start, ev.end, ev);
      life.vfRun = ev.vfWrites?.find(r => r.bufId === region.id && r.lo <= region.addressKiB![0]*1024 &&
        region.addressKiB![1]*1024 <= r.hi);
      life.retainedWrite = ev.localRanges?.some(r => r.direction === 'write' && r.bufId === region.id);
      // Verified VF write ranges use the same interval interpolation as DMA.
      if (!life.vfRun && pieces.has(region.id)) {
        const siblings = writeRegions.filter(r => r.id === region.id);
        const length = (r: BufferRegionDef) => (r.addressKiB![1] - r.addressKiB![0]) * 1024;
        life.writePart = {length: length(region), total: siblings.reduce((sum, r) => sum + length(r), 0),
          offset: siblings.reduce((sum, r) => sum + (r.addressKiB![0] < region.addressKiB![0] ? length(r) : 0), 0)};
      }
    }
  }
  for (const life of result) {
    const { region, producer, readers } = life;
    const stream = producer?.writeStreams?.[region.id] ?? readers[0]?.readStreams?.[region.id];
    if (stream && stream !== region.stream) life.region = { ...region, stream };
  }
  return result;
}

export function occupiedKiB(regions: BufferRegionDef[]): number {
  return unionKiB(regions.map(r => r.addressKiB!));
}

export function unionKiB(ranges: [number, number][]): number {
  let end = 0, used = 0;
  for (const [lo, hi] of ranges.sort((a, b) => a[0] - b[0])) {
    used += Math.max(0, hi - Math.max(lo, end));
    end = Math.max(end, hi);
  }
  return used;
}

type WriteCoverage = Pick<BufferLiveState, 'buf' | 'progress' | 'writeBytes'>;

export interface AddressVersion<S extends WriteCoverage = BufferLiveState> {
  state: S;
  live: boolean;
  readOnly?: boolean;
}

/** A containing allocation alone cannot locate a shorter DMA burst inside it. */
export function ubDmaOperand(ev: PipelineEvent, buffers: Map<string, BufferRegionDef>) {
  const access = ev.gmAccess;
  if (!access || !Number.isSafeInteger(access.bytes) || access.bytes <= 0) return;
  const ids = access.direction === 'write' ? ev.memoryOperands?.reads : ev.memoryOperands?.writes;
  if (ids?.length !== 1) return;
  const region = buffers.get(ids[0]);
  if (!region?.addressKiB || (region.mem !== 'UB0' && region.mem !== 'UB1')) return;
  const [lo, hi] = region.addressKiB;
  if ((hi - lo) * 1024 === access.bytes) return region;
}

export interface ActiveUbDma {
  region: BufferRegionDef;
  event: PipelineEvent;
}

/** Resolve the same live byte ranges for slot painting and occupancy accounting. */
export function visibleAddressRanges<S extends WriteCoverage>(regions: BufferRegionDef[], versions: AddressVersion<S>[]) {
  type Range = { lo: number; hi: number; region: BufferRegionDef; state?: S; dma?: PipelineEvent; readOnly?: boolean };
  let ranges: Range[] = [];
  function overlay(next: Range) {
    if (next.hi <= next.lo) return;
    const kept: Range[] = [];
    for (const old of ranges) {
      if (old.hi <= next.lo || old.lo >= next.hi) {
        kept.push(old);
      } else {
        if (old.lo < next.lo) kept.push({ ...old, hi: next.lo });
        if (old.hi > next.hi) kept.push({ ...old, lo: next.hi });
      }
    }
    kept.push(next);
    ranges = kept;
  }

  for (const region of regions) {
    const [lo, hi] = region.addressKiB!;
    overlay({ lo, hi, region });
  }
  for (const {state, live, readOnly} of versions) {
    if (readOnly) continue;
    const region = state.buf;
    const [lo, hi] = region.addressKiB!;
    const bytes = Math.min(Math.round((hi - lo) * 1024), state.writeBytes ?? Infinity);
    // A retired write still masks the older version of the bytes it replaced.
    const end = Math.min(hi, lo + Math.floor(bytes * state.progress) / 1024);
    overlay({lo, hi: end, region, state: live ? state : undefined});
  }

  // A live read is evidence for these bytes even if a wider alias has retired.
  // Keep the measured fill wherever a live writer already accounts for it.
  for (const {state, live, readOnly} of versions) {
    if (!readOnly || !live) continue;
    const [lo, hi] = state.buf.addressKiB!;
    for (const range of ranges) {
      if (!range.state && range.lo < hi && lo < range.hi) {
        overlay({lo: Math.max(range.lo, lo), hi: Math.min(range.hi, hi), region: state.buf, readOnly});
      }
    }
  }

  return ranges;
}

export function addressSlotFill(module: MemModuleDef, regions: BufferRegionDef[], versions: AddressVersion[],
    transfers: ActiveUbDma[] = [], colors: ByteColor[] = [], tensors: UbTensorRange[] = [], time = 0) {
  const count = module.rows * module.cols;
  const slotSize = module.capKiB / count;
  const addressSlots: NonNullable<ModuleStat['addressSlots']> = Array.from({length: count}, () => []);
  let ranges = visibleAddressRanges(regions, versions);
  // A DMA identifies the payload during execution, independently of which bytes have a known writer.
  if (transfers.length) ranges = ranges.flatMap(range => {
    const matches = transfers.filter(({region}) => region.addressKiB![0] < range.hi && range.lo < region.addressKiB![1]);
    if (!matches.length) return [range];
    const cuts = new Set([range.lo, range.hi]);
    for (const {region} of matches) for (const edge of region.addressKiB!) {
      if (range.lo < edge && edge < range.hi) cuts.add(edge);
    }
    const edges = [...cuts].sort((a, b) => a - b);
    return edges.slice(1).map((hi, i) => {
      const lo = edges[i];
      const owners = matches.filter(({region}) => region.addressKiB![0] <= lo && hi <= region.addressKiB![1]);
      return {...range, lo, hi, dma: owners.length === 1 ? owners[0].event : undefined};
    });
  });

  // Lifetimes determine coverage only. Alias names and old writers cannot override
  // the current value at a physical byte, including while the DMA is idle.
  ranges = ranges.flatMap(range => rangeColors(colors, range.lo * 1024, range.hi * 1024, range.region.stream)
    .map(c => ({...range, lo: c.lo / 1024, hi: c.hi / 1024,
      region: c.stream === range.region.stream ? range.region : {...range.region, stream: c.stream}})));
  ranges.sort((a, b) => a.lo - b.lo);
  type VisibleRange = typeof ranges[number] & {tensorReserved?: boolean; tensorWritten?: boolean};
  let visible: VisibleRange[] = ranges;
  if (tensors.length) {
    const planned = tensors.flatMap(tensor => {
      const lo = tensor.offsetBytes / 1024, hi = lo + tensor.sizeBytes / 1024;
      const region: BufferRegionDef = regions.find(r => r.addressKiB?.[0] === lo && r.addressKiB[1] === hi) ?? {
        id: `${module.id}/0x${tensor.offsetBytes.toString(16)}+${tensor.sizeBytes}`, mem: module.id,
        group: module.id === 'UB0' ? 'aiv0' : 'aiv1', stream: tensor.stream,
        addressKiB: [lo, hi], bytesStr: `${hi - lo} KiB`, r0: 0, r1: module.rows - 1, c0: 0, c1: module.cols - 1,
      };
      let writtenBytes = 0;
      for (const w of tensor.prefixWrites ?? []) {
        if (time <= w.begin) break;
        if (time < w.event.end) {
          const progress = executionProgress(time, w.begin, w.event.end);
          writtenBytes += Math.floor((w.bytes - writtenBytes) * progress);
          break;
        }
        writtenBytes = w.bytes;
      }
      const coverage: [number, number][] = [[tensor.offsetBytes, tensor.offsetBytes + writtenBytes]];
      for (const w of tensor.rangeWrites ?? []) {
        const end = w.offset + Math.floor(w.bytes * executionProgress(time, w.begin, w.end));
        if (end > w.offset) coverage.push([w.offset, end]);
      }
      const merged: [number, number][] = [];
      for (const [lo, hi] of coverage.sort((a,b) => a[0] - b[0])) {
        if (lo === hi) continue;
        const last = merged.at(-1);
        if (last && lo <= last[1]) last[1] = Math.max(hi, last[1]);
        else merged.push([lo, hi]);
      }
      return (tensor.colors ?? [{lo: tensor.offsetBytes, hi: tensor.offsetBytes + tensor.sizeBytes, stream: tensor.stream}])
        .flatMap(c => {
          const buf = {...region, stream: c.stream};
          const parts = [];
          let cursor = c.lo;
          for (const [lo, hi] of merged) {
            if (lo >= c.hi) break;
            if (hi <= cursor) continue;
            if (cursor < lo) parts.push({lo: cursor / 1024, hi: lo / 1024, region: buf, filled: false});
            parts.push({lo: Math.max(cursor, lo) / 1024, hi: Math.min(c.hi, hi) / 1024, region: buf, filled: true});
            cursor = Math.min(hi, c.hi);
          }
          if (cursor < c.hi) parts.push({lo: cursor / 1024, hi: c.hi / 1024, region: buf, filled: false});
          return parts;
        });
    }).sort((a, b) => a.lo - b.lo);
    const cuts = [...new Set([...ranges, ...planned].flatMap(r => [r.lo, r.hi]))].sort((a, b) => a - b);
    visible = [];
    for (let i = 1, a = 0, p = 0; i < cuts.length; i++) {
      const lo = cuts[i - 1], hi = cuts[i];
      while (a < ranges.length && ranges[a].hi <= lo) a++;
      while (p < planned.length && planned[p].hi <= lo) p++;
      const current = ranges[a]?.lo <= lo ? ranges[a] : undefined;
      const plan = planned[p]?.lo <= lo ? planned[p] : undefined;
      if (plan && !current?.state) visible.push({...current, lo, hi, region: plan.region, tensorReserved: !plan.filled, tensorWritten: plan.filled});
      else if (current) visible.push({...current, lo, hi});
    }
  }
  const bufferBands = new Map<BufferRegionDef['id'], {buf: BufferRegionDef; bands: NonNullable<BufferLiveState['physicalBands']>}>();
  const baseById = new Map(regions.map(r => [r.id, r.addressKiB![0]]));
  let writtenKiB = 0;
  for (const {lo, hi, region, state, dma, readOnly, tensorReserved, tensorWritten} of visible) {
    const entry = bufferBands.get(region.id) ?? {buf: region, bands: []};
    const filled = !!state || !!tensorWritten;
    const stream = filled || tensorReserved || readOnly ? region.stream : undefined;
    const bytes = (hi - lo) * 1024;
    const offsetBytes = (lo - (baseById.get(region.id) ?? region.addressKiB![0])) * 1024;
    const last = entry.bands.at(-1);
    if (last && last.offsetBytes + last.bytes === offsetBytes && last.stream === stream && last.filled === filled) last.bytes += bytes;
    else entry.bands.push({offsetBytes, bytes, stream, filled});
    bufferBands.set(region.id, entry);
    if (filled) writtenKiB += hi - lo;
    const first = Math.floor(lo / slotSize);
    const end = Math.min(count, Math.ceil(hi / slotSize));
    for (let i = first; i < end; i++) {
      const base = i * slotSize;
      const cellStart = Math.max(lo, base);
      const cellEnd = Math.min(hi, (i + 1) * slotSize);
      if (cellEnd <= cellStart) continue;
      const start = (cellStart - base) / slotSize;
      const end = Math.min(1, (cellEnd - base) / slotSize);
      addressSlots[i].push({region, state, filled, start, end, ...(dma && {dma}), ...(readOnly && {readOnly}), ...(tensorReserved && {tensorReserved})});
    }
  }
  return { addressSlots, writtenKiB, bufferBands };
}

export function asAllocation(life: AddressLifetime, memId: MemoryAllocation['memId'], index: number): MemoryAllocation {
  const [addrStartKiB, addrEndKiB] = life.region.addressKiB!;
  const first = life.producer ?? life.readers[0];
  return {
    id: `${life.region.id}_${index}`, memId, bufId: life.region.id, tensorName: life.region.id,
    stream: life.region.stream, iterId: first?.iterId ?? 0, slot: 'Shared', kind: 'tensor',
    addrStartKiB, addrEndKiB, sizeKiB: addrEndKiB - addrStartKiB, birth: life.start,
    writeEnd: life.producer?.end ?? life.start, readStart: life.readers[0]?.start ?? life.end, death: life.end,
    producerEventId: life.producer?.id ?? null, producerName: life.producer?.name ?? '无写入记录',
    consumerEventIds: life.readers.map((ev) => ev.id), consumerEndTimes: life.readers.map(ev => ev.end),
    consumerName: life.readers.map((ev) => ev.name).join(', '),
    irLine: first?.irLine || null, reuseGap: null, prevAllocId: null, hasConflict: false,
  };
}
