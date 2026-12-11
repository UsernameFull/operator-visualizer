import { STREAM_COLORS } from '../data/chipGeometry';
import type { CannStaticBufferPlan } from '../types/cann';
import type {
  MemoryAllocation,
  MemoryBufferDataset,
  MemoryBufferStats,
  MemoryConflict,
  MemoryHole,
  MemoryPlanMode,
  MemorySpillLink,
  MemoryViewerBufferId,
  PipelineEvent,
  StreamType,
} from '../types/pipeline';

interface BufferMeta {
  memId: MemoryViewerBufferId;
  title: string;
  subtitle: string;
  capKiB: number;
}

export function perMemoryBank<T>(build: (bank: MemoryViewerBufferId) => T): Record<MemoryViewerBufferId, T> {
  return { L1: build('L1'), UB0: build('UB0'), UB1: build('UB1'),
    L0A: build('L0A'), L0B: build('L0B'), L0C: build('L0C') };
}

export const MEMORY_BUFFER_METAS: Record<MemoryViewerBufferId, BufferMeta> = {
  L1: {
    memId: 'L1',
    title: 'L1 Buffer (AIC-0)',
    subtitle: '512 KiB · 静态 PlanMemory × Trace 推算',
    capKiB: 512,
  },
  L0A: {memId: 'L0A', title: 'L0A (AIC-0)', subtitle: 'Matrix A', capKiB: 64},
  L0B: {memId: 'L0B', title: 'L0B (AIC-0)', subtitle: 'Matrix B', capKiB: 64},
  L0C: {memId: 'L0C', title: 'L0C (AIC-0)', subtitle: 'Accumulator', capKiB: 256},
  UB0: {
    memId: 'UB0',
    title: 'UB0 Unified Buffer (AIV-0)',
    subtitle: '256 KiB · 静态 PlanMemory × Trace 推算',
    capKiB: 256,
  },
  UB1: {
    memId: 'UB1',
    title: 'UB1 Unified Buffer (AIV-1)',
    subtitle: '256 KiB · 静态 PlanMemory × Trace 推算',
    capKiB: 256,
  },
};

export function formatHexAddr(kib: number): string {
  const bytes = Math.max(0, Math.round(kib * 1024));
  return `0x${bytes.toString(16).toUpperCase().padStart(5, '0')}`;
}

export function formatKiB(kib: number): string {
  if (kib > 0 && kib < 1) return `${Math.round(kib * 1024)} B`;
  return Math.abs(kib - Math.round(kib)) < 0.05 ? `${Math.round(kib)}K` : `${kib.toFixed(1)}K`;
}

/** At a given time each bank contributes just its current address watermark. */
export function combinedMemoryPeaks(datasets: MemoryBufferDataset[]) {
  const changes = new Map<number, {used: number; high: number}>();
  for (const {watermarkCurve} of datasets) {
    let prevUsed = 0, prevHigh = 0;
    for (const {t, usedKiB, highWaterKiB} of watermarkCurve) {
      const delta = changes.get(t) ?? {used: 0, high: 0};
      delta.used += usedKiB - prevUsed;
      delta.high += highWaterKiB - prevHigh;
      changes.set(t, delta);
      prevUsed = usedKiB;
      prevHigh = highWaterKiB;
    }
  }
  let used = 0, high = 0, peakUsedKiB = 0, peakWatermarkKiB = 0, peakFragKiB = 0;
  let prevTime = 0, highArea = 0, fragArea = 0;
  for (const [t, delta] of [...changes].sort((a, b) => a[0] - b[0])) {
    highArea += high * (t - prevTime);
    fragArea += (high - used) * (t - prevTime);
    prevTime = t;
    used += delta.used;
    high += delta.high;
    peakUsedKiB = Math.max(peakUsedKiB, used);
    peakWatermarkKiB = Math.max(peakWatermarkKiB, high);
    peakFragKiB = Math.max(peakFragKiB, high - used);
  }
  return {peakUsedKiB, peakWatermarkKiB, peakFragKiB, avgFragPct: highArea > 0 ? Math.round(100 * fragArea / highArea) : 0};
}

export function getBufferMemory(
  bufId: string | null | undefined,
  bufferPlanMap: ReadonlyMap<string, CannStaticBufferPlan>
): MemoryViewerBufferId | null {
  if (!bufId) return null;
  const plan = bufferPlanMap.get(bufId);
  if (plan) {
    return Object.hasOwn(MEMORY_BUFFER_METAS, plan.mem) ? plan.mem as MemoryViewerBufferId : null;
  }
  // Older traces can name a hardware slot without a matching PlanMemory entry.
  if (bufId.startsWith('L1/')) return 'L1';
  if (bufId.startsWith('UB0/')) return 'UB0';
  if (bufId.startsWith('UB1/')) return 'UB1';
  return null;
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function emptyDataset(memId: MemoryViewerBufferId, maxTime: number, capKiB: number): MemoryBufferDataset {
  const meta = MEMORY_BUFFER_METAS[memId];
  return {
    memId,
    title: meta.title,
    subtitle: '缺少编译期 PlanMemory 静态偏移表',
    capKiB,
    allocations: [],
    holes: [],
    conflicts: [],
    spills: [],
    stats: {
      capKiB,
      peakUsedKiB: 0,
      peakWatermarkKiB: 0,
      peakWatermarkPct: 0,
      peakFragKiB: 0,
      avgFragPct: 0,
      conflictCount: 0,
      spillCount: 0,
      totalSpillKiB: 0,
      avgReuseGap: null,
      minReuseGap: null,
      tensorCount: 0,
    },
    watermarkCurve: [
      { t: 0, usedKiB: 0, highWaterKiB: 0 },
      { t: maxTime, usedKiB: 0, highWaterKiB: 0 },
    ],
  };
}

/**
 * Derive Address × Time tensor allocations, fragmentation holes, overlap conflicts,
 * and compiler-tagged Spill/Reload arcs directly from `PlanMemory` static offsets + reconstructed PipelineEvents.
 */
export function buildMemoryDatasets(
  events: PipelineEvent[],
  maxTime: number,
  plan: MemoryPlanMode,
  isStepMode: boolean,
  bufferPlanMap: Map<string, CannStaticBufferPlan>,
  hasStaticMemoryPlan: boolean,
  capacities: Record<MemoryViewerBufferId, number>
): Record<MemoryViewerBufferId, MemoryBufferDataset> {
  if (!hasStaticMemoryPlan || bufferPlanMap.size === 0) {
    return perMemoryBank(mem => emptyDataset(mem, maxTime, capacities[mem]));
  }

  const byBuffer = perMemoryBank<MemoryAllocation[]>(() => []);
  const spillsByBuffer = perMemoryBank<MemorySpillLink[]>(() => []);

  // Index non-spill events by (trackIdx, iterId) for producer -> consumer matching
  const eventByTrackIter = new Map<string, PipelineEvent[]>();
  for (const ev of events) {
    if (ev.spillRole) continue;
    const key = `${ev.trackIdx}:${ev.iterId}`;
    const list = eventByTrackIter.get(key);
    if (list) list.push(ev);
    else eventByTrackIter.set(key, [ev]);
  }

  // Index compiler-tagged spill_out / reload events by (bufId, iterId)
  const spillOutMap = new Map<string, PipelineEvent>();
  const reloadMap = new Map<string, PipelineEvent>();
  for (const ev of events) {
    if (ev.spillRole === 'spill_out' && ev.srcBuf) {
      spillOutMap.set(`${ev.srcBuf}:${ev.iterId}`, ev);
    } else if (ev.spillRole === 'reload' && ev.dstBuf) {
      reloadMap.set(`${ev.dstBuf}:${ev.iterId}`, ev);
    }
  }

  const findConsumer = (trackIdx: number, iterId: number, bufId: string): PipelineEvent | null => {
    const list = eventByTrackIter.get(`${trackIdx}:${iterId}`);
    if (!list) return null;
    return list.find((e) => e.srcBuf === bufId || e.auxBuf === bufId) ?? list[0] ?? null;
  };

  let allocSeq = 1;
  const pushAlloc = (
    memId: MemoryViewerBufferId,
    bufId: string,
    tensorName: string,
    stream: StreamType,
    iterId: number,
    slot: MemoryAllocation['slot'],
    kind: MemoryAllocation['kind'],
    addrStartKiB: number,
    addrEndKiB: number,
    birth: number,
    writeEnd: number,
    readStart: number,
    death: number,
    producer: PipelineEvent | null,
    consumers: PipelineEvent[],
    extra?: { isSpilled?: boolean; spillId?: string; consumerLabelOverride?: string }
  ): MemoryAllocation => {
    const clampedBirth = Math.max(0, birth);
    const clampedDeath = Math.max(clampedBirth + (isStepMode ? 0.4 : 4), death);
    const clampedWriteEnd = Math.min(clampedDeath, Math.max(clampedBirth, writeEnd));
    const clampedReadStart = Math.min(clampedDeath, Math.max(clampedWriteEnd, readStart));

    const alloc: MemoryAllocation = {
      id: `${memId}_${allocSeq++}`,
      memId,
      bufId,
      tensorName,
      stream,
      iterId,
      slot,
      kind,
      addrStartKiB: round1(addrStartKiB),
      addrEndKiB: round1(addrEndKiB),
      sizeKiB: round1(addrEndKiB - addrStartKiB),
      birth: clampedBirth,
      writeEnd: clampedWriteEnd,
      readStart: clampedReadStart,
      death: clampedDeath,
      producerEventId: producer?.id ?? null,
      consumerEventIds: consumers.map((c) => c.id),
      producerName: producer?.name ?? (kind === 'reserved' ? 'Static PlanMemory' : '无写入记录'),
      consumerName:
        extra?.consumerLabelOverride ??
        (consumers.length > 0 ? consumers.map((c) => c.name).join(', ') : 'End of Kernel'),
      irLine: producer?.irLine ?? consumers[0]?.irLine ?? null,
      reuseGap: null,
      prevAllocId: null,
      hasConflict: false,
      isSpilled: extra?.isSpilled,
      spillId: extra?.spillId,
    };
    byBuffer[memId].push(alloc);
    return alloc;
  };

  // Resolve address range from compiler PlanMemory (with optional what-if layout simulator for fragmented/conflict)
  const resolveAddr = (bufId: string, iterId: number): [number, number] => {
    const entry = bufferPlanMap.get(bufId);
    let a0 = entry ? entry.offsetKiB : 0;
    let a1 = entry ? entry.offsetKiB + entry.sizeKiB : 32;
    const size = a1 - a0;

    if (plan === 'fragmented') {
      if (bufId.startsWith('L1/')) {
        if (bufId === 'L1/A0') [a0, a1] = [0, 85.3];
        else if (bufId === 'L1/A1') [a0, a1] = [104, 189.3];
        else if (bufId === 'L1/B0') [a0, a1] = [208, 293.3];
        else if (bufId === 'L1/B1') [a0, a1] = [312, 397.3];
        else if (bufId === 'L1/Rsv') [a0, a1] = [416, 504];
      } else {
        const suffix = bufId.slice(4);
        if (suffix === 'In0') [a0, a1] = [0, 32];
        else if (suffix === 'In1') [a0, a1] = [44, 76];
        else if (suffix === 'Tmp0') [a0, a1] = [88, 120];
        else if (suffix === 'Tmp1') [a0, a1] = [132, 164];
        else if (suffix === 'Out0') [a0, a1] = [168, 184];
        else if (suffix === 'Out1') [a0, a1] = [188, 204];
        else if (suffix === 'RF') [a0, a1] = [208, 224];
        else if (suffix === 'Rsv') [a0, a1] = [232, 256];
        if ((suffix === 'Tmp0' || suffix === 'Tmp1') && iterId % 4 >= 2) {
          a0 += 4;
          a1 = a0 + size;
        }
      }
    }

    return [round1(a0), round1(a1)];
  };

  const memTimeBounds = perMemoryBank(() => ({min: Infinity, max: 0}));
  const recordTime = (memId: MemoryViewerBufferId, s: number, e: number) => {
    if (s < memTimeBounds[memId].min) memTimeBounds[memId].min = s;
    if (e > memTimeBounds[memId].max) memTimeBounds[memId].max = e;
  };

  // Deduplicate when micro-ops are expanded (group by bufId + iterId so a split op forms one tensor lifetime)
  const seenAllocKey = new Set<string>();

  for (const ev of events) {
    if (ev.spillRole) continue;
    const dstMem = getBufferMemory(ev.dstBuf, bufferPlanMap);
    const auxMem = getBufferMemory(ev.auxBuf, bufferPlanMap);
    const srcMem = getBufferMemory(ev.srcBuf, bufferPlanMap);

    // 1. L1 Matrix A / B loads (track 1 -> consumed by track 2 MTE1)
    if (dstMem === 'L1' && ev.dstBuf) {
      const kKey = `L1:${ev.dstBuf}:${ev.iterId}`;
      if (seenAllocKey.has(kKey)) continue;
      seenAllocKey.add(kKey);

      const sameProducers = (eventByTrackIter.get(`${ev.trackIdx}:${ev.iterId}`) ?? []).filter(
        (e) => e.dstBuf === ev.dstBuf
      );
      const prodStart = Math.min(...sameProducers.map((e) => e.start));
      const prodEnd = Math.max(...sameProducers.map((e) => e.end));
      const consumer = findConsumer(2, ev.iterId, ev.dstBuf);
      const [a0, a1] = resolveAddr(ev.dstBuf, ev.iterId);

      let birth = prodStart;
      let writeEnd = prodEnd;
      const readStart = consumer ? consumer.start : prodEnd;
      let death = consumer ? Math.max(prodEnd, consumer.end) : prodEnd;

      if (plan === 'conflict' && ev.iterId >= 2 && ev.iterId % 2 === 0 && !isStepMode) {
        const earlyShift = ev.routes?.includes('gm_to_l1_a') ? 56 : 44;
        birth = Math.max(0, birth - earlyShift);
        writeEnd = Math.max(birth + 20, writeEnd - earlyShift * 0.5);
      } else if (plan === 'conflict' && ev.iterId >= 2 && ev.iterId % 2 === 0 && isStepMode) {
        birth = Math.max(0, birth - 18);
      }
      if (plan === 'conflict' && ev.iterId % 2 === 0 && ev.iterId <= 4) {
        death += isStepMode ? 24 : 88;
      }

      recordTime('L1', birth, death);
      pushAlloc(
        'L1',
        ev.dstBuf,
        ev.version,
        ev.stream,
        ev.iterId,
        ev.slot,
        'tensor',
        a0,
        a1,
        birth,
        writeEnd,
        readStart,
        death,
        ev,
        consumer ? [consumer] : []
      );
    }

    // 2. UB0 / UB1 Input Loads (track 6 / 11 -> Vector track 7 / 12)
    if ((dstMem === 'UB0' || dstMem === 'UB1') && ev.dstBuf && ev.pipe === 'MTE2') {
      const kKey = `${dstMem}:${ev.dstBuf}:${ev.iterId}`;
      if (seenAllocKey.has(kKey)) continue;
      seenAllocKey.add(kKey);

      const vecTrack = dstMem === 'UB0' ? 7 : 12;
      const consumer = findConsumer(vecTrack, ev.iterId, ev.dstBuf);
      const [a0, a1] = resolveAddr(ev.dstBuf, ev.iterId);
      let birth = ev.start;
      const writeEnd = ev.end;
      const readStart = consumer ? consumer.start : ev.end;
      let death = consumer ? Math.max(ev.end, consumer.end) : ev.end;

      if (plan === 'conflict' && ev.iterId >= 2 && ev.iterId % 2 === 0) {
        birth = Math.max(0, birth - (isStepMode ? 12 : 42));
      }
      if (plan === 'conflict' && ev.iterId % 2 === 0 && ev.iterId <= 4) {
        death += isStepMode ? 16 : 64;
      }

      recordTime(dstMem, birth, death);
      pushAlloc(
        dstMem,
        ev.dstBuf,
        ev.version,
        ev.stream,
        ev.iterId,
        ev.slot,
        'tensor',
        a0,
        a1,
        birth,
        writeEnd,
        readStart,
        death,
        ev,
        consumer ? [consumer] : []
      );
    }

    // 3. UB0 / UB1 Vector Tmp Buffers -> check if real compiler-tagged Spill/Reload events exist!
    if ((dstMem === 'UB0' || dstMem === 'UB1') && ev.dstBuf && ev.pipe === 'Vector') {
      const kKey = `${dstMem}:${ev.dstBuf}:${ev.iterId}`;
      if (seenAllocKey.has(kKey)) continue;
      seenAllocKey.add(kKey);

      const sameProducers = (eventByTrackIter.get(`${ev.trackIdx}:${ev.iterId}`) ?? []).filter(
        (e) => e.dstBuf === ev.dstBuf
      );
      const prodStart = Math.min(...sameProducers.map((e) => e.start));
      const prodEnd = Math.max(...sameProducers.map((e) => e.end));
      const rfTrack = dstMem === 'UB0' ? 8 : 13;
      const consumer = findConsumer(rfTrack, ev.iterId, ev.dstBuf);
      const [a0, a1] = resolveAddr(ev.dstBuf, ev.iterId);
      const birth = prodStart;
      const writeEnd = prodEnd;
      const readStart = consumer ? consumer.start : prodEnd;
      const death = consumer ? Math.max(prodEnd, consumer.end) : prodEnd;

      const spillOutEv = spillOutMap.get(`${ev.dstBuf}:${ev.iterId}`);
      const reloadEv = reloadMap.get(`${ev.dstBuf}:${ev.iterId}`);

      if (spillOutEv && reloadEv && !isStepMode) {
        const spillOutT = spillOutEv.end;
        const reloadT = reloadEv.start;
        const spillId = spillOutEv.spillGroupId ?? `spill_${dstMem}_k${ev.iterId}`;
        const reloadA0 = plan === 'fragmented' ? Math.max(0, a0 - 12) : a0;
        const reloadA1 = reloadA0 + (a1 - a0);

        const partA = pushAlloc(
          dstMem,
          ev.dstBuf,
          `${ev.version} (Spill前)`,
          ev.stream,
          ev.iterId,
          ev.slot,
          'tensor',
          a0,
          a1,
          birth,
          spillOutT,
          spillOutT,
          spillOutT,
          ev,
          [spillOutEv],
          {
            isSpilled: true,
            spillId,
            consumerLabelOverride: `${spillOutEv.name} → GM`,
          }
        );

        const partB = pushAlloc(
          dstMem,
          ev.dstBuf,
          `${ev.version} (Reload)`,
          ev.stream,
          ev.iterId,
          'Spill',
          'reload',
          reloadA0,
          reloadA1,
          reloadT,
          reloadEv.end,
          reloadEv.end,
          death,
          reloadEv,
          consumer ? [consumer] : []
        );

        spillsByBuffer[dstMem].push({
          id: spillId,
          memId: dstMem,
          tensorName: ev.version,
          iterId: ev.iterId,
          sizeKiB: round1(a1 - a0),
          spillOutTime: spillOutT,
          reloadTime: reloadT,
          fromAddrStartKiB: a0,
          fromAddrEndKiB: a1,
          toAddrStartKiB: reloadA0,
          toAddrEndKiB: reloadA1,
          fromAllocId: partA.id,
          toAllocId: partB.id,
          gmOffsetStr: spillOutEv.spillGmOffset ?? 'GM+Workspace',
          penaltyCycles: Math.max(1, Math.round(reloadEv.end - spillOutEv.start)),
          reason: `编译器 Spill Pass 显式标记 (${spillOutEv.name} → ${reloadEv.name})`,
        });
        recordTime(dstMem, birth, death);
      } else {
        recordTime(dstMem, birth, death);
        pushAlloc(
          dstMem,
          ev.dstBuf,
          ev.version,
          ev.stream,
          ev.iterId,
          ev.slot,
          'tensor',
          a0,
          a1,
          birth,
          writeEnd,
          readStart,
          death,
          ev,
          consumer ? [consumer] : []
        );
      }
    }

    // 4. UB0 / UB1 Output Buffers written by VF/RF (auxBuf) -> consumed by MTE3
    if ((auxMem === 'UB0' || auxMem === 'UB1') && ev.auxBuf && ev.pipe === 'RF') {
      const kKey = `${auxMem}:${ev.auxBuf}:${ev.iterId}`;
      if (!seenAllocKey.has(kKey)) {
        seenAllocKey.add(kKey);
        const sameProducers = (eventByTrackIter.get(`${ev.trackIdx}:${ev.iterId}`) ?? []).filter(
          (e) => e.auxBuf === ev.auxBuf
        );
        const prodStart = Math.min(...sameProducers.map((e) => e.start));
        const prodEnd = Math.max(...sameProducers.map((e) => e.end));
        const mte3Track = auxMem === 'UB0' ? 9 : 14;
        const consumer = findConsumer(mte3Track, ev.iterId, ev.auxBuf);
        const [a0, a1] = resolveAddr(ev.auxBuf, ev.iterId);
        const birth = prodStart;
        const writeEnd = prodEnd;
        const readStart = consumer ? consumer.start : prodEnd;
        const death = consumer ? Math.max(prodEnd, consumer.end) : prodEnd;

        recordTime(auxMem, birth, death);
        pushAlloc(
          auxMem,
          ev.auxBuf,
          consumer ? consumer.version : `Out@k${ev.iterId}`,
          'Out',
          ev.iterId,
          ev.slot,
          'tensor',
          a0,
          a1,
          birth,
          writeEnd,
          readStart,
          death,
          ev,
          consumer ? [consumer] : []
        );
      }
    }

    // 5. UB0 / UB1 RF Staging buffer (srcBuf = UB0/RF or UB1/RF)
    if ((srcMem === 'UB0' || srcMem === 'UB1') && ev.srcBuf && ev.pipe === 'RF') {
      const kKey = `${srcMem}:${ev.srcBuf}:${ev.iterId}`;
      if (!seenAllocKey.has(kKey)) {
        seenAllocKey.add(kKey);
        const sameProducers = (eventByTrackIter.get(`${ev.trackIdx}:${ev.iterId}`) ?? []).filter(
          (e) => e.srcBuf === ev.srcBuf
        );
        const prodStart = Math.min(...sameProducers.map((e) => e.start));
        const prodEnd = Math.max(...sameProducers.map((e) => e.end));
        const [a0, a1] = resolveAddr(ev.srcBuf, ev.iterId);
        let birth = prodStart;
        const death = prodEnd;
        if (plan === 'conflict' && ev.iterId >= 1 && !isStepMode) {
          birth = Math.max(0, birth - 16);
        }
        recordTime(srcMem, birth, death);
        pushAlloc(
          srcMem,
          ev.srcBuf,
          ev.version,
          'RF',
          ev.iterId,
          'Shared',
          'tensor',
          a0,
          a1,
          birth,
          birth + (death - birth) * 0.45,
          birth + (death - birth) * 0.45,
          death,
          ev,
          [ev]
        );
      }
    }
  }

  // Imported IR can reference planned buffers without the load/store pairs of the built-in kernels.
  // Only show the interval covered by those accesses when a producer is missing.
  const otherAccesses = new Map<string, {
    entry: CannStaticBufferPlan;
    memId: MemoryViewerBufferId;
    accesses: PipelineEvent[];
  }>();
  for (const ev of events) {
    if (ev.spillRole) continue;
    for (const bufId of new Set([ev.srcBuf, ev.dstBuf, ev.auxBuf])) {
      if (!bufId) continue;
      const memId = getBufferMemory(bufId, bufferPlanMap);
      const key = `${memId}:${bufId}:${ev.iterId}`;
      if (!memId || seenAllocKey.has(key)) continue;
      const entry = bufferPlanMap.get(bufId);
      if (!entry || entry.reservedOnly) continue;
      const group = otherAccesses.get(key);
      if (group) group.accesses.push(ev);
      else otherAccesses.set(key, { entry, memId, accesses: [ev] });
    }
  }
  for (const { entry, memId, accesses } of otherAccesses.values()) {
    accesses.sort((a, b) => a.start - b.start);
    const first = accesses[0];
    const writes = accesses.filter((ev) => ev.dstBuf === entry.bufId);
    const reads = accesses.filter((ev) => ev.srcBuf === entry.bufId || ev.auxBuf === entry.bufId);
    const death = accesses.reduce((end, ev) => Math.max(end, ev.end), first.end);
    const writeEnd = writes.reduce((end, ev) => Math.max(end, ev.end), first.start);
    const [addrStart, addrEnd] = resolveAddr(entry.bufId, first.iterId);
    const stream = Object.hasOwn(STREAM_COLORS, entry.stream) ? entry.stream : first.stream;
    recordTime(memId, first.start, death);
    pushAlloc(
      memId, entry.bufId, entry.bufId, stream, first.iterId, first.slot, 'tensor',
      addrStart, addrEnd, first.start, writeEnd, reads[0]?.start ?? writeEnd, death,
      writes[0] ?? null, reads
    );
  }

  // Static Reserved Regions from PlanMemory (`reservedOnly: true`)
  for (const planEntry of bufferPlanMap.values()) {
    if (!planEntry.reservedOnly) continue;
    const memId = getBufferMemory(planEntry.bufId, bufferPlanMap);
    if (!memId) continue;
    const bounds = memTimeBounds[memId];
    if (!Number.isFinite(bounds.min) || bounds.max <= bounds.min) continue;
    const [r0, r1] = resolveAddr(planEntry.bufId, 0);
    if (r1 > r0) {
      pushAlloc(
        memId,
        planEntry.bufId,
        `${planEntry.bufId} (PlanMemory 预留)`,
        'Rsv',
        -1,
        'Reserved',
        'reserved',
        r0,
        r1,
        bounds.min,
        bounds.min,
        bounds.min,
        bounds.max,
        null,
        []
      );
    }
  }

  return perMemoryBank(mem => analyzeSingleBuffer(mem, byBuffer[mem], spillsByBuffer[mem], maxTime, capacities[mem]));
}

export function analyzeSingleBuffer(
  memId: MemoryViewerBufferId,
  allocations: MemoryAllocation[],
  spills: MemorySpillLink[],
  maxTime: number,
  capKiB: number,
  identity: 'logical-version' | 'physical-buffer' = 'logical-version'
): MemoryBufferDataset {
  const meta = MEMORY_BUFFER_METAS[memId];

  allocations.sort((a, b) => a.birth - b.birth || a.addrStartKiB - b.addrStartKiB);

  const bySlot = new Map<string, MemoryAllocation[]>();
  for (const alloc of allocations) {
    alloc.hasConflict = false;
    alloc.reuseGap = null;
    alloc.prevAllocId = null;
    if (alloc.kind === 'reserved' || alloc.kind === 'inferred') continue;
    const key = JSON.stringify([alloc.bufId, alloc.addrStartKiB, alloc.addrEndKiB]);
    const list = bySlot.get(key);
    if (list) list.push(alloc);
    else bySlot.set(key, [alloc]);
  }

  type Residence = { first: MemoryAllocation; last: MemoryAllocation; accesses: MemoryAllocation[] };
  const residences: Residence[] = [];
  const positiveOrNegGaps: number[] = [];
  for (const list of bySlot.values()) {
    let residence: Residence | undefined;
    for (const cur of list) {
      // Imported instructions can read and write the same physical slot in flight.
      // PC occurrences alone do not identify independently live tensor versions.
      if (identity === 'physical-buffer' && residence && cur.birth < residence.last.death) {
        residence.accesses.push(cur);
        if (cur.death > residence.last.death) residence.last = cur;
        continue;
      }
      const prev = residence?.last;
      if (prev && !(prev.spillId && prev.spillId === cur.spillId)) {
        cur.reuseGap = round1(cur.birth - prev.death);
        cur.prevAllocId = prev.id;
        positiveOrNegGaps.push(cur.reuseGap);
      }
      residence = {first: cur, last: cur, accesses: [cur]};
      residences.push(residence);
    }
  }

  const conflicts: MemoryConflict[] = [];
  residences.sort((a, b) => a.first.birth - b.first.birth);
  for (let i = 0; i < residences.length; i++) {
    const left = residences[i], a = left.first;
    for (let j = i + 1; j < residences.length; j++) {
      const right = residences[j], b = right.first;
      if (b.birth >= left.last.death) break;
      if (identity === 'physical-buffer' && a.bufId === b.bufId) continue;
      const tStart = b.birth;
      const tEnd = Math.min(left.last.death, right.last.death);
      if (tEnd <= tStart) continue;

      const addrStart = Math.max(a.addrStartKiB, b.addrStartKiB);
      const addrEnd = Math.min(a.addrEndKiB, b.addrEndKiB);
      if (addrEnd <= addrStart) continue;

      for (const access of [...left.accesses, ...right.accesses]) {
        if (access.birth < tEnd && tStart < access.death) access.hasConflict = true;
      }
      conflicts.push({
        id: `conf_${memId}_${conflicts.length + 1}`,
        memId,
        tStart,
        tEnd,
        addrStartKiB: addrStart,
        addrEndKiB: addrEnd,
        overlapKiB: addrEnd - addrStart,
        overlapDur: tEnd - tStart,
        allocAId: left.accesses.find(access => access.birth <= tStart && access.death > tStart)!.id,
        allocBId: b.id,
        allocALabel: a.tensorName === a.bufId ? a.bufId : `${a.tensorName} (${a.bufId})`,
        allocBLabel: b.tensorName === b.bufId ? b.bufId : `${b.tensorName} (${b.bufId})`,
        reason:
          a.bufId === b.bufId
            ? `槽位 ${a.bufId} 的访问区间重叠，具体读写顺序需结合指令确认`
            : '两个缓冲区的推算存活期占用了同一段地址。',
      });
    }
  }

  // 2D Sweep-Line for external fragmentation holes & watermark curve
  const timePointsSet = new Set<number>([0, maxTime]);
  for (const a of allocations) {
    timePointsSet.add(a.birth);
    timePointsSet.add(a.death);
  }
  const timePoints = Array.from(timePointsSet).sort((a, b) => a - b);

  const rawHoles: MemoryHole[] = [];
  const watermarkCurve: { t: number; usedKiB: number; highWaterKiB: number }[] = [];

  let peakUsedKiB = 0;
  let peakWatermarkKiB = 0;
  let peakFragKiB = 0;
  let weightedFragSum = 0;
  let weightedHighWaterSum = 0;

  for (let i = 0; i < timePoints.length - 1; i++) {
    const t0 = timePoints[i];
    const t1 = timePoints[i + 1];
    const dt = t1 - t0;
    if (dt <= 0) continue;
    const mid = (t0 + t1) * 0.5;

    const active = allocations.filter((a) => a.birth <= mid && a.death >= mid);
    if (active.length === 0) {
      watermarkCurve.push({ t: t0, usedKiB: 0, highWaterKiB: 0 });
      continue;
    }

    const intervals = active
      .map((a) => [a.addrStartKiB, a.addrEndKiB] as [number, number])
      .sort((x, y) => x[0] - y[0]);

    const merged: [number, number][] = [];
    for (const [s, e] of intervals) {
      if (merged.length === 0 || s > merged[merged.length - 1][1]) {
        merged.push([s, e]);
      } else {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], e);
      }
    }

    let usedKiB = 0;
    for (const [s, e] of merged) usedKiB += e - s;
    const highWaterKiB = merged[merged.length - 1][1];
    const fragKiB = Math.max(0, highWaterKiB - usedKiB);

    if (usedKiB > peakUsedKiB) peakUsedKiB = usedKiB;
    if (highWaterKiB > peakWatermarkKiB) peakWatermarkKiB = highWaterKiB;
    if (fragKiB > peakFragKiB) peakFragKiB = fragKiB;

    const hasNonReserved = active.some((a) => a.kind !== 'reserved');
    if (hasNonReserved && highWaterKiB > 0) {
      weightedFragSum += fragKiB * dt;
      weightedHighWaterSum += highWaterKiB * dt;
    }

    watermarkCurve.push({ t: t0, usedKiB, highWaterKiB });

    if (hasNonReserved) {
      let cursor = 0;
      for (const [s, e] of merged) {
        if (s - cursor >= 4) {
          const isStaticAlignGap =
            (memId === 'UB0' || memId === 'UB1') &&
            Math.abs(cursor - 176) < 1 &&
            Math.abs(s - 192) < 1;
          rawHoles.push({
            id: '',
            memId,
            tStart: t0,
            tEnd: t1,
            addrStartKiB: round1(cursor),
            addrEndKiB: round1(s),
            sizeKiB: round1(s - cursor),
            reason: isStaticAlignGap
              ? 'PlanMemory 静态对齐空洞 (UB/RF 与 UB/Rsv 之间)'
              : cursor === 0
                ? '低地址槽位释放后尚未被复用，形成外部空洞'
                : '活跃张量间存在非连续空闲段（外部碎片）',
          });
        }
        cursor = Math.max(cursor, e);
      }
    }
  }
  watermarkCurve.push({ t: maxTime, usedKiB: 0, highWaterKiB: 0 });

  const holes: MemoryHole[] = [];
  const activeHoleMap = new Map<string, MemoryHole>();
  let holeSeq = 1;
  for (const h of rawHoles) {
    const key = `${h.addrStartKiB.toFixed(1)}-${h.addrEndKiB.toFixed(1)}`;
    const prev = activeHoleMap.get(key);
    if (prev && Math.abs(prev.tEnd - h.tStart) < 0.2) {
      prev.tEnd = h.tEnd;
    } else {
      const mergedHole: MemoryHole = { ...h, id: `hole_${memId}_${holeSeq++}` };
      holes.push(mergedHole);
      activeHoleMap.set(key, mergedHole);
    }
  }

  const avgReuseGap =
    positiveOrNegGaps.length > 0
      ? round1(positiveOrNegGaps.reduce((s, v) => s + v, 0) / positiveOrNegGaps.length)
      : null;
  const minReuseGap =
    positiveOrNegGaps.length > 0 ? round1(Math.min(...positiveOrNegGaps)) : null;

  const stats: MemoryBufferStats = {
    capKiB,
    peakUsedKiB,
    peakWatermarkKiB,
    peakWatermarkPct: Math.min(100, Math.round((peakWatermarkKiB / capKiB) * 100)),
    peakFragKiB,
    avgFragPct:
      weightedHighWaterSum > 0
        ? Math.round((weightedFragSum / weightedHighWaterSum) * 100)
        : 0,
    conflictCount: conflicts.length,
    spillCount: spills.length,
    totalSpillKiB: round1(spills.reduce((s, sp) => s + sp.sizeKiB, 0)),
    avgReuseGap,
    minReuseGap,
    tensorCount: residences.length,
  };

  return {
    memId,
    title: meta.title,
    subtitle: `${capKiB} KiB · PlanMemory × 事件`,
    capKiB,
    // Inferred extents form the background. A measured access wins hit testing at the same address.
    allocations: [...allocations.filter(a => a.kind === 'inferred'), ...allocations.filter(a => a.kind !== 'inferred')],
    holes,
    conflicts,
    spills,
    stats,
    watermarkCurve,
  };
}
