import { streamColor } from '../data/chipGeometry';
import { touchesBuffer } from './AddressMemory';
import type { ChipHardwareProfile } from '../data/hardwareProfiles';
import type {
  BufferRegionDef,
  BusRouteDef,
  ComputeCardDef,
  DataLineageResult,
  LineageHop,
  PipelineEvent,
  RawPipelineEvent,
  StreamType,
} from '../types/pipeline';
import type { TimelineStore } from './TimelineStore';
import { validFrequency } from './TimeDisplay';

export function resolveRouteStreams(
  event: RawPipelineEvent & Pick<PipelineEvent, 'readStreams' | 'writeStreams' | 'gmTensor' | 'copyColors'>, profile: ChipHardwareProfile,
  lookup: (id: string) => BufferRegionDef | undefined = id => profile.bufferRegions.find(b => b.id === id)
): Record<string, StreamType> {
  const region = (id: string | undefined, streams?: Record<string, StreamType>) => {
    const buf = id ? lookup(id) : undefined;
    return buf && streams?.[buf.id] ? { ...buf, stream: streams[buf.id] } : buf;
  };
  const reads = (event.memoryOperands?.reads ?? [event.srcBuf, event.pipe === 'RF' ? undefined : event.auxBuf])
    .map(id => region(id, event.readStreams));
  const writes = (event.memoryOperands?.writes ?? [event.dstBuf, event.pipe === 'RF' ? event.auxBuf : undefined])
    .map(id => region(id, event.writeStreams));
  const streams: Record<string, StreamType> = {};
  const matches = (buf: BufferRegionDef | undefined, label: string) =>
    buf && (buf.id === label || buf.mem === label.split('/')[0]);
  for (const key of event.routes ?? []) {
    const route = profile.busRoutes[key];
    if (!route) continue;
    if (event.copyColors?.length) {
      streams[key] = event.copyColors[0].stream;
      continue;
    }
    if (event.gmTensor && (route.srcLabel.startsWith('GM/') || route.dstLabel.startsWith('GM/'))) {
      streams[key] = event.readStreams?.GM ?? event.writeStreams?.GM ?? event.gmTensor.stream;
      continue;
    }
    const named = (direction: 'read' | 'write', label: string) => {
      const mem = label.split('/')[0];
      const hint = event.localAccessHints?.find(h => h.mem === mem && h.direction === direction && h.buffer);
      return hint && (direction === 'read' ? event.readStreams : event.writeStreams)?.[mem + '/' + hint.buffer];
    };
    const namedStream = named('read', route.srcLabel) ?? named('write', route.dstLabel);
    if (namedStream) {
      streams[key] = namedStream;
      continue;
    }
    const src = reads.find(b => matches(b, route.srcLabel)) ?? writes.find(b => matches(b, route.srcLabel));
    const dst = writes.find(b => matches(b, route.dstLabel)) ?? reads.find(b => matches(b, route.dstLabel));
    // Off-chip transfers use the color of the visible on-chip operand.
    const operand = dst?.group === 'gm' ? src ?? dst : dst ?? src;
    streams[key] = operand?.stream ?? event.readStreams?.[route.srcLabel.split('/')[0]]
      ?? event.writeStreams?.[route.dstLabel.split('/')[0]] ?? event.stream;
  }
  return streams;
}

/** GM DMA bytes belong only to the external leg (a FixPipe cast may change the internal byte count). */
export function transferBytes(ev: PipelineEvent, route: BusRouteDef): number | null {
  const gmRead = route.srcLabel.startsWith('GM/');
  const gmWrite = route.dstLabel.startsWith('GM/');
  const access = ev.gmAccess;
  if (access && ((gmRead && access.direction === 'read') || (gmWrite && access.direction === 'write'))) {
    return Number.isSafeInteger(access.bytes) && access.bytes >= 0 ? access.bytes : null;
  }
  // The compiler may resolve a tile's size even when its rotating start address is ambiguous.
  const footprint = ev.localAccessHints?.find(h => !h.scopeFootprint && h.accessBytes != null && (
    (h.direction === 'write' && h.mem === route.dstLabel.split('/')[0]) ||
    (h.direction === 'read' && h.mem === route.srcLabel.split('/')[0])
  ));
  if (footprint?.accessBytes != null) return footprint.accessBytes * (footprint.burstCount ?? 1);
  if (access || (!gmRead && !gmWrite && ev.routes?.length !== 1)) return null;
  const kib = ev.transferKiB;
  return kib !== undefined && Number.isFinite(kib) && kib >= 0 ? Math.round(kib * 1024) : null;
}

export function computeBusThroughput(
  route: BusRouteDef, ev: PipelineEvent, freqGHz: number | undefined
) {
  const bytes = transferBytes(ev, route);
  const cycles = ev.cycleEnd - ev.cycleStart;
  if (bytes === null || !Number.isFinite(cycles) || cycles <= 0 || !validFrequency(freqGHz)) return null;
  const bytesPerCyc = bytes / cycles;
  const throughputGBs = bytesPerCyc * freqGHz;
  const bwPct = route.peakGBs > 0 ? 100 * throughputGBs / route.peakGBs : null;
  return { throughputGBs, bytesPerCyc, bwPct };
}

function shortBufLabel(bufId: string): string {
  if (bufId === 'GM/A_gm') return 'GM[A]';
  if (bufId === 'GM/B_gm') return 'GM[B]';
  if (bufId === 'GM/Y_gm') return 'GM[Y]';
  if (bufId === 'GM/Out_gm') return 'GM[Out]';
  return bufId;
}

function extractSlotIndexFromBuf(bufId: string): 0 | 1 | null {
  if (bufId.endsWith('0')) return 0;
  if (bufId.endsWith('1')) return 1;
  return null;
}

function findBestEventForBuf(
  store: TimelineStore,
  bufId: string,
  playhead: number
): PipelineEvent | null {
  const matches = store.events.filter(
    (e) => touchesBuffer(e, bufId)
  );
  if (matches.length === 0) return null;
  const live = matches.find((e) => e.start <= playhead && playhead < e.end);
  if (live) return live;
  const past = matches.filter((e) => e.end <= playhead);
  if (past.length > 0) return past[past.length - 1];
  return matches[0];
}

function findIterEvent(
  store: TimelineStore,
  iterId: number,
  predicate: (ev: PipelineEvent) => boolean
): PipelineEvent | undefined {
  return store.events.find((e) => e.iterId === iterId && predicate(e));
}

/**
 * Compute full upstream-to-downstream tensor data lineage across GM / AIC / AIV-0 / AIV-1.
 */
export function computeDataLineage(
  store: TimelineStore,
  selectedEvent: PipelineEvent | null,
  selectedBufId: string | null,
  playhead: number
): DataLineageResult | null {
  if (!selectedBufId && !selectedEvent) return null;
  if (!selectedBufId && selectedEvent?.controlOperation) return null;

  const seedType: 'buf' | 'event' = selectedBufId ? 'buf' : 'event';
  const refEvent = selectedBufId
    ? findBestEventForBuf(store, selectedBufId, playhead)
    : selectedEvent;

  const explicitSlot = selectedBufId ? extractSlotIndexFromBuf(selectedBufId) : null;
  const iterId = refEvent ? refEvent.iterId : explicitSlot !== null ? explicitSlot : 0;
  const s: 0 | 1 = explicitSlot !== null ? explicitSlot : ((iterId % 2) as 0 | 1);
  const slotName: 'Ping' | 'Pong' = s === 0 ? 'Ping' : 'Pong';

  const bufIds = new Set<string>();
  const routeKeys = new Set<string>();
  const computeIds = new Set<ComputeCardDef['id']>();
  const portIds = new Set<string>();
  const subunitIds = new Set<string>();
  const eventIds = new Set<number>();
  const hops: LineageHop[] = [];

  const addBuf = (id: string, isSeed = false, eventId?: number) => {
    bufIds.add(id);
    if (!hops.some((h) => h.kind === 'buf' && h.bufId === id)) {
      hops.push({
        id: `buf:${id}`,
        label: shortBufLabel(id),
        kind: 'buf',
        stream: refEvent?.writeStreams?.[id]
          ?? (refEvent?.memoryOperands?.writes.includes(id) ? undefined : refEvent?.readStreams?.[id])
          ?? store.bufferMap.get(id)?.stream ?? 'A',
        isSeed,
        bufId: id,
        eventId,
      });
    }
  };

  const addUnit = (
    unitId: ComputeCardDef['id'],
    label: string,
    stream: StreamType,
    isSeed = false,
    eventId?: number
  ) => {
    computeIds.add(unitId);
    if (!hops.some((h) => h.kind === 'unit' && h.unitId === unitId)) {
      hops.push({
        id: `unit:${unitId}`,
        label,
        kind: 'unit',
        stream,
        isSeed,
        unitId,
        eventId,
      });
    }
  };

  if (store.addressLives) {
    if (selectedBufId) addBuf(selectedBufId, true);
    if (refEvent) {
      const operands = refEvent.memoryOperands;
      for (const buf of operands?.reads ?? [refEvent.srcBuf, refEvent.auxBuf]) {
        if (buf && store.bufferMap.has(buf)) addBuf(buf, buf === selectedBufId, refEvent.id);
      }
      if (refEvent.computeUnit) addUnit(refEvent.computeUnit, refEvent.computeUnit, refEvent.stream, !selectedBufId, refEvent.id);
      for (const buf of operands?.writes ?? [refEvent.dstBuf]) {
        if (buf && store.bufferMap.has(buf)) addBuf(buf, buf === selectedBufId, refEvent.id);
      }
      for (const span of refEvent.localRanges ?? []) addBuf(span.bufId, span.bufId === selectedBufId, refEvent.id);
      for (const route of refEvent.routes ?? []) routeKeys.add(route);
      eventIds.add(refEvent.id);
    }
    const memIds = new Set([...bufIds].flatMap(id => store.bufferMap.get(id)?.mem ?? []));
    return { title: '指令操作数', seedType, iterId: null, slot: null, accentHex: '#2563eb',
      bufIds, memIds, routeKeys, computeIds, portIds, subunitIds, eventIds, hops };
  }
  const evLdA = findIterEvent(store, iterId, (e) => !!e.routes?.includes('gm_to_l1_a'));
  const evLdB = findIterEvent(store, iterId, (e) => !!e.routes?.includes('gm_to_l1_b'));
  const evL0A = findIterEvent(store, iterId, (e) => !!e.routes?.includes('l1_to_l0a'));
  const evL0B = findIterEvent(store, iterId, (e) => !!e.routes?.includes('l1_to_l0b'));
  const evCube = findIterEvent(store, iterId, (e) => e.trackIdx === 3);
  const evFix = findIterEvent(store, iterId, (e) => e.trackIdx === 4);
  const evU0In = findIterEvent(store, iterId, (e) => e.trackIdx === 6);
  const evV0 = findIterEvent(store, iterId, (e) => e.trackIdx === 7);
  const evRF0 = findIterEvent(store, iterId, (e) => e.trackIdx === 8);
  const evU0Out = findIterEvent(store, iterId, (e) => e.trackIdx === 9);
  const evU1In = findIterEvent(store, iterId, (e) => e.trackIdx === 11);
  const evV1 = findIterEvent(store, iterId, (e) => e.trackIdx === 12);
  const evRF1 = findIterEvent(store, iterId, (e) => e.trackIdx === 13);
  const evU1Out = findIterEvent(store, iterId, (e) => e.trackIdx === 14);

  const trackEvents = (evs: (PipelineEvent | undefined)[]) => {
    for (const e of evs) {
      if (e) eventIds.add(e.id);
    }
  };

  const addABranch = (seedBuf?: string) => {
    addBuf('GM/A_gm', seedBuf === 'GM/A_gm', evLdA?.id);
    addBuf(`L1/A${s}`, seedBuf === `L1/A${s}`, evLdA?.id);
    addBuf(`L0A/${s}`, seedBuf === `L0A/${s}`, evL0A?.id);
    routeKeys.add('gm_to_l1_a');
    routeKeys.add('l1_to_l0a');
    routeKeys.add('l0a_to_cube');
    portIds.add('aic_mte2');
    trackEvents([evLdA, evL0A]);
  };

  const addBBranch = (seedBuf?: string) => {
    addBuf('GM/B_gm', seedBuf === 'GM/B_gm', evLdB?.id);
    addBuf(`L1/B${s}`, seedBuf === `L1/B${s}`, evLdB?.id);
    addBuf(`L0B/${s}`, seedBuf === `L0B/${s}`, evL0B?.id);
    routeKeys.add('gm_to_l1_b');
    routeKeys.add('l1_to_l0b');
    routeKeys.add('l0b_to_cube');
    portIds.add('aic_mte2');
    trackEvents([evLdB, evL0B]);
  };

  const addCubeTail = (seedBuf?: string, seedUnit?: ComputeCardDef['id']) => {
    addUnit('Cube', 'Cube', 'C', seedUnit === 'Cube', evCube?.id);
    addBuf(`L0C/${s}`, seedBuf === `L0C/${s}`, evCube?.id);
    addUnit('FixPipe', 'FixPipe', 'FixP', seedUnit === 'FixPipe', evFix?.id);
    addBuf('GM/Y_gm', seedBuf === 'GM/Y_gm', evFix?.id);
    routeKeys.add('cube_to_l0c');
    routeKeys.add('l0c_to_fixp');
    routeKeys.add('fixp_to_gm');
    trackEvents([evCube, evFix]);
  };

  const addFixBridge = (seedBuf?: string) => {
    addBuf(`L0C/${s}`, seedBuf === `L0C/${s}`, evCube?.id);
    addUnit('FixPipe', 'FixPipe', 'FixP', false, evFix?.id);
    addBuf('GM/Y_gm', seedBuf === 'GM/Y_gm', evFix?.id);
    routeKeys.add('l0c_to_fixp');
    routeKeys.add('fixp_to_gm');
    trackEvents([evFix]);
  };

  const addAiv0Branch = (seedBuf?: string, seedUnit?: ComputeCardDef['id']) => {
    addBuf(`UB0/In${s}`, seedBuf === `UB0/In${s}`, evU0In?.id);
    addUnit('Vec0', 'Vec0', 'Tmp', seedUnit === 'Vec0', evV0?.id);
    addBuf(`UB0/Tmp${s}`, seedBuf === `UB0/Tmp${s}`, evV0?.id);
    if (store.hardwareProfile.hasSimdRf) {
      addBuf('UB0/RF', seedBuf === 'UB0/RF', evRF0?.id);
      addBuf(`RF0/${s}`, seedBuf === `RF0/${s}`, evRF0?.id);
      routeKeys.add('ub0_to_rf0');
      routeKeys.add('rf0_to_vec0');
      routeKeys.add('vec0_to_rf0');
      routeKeys.add('rf0_to_ub0');
    }
    addBuf(`UB0/Out${s}`, seedBuf === `UB0/Out${s}`, evU0Out?.id);
    addBuf('GM/Out_gm', seedBuf === 'GM/Out_gm', evU0Out?.id);
    routeKeys.add('gm_to_ub0');
    routeKeys.add('ub0_to_vec0');
    routeKeys.add('vec0_to_ub0');
    routeKeys.add('ub0_to_gm');
    portIds.add('aiv0_mte2');
    portIds.add('aiv0_mte3');
    trackEvents([evU0In, evV0, evRF0, evU0Out]);
  };

  const addAiv1Branch = (seedBuf?: string, seedUnit?: ComputeCardDef['id']) => {
    addBuf(`UB1/In${s}`, seedBuf === `UB1/In${s}`, evU1In?.id);
    addUnit('Vec1', 'Vec1', 'Tmp', seedUnit === 'Vec1', evV1?.id);
    addBuf(`UB1/Tmp${s}`, seedBuf === `UB1/Tmp${s}`, evV1?.id);
    if (store.hardwareProfile.hasSimdRf) {
      addBuf('UB1/RF', seedBuf === 'UB1/RF', evRF1?.id);
      addBuf(`RF1/${s}`, seedBuf === `RF1/${s}`, evRF1?.id);
      routeKeys.add('ub1_to_rf1');
      routeKeys.add('rf1_to_vec1');
      routeKeys.add('vec1_to_rf1');
      routeKeys.add('rf1_to_ub1');
    }
    addBuf(`UB1/Out${s}`, seedBuf === `UB1/Out${s}`, evU1Out?.id);
    addBuf('GM/Out_gm', seedBuf === 'GM/Out_gm', evU1Out?.id);
    routeKeys.add('gm_to_ub1');
    routeKeys.add('ub1_to_vec1');
    routeKeys.add('vec1_to_ub1');
    routeKeys.add('ub1_to_gm');
    portIds.add('aiv1_mte2');
    portIds.add('aiv1_mte3');
    trackEvents([evU1In, evV1, evRF1, evU1Out]);
  };

  let accentHex = '#2563eb';
  let title = '';

  if (seedType === 'buf' && selectedBufId) {
    const stream = store.bufferMap.get(selectedBufId)?.stream ?? 'A';
    accentHex = streamColor(stream).hex;
    title = `${shortBufLabel(selectedBufId)} 数据血缘 · Iter #${iterId} (${slotName})`;

    if (selectedBufId.endsWith('/Rsv')) {
      addBuf(selectedBufId, true);
      title = `${selectedBufId} 预留分区`;
    } else if (
      selectedBufId === 'GM/A_gm' ||
      selectedBufId.startsWith('L1/A') ||
      selectedBufId.startsWith('L0A/')
    ) {
      addABranch(selectedBufId);
      addCubeTail(selectedBufId);
    } else if (
      selectedBufId === 'GM/B_gm' ||
      selectedBufId.startsWith('L1/B') ||
      selectedBufId.startsWith('L0B/')
    ) {
      addBBranch(selectedBufId);
      addCubeTail(selectedBufId);
    } else if (selectedBufId.startsWith('L0C/')) {
      addABranch();
      addBBranch();
      addCubeTail(selectedBufId);
    } else if (selectedBufId === 'GM/Y_gm') {
      addCubeTail(selectedBufId);
      addAiv0Branch();
      addAiv1Branch();
    } else if (selectedBufId.startsWith('UB0/') || selectedBufId.startsWith('RF0/')) {
      addFixBridge();
      addAiv0Branch(selectedBufId);
    } else if (selectedBufId.startsWith('UB1/') || selectedBufId.startsWith('RF1/')) {
      addFixBridge();
      addAiv1Branch(selectedBufId);
    } else if (selectedBufId === 'GM/Out_gm') {
      addFixBridge();
      addAiv0Branch(selectedBufId);
      addAiv1Branch(selectedBufId);
    }
  } else if (selectedEvent) {
    accentHex = streamColor(selectedEvent.stream).hex;
    title = `${selectedEvent.name} 数据血缘 · Iter #${selectedEvent.iterId} (${selectedEvent.slot})`;
    eventIds.add(selectedEvent.id);

    const trk = selectedEvent.trackIdx;
    if (trk === 0) {
      // AIC Scalar Ctrl -> dispatches AIC MTE2 load
      subunitIds.add('Scalar');
      addABranch();
      addBBranch();
    } else if (selectedEvent.routes?.some(r => r === 'gm_to_l1_a' || r === 'l1_to_l0a')) {
      addABranch(selectedEvent.dstBuf);
      addCubeTail();
    } else if (selectedEvent.routes?.some(r => r === 'gm_to_l1_b' || r === 'l1_to_l0b')) {
      addBBranch(selectedEvent.dstBuf);
      addCubeTail();
    } else if (trk === 3) {
      addABranch();
      addBBranch();
      addCubeTail(undefined, 'Cube');
    } else if (trk === 4) {
      addABranch();
      addBBranch();
      addCubeTail(undefined, 'FixPipe');
    } else if (trk === 5) {
      // AIV-0 Wait -> receives GM[Y] and starts AIV-0 chain
      addFixBridge();
      addAiv0Branch();
    } else if (trk >= 6 && trk <= 9) {
      addFixBridge();
      addAiv0Branch(
        selectedEvent.computeUnit ? undefined : selectedEvent.dstBuf,
        selectedEvent.computeUnit === 'Vec0' ? 'Vec0' : undefined
      );
    } else if (trk === 10) {
      addFixBridge();
      addAiv1Branch();
    } else if (trk >= 11 && trk <= 14) {
      addFixBridge();
      addAiv1Branch(
        selectedEvent.computeUnit ? undefined : selectedEvent.dstBuf,
        selectedEvent.computeUnit === 'Vec1' ? 'Vec1' : undefined
      );
    }
  }

  const memIds = new Set<string>();
  for (const bId of bufIds) {
    const mId = store.bufferMap.get(bId)?.mem;
    if (mId) memIds.add(mId);
  }

  // Keep breadcrumb concise by omitting intermediate UB0/RF & UB1/RF unless it's the seed itself
  const conciseHops = hops.filter((h) => {
    if (h.bufId === 'UB0/RF' || h.bufId === 'UB1/RF') return h.isSeed;
    return true;
  });

  return {
    title,
    seedType,
    iterId,
    slot: slotName,
    accentHex,
    bufIds,
    memIds,
    routeKeys,
    computeIds,
    portIds,
    subunitIds,
    eventIds,
    hops: conciseHops,
  };
}
