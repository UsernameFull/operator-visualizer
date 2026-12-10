import type { BusRouteDef, ByteColor, GmAccess, GmAllocation, GmTransferState, PipelineEvent, StreamType } from '../types/pipeline';
import type { ChipHardwareProfile } from '../data/hardwareProfiles';
import { transferBytes } from './DataLineageAnalyzer';
import { executionProgress } from './ReplayProgress';

export function gmRoute(event: Pick<PipelineEvent, 'routes'>, profile: ChipHardwareProfile): BusRouteDef | undefined {
  return event.routes?.map(key => profile.busRoutes[key]).find(r => r &&
    (r.srcLabel.startsWith('GM/') || r.dstLabel.startsWith('GM/')));
}

export function gmInstructionLabel(ev: PipelineEvent, profile: ChipHardwareProfile) {
  const route = gmRoute(ev, profile);
  if (!route) return;
  const read = route.srcLabel.startsWith('GM/');
  const name = ev.gmTensor?.name ?? ev.gmOperandName;
  const local = (read ? route.dstLabel : route.srcLabel).split('/')[0];
  const gm = name ? `GM[${name}]` : 'GM';
  const bytes = transferBytes(ev, route);
  const localOffset = ev.localAccessHints?.find(h => h.mem === local && h.direction === (read ? 'write' : 'read'))?.offsetBytes;
  return [read ? `${gm} → ${local}` : `${local} → ${gm}`,
    bytes === null ? '载荷未知' : `${ev.gmAccess ? '' : '推算 '}${bytes} B`,
    ev.gmAccess ? `GM 0x${ev.gmAccess.address.toString(16)}` : 'GM 偏移未知',
    localOffset == null ? undefined : `${local} 槽位 0x${localOffset.toString(16)}`].filter(Boolean).join(' · ');
}

export function gmAddressRuns(a: GmAccess): [number, number][] {
  if (!Number.isSafeInteger(a.address) || !Number.isSafeInteger(a.bytes) || a.bytes <= 0) return [];
  if (a.rowBytes === undefined && a.rowStrideBytes === undefined) return [[a.address, a.address + a.bytes]];
  const {rowBytes: row, rowStrideBytes: stride} = a;
  if (!row || !stride || !Number.isSafeInteger(row) || !Number.isSafeInteger(stride) ||
      row <= 0 || stride < row || a.bytes % row || a.bytes / row > 4095) return [];
  return Array.from({length: a.bytes / row}, (_, i) => [a.address + i * stride, a.address + i * stride + row]);
}

export function gmFootprintKiB(a: GmAllocation) {
  return a.accessRanges ? a.accessRanges.reduce((n, [lo, hi]) => n + hi - lo, 0) / 1024 : a.sizeKiB;
}

export function gmTransferTotals(tensors: GmAllocation[], states: Map<GmAllocation, GmTransferState>) {
  const totals = {coveredBytes: 0, readBytes: 0, writeBytes: 0};
  for (const tensor of tensors) for (const part of tensor.parts ?? [tensor]) {
    const state = states.get(part);
    if (!state) continue;
    totals.coveredBytes += state.coveredBytes;
    totals.readBytes += state.readBytes;
    totals.writeBytes += state.writeBytes;
  }
  return totals;
}

export function gmCoveredBytes(tensor: GmAllocation, states: Map<GmAllocation, GmTransferState>) {
  return gmTransferTotals([tensor], states).coveredBytes;
}

interface TransferInterval {
  direction: 'read' | 'write';
  tensor: GmAllocation;
  begin: number;
  end: number;
}

interface GmBurst extends TransferInterval {
  colors?: ByteColor[];
  bytes: number;
  // Add the cumulative payload moved to this offset to get the frontier in this row.
  offset: number;
  lo: number;
  hi: number;
}

interface UnlocatedBurst extends TransferInterval {
  stream: StreamType;
  bytes: number | null;
}

export function indexGmTransfers(events: PipelineEvent[], tensors: GmAllocation[], stallSpan: (ev: PipelineEvent) => number,
    profile?: ChipHardwareProfile) {
  const bursts: (GmBurst | UnlocatedBurst)[] = [];
  for (const ev of events) {
    const access = ev.gmAccess;
    if (!access && profile && ev.gmTensor) {
      const route = gmRoute(ev, profile);
      if (route) bursts.push({tensor: ev.gmTensor, stream: ev.stream, direction: route.srcLabel.startsWith('GM/') ? 'read' : 'write',
        bytes: transferBytes(ev, route), begin: ev.start + stallSpan(ev), end: ev.end});
      continue;
    }
    if (!access || !Number.isSafeInteger(access.address) || !Number.isSafeInteger(access.bytes) || access.bytes <= 0) continue;
    const candidates = ev.gmTensor ? [ev.gmTensor] : tensors;
    let payloadOffset = 0;
    for (const [start, end] of gmAddressRuns(access)) {
      for (const tensor of candidates) {
        if (tensor.baseAddress === undefined) continue;
        const relative = start - tensor.baseAddress;
        const lo = Math.max(0, relative);
        const hi = Math.min(Math.round(tensor.sizeKiB * 1024), end - tensor.baseAddress!);
        if (lo < hi) bursts.push({tensor, colors: ev.gmColors?.filter(c => c.lo < end && start < c.hi),
          direction: access.direction, begin: ev.start + stallSpan(ev), end: ev.end, bytes: access.bytes,
          offset: relative - payloadOffset, lo, hi});
      }
      payloadOffset += end - start;
    }
  }
  return bursts.sort((a, b) => a.begin - b.begin);
}

export function evaluateGmTransfers(bursts: (GmBurst | UnlocatedBurst)[], time: number) {
  const states = new Map<GmAllocation, GmTransferState>();
  for (const burst of bursts) {
    if (burst.begin > time) break;
    const { tensor, begin, end } = burst;
    const done = time >= end;
    const progress = executionProgress(time, begin, end);
    const moved = Math.floor((burst.bytes ?? 0) * progress);
    let state = states.get(tensor);
    if (!state) {
      state = { covered: [], active: [], coveredBytes: 0, readBytes: 0, writeBytes: 0 };
      states.set(tensor, state);
    }
    if (!('lo' in burst)) {
      if (burst.direction === 'read') state.readBytes += moved;
      else state.writeBytes += moved;
      if (!done) (state.unlocatedActive ??= []).push({direction: burst.direction, progress, stream: burst.stream});
      continue;
    }
    const {offset, lo, hi} = burst;
    const filledEnd = Math.max(lo, Math.min(hi, offset + moved));
    if (filledEnd > lo) {
      state.covered.push([lo, filledEnd]);
      // Replay payload hues in write order when an allocation holds several values.
      for (const part of burst.colors ?? []) {
        const left = Math.max(lo, part.lo - tensor.baseAddress!);
        const right = Math.min(filledEnd, part.hi - tensor.baseAddress!);
        if (left < right) (state.colors ??= []).push({lo: left, hi: right, stream: part.stream});
      }
      if (burst.direction === 'read') state.readBytes += filledEnd - lo;
      if (burst.direction === 'write') state.writeBytes += filledEnd - lo;
    }
    if (!done && filledEnd < hi && offset + moved >= lo) state.active.push({ start: lo, end: hi, filledEnd });
  }
  for (const state of states.values()) {
    const merged: [number, number][] = [];
    for (const span of state.covered.sort((a, b) => a[0] - b[0])) {
      const prev = merged[merged.length - 1];
      if (prev && prev[1] >= span[0]) prev[1] = Math.max(prev[1], span[1]);
      else merged.push(span);
    }
    state.covered = merged;
    state.coveredBytes = merged.reduce((sum, [lo, hi]) => sum + hi - lo, 0);
  }
  return states;
}
