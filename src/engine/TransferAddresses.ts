import type { CannStaticBufferPlan } from '../types/cann';
import type { BusRouteDef, LocalAccessHint, PipelineEvent } from '../types/pipeline';
import type { ChipHardwareProfile } from '../data/hardwareProfiles';
import { ubOperandBytes } from './UbTensorPlan';
import { addressEvidenceLabel } from './AddressMemory';

const hex = (bytes: number) => '0x' + bytes.toString(16);
const range = (start: number, bytes: number) => `[${hex(start)}, ${hex(start + bytes)})`;

function footprint(start: number, bytes?: number, count = 1, stride?: number) {
  if (!bytes) return hex(start);
  if (count > 1 && stride !== bytes) {
    return `${hex(start)} · ${count} 段 × ${bytes} B，${stride == null ? '步长未知' : `步长 ${stride} B`}`;
  }
  return range(start, bytes * count);
}

function localAddress(ev: PipelineEvent, h: LocalAccessHint, plan: ReadonlyMap<string, CannStaticBufferPlan>) {
  const bytes = h.accessBytes ?? ubOperandBytes(ev, h);
  const buffer = h.buffer ? `${h.mem}/${h.buffer}` : h.mem;
  const ids = h.direction === 'read' ? ev.memoryOperands?.reads : ev.memoryOperands?.writes;
  const slots = ids?.filter(id => {
    if (!id.startsWith(buffer + '[') || h.offsetBytes == null) return false;
    const r = plan.get(id);
    return r && r.offsetKiB * 1024 <= h.offsetBytes && h.offsetBytes < (r.offsetKiB + r.sizeKiB) * 1024;
  });
  const name = slots?.length === 1 ? slots[0] : buffer;
  const label = h.scopeFootprint ? name + '（VF 覆盖）' : h.addressEvidence ? name + '（' + addressEvidenceLabel(h) + '）' : name;
  if (h.candidateOffsetsBytes?.length) {
    return `${label} · ${h.candidateOffsetsBytes.length} 个候选槽 ${h.candidateOffsetsBytes.map(hex).join(' / ')}`;
  }
  if (h.offsetBytes != null) return `${label} · ${footprint(h.offsetBytes, bytes, h.burstCount, h.strideBytes)}`;
  if (h.allocation) return `${label} · 分配范围 ${range(h.allocation.start, h.allocation.bytes)}，访问偏移未知`;
  return `${label} · 地址未知`;
}

/** Addresses belong to one instruction instance and the hovered leg of its route. */
export function transferAddresses(ev: PipelineEvent, routeKeys: readonly string[], profile: ChipHardwareProfile,
    plan: ReadonlyMap<string, CannStaticBufferPlan>) {
  const routes = (ev.routes ?? []).map(k => profile.busRoutes[k]).filter(Boolean);
  const hovered = routeKeys.filter(k => ev.routes?.includes(k)).map(k => profile.busRoutes[k]).filter(Boolean);
  const endpoint = (route: BusRouteDef, direction: 'read' | 'write') =>
    (direction === 'read' ? route.srcLabel : route.dstLabel).split('/')[0];
  function describe(bank: string, direction: 'read' | 'write'): string[] {
    if (bank === 'GM') {
      const name = ev.gmTensor?.name ?? ev.gmOperandName;
      const label = name ? `GM[${name}]` : 'GM';
      const a = ev.gmAccess;
      if (a?.direction !== direction) return [`${label} · 地址未知`];
      return [`${label} · ${footprint(a.address, a.rowBytes ?? a.bytes, a.rowBytes ? a.bytes / a.rowBytes : 1, a.rowStrideBytes)}`];
    }
    if (Object.hasOwn(profile.computeCards, bank)) return [`${bank}（计算端）`];
    const hints = ev.localAccessHints?.filter(h => h.mem === bank && h.direction === direction);
    if (hints?.length) return hints.map(h => localAddress(ev, h, plan));
    // A bound allocation can cover an interior access. Its extent alone does not give the access offset.
    const ids = direction === 'read' ? ev.memoryOperands?.reads : ev.memoryOperands?.writes;
    const regions = (ids ?? []).map(id => plan.get(id)).filter((r): r is CannStaticBufferPlan => r?.mem === bank);
    return regions.length ? regions.map(r => `${bank} · 绑定范围 ${range(r.offsetKiB * 1024, r.sizeKiB * 1024)}`)
      : [`${bank} · 地址未知`];
  }
  function side(direction: 'read' | 'write') {
    const banks = new Set(hovered.flatMap(route => {
      const bank = endpoint(route, direction);
      // FixPipe forwards one DMA through two legs. Restrict a split write to the hovered output.
      if (bank === 'FixPipe') {
        const opposite = direction === 'read' ? 'write' : 'read';
        const peers = routes.filter(r => endpoint(r, opposite) === 'FixPipe');
        if (peers.length) return peers.map(r => endpoint(r, direction));
      }
      return [bank];
    }));
    return [...banks].flatMap(bank => describe(bank, direction));
  }
  return {source: side('read'), destination: side('write')};
}
