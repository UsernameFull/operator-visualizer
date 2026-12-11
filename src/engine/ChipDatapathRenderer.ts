import type { ModuleStat } from '../types/pipeline';
import * as d3 from 'd3';
import {
  CHIP_H,
  CHIP_W,
  CROSS_CORE_SYNC_LINKS,
  streamColor,
  UB_ACCESS_COLORS,
  SYNC_EMITTER_BOX,
  hexToRgba,
  samplePolyline,
} from '../data/chipGeometry';
import type { ChipHardwareProfile } from '../data/hardwareProfiles';
import type { TimelineStore } from './TimelineStore';
import { computeBusThroughput, resolveRouteStreams, transferBytes } from './DataLineageAnalyzer';
import { gmFootprintKiB, gmTransferTotals } from './GmTransfers';
import { accessLabel, moduleAccessLabel, ubDmaOperand } from './AddressMemory';
import { formatOccupancy } from './MemoryOccupancy';
import { tensorColorAt } from './TensorColors';
import { formatBandwidthCompact, formatHeatPercent } from './WindowHeatmapAnalyzer';
import type {
  ActiveEventSample,
  BufferLiveState,
  BusHeatmapStat,
  CameraFocus,
  ChipEvaluation,
  ChipHit,
  CrossCoreSyncState,
  DataLineageResult,
  FlowStyle,
  GmAllocation,
  MemModuleDef,
  PipelineEvent,
  PortBadgeDef,
  UnlocatedTransfer,
  WindowHeatmapData,
} from '../types/pipeline';

export interface ChipRendererState {
  selectedEvent: PipelineEvent | null;
  selectedBufId: string | null;
  highlightedTrackIdx: number | null;
  flowStyle: FlowStyle;
  lineage: DataLineageResult | null;
  showSyncStall: boolean;
  heatmap: WindowHeatmapData | null;
}

function portSamples(events: ActiveEventSample[], port: PortBadgeDef) {
  const transfers = events.filter(({ev}) => ev.routes?.some(key => port.routes.includes(key)));
  return transfers.length ? transfers : events.filter(({ev}) => ev.trackIdx === port.trackIdx && ev.controlOperation);
}

export function transferStream(event: PipelineEvent, routeKeys: readonly string[], profile?: ChipHardwareProfile, progress = 0) {
  const key = routeKeys.find(route => event.routes?.includes(route) || event.routeStreams?.[route]);
  const input = event.vectorInputColors;
  const source = key && profile?.busRoutes[key]?.srcLabel.split('/')[0];
  const colors = event.copyColors ?? (input && source === input.mem ? input.spans : undefined);
  if (colors?.length) {
    const size = colors[colors.length - 1].hi;
    const byte = Math.max(0, Math.min(size - 1, Math.floor(size * progress)));
    const span = colors.find(c => c.lo <= byte && byte < c.hi);
    if (span) return span.stream;
  }
  if (!key) return event.stream;
  const stream = event.routeStreams?.[key] ?? (profile ? resolveRouteStreams(event, profile)[key] : undefined);
  return stream ?? event.stream;
}

export function transferColor(event: PipelineEvent, routeKeys: readonly string[], profile?: ChipHardwareProfile, progress = 0): string {
  return streamColor(transferStream(event, routeKeys, profile, progress)).hex;
}

/** Candidate addresses identify operands, but do not establish any physical occupancy. */
export function unlocatedTransfers(samples: ActiveEventSample[], profile: ChipHardwareProfile) {
  const byBank = new Map<string, UnlocatedTransfer[]>();
  for (const {ev, isStalled, payloadProgress} of samples) {
    if (isStalled || ev.syncInstruction || ev.controlOperation || ev.timestampOnly) continue;
    for (const hint of ev.localAccessHints ?? []) {
      if (!hint.buffer || hint.offsetBytes != null) continue;
      const endpoint = hint.direction === 'read' ? 'srcLabel' : 'dstLabel';
      const route = ev.routes?.find(key => profile.busRoutes[key]?.[endpoint].split('/')[0] === hint.mem);
      if (!route) continue;
      const operand = ev.vfOperands?.find(op => op.mem === hint.mem && op.buffer === hint.buffer && op.direction === hint.direction);
      const color = hint.scopeFootprint ? (operand && streamColor(operand.stream).hex) : transferColor(ev, [route], profile, payloadProgress);
      const entry = {ev, hint, color};
      const transfers = byBank.get(hint.mem);
      if (transfers) transfers.push(entry);
      else byBank.set(hint.mem, [entry]);
    }
  }
  return byBank;
}

export function vfRouteOperands(event: PipelineEvent, routeKeys: readonly string[], profile: ChipHardwareProfile) {
  return event.vfOperands?.filter(op => routeKeys.some(key => {
    const route = profile.busRoutes[key];
    if (!route || !event.routes?.includes(key)) return false;
    return (op.direction === 'read' ? route.srcLabel : route.dstLabel).split('/')[0] === op.mem;
  }));
}

function sampleColors(sample: ActiveEventSample, keys: readonly string[], profile: ChipHardwareProfile) {
  const operands = vfRouteOperands(sample.ev, keys, profile);
  return operands?.length ? operands.map(op => streamColor(op.stream).hex)
    : [transferColor(sample.ev, keys, profile, sample.payloadProgress)];
}

// Hard stops preserve each tensor's hue. Band widths carry no timing or byte-count meaning.
function bandPaint(ctx: CanvasRenderingContext2D, hues: string[], x: number, y: number, x2: number, y2: number) {
  const paint = ctx.createLinearGradient(x, y, x2, y2);
  hues.forEach((hue, i) => {
    paint.addColorStop(i / hues.length, hue);
    paint.addColorStop((i + 1) / hues.length, hue);
  });
  return paint;
}

export function formatGmSize(kib: number): string {
  return kib < 1 ? `${Math.round(kib * 1024)} B` : `${Number(kib.toFixed(2))} KiB`;
}

/** Draw and pick the same byte spans in address-based and logical capture layouts. */
export function chipMemorySlots(module: MemModuleDef, stat: ModuleStat, states: ChipEvaluation['bufStates']) {
  if (stat.addressSlots) return stat.addressSlots;
  const slots: NonNullable<ModuleStat['addressSlots']> = Array.from({length: module.rows * module.cols}, () => []);
  const cellBytes = module.capKiB * 1024 / slots.length;
  for (const buf of stat.regions) {
    const state = states.get(buf.id);
    if (!state) continue;
    let index = 0;
    for (let row = buf.r0; row <= buf.r1; row++) {
      for (let col = buf.c0; col <= buf.c1; col++, index++) {
        const cell = slots[row * module.cols + col];
        const base = index * cellBytes;
        for (const span of state.logicalColors ?? []) {
          const start = Math.max(0, (span.lo - base) / cellBytes);
          const end = Math.min(1, (span.hi - base) / cellBytes);
          if (start >= end) continue;
          const region = span.stream === state.buf.stream ? state.buf : {...state.buf, stream: span.stream};
          cell.push({region, start, end, state, filled: true});
        }
        const pending = Math.max(0, ((state.logicalFilledBytes ?? 0) - base) / cellBytes);
        if (pending < 1) cell.push({region: state.buf, start: pending, end: 1, filled: false, tensorReserved: !buf.reservedOnly});
      }
    }
  }
  return slots;
}

/** Draw and pick a normalized range on the same segmented scale, excluding gutters. */
export function slotBar(x: number, width: number, slots: number) {
  const gap = Math.min(1.5, width / slots / 5);
  const pitch = (width + gap) / slots;
  const cell = pitch - gap;
  return {
    fractionAt(px: number) {
      const index = Math.floor((px - x) / pitch);
      const local = px - x - index * pitch;
      return index < 0 || index >= slots || local >= cell ? undefined : (index + local / cell) / slots;
    },
    fill(ctx: CanvasRenderingContext2D, y: number, height: number, lo: number, hi: number) {
      const start = Math.max(0, lo * slots), end = Math.min(slots, hi * slots);
      if (end <= start) return;
      for (let i = Math.floor(start); i < end; i++) {
        const left = Math.max(start, i), right = Math.min(end, i + 1);
        ctx.fillRect(x + i * pitch + (left - i) * cell, y, (right - left) * cell, height);
      }
    },
  };
}

export function gmDmaPath(ev: PipelineEvent, store: TimelineStore): string {
  const access = ev.gmAccess;
  if (!access) return '';
  const layout = access.rowBytes ? `（${access.bytes / access.rowBytes} 行 × ${access.rowBytes} B，行距 ${access.rowStrideBytes} B）` : '';
  const gm = `GM 0x${access.address.toString(16)}${layout}`;
  const operand = ubDmaOperand(ev, store.bufferMap);
  if (!operand?.addressKiB) return `${gm} · ${access.direction === 'read' ? '读' : '写'}`;
  const ub = `${operand.mem} 0x${(operand.addressKiB[0] * 1024).toString(16)}`;
  return access.direction === 'write' ? `${ub} → ${gm}` : `${gm} → ${ub}`;
}

export function gmPageLayout(height: number, count: number, requestedPage = 0) {
  const minRowHeight = 28;
  const footerHeight = count * minRowHeight > height ? 18 : 0;
  const rowsHeight = height - footerHeight;
  const capacity = Math.max(1, Math.floor(rowsHeight / minRowHeight));
  const pages = Math.max(1, Math.ceil(count / capacity));
  const page = Math.max(0, Math.min(requestedPage, pages - 1));
  const start = page * capacity;
  const end = Math.min(count, start + capacity);
  const rowHeight = rowsHeight / (pages > 1 ? capacity : Math.max(1, count));
  return { page, pages, capacity, start, end, rowHeight, rowsHeight, footerHeight };
}

export function activeGmPage(height: number, rows: GmAllocation[], transfers: ChipEvaluation['gmTransfers'], current: number) {
  const layout = gmPageLayout(height, rows.length, current);
  if (layout.pages === 1 || !transfers.size) return layout.page;
  const isActive = (part: GmAllocation) => {
    const state = transfers.get(part);
    return Boolean(state?.active.length || state?.unlocatedActive?.length);
  };
  let firstActivePage: number | undefined;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    if (!(row.parts ? row.parts.some(isActive) : isActive(row))) continue;
    const page = Math.floor(i / layout.capacity);
    if (page === layout.page) return page;
    firstActivePage ??= page;
  }
  return firstActivePage ?? layout.page;
}

/** Smooth high-contrast thermal ramp: cold slate -> cool sky -> teal -> warm amber -> crimson hot */
export function heatColor(pct: number, dark: boolean): string {
  const v = Math.max(0, Math.min(100, pct));
  if (v < 1) return dark ? '#475569' : '#94a3b8';

  const stops: { p: number; rgb: [number, number, number] }[] = dark
    ? [
        { p: 0, rgb: [56, 189, 248] },   // sky-400
        { p: 40, rgb: [45, 212, 191] },  // teal-400
        { p: 70, rgb: [245, 158, 11] },  // amber-500
        { p: 95, rgb: [239, 68, 68] },   // red-500
      ]
    : [
        { p: 0, rgb: [2, 132, 199] },    // sky-600
        { p: 40, rgb: [13, 148, 136] },  // teal-600
        { p: 70, rgb: [217, 119, 6] },   // amber-600
        { p: 95, rgb: [220, 38, 38] },   // red-600
      ];

  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (v <= b.p) {
      const t = (v - a.p) / Math.max(1, b.p - a.p);
      const r = Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * t);
      const g = Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * t);
      const bl = Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * t);
      return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${bl.toString(16).padStart(2, '0')}`;
    }
  }
  const last = stops[stops.length - 1].rgb;
  return `#${last[0].toString(16).padStart(2, '0')}${last[1].toString(16).padStart(2, '0')}${last[2].toString(16).padStart(2, '0')}`;
}

const HEATMAP_BUS_TAGS: Record<
  string,
  { x: number; y: number; format: (s: BusHeatmapStat) => string }
> = {
  gm_to_l1_a: {
    x: 266,
    y: 115,
    format: (s) => `${formatHeatPercent(s.dutyPct)} · ${formatBandwidthCompact(s)}`,
  },
  gm_to_l1_b: {
    x: 266,
    y: 192,
    format: (s) => `${formatHeatPercent(s.dutyPct)} · ${formatBandwidthCompact(s)}`,
  },
  l0a_to_cube: {
    x: 995,
    y: 83,
    format: (s) => `${formatHeatPercent(s.dutyPct)}`,
  },
  cube_to_l0c: {
    x: 1252,
    y: 94,
    format: (s) => `${formatHeatPercent(s.dutyPct)}`,
  },
  gm_to_ub1: {
    x: 470,
    y: 408,
    format: (s) => `GM→UB1 ${formatHeatPercent(s.dutyPct)} · ${formatBandwidthCompact(s)}`,
  },
  ub1_to_gm: {
    x: 620,
    y: 804,
    format: (s) => `UB1→GM ${formatHeatPercent(s.dutyPct)} · ${formatBandwidthCompact(s)}`,
  },
};

function pointToSegmentDist(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq <= 1e-6) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function pointToPolylineDist(px: number, py: number, pts: [number, number][]): number {
  let best = Infinity;
  for (let i = 0; i < pts.length - 1; i++) {
    const d = pointToSegmentDist(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    if (d < best) best = d;
  }
  return best;
}

export function chipHitKey(hit: ChipHit | null): string | null {
  if (!hit) return null;
  switch (hit.kind) {
    case 'surface':
      return `surface:${hit.id}`;
    case 'unlocatedTransfers':
      return `unlocated:${hit.mod.id}:${hit.transfers.map(t => `${t.ev.id}/${t.color ?? ''}`).join(',')}`;
    case 'gmEmpty':
      return `gmEmpty:${hit.mod.id}:${hit.rowName}:${Boolean(hit.gap)}`;
    case 'gmAllocation':
      return `gm:${hit.mod.id}:${hit.allocation.name}`;
    case 'slot':
      return ['slot', hit.mod.id, hit.row, hit.col, hit.buf?.id, hit.tensor?.offsetBytes, hit.dma?.id,
        hit.filled, hit.readOnly, hit.stream, hit.state?.status, hit.state?.latestWrite, hit.state?.activeReaders,
        hit.state?.status === 'writing' ? Math.round(100 * hit.state.progress) : '',
        hit.accessHints?.map(h => `${h.direction}${h.offsetBytes}`).join(',')].join(':');
    case 'compute':
      return `compute:${hit.card.id}`;
    case 'port':
      return `port:${hit.port.id}:${hit.active?.ev.id}:${hit.samples.map(s => s.ev.id + '@' + Math.floor(s.payloadProgress * 100))}`;
    case 'subunit':
      return `subunit:${hit.subunit.id}`;
    case 'bus':
      return `bus:${hit.routeKey}:${hit.active?.ev.id}:${hit.samples.map(s => s.ev.id + '@' + Math.floor(s.payloadProgress * 100))}`;
    case 'sync':
      return `sync:${hit.sync.id}`;
  }
}

const CHIP_MIN_ZOOM = 0.2;
const CHIP_MAX_ZOOM = 5;

const CORE_BOXES = {
  GM: { x: 20, y: 20, w: 208, h: 766 },
  AIC: { x: 298, y: 20, w: 1316, h: 364 },
  AIV0: { x: 298, y: 420, w: 626, h: 376 },
  AIV1: { x: 988, y: 420, w: 626, h: 376 },
};

function strokeEdge(ctx: CanvasRenderingContext2D, hovered: boolean, dark: boolean, signalColor?: string) {
  if (!hovered) {
    ctx.stroke();
    return;
  }
  ctx.save();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = signalColor ? d3.interpolateRgb(signalColor, '#ffffff')(0.32) : dark ? '#7dd3fc' : '#0284c7';
  ctx.stroke();
  ctx.restore();
}

export class ChipDatapathRenderer {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  transform: d3.ZoomTransform = d3.zoomIdentity;
  width = 900;
  height = 380;
  private scaleX = 2;
  private scaleY = 2;
  private lastDpr = 0;
  lastEval: ChipEvaluation | null = null;
  private selectedEventId?: number;
  private routeSamples = new Map<string, ActiveEventSample[]>();
  private unlocatedByBank = new Map<string, UnlocatedTransfer[]>();
  private slotPaths = new WeakMap<MemModuleDef, {grid: Path2D; cells: Path2D[]}>();
  gmPages: Record<string, number> = {};
  hoveredHit: ChipHit | null = null;
  private readonly store: TimelineStore;
  get hardwareProfile(): ChipHardwareProfile { return this.store.hardwareProfile; }
  zoom: d3.ZoomBehavior<HTMLCanvasElement, unknown>;
  d3Sel: d3.Selection<HTMLCanvasElement, unknown, null, undefined>;
  private zoomBadgeEl: HTMLSpanElement | null;
  private onZoom?: () => void;

  constructor(
    store: TimelineStore,
    canvas: HTMLCanvasElement,
    zoomBadgeEl: HTMLSpanElement | null,
    onZoom?: () => void
  ) {
    this.store = store;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d')!;
    this.zoomBadgeEl = zoomBadgeEl;
    this.onZoom = onZoom;

    this.zoom = d3
      .zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([CHIP_MIN_ZOOM, CHIP_MAX_ZOOM])
      .on('zoom', (e: d3.D3ZoomEvent<HTMLCanvasElement, unknown>) => {
        this.transform = e.transform;
        if (this.zoomBadgeEl) {
          this.zoomBadgeEl.textContent = `${Math.round(e.transform.k * 100)}%`;
        }
        this.onZoom?.();
      });

    this.d3Sel = d3.select(this.canvas).call(this.zoom);
  }

  destroy(): void {
    this.d3Sel.on('.zoom', null);
  }

  isDark(): boolean {
    return document.documentElement.classList.contains('dark');
  }

  private getRenderScale(): number {
    return Math.min(3, Math.max(window.devicePixelRatio || 1, 1));
  }

  resize(): boolean {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return false;
    const renderScale = this.getRenderScale();
    this.width = r.width;
    this.height = r.height;
    const bw = Math.max(1, Math.round(r.width * renderScale));
    const bh = Math.max(1, Math.round(r.height * renderScale));
    if (this.canvas.width !== bw || this.canvas.height !== bh || this.lastDpr !== renderScale) {
      this.canvas.width = bw;
      this.canvas.height = bh;
      this.lastDpr = renderScale;
    }
    this.scaleX = bw / r.width;
    this.scaleY = bh / r.height;
    this.ctx.setTransform(this.scaleX, 0, 0, this.scaleY, 0, 0);
    return true;
  }

  private strokePx(baseLogical: number): number {
    return Math.max(baseLogical, 1.05 / this.transform.k);
  }

  focusBox(x: number, y: number, w: number, h: number, animate = true): void {
    const pad = 8;
    const k = Math.min(
      CHIP_MAX_ZOOM,
      Math.max(CHIP_MIN_ZOOM, Math.min((this.width - pad * 2) / w, (this.height - pad * 2) / h))
    );
    const tx = (this.width - w * k) / 2 - x * k;
    const ty = (this.height - h * k) / 2 - y * k;
    const t = d3.zoomIdentity.translate(tx, ty).scale(k);
    if (animate) {
      this.d3Sel.transition().duration(280).ease(d3.easeCubicOut).call(this.zoom.transform, t);
    } else {
      this.d3Sel.call(this.zoom.transform, t);
    }
  }

  showInitialOverview(): void {
    const scale = Math.min(0.45, Math.max(CHIP_MIN_ZOOM, (this.width - 16) / CHIP_W));
    const x = Math.max(0, this.width - CHIP_W * scale) * 0.59;
    const y = Math.max(-6, (this.height - CHIP_H * scale) / 2);
    this.d3Sel.call(this.zoom.transform, d3.zoomIdentity.translate(x, y).scale(scale));
  }

  focusCamera(cam: CameraFocus, animate = true): void {
    if (cam === 'aic') this.focusBox(240, 12, 1384, 382, animate);
    else if (cam === 'aiv0') this.focusBox(238, 410, 706, 392, animate);
    else if (cam === 'aiv1') this.focusBox(928, 410, 706, 392, animate);
    else this.focusBox(0, 0, CHIP_W, CHIP_H, animate);
  }

  hitTestClient(clientX: number, clientY: number, includeSync = true): ChipHit | null {
    if (!this.lastEval) return null;
    const r = this.canvas.getBoundingClientRect();
    const [lx, ly] = this.transform.invert([clientX - r.left, clientY - r.top]);
    return this.hitTestRegion(lx, ly, includeSync);
  }

  /** Full-component hit testing: Sync Flags > Port Badges > Compute Cards > Subunits > Memory Slots > Bus Capsules & Polylines */
  private busHit(key: string, evalRes: ChipEvaluation): ChipHit {
    const samples = this.routeSamples.get(key) ?? [];
    const active = samples.find(s => s.ev.id === this.selectedEventId) ?? samples[0] ?? null;
    let route = this.hardwareProfile.busRoutes[key];
    const payloadBytes = active ? transferBytes(active.ev, route) : null;
    const bw = active && this.store.audit.capabilities.hasCycleTimeline
      ? computeBusThroughput(route, active.ev, this.store.bundle.freqGHz) : null;
    if ((active?.ev.gmOperandName || Object.values(evalRes.modStats).some(s => s.gmGroup)) &&
        (route.srcLabel.startsWith('GM/') || route.dstLabel.startsWith('GM/'))) {
      const names = [...new Set(samples.map(s => s.ev.gmTensor?.name ?? s.ev.gmOperandName).filter(Boolean))];
      const gm = names.length ? `GM[${names.join(' / ')}]` : 'GM';
      const srcLabel = route.srcLabel.startsWith('GM/') ? gm : route.srcLabel.split('/')[0];
      const dstLabel = route.dstLabel.startsWith('GM/') ? gm : route.dstLabel.split('/')[0];
      route = { ...route, srcLabel, dstLabel, name: `${srcLabel} → ${dstLabel}` };
    }
    return { kind: 'bus', routeKey: key, route, samples, active, payloadBytes, throughputGBs: bw?.throughputGBs ?? null,
      bytesPerCyc: bw?.bytesPerCyc ?? null, bwPct: bw?.bwPct ?? null };
  }

  hitTestRegion(lx: number, ly: number, includeSync = true): ChipHit | null {
    const evalRes = this.lastEval;
    if (!evalRes) return null;

    // 0. Cross-Core Sync Flag Badges (AIV-0 / AIV-1 header)
    if (includeSync) {
      for (const link of CROSS_CORE_SYNC_LINKS) {
        const b = link.badge;
        if (lx >= b.x && lx <= b.x + b.w && ly >= b.y && ly <= b.y + b.h) {
          const sync = evalRes.crossCoreSyncs.find((s) => s.id === link.id);
          if (sync) return { kind: 'sync', sync };
        }
      }
    }

    // 1. MTE2 / MTE3 Port Badges
    for (const port of this.hardwareProfile.portBadges) {
      if (
        lx >= port.x - 5 &&
        lx <= port.x + port.w + 5 &&
        ly >= port.y - 3 &&
        ly <= port.y + port.h + 3
      ) {
        const samples = portSamples(evalRes.activeEvents, port);
        const active = samples.find(s => s.ev.id === this.selectedEventId) ?? samples[0] ?? null;
        const key = active?.ev.routes?.find(rk => port.routes.includes(rk));
        const bw = key && active && this.store.audit.capabilities.hasCycleTimeline
          ? computeBusThroughput(this.hardwareProfile.busRoutes[key], active.ev, this.store.bundle.freqGHz) : null;
        return {
          kind: 'port',
          port,
          samples,
          active,
          throughputGBs: bw?.throughputGBs ?? null,
          bytesPerCyc: bw?.bytesPerCyc ?? null,
          bwPct: bw?.bwPct ?? null,
        };
      }
    }

    // 2. Compute Unit Cards (Cube, FixPipe, Vec0, Vec1)
    for (const card of Object.values(this.hardwareProfile.computeCards)) {
      if (lx >= card.x && lx <= card.x + card.w && ly >= card.y && ly <= card.y + card.h) {
        const active =
          evalRes.activeEvents.find(({ ev }) => ev.computeUnit === card.id) ?? null;
        return {
          kind: 'compute',
          card,
          active,
          trackIdx: card.trackIdx,
        };
      }
    }

    // 3. AIC Subunits (BT, FPBuf, Scalar, DCache)
    for (const subunit of this.hardwareProfile.aicSubunits) {
      if (
        lx >= subunit.x &&
        lx <= subunit.x + subunit.w &&
        ly >= subunit.y &&
        ly <= subunit.y + subunit.h
      ) {
        const active =
          subunit.id === 'Scalar'
            ? (evalRes.activeEvents.find(({ ev }) => ev.trackIdx === 0) ?? null)
            : null;
        return {
          kind: 'subunit',
          subunit,
          active,
          trackIdx: subunit.trackIdx,
        };
      }
    }

    // 4. Memory Module Inner Slot Regions
    for (const [mId, m] of Object.entries(this.hardwareProfile.memModules)) {
      const vp = m.vp;
      const transfers = this.unlocatedByBank.get(mId);
      if (transfers && lx >= vp.x && lx <= vp.x + vp.w && ly >= m.y + 29 && ly < vp.y) {
        return {kind: 'unlocatedTransfers', mod: m, transfers};
      }
      if (lx >= vp.x && lx <= vp.x + vp.w && ly >= vp.y && ly <= vp.y + vp.h) {
        const gap = mId === 'RF0' || mId === 'RF1' ? 5 : 2;
        const col = Math.min(m.cols - 1, Math.max(0, Math.floor((lx - vp.x - 2) * m.cols / (vp.w - 4 + gap))));
        const row = Math.min(m.rows - 1, Math.max(0, Math.floor((ly - vp.y - 2) * m.rows / (vp.h - 4 + gap))));
        const stat = evalRes.modStats[mId];
        if (stat.gmGroup) {
          const items = stat.gmGroup.allocations;
          const layout = gmPageLayout(vp.h, items.length, this.gmPages[mId]);
          const visibleRow = Math.floor((ly - vp.y) / layout.rowHeight);
          const index = layout.start + visibleRow;
          if (index >= layout.end) return { kind: 'surface', id: mId };
          const allocation = items[index];
          const y = vp.y + layout.rowHeight * (visibleRow + 0.5);
          if (!allocation.operandOnly && ly >= y + 4 && ly < y + 14) {
            const fraction = slotBar(vp.x, vp.w, m.cols).fractionAt(lx);
            if (fraction === undefined) return {kind: 'surface', id: mId};
            const atKiB = fraction * this.gmScale;
            if (atKiB >= allocation.sizeKiB) return { kind: 'gmEmpty', rowName: allocation.name, mod: m };
            if (allocation.accessRanges && !allocation.accessRanges.some(([lo, hi]) => lo <= atKiB * 1024 && atKiB * 1024 < hi)) {
              return {kind: 'gmEmpty', rowName: allocation.name, mod: m, gap: true};
            }
            let end = 0;
            for (const part of allocation.parts ?? []) {
              end += part.sizeKiB;
              if (atKiB < end) return { kind: 'gmAllocation', allocation: part, mod: m };
            }
          }
          return { kind: 'gmAllocation', allocation, mod: m };
        }
        let buf = null;
        let filled: boolean | undefined;
        let readOnly: boolean | undefined;
        let versionState;
        let tensor;
        let stream;
        let dma;
        let addressByte: number | undefined;
        let chipHints: ModuleStat['activeAccessHints'];
        const pitchX = (vp.w - 4 + gap) / m.cols;
        const pitchY = (vp.h - 4 + gap) / m.rows;
        const fraction = (lx - vp.x - 2 - col * pitchX) / (pitchX - gap);
        const cellY = ly - vp.y - 2 - row * pitchY;
        if (fraction >= 0 && fraction < 1 && cellY >= 0 && cellY < pitchY - gap) {
          if (stat.addressMapped) {
            const byte = (row * m.cols + col + fraction) * m.capKiB * 1024 / (m.rows * m.cols);
            addressByte = byte;
            if (stat.accessCells) chipHints = stat.accessCells.get(row * m.cols + col)?.filter(
              span => fraction >= span.from && fraction < span.to).map(span => span.hint) ?? [];
            const allocation = stat.liveTensors?.find(a => a.offsetBytes <= byte && byte < a.offsetBytes + a.sizeBytes);
            if (allocation) {
              tensor = allocation;
              stream = tensorColorAt(allocation, byte);
            }
          }
          const segments = chipMemorySlots(m, stat, evalRes.bufStates)[row * m.cols + col];
          for (let index = segments.length - 1; index >= 0; index--) {
            const segment = segments[index];
            if (fraction < segment.start || fraction >= segment.end) continue;
            buf = segment.region;
            if (segment.filled || segment.readOnly || segment.tensorReserved) stream = buf.stream;
            filled = segment.filled;
            readOnly = segment.readOnly;
            versionState = segment.state;
            dma = segment.dma;
            break;
          }
        }
        return {
          kind: 'slot',
          mod: m,
          row,
          col,
          tensor,
          stream,
          dma,
          addressByte,
          accessEvent: chipHints?.length ? evalRes.activeEvents.find(a => a.ev.localAccessHints?.some(h => chipHints!.includes(h)))?.ev : undefined,
          accessHints: chipHints ?? stat.activeAccessHints?.filter(h => h.offsetBytes != null &&
            Math.floor(h.offsetBytes * m.rows * m.cols / (m.capKiB * 1024)) === row * m.cols + col),
          buf,
          filled,
          readOnly,
          state: versionState ?? (buf ? evalRes.bufStates.get(buf.id) ?? null : null),
        };
      }
    }

    // 5. Bus Capsules (MTE1 / 聚合读 / 聚合写) — generous click box
    for (const [rk, route] of Object.entries(this.hardwareProfile.busRoutes)) {
      if (route.capsule) {
        const cw = 72;
        const ch = 24;
        if (
          lx >= route.capsule.x - cw / 2 &&
          lx <= route.capsule.x + cw / 2 &&
          ly >= route.capsule.y - ch / 2 &&
          ly <= route.capsule.y + ch / 2
        ) {
          return this.busHit(rk, evalRes);
        }
      }
    }

    // 6. Bus Polylines (nearest segment within zoom-scaled tolerance)
    const tol = Math.max(7, 10 / Math.max(0.45, this.transform.k));
    let bestRouteKey: string | null = null;
    let bestDist = tol;
    for (const [rk, route] of Object.entries(this.hardwareProfile.busRoutes)) {
      const d = pointToPolylineDist(lx, ly, route.pts);
      if (d < bestDist) {
        bestDist = d;
        bestRouteKey = rk;
      }
    }

    if (bestRouteKey) return this.busHit(bestRouteKey, evalRes);

    // 7. Cross-Core Sync Signal Wires
    if (includeSync) {
      for (const link of CROSS_CORE_SYNC_LINKS) {
        if (pointToPolylineDist(lx, ly, link.pts) < tol) {
          const sync = evalRes.crossCoreSyncs.find((s) => s.id === link.id);
          if (sync) return { kind: 'sync', sync };
        }
      }
    }

    const contains = (box: { x: number; y: number; w: number; h: number }) =>
      lx >= box.x && lx <= box.x + box.w && ly >= box.y && ly <= box.y + box.h;
    if (includeSync && contains(SYNC_EMITTER_BOX)) return { kind: 'surface', id: 'syncTx' };
    const mem = Object.values(this.hardwareProfile.memModules).find(contains);
    if (mem) return { kind: 'surface', id: mem.id };
    const core = Object.entries(CORE_BOXES).find(([, box]) => contains(box));
    return core ? { kind: 'surface', id: core[0] } : null;
  }

  render(evalRes: ChipEvaluation, state: ChipRendererState): void {
    this.lastEval = evalRes;
    this.selectedEventId = state.selectedEvent?.id;
    this.unlocatedByBank = state.heatmap ? new Map() : unlocatedTransfers(evalRes.activeEvents, this.hardwareProfile);
    this.routeSamples.clear();
    for (const sample of evalRes.activeEvents) for (const key of sample.ev.routes ?? []) {
      const samples = this.routeSamples.get(key);
      if (samples) samples.push(sample);
      else this.routeSamples.set(key, [sample]);
    }
    if (this.lastDpr !== this.getRenderScale()) {
      this.resize();
    }
    const ctx = this.ctx;
    const dark = this.isDark();

    ctx.setTransform(this.scaleX, 0, 0, this.scaleY, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.save();
    const snappedX = Math.round(this.transform.x * this.scaleX) / this.scaleX;
    const snappedY = Math.round(this.transform.y * this.scaleY) / this.scaleY;
    ctx.translate(snappedX, snappedY);
    ctx.scale(this.transform.k, this.transform.k);

    this.drawContainers(ctx, dark, state.lineage);
    this.drawBuses(ctx, dark, state);
    if (state.showSyncStall) {
      this.drawCrossCoreSyncs(ctx, dark, evalRes.crossCoreSyncs, state);
    }
    this.drawMemoryModules(ctx, dark, evalRes, state);
    this.drawComputeUnits(ctx, dark, evalRes.activeEvents, state);
    this.drawPortBadges(ctx, dark, evalRes.activeEvents, state);

    ctx.restore();
  }

  private drawContainers(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    lineage: DataLineageResult | null
  ): void {
    const borderW = this.strokePx(1.4);
    const hovered = this.hoveredHit?.kind === 'surface' ? this.hoveredHit.id : undefined;
    const hasLineage = lineage !== null;
    const gmActive =
      !hasLineage ||
      lineage.memIds.has('GM_A') ||
      lineage.memIds.has('GM_B') ||
      lineage.memIds.has('GM_Y') ||
      lineage.memIds.has('GM_Out');
    const aicActive =
      !hasLineage ||
      lineage.computeIds.has('Cube') ||
      lineage.computeIds.has('FixPipe') ||
      lineage.memIds.has('L1') ||
      lineage.memIds.has('L0A') ||
      lineage.memIds.has('L0B') ||
      lineage.memIds.has('L0C') ||
      lineage.subunitIds.size > 0;
    const aiv0Active =
      !hasLineage ||
      lineage.computeIds.has('Vec0') ||
      lineage.memIds.has('UB0') ||
      lineage.memIds.has('RF0');
    const aiv1Active =
      !hasLineage ||
      lineage.computeIds.has('Vec1') ||
      lineage.memIds.has('UB1') ||
      lineage.memIds.has('RF1');

    // GM / L2
    ctx.save();
    ctx.globalAlpha = gmActive ? 1 : 0.45;
    const gm = CORE_BOXES.GM;
    this.roundRect(ctx, gm.x, gm.y, gm.w, gm.h, 10);
    ctx.fillStyle = dark ? '#0f1c1a' : '#f1faf7';
    ctx.fill();
    ctx.strokeStyle = dark ? '#224740' : '#a7f3d0';
    ctx.lineWidth = borderW;
    strokeEdge(ctx, hovered === 'GM', dark);
    ctx.fillStyle = dark ? '#34d399' : '#065f46';
    ctx.font = '700 14.5px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    const gmGroups = Object.values(this.lastEval?.modStats ?? {}).filter(s => s.gmGroup);
    const gmTotal = gmGroups.reduce((sum, s) => sum + s.usedKiB, 0);
    const incomplete = gmGroups.some(s => s.gmGroup?.allocations.some(a => a.operandOnly));
    const gmTitle = incomplete ? (gmTotal ? `GM 已知分配 · ${formatGmSize(gmTotal)}` : 'GM · 分配大小未知')
      : gmGroups.length ? `GM 已分配 · ${formatGmSize(gmTotal)}` : 'GM / L2 · 全局存储';
    ctx.fillText(gmTitle, 34, 46, 180);
    ctx.restore();

    // AIC Cube Core
    ctx.save();
    ctx.globalAlpha = aicActive ? 1 : 0.45;
    const aic = CORE_BOXES.AIC;
    this.roundRect(ctx, aic.x, aic.y, aic.w, aic.h, 10);
    ctx.fillStyle = dark ? '#141627' : '#f8f7ff';
    ctx.fill();
    ctx.strokeStyle = dark ? '#312e81' : '#ddd6fe';
    ctx.lineWidth = borderW;
    strokeEdge(ctx, hovered === 'AIC', dark);
    ctx.fillStyle = '#6366f1';
    this.roundRect(ctx, 312, 30, 4, 16, 2);
    ctx.fill();
    ctx.fillStyle = dark ? '#f1f5f9' : '#0f172a';
    ctx.font = '700 14.5px Inter, sans-serif';
    ctx.fillText('AIC · Cube 核', 324, 43);
    ctx.restore();

    // AIV 0 & AIV 1 Vector Cores
    for (const a of [
      { title: 'AIV 0 · Vector 核', ...CORE_BOXES.AIV0, active: aiv0Active, hovered: hovered === 'AIV0' },
      { title: 'AIV 1 · Vector 核', ...CORE_BOXES.AIV1, active: aiv1Active, hovered: hovered === 'AIV1' },
    ]) {
      ctx.save();
      ctx.globalAlpha = a.active ? 1 : 0.45;
      this.roundRect(ctx, a.x, a.y, a.w, a.h, 10);
      ctx.fillStyle = dark ? '#0f1d19' : '#f3faf7';
      ctx.fill();
      ctx.strokeStyle = dark ? '#14532d' : '#bbf7d0';
      ctx.lineWidth = borderW;
      strokeEdge(ctx, a.hovered, dark);
      ctx.fillStyle = '#059669';
      this.roundRect(ctx, a.x + 14, 430, 4, 16, 2);
      ctx.fill();
      ctx.fillStyle = dark ? '#f1f5f9' : '#0f172a';
      ctx.font = '700 14.5px Inter, sans-serif';
      ctx.fillText(a.title, a.x + 26, 443);
      ctx.restore();
    }
  }

  private drawBuses(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    state: ChipRendererState
  ): void {
    const activeRoutes = this.routeSamples;
    const selRoutes = new Set<string>(state.selectedEvent?.routes ?? []);
    const lineage = state.lineage;
    const hovRouteKey = this.hoveredHit?.kind === 'bus' ? this.hoveredHit.routeKey : null;

    const hm = state.heatmap;

    // Draw cooler buses first; hover only changes the existing stroke.
    const entries = Object.entries(this.hardwareProfile.busRoutes).sort(([rkA], [rkB]) => {
      if (hm) {
        const hA = hm.busStats[rkA]?.heatPct ?? 0;
        const hB = hm.busStats[rkB]?.heatPct ?? 0;
        return hA - hB;
      }
      const pA =
        (lineage?.routeKeys.has(rkA) ? 2 : 0) +
        (activeRoutes.has(rkA) ? 1 : 0);
      const pB =
        (lineage?.routeKeys.has(rkB) ? 2 : 0) +
        (activeRoutes.has(rkB) ? 1 : 0);
      return pA - pB;
    });

    for (const [rk, r] of entries) {
      const samples = activeRoutes.get(rk) ?? [];
      const active = samples.find(s => s.ev.id === state.selectedEvent?.id) ?? samples[0];
      const isSel = selRoutes.has(rk);
      const inLineage = lineage ? lineage.routeKeys.has(rk) : false;
      const isHov = hovRouteKey === rk;
      const isTrackHi =
        !state.selectedEvent?.controlOperation && state.highlightedTrackIdx === r.trackIdx;
      const isDimmed = Boolean(lineage && !inLineage);

      const bStat = hm ? (hm.busStats[rk] ?? null) : null;
      const heatPct = bStat?.heatPct ?? 0;

      const isStalledBus = Boolean(!hm && state.showSyncStall && active && samples.every(s => s.isStalled));
      const stallAmber = dark ? '#f59e0b' : '#d97706';

      const payloadColor = active ? transferColor(active.ev, [rk], this.hardwareProfile, active.payloadProgress) : undefined;
      const selectedOperands = isSel && state.selectedEvent && vfRouteOperands(state.selectedEvent, [rk], this.hardwareProfile);
      const hues = hm ? [] : [...new Set(samples.length ? samples.flatMap(s => sampleColors(s, [rk], this.hardwareProfile))
        : selectedOperands ? selectedOperands.map(o => streamColor(o.stream).hex) : [])];
      const multi = hues.length > 1;
      const knownStream = this.store.routeStream.get(rk);
      const focusColor = knownStream ? streamColor(knownStream).hex : dark ? '#94a3b8' : '#64748b';
      const emphasized = hm
        ? Boolean(heatPct > 0 || inLineage || isTrackHi)
        : Boolean(active || isSel || inLineage || isTrackHi);
      const selectedColor = isSel && state.selectedEvent ? transferColor(state.selectedEvent, [rk], this.hardwareProfile) : undefined;
      const routeCol = hm
        ? heatColor(heatPct, dark)
        : multi ? (dark ? '#cbd5e1' : '#475569') : emphasized ? payloadColor ?? selectedColor ?? focusColor
          : dark ? '#475569' : '#94a3b8';

      const heatLineWidth = hm ? (heatPct > 0 ? 1.5 + (heatPct / 100) * 5.0 : 1.15) : 2.1;

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.14 : 1;

      // Halo for a hot, stalled or traced route.
      if (
        !isDimmed &&
        ((hm && (heatPct >= 45 || inLineage || bStat?.isBottleneck)) ||
          (!hm && (inLineage || isStalledBus)))
      ) {
        ctx.beginPath();
        r.pts.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
        ctx.strokeStyle = hexToRgba(routeCol, dark ? 0.28 : 0.2);
        ctx.lineWidth = this.strokePx(
          hm ? Math.max(6.5, heatLineWidth + 4.4) : 6
        );
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();
      }

      // Main polyline
      ctx.beginPath();
      r.pts.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
      if (hm) {
        ctx.strokeStyle = heatPct > 0 ? routeCol : dark ? '#334155' : '#cbd5e1';
        ctx.lineWidth = this.strokePx(heatLineWidth);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.setLineDash(heatPct === 0 ? [4, 3] : r.dashed && heatPct < 20 ? [6, 3] : []);
      } else if (emphasized) {
        const first = r.pts[0], last = r.pts[r.pts.length - 1];
        ctx.strokeStyle = multi ? bandPaint(ctx, hues, first[0], first[1], last[0], last[1]) : routeCol;
        ctx.lineWidth = this.strokePx(inLineage || isSel || isStalledBus ? 2.6 : 2.1);
        ctx.setLineDash(
          isStalledBus ? [6, 4] : r.dashed && !inLineage ? [5, 3] : r.dashed ? [7, 3] : []
        );
      } else {
        ctx.strokeStyle = dark ? '#334155' : '#cbd5e1';
        ctx.lineWidth = this.strokePx(1.2);
        ctx.setLineDash([4, 3]);
      }
      const signalColor = emphasized ? routeCol : undefined;
      strokeEdge(ctx, isHov && !multi, dark, signalColor);
      ctx.setLineDash([]);

      // Directional lineage markers along polyline when lineage is active (even if paused/idle)
      if (!hm && inLineage && !active) {
        for (const u of [0.34, 0.66]) {
          const p0 = samplePolyline(r.pts, Math.max(0.02, u - 0.02));
          const p1 = samplePolyline(r.pts, Math.min(0.98, u + 0.02));
          const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x);
          const pos = samplePolyline(r.pts, u);
          ctx.save();
          ctx.translate(pos.x, pos.y);
          ctx.rotate(ang);
          ctx.beginPath();
          ctx.moveTo(4.2, 0);
          ctx.lineTo(-2.8, -3.2);
          ctx.lineTo(-1.2, 0);
          ctx.lineTo(-2.8, 3.2);
          ctx.closePath();
          ctx.fillStyle = routeCol;
          ctx.fill();
          ctx.restore();
        }
      }

      // Arrowhead
      const last = r.pts[r.pts.length - 1];
      const prev = r.pts[r.pts.length - 2];
      const ang = Math.atan2(last[1] - prev[1], last[0] - prev[0]);
      const arrowLen = hm
        ? Math.max(7.2, Math.min(11.5, heatLineWidth + 4.4))
        : inLineage || isStalledBus
          ? 8.5
          : 7;
      ctx.fillStyle = hm && heatPct === 0 ? (dark ? '#475569' : '#94a3b8') : routeCol;
      ctx.beginPath();
      ctx.moveTo(last[0], last[1]);
      ctx.lineTo(
        last[0] - arrowLen * Math.cos(ang - 0.42),
        last[1] - arrowLen * Math.sin(ang - 0.42)
      );
      ctx.lineTo(
        last[0] - arrowLen * Math.cos(ang + 0.42),
        last[1] - arrowLen * Math.sin(ang + 0.42)
      );
      ctx.closePath();
      ctx.fill();

      if (r.label) {
        const showGmTensor = rk === 'fixp_to_gm' && this.lastEval?.modStats.GM_Y?.gmGroup;
        const baseLabel = showGmTensor
          ? `FIXPIPE → ${active?.ev.gmTensor ? `GM[${active.ev.gmTensor.name}]` : 'GM'}` : r.label.text;
        const labelTxt =
          hm && bStat && (bStat.dutyPct ?? 0) > 0
            ? rk === 'fixp_to_gm'
              ? `${baseLabel} · ${formatHeatPercent(bStat.dutyPct)} · ${formatBandwidthCompact(bStat)}/s`
              : rk === 'l0c_to_fixp'
                ? `FP32 · ${formatHeatPercent(bStat.dutyPct)}`
                : baseLabel
            : baseLabel;
        ctx.fillStyle =
          hm && bStat && (bStat.dutyPct ?? 0) > 0
            ? routeCol
            : inLineage || isStalledBus
              ? routeCol
              : dark
                ? '#cbd5e1'
                : '#475569';
        ctx.font =
          hm && bStat && (bStat.dutyPct ?? 0) > 0
            ? '700 10px "JetBrains Mono", monospace'
            : inLineage || isStalledBus
              ? '700 10.5px Inter, sans-serif'
              : '600 10.5px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(labelTxt, r.label.x, r.label.y);
      }

      if (r.capsule) {
        if (hm && bStat) {
          const cw = 72;
          const ch = 23;
          const cx0 = r.capsule.x - cw / 2;
          const cy0 = r.capsule.y - ch / 2;
          this.roundRect(ctx, cx0, cy0, cw, ch, 5);
          ctx.fillStyle = dark ? '#0f172a' : '#ffffff';
          ctx.fill();
          if (heatPct > 0) {
            this.roundRect(ctx, cx0, cy0, cw, ch, 5);
            ctx.fillStyle = hexToRgba(routeCol, dark ? 0.2 : 0.1);
            ctx.fill();
          }
          ctx.strokeStyle = heatPct > 0 ? routeCol : dark ? '#475569' : '#94a3b8';
          ctx.lineWidth = this.strokePx(bStat.isBottleneck ? 2.0 : heatPct > 0 ? 1.6 : 1.1);
          strokeEdge(ctx, isHov, dark, signalColor);

          ctx.fillStyle = heatPct > 0 ? routeCol : dark ? '#94a3b8' : '#64748b';
          ctx.font = '700 9.5px "JetBrains Mono", monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${r.capsule.text} ${formatHeatPercent(bStat.dutyPct)}`, r.capsule.x, cy0 + 9.5);

          // Tiny exec + stall thermal bar inside capsule
          const bx = cx0 + 5;
          const by = cy0 + ch - 5.5;
          const bw = cw - 10;
          this.roundRect(ctx, bx, by, bw, 2.8, 1.4);
          ctx.fillStyle = dark ? '#1e293b' : '#e2e8f0';
          ctx.fill();
          if ((bStat.execPct ?? 0) > 0) {
            this.roundRect(ctx, bx, by, bw * ((bStat.execPct ?? 0) / 100), 2.8, 1.4);
            ctx.fillStyle = routeCol;
            ctx.fill();
          }
          if ((bStat.stallPct ?? 0) > 0) {
            const sx = bx + bw * ((bStat.execPct ?? 0) / 100);
            const sw = Math.max(2, bw * ((bStat.stallPct ?? 0) / 100));
            this.roundRect(ctx, sx, by, Math.min(bw - (sx - bx), sw), 2.8, 1.4);
            ctx.fillStyle = stallAmber;
            ctx.fill();
          }
        } else {
          const cw = isStalledBus ? 58 : 52;
          const ch = 20;
          this.roundRect(ctx, r.capsule.x - cw / 2, r.capsule.y - ch / 2, cw, ch, 6);
          ctx.fillStyle = isStalledBus
            ? dark
              ? '#3b2106'
              : '#fef3c7'
            : dark ? '#1e293b' : '#ffffff';
          ctx.fill();
          ctx.strokeStyle = emphasized ? routeCol : dark ? '#475569' : '#94a3b8';
          ctx.lineWidth = this.strokePx(isStalledBus ? 2.1 : emphasized ? 1.7 : 1.1);
          strokeEdge(ctx, isHov, dark, signalColor);
          ctx.fillStyle = emphasized ? routeCol : dark ? '#e2e8f0' : '#334155';
          ctx.font = '700 10px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(
            isStalledBus ? `${r.capsule.text}·等` : r.capsule.text,
            r.capsule.x,
            r.capsule.y + 0.5
          );
        }
      }

      // Inline Heatmap Duty & Bandwidth Tag on key memory-wall buses
      if (hm && bStat && (bStat.dutyPct ?? 0) > 0 && !isDimmed) {
        const tagSpec = HEATMAP_BUS_TAGS[rk];
        if (tagSpec) {
          const txt = tagSpec.format(bStat);
          ctx.font = '700 9px "JetBrains Mono", monospace';
          const tw = Math.ceil(ctx.measureText(txt).width) + 10;
          const th = 15;
          this.roundRect(ctx, tagSpec.x - tw / 2, tagSpec.y - th / 2, tw, th, 3.5);
          ctx.fillStyle = dark ? 'rgba(15, 23, 42, 0.94)' : 'rgba(255, 255, 255, 0.95)';
          ctx.fill();
          ctx.strokeStyle = hexToRgba(routeCol, dark ? 0.8 : 0.72);
          ctx.lineWidth = this.strokePx(1.1);
          ctx.stroke();
          ctx.fillStyle = routeCol;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(txt, tagSpec.x, tagSpec.y + 0.5);
        }
      }

      // Dual animation modes OR stalled wait indicator (in Heatmap mode, draw subtle playhead dot only)
      if (!isDimmed) for (const [index, sample] of samples.entries()) {
        const active = sample;
        const markerHues = [...new Set(sampleColors(sample, [rk], this.hardwareProfile))];
        const markerColor = markerHues[0];
        if (hm) {
          const pos = samplePolyline(r.pts, active.isStalled ? 0.5 : active.progress);
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = markerColor;
          ctx.fill();
          ctx.strokeStyle = active.isStalled ? stallAmber : (dark ? '#0d1117' : '#ffffff');
          ctx.lineWidth = this.strokePx(1.8);
          ctx.stroke();
        } else if (state.showSyncStall && active.isStalled) {
          const pos = samplePolyline(r.pts, 0.5);
          const tag = active.stallLabel?.includes('HBM') ? '拥塞' : '等待';
          const bw = 34;
          const bh = 16;
          this.roundRect(ctx, pos.x - bw / 2, pos.y - bh / 2, bw, bh, 4);
          ctx.fillStyle = stallAmber;
          ctx.fill();
          ctx.strokeStyle = dark ? '#0d1117' : '#ffffff';
          ctx.lineWidth = this.strokePx(1.3);
          ctx.stroke();
          ctx.fillStyle = '#ffffff';
          ctx.font = '700 9.5px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(tag, pos.x, pos.y + 0.5);
        } else {
          const prog = active.payloadProgress;
          if (state.flowStyle === 'dots') {
            for (let i = 0; i < 4; i++) {
              const u = (prog + i / 4) % 1;
              if (u < 0.05 || u > 0.93) continue;
              const pos = samplePolyline(r.pts, u);
              ctx.beginPath();
              ctx.arc(pos.x, pos.y, 4, 0, Math.PI * 2);
              ctx.fillStyle = markerHues.length > 1 ? bandPaint(ctx, markerHues, pos.x - 4, pos.y, pos.x + 4, pos.y) : markerColor;
              ctx.fill();
              ctx.strokeStyle = dark ? '#0d1117' : '#ffffff';
              ctx.lineWidth = this.strokePx(1.3);
              ctx.stroke();
            }
          } else {
            const pos = samplePolyline(r.pts, prog);
            const gmEndpoint = r.srcLabel.startsWith('GM/') || r.dstLabel.startsWith('GM/');
            if (gmEndpoint && samples.length > 1) pos.y += (index - (samples.length - 1) / 2) * 16;
            const tag = (gmEndpoint && (active.ev.gmTensor?.name ?? active.ev.gmOperandName)) || active.ev.tag || active.ev.name.slice(0, 5);
            const bw = Math.max(36, tag.length * 6.4 + 10);
            const bh = 16;
            this.roundRect(ctx, pos.x - bw / 2, pos.y - bh / 2, bw, bh, 4);
            ctx.fillStyle = markerHues.length > 1 ? bandPaint(ctx, markerHues, pos.x - bw / 2, pos.y, pos.x + bw / 2, pos.y) : markerColor;
            ctx.fill();
            ctx.strokeStyle = dark ? '#0d1117' : '#ffffff';
            ctx.lineWidth = this.strokePx(1.3);
            ctx.stroke();
            ctx.fillStyle = '#ffffff';
            ctx.font = '700 9.5px "JetBrains Mono", monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(tag, pos.x, pos.y + 0.5);
          }
        }
      }

      ctx.restore();
    }
  }

  /** Draw AIC -> AIV-0 / AIV-1 Cross-Core Sync Flag signal wires, emitter tap, and AIV flag badges */
  private drawCrossCoreSyncs(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    syncs: CrossCoreSyncState[],
    state: ChipRendererState
  ): void {
    const lineage = state.lineage;
    const hovSyncId = this.hoveredHit?.kind === 'sync' ? this.hoveredHit.sync.id : null;
    const anyPulsing = syncs.some((s) => s.status === 'pulsing');
    const anyWaiting = syncs.some((s) => s.status === 'waiting');

    const amber = dark ? '#f59e0b' : '#d97706';
    const cyan = dark ? '#38bdf8' : '#0284c7';
    const emerald = dark ? '#34d399' : '#059669';
    const idleCol = dark ? '#475569' : '#94a3b8';

    // Draw signal lines + AIV receiver flag badges
    for (const link of CROSS_CORE_SYNC_LINKS) {
      const s = syncs.find((item) => item.id === link.id);
      if (!s) continue;

      const isHov = hovSyncId === link.id;
      const isTrackHi =
        state.highlightedTrackIdx !== null && state.highlightedTrackIdx === link.trackIdx;
      const isDimmed = Boolean(
        lineage &&
          s.status === 'idle' &&
          !isTrackHi &&
          !(link.targetCore === 'AIV-0'
            ? lineage.computeIds.has('Vec0') || lineage.memIds.has('UB0')
            : lineage.computeIds.has('Vec1') || lineage.memIds.has('UB1'))
      );

      const sigCol =
        s.status === 'waiting'
          ? amber
          : s.status === 'pulsing'
            ? cyan
            : s.status === 'acked'
              ? emerald
              : isTrackHi
                ? '#2563eb'
                : idleCol;

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.2 : s.status === 'idle' && !isTrackHi ? 0.65 : 1;

      if (s.status === 'waiting' || s.status === 'pulsing') {
        ctx.beginPath();
        link.pts.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
        ctx.strokeStyle = hexToRgba(sigCol, dark ? 0.28 : 0.2);
        ctx.lineWidth = this.strokePx(5.5);
        ctx.lineJoin = 'round';
        ctx.stroke();
      }

      // Main sync wire
      ctx.beginPath();
      link.pts.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt[0], pt[1]) : ctx.lineTo(pt[0], pt[1])));
      ctx.strokeStyle = sigCol;
      ctx.lineWidth = this.strokePx(
        s.status === 'pulsing' || s.status === 'waiting' ? 2.1 : 1.15
      );
      ctx.setLineDash(
        s.status === 'pulsing' || s.status === 'acked' ? [] : s.status === 'waiting' ? [6, 4] : [3, 4]
      );
      ctx.lineJoin = 'round';
      strokeEdge(ctx, isHov, dark, s.status === 'idle' ? undefined : sigCol);
      ctx.setLineDash([]);

      // Small arrowhead pointing into AIV Flag badge top
      const last = link.pts[link.pts.length - 1];
      const prev = link.pts[link.pts.length - 2];
      const ang = Math.atan2(last[1] - prev[1], last[0] - prev[0]);
      ctx.fillStyle = sigCol;
      ctx.beginPath();
      ctx.moveTo(last[0], last[1]);
      ctx.lineTo(last[0] - 6.5 * Math.cos(ang - 0.45), last[1] - 6.5 * Math.sin(ang - 0.45));
      ctx.lineTo(last[0] - 6.5 * Math.cos(ang + 0.45), last[1] - 6.5 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();

      // Traveling Sync Flag pulse packet when AIC sets FLAG_0
      if (s.status === 'pulsing') {
        const pos = samplePolyline(link.pts, s.pulseProgress);
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = hexToRgba(cyan, 0.28);
        ctx.fill();

        const pw = 54;
        const ph = 15;
        this.roundRect(ctx, pos.x - pw / 2, pos.y - ph / 2, pw, ph, 4);
        ctx.fillStyle = cyan;
        ctx.fill();
        ctx.strokeStyle = dark ? '#0d1117' : '#ffffff';
        ctx.lineWidth = this.strokePx(1.2);
        ctx.stroke();
        ctx.fillStyle = '#ffffff';
        ctx.font = '700 8.5px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`SET ${s.flagName}`, pos.x, pos.y + 0.5);
      }

      // Receiver Sync Flag Badge inside AIV-0 / AIV-1 top header
      const b = link.badge;
      this.roundRect(ctx, b.x, b.y, b.w, b.h, 5);
      if (s.status === 'waiting') {
        ctx.fillStyle = dark ? '#361d05' : '#fffbeb';
        ctx.fill();
      } else if (s.status === 'pulsing') {
        ctx.fillStyle = dark ? '#0c273a' : '#e0f2fe';
        ctx.fill();
      } else if (s.status === 'acked') {
        ctx.fillStyle = dark ? '#09291e' : '#ecfdf5';
        ctx.fill();
      } else {
        ctx.fillStyle = dark ? '#111827' : '#ffffff';
        ctx.fill();
      }

      ctx.strokeStyle = sigCol;
      ctx.lineWidth = this.strokePx(
        s.status === 'waiting' || s.status === 'pulsing' || isTrackHi ? 1.8 : 1.1
      );
      this.roundRect(ctx, b.x, b.y, b.w, b.h, 5);
      strokeEdge(ctx, isHov, dark);

      // Status marker dot + crisp label
      ctx.beginPath();
      ctx.arc(b.x + 10, b.y + b.h / 2, 3, 0, Math.PI * 2);
      ctx.fillStyle = sigCol;
      ctx.fill();

      const badgeText =
        s.status === 'waiting'
          ? `等待 ${s.flagName} · 等AIC`
          : s.status === 'pulsing'
            ? `${s.flagName} 脉冲 · k=${s.iterId}`
            : s.status === 'acked'
              ? `${s.flagName} 已同步 · k=${s.iterId}`
              : `${s.flagName} · 跨核同步待机`;

      ctx.fillStyle =
        s.status === 'waiting'
          ? dark
            ? '#fcd34d'
            : '#b45309'
          : s.status === 'pulsing'
            ? dark
              ? '#7dd3fc'
              : '#0369a1'
            : s.status === 'acked'
              ? dark
                ? '#6ee7b7'
                : '#047857'
              : dark
                ? '#94a3b8'
                : '#64748b';
      ctx.font =
        s.status === 'idle'
          ? '500 10px "JetBrains Mono", monospace'
          : '700 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeText, b.x + 18, b.y + b.h / 2 + 0.5);

      ctx.restore();
    }

    // AIC Sync TX junction tap box on AIC bottom rail
    const em = SYNC_EMITTER_BOX;
    const emCol = anyPulsing ? cyan : anyWaiting ? amber : idleCol;
    ctx.save();
    ctx.globalAlpha = anyPulsing || anyWaiting ? 1 : 0.72;
    this.roundRect(ctx, em.x, em.y, em.w, em.h, 5);
    ctx.fillStyle = anyPulsing
      ? dark
        ? '#0c273a'
        : '#e0f2fe'
      : anyWaiting
        ? dark
          ? '#361d05'
          : '#fffbeb'
        : dark
          ? '#1e293b'
          : '#ffffff';
    ctx.fill();
    ctx.strokeStyle = emCol;
    ctx.lineWidth = this.strokePx(anyPulsing || anyWaiting ? 1.6 : 1.1);
    strokeEdge(ctx, this.hoveredHit?.kind === 'surface' && this.hoveredHit.id === 'syncTx', dark);
    ctx.fillStyle = anyPulsing || anyWaiting ? emCol : dark ? '#94a3b8' : '#64748b';
    ctx.font = '700 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(anyPulsing ? 'SYNC TX' : 'FLAG_0', em.x + em.w / 2, em.y + em.h / 2 + 0.5);
    ctx.restore();
  }

  private gmScale = 1;

  private drawMemoryModules(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    evalRes: ChipEvaluation,
    state: ChipRendererState
  ): void {
    const selBuf = state.selectedBufId;
    const lineage = state.lineage;
    const hit = this.hoveredHit;
    const hoveredModule = hit && 'mod' in hit ? hit.mod.id : hit?.kind === 'surface' ? hit.id : undefined;
    const cardStroke = this.strokePx(1.3);
    const gmScale = this.gmScale = Math.max(1, ...Object.values(evalRes.modStats)
      .flatMap(stat => stat.gmGroup?.allocations.map(a => a.sizeKiB) ?? []));

    const ubReads = new Set<string>();
    const ubWrites = new Set<string>();
    if (!state.heatmap) for (const { ev, isStalled } of evalRes.activeEvents) {
      if (ev.syncInstruction || isStalled) continue;
      if (ev.pipe !== 'Vector' && ev.pipe !== 'MTE1' && ev.pipe !== 'MTE2' && ev.pipe !== 'MTE3') continue;
      for (const direction of ['read', 'write'] as const) {
        const ids = direction === 'read' ? ev.memoryOperands?.reads ?? [ev.srcBuf, ev.auxBuf] : ev.memoryOperands?.writes ?? [ev.dstBuf];
        for (const id of ids) {
          if (!id) continue;
          const bank = this.store.bufferMap.get(id)?.mem;
          if (!bank?.startsWith('UB')) continue;
          if (ev.localAccessHints?.some(h => h.mem === bank && h.direction === direction &&
            (h.offsetBytes != null || h.candidateOffsetsBytes || h.scopeFootprint || h.allocation) &&
            (!h.buffer || id === bank + '/' + h.buffer || id.startsWith(bank + '/' + h.buffer + '[')))) continue;
          (direction === 'read' ? ubReads : ubWrites).add(id);
        }
      }
    }

    for (const [mId, m] of Object.entries(this.hardwareProfile.memModules)) {
      const st = evalRes.modStats[mId];
      if (!st) continue;
      const isRF = mId === 'RF0' || mId === 'RF1';
      const isGM = mId.startsWith('GM_');
      const isUB = mId.startsWith('UB');
      const modInLineage = lineage ? lineage.memIds.has(mId) : true;
      const modDimmed = Boolean(lineage && !modInLineage);

      ctx.save();
      ctx.globalAlpha = modDimmed ? 0.22 : 1;
      this.roundRect(ctx, m.x, m.y, m.w, m.h, 8);
      ctx.fillStyle = dark ? '#111827' : '#ffffff';
      ctx.fill();
      ctx.strokeStyle =
        lineage && modInLineage
          ? hexToRgba(lineage.accentHex, dark ? 0.65 : 0.55)
          : isGM
            ? dark
              ? '#1f4940'
              : '#a7f3d0'
            : isUB || isRF
              ? dark
                ? '#1f4e3d'
                : '#bbf7d0'
              : dark
                ? '#312e81'
                : '#ddd6fe';
      ctx.lineWidth = lineage && modInLineage ? this.strokePx(1.8) : cardStroke;
      strokeEdge(ctx, hoveredModule === mId, dark);

      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
      if (st.gmGroup) {
        const { title, allocations } = st.gmGroup;
        const vp = m.vp;
        const totals = gmTransferTotals(allocations, evalRes.gmTransfers);
        ctx.font = '700 15px Inter, sans-serif';
        const partial = allocations.some(a => a.operandOnly);
        const sizeLabel = partial ? (st.usedKiB ? `已知 ${formatGmSize(st.usedKiB)}` : '大小未知') : formatGmSize(st.usedKiB);
        ctx.fillText(`${title} · ${sizeLabel}`, vp.x, m.y + 24, vp.w);
        ctx.fillStyle = dark ? '#94a3b8' : '#64748b';
        ctx.font = '500 12px Inter, sans-serif';
        const coverage = allocations.some(a => (a.operandOnly || a.launchArgument !== undefined) && a.baseAddress === undefined)
          ? '偏移未知' : `覆盖 ${formatGmSize(totals.coveredBytes / 1024)}`;
        ctx.fillText(`${coverage} · 读 ${formatGmSize(totals.readBytes / 1024)} · 写 ${formatGmSize(totals.writeBytes / 1024)}`, vp.x, m.y + 43, vp.w);
        const layout = gmPageLayout(vp.h, allocations.length, this.gmPages[mId]);
        const bar = slotBar(vp.x, vp.w, m.cols);
        const scaleBytes = gmScale * 1024;
        for (let i = layout.start; i < layout.end; i++) {
          const a = allocations[i];
          const y = vp.y + layout.rowHeight * (i - layout.start + 0.5);
          const color = streamColor(a.stream).hex;
          ctx.fillStyle = color;
          ctx.fillRect(vp.x, y - 12, 8, 8);
          ctx.fillStyle = dark ? '#e2e8f0' : '#334155';
          ctx.font = '600 14px Inter, sans-serif';
          ctx.textAlign = 'left';
          const size = a.operandOnly ? '大小未知' : formatGmSize(gmFootprintKiB(a));
          const nameX = vp.x + 12;
          const nameWidth = vp.x + vp.w - ctx.measureText(size).width - 6 - nameX;
          const active = evalRes.gmTransfers.get(a)?.unlocatedActive ?? [];
          const operations = [...new Set(active.map(item => item.direction === 'read' ? '读' : '写'))].join('/');
          const activity = active.length === 1 ? ` · ${operations} ${Math.floor(active[0].progress * 100)}%`
            : active.length > 1 ? ` · ${operations} ${active.length} 条重叠` : '';
          ctx.fillText(a.name + activity, nameX, y - 3, Math.max(1, nameWidth));
          ctx.textAlign = 'right';
          ctx.fillText(size, vp.x + vp.w, y - 3);
          if (a.operandOnly) continue;
          ctx.fillStyle = dark ? '#273449' : '#e2e8f0';
          bar.fill(ctx, y + 4, 10, 0, 1);
          let offset = 0;
          for (const part of a.parts ?? [a]) {
            const width = vp.w * part.sizeKiB / gmScale;
            const color = streamColor(part.stream).hex;
            const transfer = evalRes.gmTransfers.get(part);
            ctx.fillStyle = hexToRgba(color, dark ? 0.32 : 0.23);
            for (const [lo, hi] of part.accessRanges ?? [[0, part.sizeKiB * 1024]]) {
              bar.fill(ctx, y + 4, 10, (offset + lo) / scaleBytes, (offset + hi) / scaleBytes);
            }
            ctx.fillStyle = color;
            for (const [lo, hi] of transfer?.covered ?? []) {
              bar.fill(ctx, y + 4, 10, (offset + lo) / scaleBytes, (offset + hi) / scaleBytes);
            }
            for (const span of transfer?.colors ?? []) {
              ctx.fillStyle = streamColor(span.stream).hex;
              bar.fill(ctx, y + 4, 10, (offset + span.lo) / scaleBytes, (offset + span.hi) / scaleBytes);
            }
            // A repeated DMA can traverse bytes that are already solid. Show its remaining span along the bottom.
            ctx.fillStyle = dark ? 'rgba(15,23,42,0.55)' : 'rgba(255,255,255,0.7)';
            for (const { filledEnd, end } of transfer?.active ?? []) {
              bar.fill(ctx, y + 11, 3, (offset + filledEnd) / scaleBytes, (offset + end) / scaleBytes);
            }
            if (a.parts && width > 18) {
              const left = vp.x + vp.w * offset / scaleBytes;
              ctx.font = '700 9px Inter, sans-serif';
              ctx.textAlign = 'center';
              ctx.lineWidth = 1.8;
              ctx.strokeStyle = dark ? '#0f172a' : '#ffffff';
              ctx.strokeText(part.name, left + width / 2, y + 12, width - 3);
              ctx.fillStyle = dark ? '#ffffff' : '#1e293b';
              ctx.fillText(part.name, left + width / 2, y + 12, width - 3);
            }
            offset += part.sizeKiB * 1024;
          }
        }
        ctx.restore();
        continue;
      }
      ctx.font = isRF ? '700 12.5px Inter, sans-serif' : '700 14.5px Inter, sans-serif';
      const pre = `${m.title} · `;
      ctx.fillText(pre, m.x + 12, m.y + (isRF ? 22 : 25));
      const pw = ctx.measureText(pre).width;

      const hints = st.activeAccessHints ?? [];
      const transfers = this.unlocatedByBank.get(mId);
      const liveTensors = st.liveTensors ?? [];
      const tensorBytes = liveTensors.reduce((sum, a) => sum + a.sizeBytes, 0);
      const located = transfers && Number.isFinite(st.usedKiB) ? '已定位 ' : '';
      const usedStr = Object.hasOwn(this.store.occupancy, mId) ? located + formatOccupancy(st.usedKiB) : hints.length ? (st.writtenKiB ? `已知 ${formatGmSize(st.writtenKiB)}` : '占用未知')
        : st.addressMapped && !st.regions.length ? '—'
        : st.writtenKiB !== undefined && st.writtenKiB > 0 && st.writtenKiB < 1 ? formatGmSize(st.writtenKiB)
        : (st.writtenKiB ?? st.usedKiB).toFixed(1);
      ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
      ctx.font = isRF
        ? '600 11.5px "JetBrains Mono", monospace'
        : '600 13.5px "JetBrains Mono", monospace';
      ctx.fillText(usedStr, m.x + 12 + pw, m.y + (isRF ? 22 : 25));
      const uw = ctx.measureText(usedStr).width;

      ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
      ctx.font = isRF ? '700 12.5px Inter, sans-serif' : '700 14.5px Inter, sans-serif';
      if (!isGM || !st.addressMapped) {
        ctx.fillText(`/${m.capKiB} KiB`, m.x + 12 + pw + uw, m.y + (isRF ? 22 : 25));
      }

      ctx.fillStyle = dark ? '#94a3b8' : '#64748b';
      ctx.font = '500 11px Inter, sans-serif';
      if (st.vfProgressEstimated) {
        const candidates = transfers?.length ? ' · 含待定位槽' : '';
        ctx.fillText('VF 地址读回 · 推算已写 ' + formatOccupancy(st.writtenKiB ?? 0) + candidates, m.x + 12, m.y + 42, m.w - 24);
      } else if (transfers) {
        const {hint, color} = transfers.find(t => t.ev.id === this.selectedEventId) ?? transfers.find(t => !t.hint.scopeFootprint) ?? transfers[0];
        if (color) {
          ctx.fillStyle = color;
          ctx.fillRect(m.vp.x, m.y + 34, 8, 8);
        }
        ctx.fillStyle = dark ? '#e2e8f0' : '#334155';
        const position = hint.candidateOffsetsBytes?.length ? '' : ' · 偏移未知';
        const count = transfers.length > 1 ? ` · ${transfers.length} 项待定位` : '';
        ctx.fillText(accessLabel(hint) + position + count, m.vp.x + 13, m.y + 42, m.vp.w - 13);
      } else if (hints.some(h => h.buffer)) {
        ctx.fillText(moduleAccessLabel(hints), m.x + 12, m.y + 42, m.w - 24);
      } else if (tensorBytes) {
        const writes = st.writtenKiB || liveTensors.every(a => a.prefixWrites?.length || a.rangeWrites?.length)
          ? `推算已写 ${Math.round((st.writtenKiB ?? 0) * 1024)} B` : '写入量未知';
        ctx.fillText(`张量占用推算 · ${writes}`, m.x + 12, m.y + 42, m.w - 24);
      } else if (hints.length) {
        const read = hints.some(h => h.direction === 'read');
        const write = hints.some(h => h.direction === 'write');
        ctx.fillText(`${read && write ? '读写中' : read ? '读取中' : '写入中'} · 访问字节数未知`, m.x + 12, m.y + 42);
      } else if (st.addressMapped) {
        ctx.fillText(st.regions.length ? '占用推算 · 物理槽位' : isGM ? '未采集 GM 占用'
          : st.hasAddressHints ? '有访问地址 · 大小未知' : '无已解析地址',
          m.x + 12, m.y + 42);
      } else if (isRF) {
        ctx.fillText(
          st.usedKiB > 0.05 ? `${st.usedKiB.toFixed(1)} KiB · 暂存中` : '0 B · 预留槽位',
          m.x + 12,
          m.y + 40
        );
      } else {
        ctx.fillText(`预留 ${st.reservedKiB.toFixed(1)} KiB · 逻辑槽位排布`, m.x + 12, m.y + 42);
      }

      // STRICTLY CLIPPED INNER SLOT VIEWPORT
      const vp = m.vp;
      ctx.save();
      this.roundRect(ctx, vp.x, vp.y, vp.w, vp.h, 5);
      ctx.clip();

      const gap = isRF ? 5 : 2;
      const padIn = 2;
      const innerX = vp.x + padIn;
      const innerY = vp.y + padIn;
      const innerW = vp.w - padIn * 2;
      const innerH = vp.h - padIn * 2;
      const cw = (innerW - (m.cols - 1) * gap) / m.cols;
      const ch = (innerH - (m.rows - 1) * gap) / m.rows;
      const cellRad = isRF ? 4 : Math.min(2.6, cw * 0.35, ch * 0.35);
      const dotDiameter = Math.min(cw, ch) * 0.6;
      const dotStroke = dotDiameter / 8;
      const radius = (dotDiameter - dotStroke) / 2;
      const accessDots = new Map<string, { x: number; y: number; colors: string[] }>();
      const markBufferAccess = (id: string, left: number, top: number, width: number, version?: BufferLiveState) => {
        const read = isUB ? ubReads.has(id) && (!version || version.activeReaders > 0) : !!version?.activeReaders;
        const write = isUB ? ubWrites.has(id) && (!version || version.status === 'writing')
          : version?.status === 'writing';
        const key = `${id}:${read}:${write}`;
        if ((!read && !write) || accessDots.has(key)) return;
        const colors = [];
        if (read) colors.push(UB_ACCESS_COLORS.read);
        if (write) colors.push(UB_ACCESS_COLORS.write);
        accessDots.set(key, {
          x: left + Math.min(dotDiameter / 2, width / 2),
          y: top + dotDiameter / 2,
          colors,
        });
      };

      const slots = chipMemorySlots(m, st, evalRes.bufStates);
      let paths = this.slotPaths.get(m);
      if (!paths) {
        paths = {grid: new Path2D(), cells: []};
        for (let i = 0; i < m.rows * m.cols; i++) {
          const path = new Path2D();
          path.roundRect(innerX + i % m.cols * (cw + gap), innerY + Math.floor(i / m.cols) * (ch + gap),
            cw, ch, cellRad);
          paths.grid.addPath(path);
          paths.cells.push(path);
        }
        this.slotPaths.set(m, paths);
      }
      ctx.fillStyle = dark ? '#1e293b' : '#f1f5f9';
      ctx.fill(paths.grid);
      for (let r = 0; r < m.rows; r++) {
        for (let c = 0; c < m.cols; c++) {
          const index = r * m.cols + c;
          const segments = slots[index];
          if (!segments.length) continue;
          const x = innerX + c * (cw + gap);
          const y = innerY + r * (ch + gap);
          // A full cell needs just one fill. Clip only fractional or mixed cells.
          const full = segments.length === 1 && segments[0].start === 0 && segments[0].end >= 1 - 1e-12;
          if (!full) {
            ctx.save();
            ctx.clip(paths.cells[index]);
          }
          for (const segment of segments) {
            const dim = lineage ? !lineage.bufIds.has(segment.region.id) : selBuf && selBuf !== segment.region.id;
            ctx.globalAlpha = modDimmed ? 0.22 : dim ? 0.25 : 1;
            const reserved = dark ? '#475569' : '#cbd5e1';
            const color = streamColor(segment.region.stream).hex;
            const left = x + segment.start * cw;
            const width = (segment.end - segment.start) * cw;
            ctx.fillStyle = segment.filled ? color : reserved;
            if (full) ctx.fill(paths.cells[index]);
            else ctx.fillRect(left, y, width, ch);
            if (!segment.filled && (segment.readOnly || segment.tensorReserved)) {
              ctx.fillStyle = hexToRgba(color, dark ? 0.52 : 0.40);
              if (full) ctx.fill(paths.cells[index]);
              else ctx.fillRect(left, y, width, ch);
            }
            if ((isUB && (segment.filled || segment.readOnly || !st.addressMapped)) || (mId === 'L1' && !st.addressMapped && !state.heatmap)) {
              const version = st.addressMapped ? segment.state : evalRes.bufStates.get(segment.region.id);
              markBufferAccess(segment.region.id, left, y, width, version);
            }
          }
          if (!full) ctx.restore();
        }
      }

      ctx.restore(); // Markers at the edge of the grid need their full outline.
      // An address alone locates a marker, but cannot establish a filled byte range.
      const cellBytes = m.capKiB * 1024 / (m.cols * m.rows);
      const showAddressDots = !state.heatmap && (isUB || (mId === 'L1' && st.addressMapped));
      for (const {offsetBytes, direction, scopeFootprint, allocation, candidateOffsetsBytes} of showAddressDots ? hints : []) {
        if (scopeFootprint || allocation || candidateOffsetsBytes) continue;
        if (offsetBytes == null || !Number.isSafeInteger(offsetBytes) || offsetBytes < 0 || offsetBytes >= m.capKiB * 1024) continue;
        const cell = Math.floor(offsetBytes / cellBytes);
        const key = `offset:${offsetBytes}`;
        const color = UB_ACCESS_COLORS[direction];
        const anchor = accessDots.get(key);
        if (anchor) {
          if (!anchor.colors.includes(color)) anchor.colors.push(color);
        } else accessDots.set(key, {
          x: innerX + cell % m.cols * (cw + gap) + Math.min(cw - dotDiameter / 2, (offsetBytes % cellBytes) / cellBytes * cw + dotDiameter / 2),
          y: innerY + Math.floor(cell / m.cols) * (ch + gap) + dotDiameter / 2,
          colors: [color],
        });
      }
      const placed: { left: number; right: number; y: number }[] = [];
      const spacing = dotDiameter + dotStroke;
      for (const anchor of accessDots.values()) {
        const colors = anchor.colors;
        const x = anchor.x;
        const right = x + spacing * (colors.length - 1);
        let y = anchor.y;
        // Stagger nearby buffers vertically when their dots would obscure each other.
        for (const prev of placed) {
          if (x < prev.right + spacing && right > prev.left - spacing && Math.abs(y - prev.y) < spacing) {
            y = prev.y + spacing;
          }
        }
        placed.push({ left: x, right, y });
        colors.forEach((color, i) => {
          ctx.beginPath();
          ctx.arc(x + i * spacing, y, radius, 0, 2 * Math.PI);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = dark ? '#e2e8f0' : '#ffffff';
          ctx.lineWidth = dotStroke;
          ctx.stroke();
        });
      }
      ctx.restore();
    }
  }

  private drawComputeUnits(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    activeEvents: ActiveEventSample[],
    state: ChipRendererState
  ): void {
    const activeMap = new Map<string, ActiveEventSample>();
    let scalarActive = false;
    for (const item of activeEvents) {
      if (item.ev.computeUnit) activeMap.set(item.ev.computeUnit, item);
      if (item.ev.pipe === 'Scalar' && item.ev.trackIdx === 0) scalarActive = true;
    }

    const lineage = state.lineage;
    const hm = state.heatmap;
    const hovComputeId =
      this.hoveredHit?.kind === 'compute' ? this.hoveredHit.card.id : null;
    const hovSubunitId =
      this.hoveredHit?.kind === 'subunit' ? this.hoveredHit.subunit.id : null;

    for (const u of Object.values(this.hardwareProfile.computeCards)) {
      const act = activeMap.get(u.id);
      const isStalled = Boolean(state.showSyncStall && act && act.isStalled);
      const amber = dark ? '#f59e0b' : '#d97706';
      const inLineage = lineage ? lineage.computeIds.has(u.id) : false;
      const isHov = hovComputeId === u.id;
      const isTrackHi =
        state.highlightedTrackIdx !== null && state.highlightedTrackIdx === u.trackIdx;
      const isDimmed = Boolean(lineage && !inLineage);

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.22 : 1;

      if (hm) {
        const uStat = hm.computeStats[u.id];
        const hCol = heatColor(uStat.activePct ?? 0, dark);

        if ((inLineage || isTrackHi || uStat.isBottleneck) && !isDimmed) {
          this.roundRect(ctx, u.x - 3, u.y - 3, u.w + 6, u.h + 6, 10);
          ctx.strokeStyle = hexToRgba(hCol, dark ? 0.65 : 0.45);
          ctx.lineWidth = this.strokePx(uStat.isBottleneck ? 2.4 : 1.8);
          ctx.setLineDash(isTrackHi && !uStat.isBottleneck ? [5, 3] : []);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Thermal card body
        this.roundRect(ctx, u.x, u.y, u.w, u.h, 8);
        ctx.fillStyle = dark ? '#0f172a' : '#ffffff';
        ctx.fill();
        this.roundRect(ctx, u.x, u.y, u.w, u.h, 8);
        ctx.fillStyle = hexToRgba(hCol, dark ? 0.16 : 0.08);
        ctx.fill();
        ctx.strokeStyle = uStat.isBottleneck ? hCol : hexToRgba(hCol, dark ? 0.78 : 0.68);
        ctx.lineWidth = this.strokePx(uStat.isBottleneck ? 2.3 : 1.6);
        strokeEdge(ctx, isHov, dark);

        // Top row: Unit title (left) + Big tabular utilization % (right)
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
        ctx.font = '700 13.5px Inter, sans-serif';
        ctx.fillText(u.title, u.x + 12, u.y + 24);

        ctx.textAlign = 'right';
        ctx.fillStyle = hCol;
        ctx.font = '700 17px "JetBrains Mono", monospace';
        ctx.fillText(`${formatHeatPercent(uStat.activePct)}`, u.x + u.w - 12, u.y + 25);

        // Middle row: Effective exec % & Stall %
        ctx.textAlign = 'left';
        ctx.font = '600 10.5px "JetBrains Mono", monospace';
        const execLabel = `有效${hm.windowSource === 'pmu' ? '≈' : ' '}${formatHeatPercent(uStat.execPct)}`;
        ctx.fillStyle = dark ? '#cbd5e1' : '#334155';
        ctx.fillText(execLabel, u.x + 12, u.y + 44);
        const exW = ctx.measureText(execLabel).width;

        if ((uStat.stallPct ?? 0) > 0) {
          ctx.fillStyle = dark ? '#fbbf24' : '#b45309';
          ctx.fillText(` · 停顿 ${uStat.stallPct}%`, u.x + 12 + exW, u.y + 44);
        } else {
          ctx.fillStyle = dark ? '#64748b' : '#94a3b8';
          ctx.fillText(` · 停顿 ${formatHeatPercent(uStat.stallPct)}`, u.x + 12 + exW, u.y + 44);
        }

        // Secondary info row when card is tall enough (Cube, Vec0, Vec1)
        if (u.h >= 96) {
          ctx.font = '500 10px "JetBrains Mono", monospace';
          ctx.fillStyle = dark ? '#94a3b8' : '#64748b';
          ctx.fillText(hm.windowSource === 'pmu' ? `推算空闲 ${formatHeatPercent(uStat.idlePct)}` : `空闲 ${formatHeatPercent(uStat.idlePct)} · ${uStat.opCount} ops`, u.x + 12, u.y + 62);
          if (uStat.isBottleneck) {
            ctx.textAlign = 'right';
            ctx.font = '700 10px Inter, sans-serif';
            ctx.fillStyle = hCol;
            ctx.fillText(hm.windowSource === 'pmu' ? '活跃率最高' : '窗口瓶颈', u.x + u.w - 12, u.y + 62);
            ctx.textAlign = 'left';
          }
        }

        // Stacked utilization + stall progress bar
        const bx = u.x + 12;
        const by = u.y + u.h - 15;
        const bw = u.w - 24;
        const bh = 6.5;
        this.roundRect(ctx, bx, by, bw, bh, 3);
        ctx.fillStyle = dark ? '#1e293b' : '#e2e8f0';
        ctx.fill();

        const execW = bw * ((uStat.execPct ?? 0) / 100);
        if (execW > 0.5) {
          this.roundRect(ctx, bx, by, execW, bh, 3);
          ctx.fillStyle = hCol;
          ctx.fill();
        }
        const stallW = bw * ((uStat.stallPct ?? 0) / 100);
        if (stallW > 0.5) {
          const sx = bx + execW;
          this.roundRect(ctx, sx, by, Math.min(bw - execW, Math.max(3, stallW)), bh, 2.5);
          ctx.fillStyle = amber;
          ctx.fill();
        }

        ctx.restore();
        continue;
      }

      if ((inLineage || isTrackHi) && !isDimmed) {
        this.roundRect(ctx, u.x - 3, u.y - 3, u.w + 6, u.h + 6, 10);
        ctx.strokeStyle = hexToRgba(
          isStalled ? amber : inLineage && lineage ? lineage.accentHex : u.activeBg,
          dark ? 0.72 : 0.6
        );
        ctx.lineWidth = this.strokePx(2.0);
        ctx.setLineDash(isTrackHi && !inLineage ? [5, 3] : []);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      this.roundRect(ctx, u.x, u.y, u.w, u.h, 8);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';

      if (isStalled && act) {
        ctx.fillStyle = dark ? '#2b1806' : '#fffbeb';
        ctx.fill();
        this.roundRect(ctx, u.x, u.y, u.w, u.h, 8);
        ctx.strokeStyle = amber;
        ctx.lineWidth = this.strokePx(2.1);
        strokeEdge(ctx, isHov, dark);

        // Pause-bar glyph (||) to signal stalled state independent of color
        ctx.fillStyle = amber;
        ctx.fillRect(u.x + u.w - 19, u.y + 13, 2.8, 9.5);
        ctx.fillRect(u.x + u.w - 13.5, u.y + 13, 2.8, 9.5);

        ctx.fillStyle = dark ? '#fef3c7' : '#78350f';
        ctx.font = '700 15px Inter, sans-serif';
        ctx.fillText(u.title, u.x + 12, u.y + 26);

        ctx.fillStyle = dark ? '#fbbf24' : '#b45309';
        ctx.font = '700 12.5px Inter, sans-serif';
        ctx.fillText('阻塞停顿', u.x + 12, u.y + 47);

        ctx.fillStyle = dark ? '#fde68a' : '#92400e';
        ctx.font = '600 10.5px "JetBrains Mono", monospace';
        const waitTxt = act.stallLabel || '等待依赖';
        ctx.fillText(waitTxt.length > 20 ? `${waitTxt.slice(0, 19)}…` : waitTxt, u.x + 12, u.y + u.h - 22);

        const bx = u.x + 12;
        const by = u.y + u.h - 12;
        const bw = u.w - 24;
        const bar = slotBar(bx, bw, 12);
        ctx.fillStyle = hexToRgba(amber, dark ? 0.28 : 0.22);
        bar.fill(ctx, by, 4.5, 0, 1);
        ctx.fillStyle = amber;
        bar.fill(ctx, by, 4.5, 0, act.stallProgress);
      } else if (act) {
        ctx.fillStyle = dark ? '#111827' : '#ffffff';
        ctx.fill();
        ctx.fillStyle = hexToRgba(u.activeBg, dark ? 0.16 : 0.08);
        ctx.fill();
        ctx.strokeStyle = u.activeBg;
        ctx.lineWidth = this.strokePx(1.6);
        strokeEdge(ctx, isHov, dark);
        ctx.beginPath();
        ctx.arc(u.x + u.w - 14, u.y + 18, 4, 0, Math.PI * 2);
        ctx.fillStyle = u.activeBg;
        ctx.fill();
        ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
        ctx.font = '700 15px Inter, sans-serif';
        ctx.fillText(u.title, u.x + 12, u.y + 26);
        ctx.font = '700 13px Inter, sans-serif';
        ctx.fillText('执行中', u.x + 12, u.y + 48);
        ctx.font = '600 10.5px "JetBrains Mono", monospace';
        ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
        const txt = act.ev.opText || act.ev.name;
        ctx.fillText(txt.length > 20 ? `${txt.slice(0, 19)}…` : txt, u.x + 12, u.y + u.h - 22);
        const bx = u.x + 12;
        const by = u.y + u.h - 12;
        const bw = u.w - 24;
        const bar = slotBar(bx, bw, 12);
        ctx.fillStyle = hexToRgba(u.activeBg, dark ? 0.32 : 0.23);
        bar.fill(ctx, by, 4.5, 0, 1);
        ctx.fillStyle = u.activeBg;
        bar.fill(ctx, by, 4.5, 0, act.payloadProgress);
      } else {
        ctx.fillStyle = inLineage
          ? hexToRgba(u.activeBg, dark ? 0.16 : 0.08)
          : dark
            ? '#111827'
            : '#ffffff';
        ctx.fill();
        ctx.strokeStyle =
          inLineage || isTrackHi
            ? u.activeBg
            : dark
              ? '#273449'
              : '#cbd5e1';
        ctx.lineWidth = this.strokePx(inLineage ? 2.0 : 1.3);
        strokeEdge(ctx, isHov, dark);
        ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
        ctx.font = '700 14.5px Inter, sans-serif';
        ctx.fillText(u.title, u.x + 12, u.y + 26);
        ctx.fillStyle = inLineage ? u.activeBg : dark ? '#94a3b8' : '#64748b';
        ctx.font = inLineage ? '600 11.5px Inter, sans-serif' : '500 12px Inter, sans-serif';
        ctx.fillText(inLineage ? '血缘经过 · 空闲' : '空闲', u.x + 12, u.y + 49);
      }
      ctx.restore();
    }

    for (const s of this.hardwareProfile.aicSubunits) {
      const isScAct = s.id === 'Scalar' && scalarActive;
      const inLineage = lineage ? lineage.subunitIds.has(s.id) : false;
      const isHov = hovSubunitId === s.id;
      const isTrackHi =
        s.trackIdx !== null &&
        state.highlightedTrackIdx !== null &&
        state.highlightedTrackIdx === s.trackIdx;
      const isDimmed = Boolean(lineage && !inLineage);

      const scStat = hm && s.id === 'Scalar' ? hm.scalarStat : null;
      const scHeatCol = scStat ? heatColor(scStat.activePct ?? 0, dark) : null;

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.22 : 1;
      this.roundRect(ctx, s.x, s.y, s.w, s.h, 7);
      ctx.fillStyle = dark ? '#111827' : '#ffffff';
      ctx.fill();
      if (scStat && scHeatCol && (scStat.activePct ?? 0) > 0) {
        this.roundRect(ctx, s.x, s.y, s.w, s.h, 7);
        ctx.fillStyle = hexToRgba(scHeatCol, dark ? 0.14 : 0.07);
        ctx.fill();
      }
      ctx.strokeStyle =
        scHeatCol && scStat && (scStat.activePct ?? 0) > 0
          ? scHeatCol
          : isTrackHi || inLineage || isScAct
            ? '#2563eb'
            : dark
              ? '#273449'
              : '#e2e8f0';
      ctx.lineWidth = this.strokePx(
        isTrackHi || inLineage || isScAct || (scStat && (scStat.activePct ?? 0) > 0) ? 1.8 : 1.2
      );
      strokeEdge(ctx, isHov, dark);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
      ctx.font = '600 12.5px Inter, sans-serif';
      ctx.fillText(s.label, s.x + 12, s.y + 20);

      if (scStat && scHeatCol) {
        ctx.textAlign = 'right';
        ctx.fillStyle = scHeatCol;
        ctx.font = '700 12.5px "JetBrains Mono", monospace';
        ctx.fillText(`${formatHeatPercent(scStat.activePct)}`, s.x + s.w - 12, s.y + 20);
        ctx.textAlign = 'left';
        ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
        ctx.font = '500 10.5px "JetBrains Mono", monospace';
        ctx.fillText(
          `有效${hm?.windowSource === 'pmu' ? '≈' : ' '}${formatHeatPercent(scStat.execPct)} · 停顿 ${formatHeatPercent(scStat.stallPct)}${hm?.windowSource === 'pmu' ? '' : ` · ${scStat.opCount} ops`}`,
          s.x + 12,
          s.y + 36
        );
        const bx = s.x + 12;
        const by = s.y + s.h - 6.5;
        const bw = s.w - 24;
        this.roundRect(ctx, bx, by, bw, 3, 1.5);
        ctx.fillStyle = dark ? '#1e293b' : '#e2e8f0';
        ctx.fill();
        if ((scStat.activePct ?? 0) > 0) {
          this.roundRect(ctx, bx, by, bw * ((scStat.activePct ?? 0) / 100), 3, 1.5);
          ctx.fillStyle = scHeatCol;
          ctx.fill();
        }
      } else {
        ctx.fillStyle =
          isScAct || isTrackHi || inLineage
            ? '#2563eb'
            : dark
              ? '#94a3b8'
              : '#64748b';
        ctx.font = '500 11px "JetBrains Mono", monospace';
        ctx.fillText(
          s.id === 'Scalar' ? (isScAct ? '执行中 · Loop Ctrl' : '空闲') : s.cap,
          s.x + 12,
          s.y + 38
        );
      }
      ctx.restore();
    }
  }

  private drawPortBadges(
    ctx: CanvasRenderingContext2D,
    dark: boolean,
    activeEvents: ActiveEventSample[],
    state: ChipRendererState
  ): void {
    const lineage = state.lineage;
    const hm = state.heatmap;
    const hovPortId = this.hoveredHit?.kind === 'port' ? this.hoveredHit.port.id : null;

    for (const b of this.hardwareProfile.portBadges) {
      const samples = portSamples(activeEvents, b);
      const act = samples.find(s => s.ev.id === state.selectedEvent?.id) ?? samples[0];
      const isStalled = Boolean(state.showSyncStall && act && samples.every(s => s.isStalled));
      const amber = dark ? '#f59e0b' : '#d97706';
      const inLineage = lineage ? lineage.portIds.has(b.id) : false;
      const isHov = hovPortId === b.id;
      const isTrackHi =
        state.highlightedTrackIdx !== null && state.highlightedTrackIdx === b.trackIdx;
      const isDimmed = Boolean(lineage && !inLineage);

      if (hm) {
        const pStat = hm.portStats[b.id];
        if (!pStat) continue;
        const hCol = heatColor(pStat.heatPct, dark);
        const bx = b.x - 5;
        const by = b.y - 3;
        const bw = b.w + 10;
        const bh = b.h + 6;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.18 : 1;

        if ((isTrackHi || inLineage || pStat.isBottleneck) && !isDimmed) {
          this.roundRect(ctx, bx - 2.5, by - 2.5, bw + 5, bh + 5, 8);
          ctx.strokeStyle = hexToRgba(hCol, dark ? 0.6 : 0.42);
          ctx.lineWidth = this.strokePx(2.0);
          ctx.stroke();
        }

        this.roundRect(ctx, bx, by, bw, bh, 6);
        ctx.fillStyle = dark ? '#0f172a' : '#ffffff';
        ctx.fill();
        if (pStat.heatPct > 0) {
          this.roundRect(ctx, bx, by, bw, bh, 6);
          ctx.fillStyle = hexToRgba(hCol, dark ? 0.2 : 0.1);
          ctx.fill();
        }
        ctx.strokeStyle = pStat.heatPct > 0 ? hCol : dark ? '#475569' : '#94a3b8';
        ctx.lineWidth = this.strokePx(pStat.isBottleneck ? 2.1 : pStat.heatPct > 0 ? 1.6 : 1.15);
        strokeEdge(ctx, isHov, dark);

        // Line 1: Port title (left) + Duty % (right)
        ctx.textBaseline = 'alphabetic';
        ctx.textAlign = 'left';
        ctx.fillStyle = dark ? '#f8fafc' : '#0f172a';
        ctx.font = '700 9.5px Inter, sans-serif';
        ctx.fillText(b.title, bx + 4.5, by + 13);

        ctx.textAlign = 'right';
        ctx.fillStyle = pStat.heatPct > 0 ? hCol : dark ? '#94a3b8' : '#64748b';
        ctx.font = '700 10.5px "JetBrains Mono", monospace';
        ctx.fillText(`${formatHeatPercent(pStat.dutyPct)}`, bx + bw - 4.5, by + 13);

        // Line 2: Stall % (if noticeable) or Average Bandwidth
        ctx.font = '600 8.5px "JetBrains Mono", monospace';
        if ((pStat.stallPct ?? 0) >= 5) {
          ctx.textAlign = 'left';
          ctx.fillStyle = dark ? '#fbbf24' : '#b45309';
          ctx.fillText(`停${pStat.stallPct}%`, bx + 4.5, by + 24.5);
          ctx.textAlign = 'right';
          ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
          ctx.fillText(formatBandwidthCompact(pStat), bx + bw - 4.5, by + 24.5);
        } else {
          ctx.textAlign = 'center';
          ctx.fillStyle = dark ? '#cbd5e1' : '#475569';
          ctx.fillText(
            pStat.avgGBs === null ? '未采集' : `${formatBandwidthCompact(pStat)}/s`,
            bx + bw / 2,
            by + 24.5
          );
        }

        // Stacked exec + stall bar
        const barX = bx + 5;
        const barY = by + bh - 7.5;
        const barW = bw - 10;
        const barH = 3.5;
        this.roundRect(ctx, barX, barY, barW, barH, 1.8);
        ctx.fillStyle = dark ? '#1e293b' : '#e2e8f0';
        ctx.fill();
        const exW = barW * ((pStat.execPct ?? 0) / 100);
        if (exW > 0.5) {
          this.roundRect(ctx, barX, barY, exW, barH, 1.8);
          ctx.fillStyle = hCol;
          ctx.fill();
        }
        const stW = barW * ((pStat.stallPct ?? 0) / 100);
        if (stW > 0.5) {
          this.roundRect(ctx, barX + exW, barY, Math.min(barW - exW, Math.max(2.5, stW)), barH, 1.5);
          ctx.fillStyle = amber;
          ctx.fill();
        }

        ctx.restore();
        continue;
      }

      const bands = [...new Set(samples.flatMap(s => sampleColors(s, b.routes, this.hardwareProfile)))];
      const col = bands.length > 1 ? (dark ? '#cbd5e1' : '#475569') : act
          ? transferColor(act.ev, b.routes, this.hardwareProfile, act.payloadProgress)
          : inLineage && lineage
            ? lineage.accentHex
            : isTrackHi
              ? '#2563eb'
              : dark
                ? '#475569'
                : '#94a3b8';

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.18 : 1;

      if ((isTrackHi || inLineage) && !isDimmed) {
        this.roundRect(ctx, b.x - 2.5, b.y - 2.5, b.w + 5, b.h + 5, 8);
        ctx.strokeStyle = hexToRgba(col, dark ? 0.65 : 0.45);
        ctx.lineWidth = this.strokePx(2.0);
        ctx.stroke();
      }

      this.roundRect(ctx, b.x, b.y, b.w, b.h, 6);
      if (isStalled) {
        ctx.fillStyle = dark ? '#2b1806' : '#fffbeb';
        ctx.fill();
        this.roundRect(ctx, b.x, b.y, b.w, b.h, 6);
      } else {
        ctx.fillStyle = dark ? '#111827' : '#ffffff';
        ctx.fill();
      }
      ctx.strokeStyle = bands.length > 1 ? bandPaint(ctx, bands, b.x, b.y, b.x + b.w, b.y) : col;
      ctx.lineWidth = this.strokePx(isStalled || act || inLineage || isTrackHi ? 1.9 : 1.15);
      strokeEdge(ctx, isHov && bands.length <= 1, dark);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = isStalled ? (dark ? '#fef3c7' : '#78350f') : dark ? '#f8fafc' : '#0f172a';
      ctx.font = '700 11px Inter, sans-serif';
      ctx.fillText(b.title, b.x + b.w / 2, b.y + 14.5);
      ctx.fillStyle = isStalled
        ? dark
          ? '#fbbf24'
          : '#b45309'
        : act || inLineage || isTrackHi
          ? col
          : dark
            ? '#94a3b8'
            : '#64748b';
      ctx.font = '600 9.5px Inter, sans-serif';
      const statusTxt = isStalled && act
        ? act.stallLabel?.includes('HBM')
          ? '拥塞'
          : '等待'
        : act
          ? act.ev.controlOperation ?? (samples.length > 1 ? `${samples.length} 条重叠` : '搬运中')
          : inLineage
            ? '血缘'
            : '空闲';
      ctx.fillText(statusTxt, b.x + b.w / 2, b.y + 27.5, b.w - 4);
      ctx.restore();
    }
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ): void {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }
}
