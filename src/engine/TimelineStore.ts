import { CANN_DATASET_PRESETS } from '../data/cannDatasets';
import attentionCapture from '../../attn_fwd_a3_bundle.json';
import { CROSS_CORE_SYNC_LINKS, LOCAL_TILE_ROUTES, STREAM_COLORS } from '../data/chipGeometry';
import { resolveHardwareProfile, type ChipHardwareProfile } from '../data/hardwareProfiles';
import { deriveFromCannArtifacts, type CannDerivationResult } from './CannDerivationEngine';
import { resolveRouteStreams } from './DataLineageAnalyzer';
import { deriveMemoryDependencies } from './MemoryDependencyAnalyzer';
import { evaluateGmTransfers, gmAddressRuns, gmFootprintKiB, gmRoute, indexGmTransfers } from './GmTransfers';
import { ubOperandBytes, ubTensorLifetimes, ubTensorLiveAt } from './UbTensorPlan';
import { executionProgress, leadingStallSpan } from './ReplayProgress';
import { buildMemoryOccupancy } from './MemoryOccupancy';
import { destinationBytes, rangeColors, resolveTensorColors } from './TensorColors';
import { perMemoryBank, analyzeSingleBuffer, buildMemoryDatasets } from './MemoryLifetimeAnalyzer';
import { accessSegments, addressWriteProgress, projectAccessCells, addressLifetimes, addressSlotFill, asAllocation, importedRegions, occupiedKiB, ubDmaOperand, type ActiveUbDma, type AddressLifetime, type AddressVersion } from './AddressMemory';
import type {
  CannArtifactBundle,
  CannStaticBufferPlan,
  DerivationAudit,
  ProvenanceRow,
} from '../types/cann';
import type {
  ActiveEventSample,
  BufferLiveState,
  BufferRegionDef,
  ChipEvaluation,
  CrossCoreSyncState,
  GmAllocation,
  IRLine,
  LayoutRow,
  MemoryBufferDataset,
  MemoryAllocation,
  WatermarkBufferId,
  MemoryPlanMode,
  MemoryViewerBufferId,
  ModuleStat,
  PipelineEvent,
  RawPipelineEvent,
  SyncEdge,
  StreamType,
  TimelineMode,
  TrackDefinition,
  TrackGroup,
} from '../types/pipeline';

export const LANE_HEIGHT = 28;
export const TIMELINE_MARKER_PX = 2;

export class TimelineStore {
  expandedTracks = new Set<number>();
  trackDepths: number[] = [];
  private capturedCrossEdges: SyncEdge[] | null = null;
  gmStats: Record<string, ModuleStat> = {};
  private gmTensors: GmAllocation[] = [];
  private modulesWithOffsets = new Set<string>();
  private gmPalette = new Map<GmAllocation, StreamType>();
  private gmBursts: ReturnType<typeof indexGmTransfers> = [];
  private eventsByStart: PipelineEvent[] = [];
  routeStream = new Map<string, StreamType | null>();
  addressLives: AddressLifetime[] | null = null;
  private ubLifetimes: ReturnType<typeof ubTensorLifetimes> = {};
  occupancy!: Record<WatermarkBufferId, ReturnType<typeof buildMemoryOccupancy>>;
  private memoryColors!: ReturnType<typeof resolveTensorColors>;
  groups: TrackGroup[];
  tracks: TrackDefinition[];
  bufferMap: Map<string, BufferRegionDef>;
  hardwareProfile: ChipHardwareProfile;
  bundle: CannArtifactBundle;
  foldMicroOps = true;
  irLines: IRLine[] = [];
  bufferPlanMap: Map<string, CannStaticBufferPlan> = new Map();
  audit!: DerivationAudit;
  provenance: ProvenanceRow[] = [];

  rawEvents: RawPipelineEvent[] = [];
  edges: SyncEdge[] = [];
  memoryDependencies: ReturnType<typeof deriveMemoryDependencies> = [];

  mode: TimelineMode = 'cycle';
  private timelineEvents: PipelineEvent[] = [];
  get events(): PipelineEvent[] { return this.timelineEvents; }
  set events(events: PipelineEvent[]) {
    this.timelineEvents = events;
    this.eventsByStart = [...events].sort((a, b) => a.start - b.start);
  }
  minTime = 0;
  maxTime = 0;
  unit: 'cyc' | 'step' = 'cyc';

  trackEvents: PipelineEvent[][] = [];
  trackMaxEnd: Float64Array[] = [];
  eventMap: Map<number, PipelineEvent> = new Map();
  upstreamMap: Map<number, SyncEdge[]> = new Map();
  downstreamMap: Map<number, SyncEdge[]> = new Map();
  private memoryDatasetCache: Partial<
    Record<MemoryPlanMode, Record<MemoryViewerBufferId, MemoryBufferDataset>>
  > = {};

  constructor(initialBundle: CannArtifactBundle = CANN_DATASET_PRESETS.sim_full) {
    this.groups = [
      { id: 'AIC-0', label: 'AIC-0 · Cube 核',   collapsed: false },
      { id: 'AIV-0', label: 'AIV-0 · Vector 核', collapsed: false },
      { id: 'AIV-1', label: 'AIV-1 · Vector 核', collapsed: false },
    ];

    this.tracks = [
      { id: 'aic0_scalar', group: 'AIC-0', pipe: 'Scalar', label: 'Scalar (Ctrl)',  pinned: false },
      { id: 'aic0_mte2',   group: 'AIC-0', pipe: 'MTE2',   label: 'MTE2 (GM→L1)',   pinned: false },
      { id: 'aic0_mte1',   group: 'AIC-0', pipe: 'MTE1',   label: 'MTE1 (L1→L0)',   pinned: false },
      { id: 'aic0_cube',   group: 'AIC-0', pipe: 'Cube',   label: 'Cube (MMAD)',    pinned: false },
      { id: 'aic0_fixp',   group: 'AIC-0', pipe: 'FixP',   label: 'FixP (Cast)',    pinned: false },
      { id: 'aiv0_scalar', group: 'AIV-0', pipe: 'Scalar', label: 'Scalar',  pinned: false },
      { id: 'aiv0_mte2',   group: 'AIV-0', pipe: 'MTE2',   label: 'MTE2 (GM→UB0)',  pinned: false },
      { id: 'aiv0_vec',    group: 'AIV-0', pipe: 'Vector', label: 'Vector (ALU0)',  pinned: false },
      { id: 'aiv0_rf',     group: 'AIV-0', pipe: 'RF',     label: 'VF/RF (SIMD0)',  pinned: false },
      { id: 'aiv0_mte3',   group: 'AIV-0', pipe: 'MTE3',   label: 'MTE3 (UB0→GM)',  pinned: false },
      { id: 'aiv1_scalar', group: 'AIV-1', pipe: 'Scalar', label: 'Scalar',  pinned: false },
      { id: 'aiv1_mte2',   group: 'AIV-1', pipe: 'MTE2',   label: 'MTE2 (GM→UB1)',  pinned: false },
      { id: 'aiv1_vec',    group: 'AIV-1', pipe: 'Vector', label: 'Vector (ALU1)',  pinned: false },
      { id: 'aiv1_rf',     group: 'AIV-1', pipe: 'RF',     label: 'VF/RF (SIMD1)',  pinned: false },
      { id: 'aiv1_mte3',   group: 'AIV-1', pipe: 'MTE3',   label: 'MTE3 (UB1→GM)',  pinned: false },
    ];

    this.hardwareProfile = resolveHardwareProfile(initialBundle.socVersion);
    this.bufferMap = new Map(this.hardwareProfile.bufferRegions.map((b) => [b.id, b]));
    this.bundle = initialBundle;
    this.loadArtifactBundle(initialBundle, { foldMicroOps: true });
  }

  /**
   * Ingest a minimal CANN artifact bundle (msprof simulator trace + optional compiler dump + optional PMU),
   * run the deterministic derivation engine, and refresh all timeline indices & caches.
   */
  loadArtifactBundle(
    bundle: CannArtifactBundle,
    opts?: { foldMicroOps?: boolean; preferredMode?: TimelineMode }
  ): CannDerivationResult {
    if (this.bundle !== bundle) this.expandedTracks.clear();
    this.bundle = bundle;
    this.hardwareProfile = resolveHardwareProfile(bundle.socVersion);
    this.gmStats = {};
    this.gmTensors = [];
    this.gmPalette.clear();
    const oldWorkspace = bundle.compilerDump?.gmAllocations?.GM_Y?.allocations?.find(a => a?.name === 'workspace');
    // An older export of this exact replay has the same DMA addresses but no GM layout.
    const sameReplay = (() => {
      if (!oldWorkspace || oldWorkspace.parts || bundle.kernelName !== attentionCapture.kernelName ||
          bundle.compilerDump?.memorySource?.simulatorProfile !== attentionCapture.compilerDump?.memorySource?.simulatorProfile) return false;
      const dmaTrace = bundle.simTrace.filter(r => r.gmAccess);
      const referenceDma = attentionCapture.simTrace.filter(r => r.gmAccess);
      return dmaTrace.length === referenceDma.length && dmaTrace.every((r, i) => {
        const ref = referenceDma[i];
        return r.pc === ref.pc && r.coreId === ref.coreId && r.gmAccess?.address === ref.gmAccess?.address &&
          r.gmAccess?.bytes === ref.gmAccess?.bytes && r.gmAccess?.direction === ref.gmAccess?.direction;
      });
    })();
    const reference = (attentionCapture as CannArtifactBundle).compilerDump?.gmAllocations ?? {};
    for (const [id, group] of Object.entries(bundle.compilerDump?.gmAllocations ?? {})) {
      if (!id.startsWith('GM_') || !this.hardwareProfile.memModules[id] || !Array.isArray(group?.allocations)) continue;
      let allocations = group.allocations.filter(a => a && typeof a.name === 'string' &&
        Number.isFinite(a.sizeKiB) && a.sizeKiB > 0 && Object.hasOwn(STREAM_COLORS, a.stream));
      if (!allocations.length) continue;
      if (sameReplay) {
        const known = reference[id as keyof typeof reference]?.allocations;
        allocations = allocations.map(a => a.baseAddress === undefined && !a.parts
          ? known?.find(ref => ref.name === a.name && ref.sizeKiB === a.sizeKiB) ?? a : a);
      }
      // Earlier attention bundles tagged the two GM outputs as vector temporaries.
      if (sameReplay && id === 'GM_Out') {
        allocations = allocations.map(a => a.stream === 'Tmp' && (a.name === 'Out' || a.name === 'M')
          ? { ...a, stream: 'Out' } : a);
      }
      const usedKiB = allocations.reduce((sum, a) => sum + gmFootprintKiB(a), 0);
      allocations = allocations.map(a => {
        if (!a.parts) return {...a};
        const parts = Array.isArray(a.parts) && a.parts.every(p => p && typeof p.name === 'string' &&
          Number.isFinite(p.sizeKiB) && p.sizeKiB > 0 && Object.hasOwn(STREAM_COLORS, p.stream)) &&
          a.parts.reduce((sum, p) => sum + p.sizeKiB, 0) === a.sizeKiB ? a.parts : undefined;
        return { ...a, parts: parts?.map(p => ({...p})) };
      });
      this.gmTensors.push(...allocations.flatMap(a => a.parts ?? [a]));
      this.gmStats[id] = { gmGroup: { title: group.title || id, allocations }, usedKiB, reservedKiB: usedKiB, regions: [] };
    }
    if (bundle.id === 'custom') {
      this.hardwareProfile = {
        ...this.hardwareProfile,
        bufferRegions: importedRegions(this.hardwareProfile, bundle.compilerDump?.memoryPlan ?? []),
      };
    }
    this.bufferMap = new Map(this.hardwareProfile.bufferRegions.map((b) => [b.id, b]));
    if (typeof opts?.foldMicroOps === 'boolean') {
      this.foldMicroOps = opts.foldMicroOps;
    }

    const derived = deriveFromCannArtifacts(bundle, { foldMicroOps: this.foldMicroOps });
    this.rawEvents = derived.rawEvents;
    // A trace can identify a GM operand even when the runner supplied no allocation table.
    const named = new Set(Object.values(this.gmStats).flatMap(s =>
      s.gmGroup!.allocations.flatMap(a => [a.name, ...(a.parts ?? []).map(p => p.name)])));
    for (const event of this.rawEvents) {
      const name = event.gmOperandName;
      if (!name || named.has(name) || event.gmAccess) continue;
      const route = gmRoute(event, this.hardwareProfile);
      if (!route) continue;
      const read = route.srcLabel.startsWith('GM/');
      const id = read ? 'GM_A' : 'GM_Out';
      const stat = this.gmStats[id] ??= {usedKiB: 0, reservedKiB: 0, regions: [],
        gmGroup: {title: read ? 'GM 输入' : 'GM 输出', allocations: []}};
      const tensor: GmAllocation = {name, stream: 'Unknown', operandOnly: true, sizeKiB: 0,
        detail: '编译映射确认了 GM 操作数，本次采集缺少分配大小和逐次 DMA 偏移。'};
      stat.gmGroup!.allocations.push(tensor);
      this.gmTensors.push(tensor);
      named.add(name);
    }
    for (const a of this.gmTensors) this.gmPalette.set(a, a.stream);
    this.modulesWithOffsets = new Set(this.rawEvents.flatMap(e =>
      (e.localAccessHints ?? []).filter(h => Number.isSafeInteger(h.offsetBytes)).map(h => h.mem)));
    if (this.hardwareProfile.id === 'ascend950') {
      const observed = new Set(this.rawEvents.flatMap(ev => ev.routes ?? []));
      const localRoutes = Object.entries(LOCAL_TILE_ROUTES).filter(([key]) => observed.has(key));
      if (localRoutes.length) this.hardwareProfile = {...this.hardwareProfile,
        busRoutes: {...this.hardwareProfile.busRoutes, ...Object.fromEntries(localRoutes)}};
    }
    this.edges = derived.edges;
    this.capturedCrossEdges = derived.rawEvents.some(e => e.syncInstruction)
      ? this.edges.filter(e => e.toWaitEnd && e.syncType === 'CROSS_CORE') : null;
    this.irLines = derived.irLines;
    this.bufferPlanMap = derived.bufferPlanMap;
    this.memoryDependencies = deriveMemoryDependencies(this.rawEvents, this.bufferPlanMap);
    this.audit = derived.audit;
    this.provenance = derived.provenance;

    const targetMode: TimelineMode = !derived.audit.capabilities.hasCycleTimeline
      ? 'step'
      : opts?.preferredMode ?? this.mode;
    this.loadMode(targetMode);
    return derived;
  }

  setFoldMicroOps(fold: boolean): CannDerivationResult {
    this.foldMicroOps = fold;
    return this.loadArtifactBundle(this.bundle, {
      foldMicroOps: fold,
      preferredMode: this.mode,
    });
  }

  loadMode(mode: TimelineMode): void {
    const effectiveMode: TimelineMode =
      !this.audit?.capabilities.hasCycleTimeline ? 'step' : mode;
    this.mode = effectiveMode;
    this.unit = effectiveMode === 'step' ? 'step' : 'cyc';

    let maxT = 0;
    for (const [gm, stream] of this.gmPalette) gm.stream = stream;
    this.events = this.rawEvents.map((e) => {
      const start = effectiveMode === 'cycle' ? e.cycleStart : e.stepStart;
      const end = effectiveMode === 'cycle' ? e.cycleEnd : e.stepEnd;
      if (end > maxT) maxT = end;
      const access = e.gmAccess;
      const runs = access && gmAddressRuns(access);
      const matches = runs?.length ? this.gmTensors.filter(a => a.baseAddress !== undefined && a.baseAddress <= runs[0][0] &&
        runs[runs.length - 1][1] <= a.baseAddress + a.sizeKiB * 1024)
        : !access && e.gmOperandName && gmRoute(e, this.hardwareProfile)
          ? this.gmTensors.filter(a => a.name === e.gmOperandName) : [];
      const gmTensor = matches.length === 1 ? matches[0] : undefined;
      return { ...e, start, end, subrow: 0, gmTensor, stream: gmTensor?.stream ?? e.stream };
    });

    this.minTime = 0;
    this.maxTime = Math.max(10, Math.ceil(maxT + (effectiveMode === 'cycle' ? 30 : 4)));

    this.eventMap = new Map(this.events.map((e) => [e.id, e]));
    this.trackEvents = this.tracks.map(() => []);
    this.upstreamMap = new Map();
    this.downstreamMap = new Map();

    for (const ev of this.events) {
      if (this.trackEvents[ev.trackIdx]) {
        this.trackEvents[ev.trackIdx].push(ev);
      }
    }

    this.trackDepths = [];
    this.trackMaxEnd = this.trackEvents.map((arr) => {
      arr.sort((a, b) => a.start - b.start);
      const maxEnds = new Float64Array(arr.length);
      let curMax = 0;
      const lastOnRow: PipelineEvent[] = [];
      for (let i = 0; i < arr.length; i++) {
        const ev = arr[i];
        const free = lastOnRow.findIndex(prev => prev.end < ev.start ||
          (prev.end === ev.start && prev.start < ev.start));
        ev.subrow = free < 0 ? lastOnRow.length : free;
        lastOnRow[ev.subrow] = ev;
        if (arr[i].end > curMax) curMax = arr[i].end;
        maxEnds[i] = curMax;
      }
      this.trackDepths.push(Math.max(1, lastOnRow.length));
      return maxEnds;
    });

    for (const edge of this.edges) {
      if (!this.downstreamMap.has(edge.fromEventId)) {
        this.downstreamMap.set(edge.fromEventId, []);
      }
      if (!this.upstreamMap.has(edge.toEventId)) {
        this.upstreamMap.set(edge.toEventId, []);
      }
      this.downstreamMap.get(edge.fromEventId)!.push(edge);
      this.upstreamMap.get(edge.toEventId)!.push(edge);
    }

    this.memoryDatasetCache = {};
    const memoryEvents = this.events.filter(ev => this.hasMemoryExecution(ev));
    this.ubLifetimes = ubTensorLifetimes(this.bundle, memoryEvents, this.bufferMap, this.hardwareProfile.memModules,
      ev => this.getEventStallSpan(ev));
    this.memoryColors = resolveTensorColors(memoryEvents, this.bufferMap, this.ubLifetimes,
      ev => this.getEventStallSpan(ev), b => this.logicalCapacityBytes(b), this.bundle.compilerDump?.irTextLines,
      this.bundle.compilerDump?.kernelSource?.frontend === 'TileLang', this.gmTensors);
    this.addressLives = this.bundle.id === 'custom'
      ? addressLifetimes(memoryEvents, this.bufferMap, this.maxTime, this.ubLifetimes) : null;
    const bankOccupancy = (bank: WatermarkBufferId) => buildMemoryOccupancy(bank,
      this.hardwareProfile.bufferRegions.filter(r => r.mem === bank), this.addressLives, this.ubLifetimes[bank] ?? [],
      memoryEvents, this.audit.capabilities.hasStaticMemoryPlan, this.maxTime,
      ev => this.getEventStallSpan(ev), r => this.logicalCapacityBytes(r));
    this.occupancy = {
      L1: bankOccupancy('L1'), L0A: bankOccupancy('L0A'), L0B: bankOccupancy('L0B'),
      L0C: bankOccupancy('L0C'), UB0: bankOccupancy('UB0'), UB1: bankOccupancy('UB1'),
    };
    this.gmBursts = indexGmTransfers(memoryEvents, this.gmTensors, ev => this.getEventStallSpan(ev), this.hardwareProfile);
    this.routeStream.clear();
    for (const ev of this.events) {
      const streams = resolveRouteStreams(ev, this.hardwareProfile, id => this.bufferMap.get(id));
      ev.routeStreams = streams;
      if (!ev.syncInstruction) for (const [key, stream] of Object.entries(streams)) {
        const previous = this.routeStream.get(key);
        this.routeStream.set(key, previous === undefined || previous === stream ? stream : null);
      }
    }
  }

  getMemoryDatasets(plan: MemoryPlanMode): Record<MemoryViewerBufferId, MemoryBufferDataset> {
    const cached = this.memoryDatasetCache[plan];
    if (cached) return cached;
    const lives = this.addressLives;
    if (lives) {
      const build = (mem: MemoryViewerBufferId) => {
        const allocations = lives.filter(l => l.region.mem === mem).map((l, i) => asAllocation(l, mem, i));
        const inferred = (this.ubLifetimes[mem] ?? []).map((a): MemoryAllocation => ({
          id: `${mem}:compiler:${a.offsetBytes}`, bufId: mem, memId: mem, kind: 'inferred',
          tensorName: a.names.join(' / ') || 'CAModel UB @0x' + a.offsetBytes.toString(16), stream: a.stream, iterId: 0, slot: 'Shared',
          addrStartKiB: a.offsetBytes / 1024, addrEndKiB: (a.offsetBytes + a.sizeBytes) / 1024, sizeKiB: a.sizeBytes / 1024,
          birth: a.start, death: a.end, writeEnd: a.start, readStart: a.end,
          producerEventId: null, producerName: '', consumerEventIds: [], consumerName: '',
          irLine: null, reuseGap: null, prevAllocId: null, hasConflict: false,
        }));
        const data = analyzeSingleBuffer(mem, [...inferred, ...allocations], [], this.maxTime, this.hardwareProfile.bufferCaps[mem], 'physical-buffer');
        data.accessRanges = this.events.flatMap(ev => (ev.localAccessHints ?? []).flatMap(hint =>
          (hint.mem === mem ? accessSegments(hint) : []).map(offsetBytes =>
            ({eventId: ev.id, start: ev.start + this.getEventStallSpan(ev), end: ev.end, offsetBytes, hint}))));
        return data;
      };
      return this.memoryDatasetCache[plan] = perMemoryBank(build);
    }
    const built = buildMemoryDatasets(
      this.events,
      this.maxTime,
      plan,
      this.mode === 'step',
      this.bufferPlanMap,
      this.audit.capabilities.hasStaticMemoryPlan,
      this.hardwareProfile.bufferCaps
    );
    this.memoryDatasetCache[plan] = built;
    return built;
  }

  /** O(log N) binary search for visible events in [viewStart, viewEnd] */
  queryTrackVisible(trackIdx: number, viewStart: number, viewEnd: number): PipelineEvent[] {
    const arr = this.trackEvents[trackIdx];
    const maxEnds = this.trackMaxEnd[trackIdx];
    if (!arr || arr.length === 0) return [];

    let lo = 0;
    let hi = arr.length - 1;
    let firstIdx = arr.length;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (maxEnds[mid] >= viewStart) {
        firstIdx = mid;
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }

    const result: PipelineEvent[] = [];
    for (let i = firstIdx; i < arr.length; i++) {
      const ev = arr[i];
      if (ev.start > viewEnd) break;
      if (ev.end >= viewStart) result.push(ev);
    }
    return result;
  }

  /** O(log N) hit test at exact time t on trackIdx */
  hitTest(trackIdx: number, t: number, subrow = 0, markerTolerance = 0): PipelineEvent | null {
    const visible = this.queryTrackVisible(trackIdx, t - markerTolerance, t);
    for (let i = visible.length - 1; i >= 0; i--) {
      const ev = visible[i];
      const end = this.isCycleMarker(ev) ? ev.end + markerTolerance : ev.end;
      if (this.eventSubrow(ev) === subrow && ev.start <= t && t <= end) return ev;
    }
    return null;
  }

  eventSubrow(ev: PipelineEvent): number {
    return this.expandedTracks.has(ev.trackIdx) ? ev.subrow : 0;
  }

  isCycleMarker(ev: PipelineEvent): boolean {
    return this.mode === 'cycle' && ev.start === ev.end;
  }

  get hasTimedWindow(): boolean {
    return this.mode === 'cycle' && this.audit.capabilities.hasCycleTimeline && !this.audit.capabilities.timestampOnly;
  }

  /** Locate the same trace instruction after changing IR aggregation. */
  correspondingEvent(previous: PipelineEvent, cycle: number): PipelineEvent | null {
    if (!previous.rawSeqRange) return this.eventMap.get(previous.id) ?? null;
    const sequences = new Set(previous.foldedSequences ?? [previous.rawSeqRange[0]]);
    let best: PipelineEvent | null = null;
    let distance = Infinity;
    for (const event of this.trackEvents[previous.trackIdx]) {
      if (!event.rawSeqRange || !(event.foldedSequences ?? [event.rawSeqRange[0]]).some(seq => sequences.has(seq))) continue;
      const gap = Math.max(event.cycleStart - cycle, cycle - event.cycleEnd, 0);
      if (gap < distance) {
        best = event;
        distance = gap;
        if (!gap) break;
      }
    }
    return best;
  }

  nearestEvent(time: number, preferred: PipelineEvent | null): PipelineEvent | null {
    if (preferred && preferred.start <= time && time <= preferred.end) return preferred;
    let best: PipelineEvent | null = null;
    let distance = Infinity;
    for (const event of this.events) {
      const gap = Math.max(event.start - time, time - event.end, 0);
      if (gap < distance) {
        best = event;
        distance = gap;
        if (!gap) break;
      }
    }
    return best;
  }

  /** Layout rows: Pinned section at top + collapsible core groups */
  getLayoutRows(): { rows: LayoutRow[]; totalHeight: number } {
    const rows: LayoutRow[] = [];
    let y = 0;
    const GROUP_H = 24;
    const appendTrack = (idx: number) => {
      const track = this.tracks[idx];
      const h = LANE_HEIGHT * (this.expandedTracks.has(idx) ? this.trackDepths[idx] : 1);
      rows.push({ type: 'lane', track, trackIdx: idx, pinned: track.pinned, y, h });
      y += h;
    };

    const pinned: number[] = [];
    this.tracks.forEach((tr, idx) => {
      if (tr.pinned && (tr.pipe !== 'RF' || this.hardwareProfile.hasSimdRf)) pinned.push(idx);
    });

    if (pinned.length) {
      rows.push({
        type: 'pinned-header',
        label: `已置顶 (${pinned.length})`,
        count: pinned.length,
        y,
        h: GROUP_H,
      });
      y += GROUP_H;
      pinned.forEach(appendTrack);
    }

    for (const grp of this.groups) {
      rows.push({ type: 'group', group: grp, y, h: GROUP_H });
      y += GROUP_H;
      if (!grp.collapsed) {
        this.tracks.forEach((track, idx) => {
          if (track.pipe === 'RF' && !this.hardwareProfile.hasSimdRf) return;
          if (track.group === grp.id && !track.pinned) {
            appendTrack(idx);
          }
        });
      }
    }

    return { rows, totalHeight: y };
  }

  private parseStallInfo(ev: PipelineEvent): { label: string; waitFor: string } {
    const r = ev.stallReason ?? '';
    if (ev.syncInstruction) return {label: `等待 ${ev.version}`, waitFor: r};
    if (r.includes('HBM_JITTER') || r.includes('访存拥塞')) {
      return { label: '推算: HBM 拥塞', waitFor: 'GM / HBM 通道超基线' };
    }
    if (r.includes('L1/A') || r.includes('L1_A')) {
      return { label: '等待 L1/A', waitFor: 'FIFO 配对 MTE2 → L1' };
    }
    if (r.includes('L0A') || r.includes('L0_READY')) {
      return { label: '等待 L0A/L0B', waitFor: 'FIFO 配对 MTE1 → L0' };
    }
    if (r.includes('FLAG_0')) {
      return { label: '等待 FLAG_0', waitFor: '跨核 AIC FixPipe 同步' };
    }
    if (r.includes('UB0')) {
      return { label: '等待 UB0_In', waitFor: 'FIFO 配对 AIV-0 MTE2' };
    }
    if (r.includes('UB1')) {
      return { label: '等待 UB1_In', waitFor: 'FIFO 配对 AIV-1 MTE2' };
    }
    return { label: '等待前驱依赖', waitFor: r || 'FIFO 配对前驱流水' };
  }

  private getEventStallSpan(ev: PipelineEvent): number {
    return leadingStallSpan(ev, this.mode === 'step');
  }

  private hasMemoryExecution(ev: PipelineEvent): boolean {
    return !ev.timestampOnly && !ev.syncInstruction && ev.cycleEnd - ev.cycleStart > ev.stallDur;
  }

  private evaluateCrossCoreSyncs(t: number): CrossCoreSyncState[] {
    const fixEvents = this.trackEvents[4] ?? [];
    const pulseWin = this.mode === 'cycle' ? 28 : 1.6;
    const ackWin = this.mode === 'cycle' ? 18 : 1.0;

    return CROSS_CORE_SYNC_LINKS.map((link) => {
      const waitTrack = link.trackIdx;
      const loadTrack = link.id === 'aic_to_aiv0' ? 6 : 11;
      const waitEvents = this.trackEvents[waitTrack] ?? [];
      const loadEvents = this.trackEvents[loadTrack] ?? [];

      let waitingMatch: CrossCoreSyncState | null = null;
      let pulsingMatch: CrossCoreSyncState | null = null;
      let ackedMatch: CrossCoreSyncState | null = null;

      const pairs = this.capturedCrossEdges
        ? this.capturedCrossEdges.filter(edge => this.eventMap.get(edge.toEventId)?.trackIdx === waitTrack)
          .map(edge => ({ evFix: this.eventMap.get(edge.fromEventId)!, evWait: this.eventMap.get(edge.toEventId)!,
            evLoad: null, flagName: this.eventMap.get(edge.toEventId)!.version }))
        : fixEvents.map(evFix => ({evFix, evWait: waitEvents.find(w => w.iterId === evFix.iterId) ?? null,
            evLoad: loadEvents.find(l => l.iterId === evFix.iterId) ?? null, flagName: link.flagName}));
      for (const {evFix, evWait, evLoad, flagName} of pairs) {
        const k = evFix.iterId;
        const tSet = evFix.end;

        if (evWait && evWait.start <= t && t < evWait.end) {
          const inferredWaitEnd = Math.min(tSet, evWait.end);
          const waitEnd = this.capturedCrossEdges ? inferredWaitEnd :
            Math.max(inferredWaitEnd, evWait.start + this.getEventStallSpan(evWait));
          if (t < waitEnd) {
            waitingMatch = {
              id: link.id,
              targetCore: link.targetCore,
              flagName,
              status: 'waiting',
              iterId: k,
              pulseProgress: 0,
              waitDur: waitEnd - evWait.start,
              waitReason: `等待 AIC ${evFix.name} 释放 ${flagName}`,
              producerEvent: evFix,
              waitEvent: evWait,
              consumerEvent: evLoad,
              trackIdx: waitTrack,
            };
          } else if (!ackedMatch) {
            ackedMatch = {
              id: link.id,
              targetCore: link.targetCore,
              flagName,
              status: 'acked',
              iterId: k,
              pulseProgress: 1,
              waitDur: 0,
              waitReason: null,
              producerEvent: evFix,
              waitEvent: evWait,
              consumerEvent: evLoad,
              trackIdx: waitTrack,
            };
          }
        }

        if (t >= tSet && t <= tSet + pulseWin) {
          pulsingMatch = {
            id: link.id,
            targetCore: link.targetCore,
            flagName,
            status: 'pulsing',
            iterId: k,
            pulseProgress: Math.max(0, Math.min(1, (t - tSet) / pulseWin)),
            waitDur: 0,
            waitReason: null,
            producerEvent: evFix,
            waitEvent: evWait,
            consumerEvent: evLoad,
            trackIdx: waitTrack,
          };
        } else if (!ackedMatch && t > tSet + pulseWin && t <= tSet + pulseWin + ackWin) {
          ackedMatch = {
            id: link.id,
            targetCore: link.targetCore,
            flagName,
            status: 'acked',
            iterId: k,
            pulseProgress: 1,
            waitDur: 0,
            waitReason: null,
            producerEvent: evFix,
            waitEvent: evWait,
            consumerEvent: evLoad,
            trackIdx: waitTrack,
          };
        }
      }

      if (waitingMatch) return waitingMatch;
      if (pulsingMatch) return pulsingMatch;
      if (ackedMatch) return ackedMatch;

      return {
        id: link.id,
        targetCore: link.targetCore,
        flagName: link.flagName,
        status: 'idle',
        iterId: null,
        pulseProgress: 0,
        waitDur: 0,
        waitReason: null,
        producerEvent: null,
        waitEvent: null,
        consumerEvent: null,
        trackIdx: waitTrack,
      };
    });
  }

  private logicalCapacityBytes(region: BufferRegionDef): number {
    const module = this.hardwareProfile.memModules[region.mem];
    const cells = (region.r1 - region.r0 + 1) * (region.c1 - region.c0 + 1);
    return cells * (module.capKiB * 1024 / (module.rows * module.cols));
  }

  /** Replay event stream up to timestamp t to derive live on-chip buffer versions & stalls */
  evaluateAtTime(t: number): ChipEvaluation {
    const hasPlan = this.audit?.capabilities.hasStaticMemoryPlan ?? false;
    const bufStates = new Map<string, BufferLiveState>();
    for (const b of this.hardwareProfile.bufferRegions) {
      bufStates.set(b.id, {
        buf: b,
        physicalBands: this.addressLives && b.addressKiB ? [] : undefined,
        status: b.alwaysCommitted && hasPlan ? 'committed' : 'reserved',
        progress: b.alwaysCommitted && hasPlan ? 1 : 0,
        logicalFilledBytes: this.addressLives ? undefined
          : b.alwaysCommitted && hasPlan ? Math.floor(this.logicalCapacityBytes(b)) : 0,
        latestWrite: !hasPlan
          ? '未知'
          : b.alwaysCommitted
            ? 'init'
            : b.reservedOnly
              ? '预留'
              : '·',
        prevVersion: '·',
        committedVersion: !hasPlan
          ? '未映射'
          : b.alwaysCommitted
            ? 'init'
            : b.reservedOnly
              ? '预留'
              : '·',
        irLine: null,
        activeReaders: 0,
        activeEvent: null,
      });
    }

    const activeEvents: ActiveEventSample[] = [];
    for (const ev of this.eventsByStart) {
      if (ev.start > t) break;
      const done = ev.end <= t;
      let execP = 1;
      let isStalled = false;
      if (!done) {
        const p = Math.max(0, Math.min(1, (t - ev.start) / Math.max(0.001, ev.end - ev.start)));
        const stallSpan = this.getEventStallSpan(ev);
        isStalled = stallSpan > 0 && t < ev.start + stallSpan;
        const stallProgress = isStalled
          ? Math.max(0, Math.min(1, (t - ev.start) / Math.max(0.001, stallSpan)))
          : 1;
        const stallInfo = isStalled ? this.parseStallInfo(ev) : null;

        const execStart = ev.start + stallSpan;
        execP = executionProgress(t, execStart, ev.end);
        activeEvents.push({
          ev,
          progress: p,
          payloadProgress: execP,
          isStalled,
          stallProgress,
          stallLabel: stallInfo?.label ?? null,
          stallWaitFor: stallInfo?.waitFor ?? null,
        });

        if (!isStalled && this.hasMemoryExecution(ev)) {
          const reads = ev.memoryOperands?.reads ?? [ev.srcBuf, ev.pipe === 'RF' ? undefined : ev.auxBuf];
          for (const id of new Set(reads)) {
            const src = id && bufStates.get(id);
            if (src) {
              src.activeReaders++;
              src.activeEvent ??= ev;
            }
          }
        }
      }
      if (!this.hasMemoryExecution(ev)) continue;
      const writes = ev.memoryOperands?.writes ?? [ev.dstBuf, ev.pipe === 'RF' ? ev.auxBuf : undefined];
      for (const id of new Set(writes)) {
        const dst = id && bufStates.get(id);
        if (!dst || dst.buf.alwaysCommitted) continue;
        if (dst.committedVersion !== '·' && dst.committedVersion !== ev.version) dst.prevVersion = dst.committedVersion;
        dst.latestWrite = ev.version;
        dst.irLine = ev.irLine || null;
        if (!done) dst.activeEvent = ev;
        if (isStalled) continue;
        if (!this.addressLives && id && ev.writeStreams?.[id]) dst.buf = {...dst.buf, stream: ev.writeStreams[id]};
        dst.writeBytes = id === ev.dstBuf ? destinationBytes(ev) : undefined;
        dst.progress = execP;
        dst.status = done ? 'committed' : 'writing';
        if (done) dst.committedVersion = ev.version;
        if (dst.logicalFilledBytes !== undefined) {
          const bytes = Math.min(this.logicalCapacityBytes(dst.buf), dst.writeBytes ?? Infinity);
          dst.logicalFilledBytes = Math.max(dst.logicalFilledBytes, Math.floor(bytes * execP));
        }
      }
    }

    const modStats: Record<string, ModuleStat> = {};
    const liveRegions = new Map<string, BufferRegionDef[]>();
    const addressVersions = new Map<string, AddressVersion[]>();
    const ubDmas: Record<string, ActiveUbDma[]> = {};
    if (this.addressLives) {
      for (const {ev, isStalled} of activeEvents) {
        if (isStalled || !this.hasMemoryExecution(ev) || !ev.gmTensor) continue;
        const region = ubDmaOperand(ev, this.bufferMap);
        if (region) (ubDmas[region.mem] ??= []).push({region, event: ev});
      }
      for (const st of bufStates.values()) {
        st.status = 'reserved';
        st.progress = 0;
      }
      for (const life of this.addressLives) {
        if (t < life.start) continue;
        const writer = life.producer;
        const hasKnownWrite = !!writer || !!life.region.alwaysCommitted;
        if (t < life.end) {
          const live = liveRegions.get(life.region.mem) ?? [];
          live.push(life.region);
          liveRegions.set(life.region.mem, live);
        }
        const live = t < life.end || t === writer?.end;
        const writing = writer && t < writer.end;
        const previous = bufStates.get(life.region.id)!;
        const version = writer?.version ?? (life.region.alwaysCommitted ? 'init' : '·');
        const readers = live ? life.readers.filter(ev => ev.start + this.getEventStallSpan(ev) <= t && t < ev.end) : [];
        const progress = addressWriteProgress(life, t, writer ? writer.start + this.getEventStallSpan(writer) : life.start);
        const st: BufferLiveState = {
          ...previous, buf: life.region, status: !hasKnownWrite ? 'reserved' : writing ? 'writing' : 'committed',
          progress,
          writeBytes: writer?.dstBuf === life.region.id ? destinationBytes(writer) : undefined,
          latestWrite: version, committedVersion: writing ? previous.committedVersion : version,
          irLine: writer?.irLine ?? null, activeReaders: readers.length,
          activeEvent: writing ? writer : readers[0] ?? null,
        };
        const observedWrite = life.retainedWrite;
        if (live || observedWrite) {
          const region = this.bufferMap.get(life.region.id)!;
          // Byte-level ownership stays in addressSlots. The table keeps the full tensor.
          const existing = bufStates.get(region.id)!;
          const whole = life.region.addressKiB === region.addressKiB;
          if (whole || !existing.activeEvent || st.activeEvent) bufStates.set(region.id,
            whole ? st : {...st, buf: {...region, stream: life.region.stream}});
        }
        if (!hasKnownWrite && !live) continue;
        const mem = life.region.mem;
        if (!addressVersions.has(mem)) addressVersions.set(mem, []);
        addressVersions.get(mem)!.push({state: st, live: live || !!observedWrite, readOnly: !hasKnownWrite});
      }
    }
    for (const [mId, m] of Object.entries(this.hardwareProfile.memModules)) {
      if (this.gmStats[mId]) {
        modStats[mId] = this.gmStats[mId];
        continue;
      }
      const totalSlots = m.cols * m.rows;
      const slotKiB = m.capKiB / totalSlots;
      let usedKiB = 0;
      let reservedKiB = 0;
      const regions = this.hardwareProfile.bufferRegions.filter((b) => b.mem === mId);
      if (this.addressLives) {
        const colors = this.memoryColors(mId, t);
        const activeTensors = this.ubLifetimes[mId]?.filter(a => ubTensorLiveAt(a, t));
        const reservationColors = activeTensors?.length ? this.memoryColors(mId, t, true) : colors;
        const liveTensors = activeTensors?.map(a => ({
          ...a, colors: rangeColors(reservationColors, a.offsetBytes, a.offsetBytes + a.sizeBytes,
            a.prefixWrites?.at(-1)?.event.stream ?? a.stream),
        }));
        usedKiB = Object.hasOwn(this.occupancy, mId) ? this.occupancy[mId as WatermarkBufferId].at(t)
          : occupiedKiB(liveRegions.get(mId) ?? []);
        const {addressSlots, writtenKiB, bufferBands} = addressSlotFill(m, regions, addressVersions.get(mId) ?? [], ubDmas[mId], colors, liveTensors, t);
        for (const {buf, bands} of bufferBands.values()) {
          const st = bufStates.get(buf.id);
          if (st) st.physicalBands = bands;
          else bufStates.set(buf.id, {buf, status: 'reserved', progress: 0, physicalBands: bands,
            latestWrite: '·', prevVersion: '·', committedVersion: '·', irLine: null, activeReaders: 0, activeEvent: null});
        }
        modStats[mId] = {usedKiB, reservedKiB: occupiedKiB(regions), regions, addressMapped: true, liveTensors,
          hasAddressHints: this.modulesWithOffsets.has(mId), addressSlots, writtenKiB};
        continue;
      }
      for (const b of regions) {
        const st = bufStates.get(b.id)!;
        st.logicalColors = rangeColors(this.memoryColors(b.id, t), 0, st.logicalFilledBytes!, st.buf.stream);
        const cnt = (b.r1 - b.r0 + 1) * (b.c1 - b.c0 + 1);
        reservedKiB += cnt * slotKiB;
        usedKiB += st.logicalFilledBytes! / 1024;
      }
      modStats[mId] = { usedKiB, reservedKiB, regions };
    }

    const crossCoreSyncs = this.evaluateCrossCoreSyncs(t);
    for (const { ev, isStalled } of activeEvents) {
      if (isStalled || ev.syncInstruction) continue;
      if (ev.vfWrites?.length) {
        const bank = this.bufferMap.get(ev.vfWrites[0].bufId)?.mem;
        if (bank && modStats[bank]) modStats[bank].vfProgressEstimated = true;
      }
      for (const hint of ev.localAccessHints ?? []) {
        const stat = modStats[hint.mem];
        if (!stat) continue;
        const hints = stat.activeAccessHints ??= [];
        if (!hints.some(h => h === hint || (h.direction === hint.direction && h.buffer === hint.buffer &&
          !!h.scopeFootprint === !!hint.scopeFootprint && h.burstCount === hint.burstCount && h.strideBytes === hint.strideBytes &&
          h.allocation?.start === hint.allocation?.start && h.allocation?.bytes === hint.allocation?.bytes &&
          h.accessBytes === hint.accessBytes && h.offsetBytes === hint.offsetBytes &&
          h.candidateOffsetsBytes?.join(',') === hint.candidateOffsetsBytes?.join(',')))) {
          const bytes = ubOperandBytes(ev, hint);
          hints.push(bytes === undefined ? hint : {...hint, inferredBytes: bytes});
        }
      }
    }

    for (const [bank, stat] of Object.entries(modStats)) {
      if (stat.activeAccessHints?.some(h => h.buffer)) stat.accessCells = projectAccessCells(this.hardwareProfile.memModules[bank], stat.activeAccessHints);
    }
    return { time: t, bufStates, activeEvents, modStats, crossCoreSyncs, gmTransfers: evaluateGmTransfers(this.gmBursts, t) };
  }
}
