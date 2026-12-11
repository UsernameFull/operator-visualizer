export type PipeType = 'Scalar' | 'MTE2' | 'MTE1' | 'Cube' | 'FixP' | 'Vector' | 'RF' | 'MTE3';

export type BaseStream =
  | 'A'
  | 'B'
  | 'C'
  | 'FixP'
  | 'Y_in'
  | 'Tmp'
  | 'RF'
  | 'Out'
  | 'Rsv'
  | 'Unknown'
  | 'Scalar';

/** Derived replay-only ID. The index selects a hue and the label names its value. */
export type TensorStream = `tensor/${number}/${string}`;
export type StreamType = BaseStream | TensorStream;

export type TimelineMode = 'cycle' | 'step';

export type LayoutMode = 'dual' | 'chip' | 'timeline' | 'memory';

export type MemoryPanelMode = 'curve' | 'lifetime';

export type MemoryViewerBufferId = WatermarkBufferId;

export type MemoryPlanMode = 'compact' | 'fragmented' | 'conflict';

export type MemoryColorMode = 'stream' | 'iter' | 'slot';

export type CameraFocus = 'all' | 'aic' | 'aiv0' | 'aiv1';

export type FlowStyle = 'blocks' | 'dots';

export type ColorMode = 'pipe' | 'iter';

export type SyncMode = 'selected' | 'all' | 'none';

export type FocusPreset = 'all' | 'prologue' | 'steady' | 'stall' | 'epilogue';

export type SyncType = 'EVENT_FLAG' | 'CROSS_CORE';

export type RightDrawerTab = 'ir' | 'buf' | 'pmu' | 'provenance';

export type BufferFilterGroup = 'all' | 'active' | 'aic' | 'aiv0' | 'aiv1';

export type WatermarkBufferId = 'L1' | 'L0A' | 'L0B' | 'L0C' | 'UB0' | 'UB1';

export interface LocalAccessHint {
  addressEvidence?: 'probe' | 'inferred';
  bytes?: number;
  copyBlockBytes?: number;
  mem: WatermarkBufferId;
  direction: 'read' | 'write';
  buffer?: string;
  offsetBytes?: number;
  candidateOffsetsBytes?: number[];
  /** Contiguous operand footprint, distinct from bytes completed at the playhead. */
  accessBytes?: number;
  burstCount?: number;
  strideBytes?: number;
  scopeFootprint?: boolean;
  /** Only the containing allocation is known for this vector scope. */
  allocation?: {start: number; bytes: number};
}

export type DirtyLayer =
  | 'base'
  | 'data'
  | 'overlay'
  | 'ruler'
  | 'minimap'
  | 'counter'
  | 'memory'
  | 'treeStats';

export interface StreamColorSpec {
  hex: string;
  name: string;
}

export interface WatermarkBufferDef {
  id: WatermarkBufferId;
  label: string;
  capKiB: number;
  color: string;
  defaultVisible: boolean;
}

export interface GmAccess {
  direction: 'read' | 'write';
  address: number;
  bytes: number;
  rowBytes?: number;
  rowStrideBytes?: number;
}

export interface RawPipelineEvent {
  vfWrites?: import('../engine/VfReplay').VfWriteRun[];
  memoryInference?: string;
  controlOperation?: string;
  /** Fixed byte spans inside a planned buffer, including individual DMA bursts. */
  localRanges?: {bufId: string; direction: 'read' | 'write'; start: number; end: number}[];
  /** Includes each possible rotating slot for filtering and navigation. */
  localBufferIds?: string[];
  localAccessHints?: LocalAccessHint[];
  timestampOnly?: boolean;
  gmAccess?: GmAccess;
  gmOperandName?: string;
  syncInstruction?: boolean;
  traceLane?: string;
  waitDurationCycles?: number;
  realStallCycles?: number;
  memoryOperands?: { reads: string[]; writes: string[] };
  id: number;
  trackIdx: number;
  pipe: PipeType;
  stream: StreamType;
  name: string;
  tag: string;
  opText?: string;
  iterId: number;
  slot: 'Ping' | 'Pong';
  version: string;
  irLine: number;
  computeUnit?: 'Cube' | 'FixPipe' | 'Vec0' | 'Vec1';
  srcBuf?: string;
  dstBuf?: string;
  auxBuf?: string;
  routes?: string[];
  cycleStart: number;
  cycleEnd: number;
  stepStart: number;
  stepEnd: number;
  stallDur: number;
  stallReason?: string | null;
  /** CANN raw trace & derivation provenance metadata */
  pc?: string;
  mnemonic?: string;
  microOpCount?: number;
  rawSeqRange?: [number, number];
  /** Exact trace members of a folded event, including across interleaved lanes. */
  foldedSequences?: number[];
  transferKiB?: number;
  stallAttribution?: 'measured_wait_paired' | 'heuristic_bandwidth' | 'raw_wait' | 'hardware_counter' | 'none';
  spillRole?: 'spill_out' | 'reload';
  spillGroupId?: string;
  spillGmOffset?: string;
}

export interface PipelineEvent extends RawPipelineEvent {
  /** Contiguous bytes per UB operand, when the compiler operation matches the executed instructions. */
  inferredUbBytes?: {read: number; write: number; readAt?: Record<number, number>};
  subrow: number;
  gmTensor?: GmAllocation;
  gmColors?: ByteColor[];
  /** Color runs in DMA payload order, independent of source and destination addresses. */
  copyColors?: ByteColor[];
  /** Input hues in operand order for a vector instruction reading a mixed-color tile. */
  vectorInputColors?: {mem: string; spans: ByteColor[]};
  vfOperands?: {mem: string; direction: 'read' | 'write'; buffer: string; stream: StreamType}[];
  readStreams?: Record<string, StreamType>;
  writeStreams?: Record<string, StreamType>;
  routeStreams?: Partial<Record<string, StreamType>>;
  start: number;
  end: number;
}

export interface SyncEdge {
  /** A captured wait can begin before its sender signals. */
  toWaitEnd?: boolean;
  fromEventId: number;
  toEventId: number;
  syncType: SyncType;
  label: string;
}

export type MemoryHazard = 'RAW' | 'WAR' | 'WAW';

export interface MemoryDependency {
  fromEventId: number;
  toEventId: number;
  reasons: { kind: MemoryHazard; memory: string }[];
}

export type TimelineDependency = SyncEdge | MemoryDependency;

export interface MemorySample {
  t: number;
  val: number;
}

export type MemoryCounters = Record<WatermarkBufferId, MemorySample[]>;

export interface TrackGroup {
  id: string;
  label: string;
  collapsed: boolean;
}

export interface TrackDefinition {
  id: string;
  group: string;
  pipe: PipeType;
  label: string;
  pinned: boolean;
}

export type LayoutRow =
  | {
      type: 'pinned-header';
      label: string;
      count: number;
      y: number;
      h: number;
    }
  | {
      type: 'group';
      group: TrackGroup;
      y: number;
      h: number;
    }
  | {
      type: 'lane';
      track: TrackDefinition;
      trackIdx: number;
      pinned: boolean;
      y: number;
      h: number;
    };

export interface RangeSelection {
  startT: number;
  endT: number;
}

export type IRTokenKind = 'plain' | 'kw' | 'op' | 'ty' | 'cm' | 'var';

export interface IRToken {
  kind: IRTokenKind;
  text: string;
}

export interface IRLine {
  line: number;
  tokens: IRToken[];
}

export interface MemModuleDef {
  id: string;
  title: string;
  capKiB: number;
  cols: number;
  rows: number;
  x: number;
  y: number;
  w: number;
  h: number;
  vp: { x: number; y: number; w: number; h: number };
}

export interface BufferRegionDef {
  addressKiB?: [number, number];
  id: string;
  mem: string;
  group: 'gm' | 'aic' | 'aiv0' | 'aiv1';
  stream: StreamType;
  r0: number;
  r1: number;
  c0: number;
  c1: number;
  bytesStr: string;
  alwaysCommitted?: boolean;
  reservedOnly?: boolean;
}

export interface ComputeCardDef {
  id: 'Cube' | 'FixPipe' | 'Vec0' | 'Vec1';
  title: string;
  spec: string;
  coreGroup: string;
  trackIdx: number;
  x: number;
  y: number;
  w: number;
  h: number;
  activeBg: string;
}

export interface AicSubunitDef {
  id: string;
  label: string;
  cap: string;
  desc: string;
  trackIdx: number | null;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PortBadgeDef {
  id: string;
  title: string;
  subtitle: string;
  coreGroup: string;
  pipe: PipeType;
  trackIdx: number;
  routes: string[];
  nominalKiB: number;
  peakGBs: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface BusRouteDef {
  name: string;
  srcLabel: string;
  dstLabel: string;
  pipe: PipeType;
  trackIdx: number;
  nominalKiB: number;
  peakGBs: number;
  pts: [number, number][];
  dashed: boolean;
  capsule?: { text: string; x: number; y: number };
  label?: { text: string; x: number; y: number };
}

export interface BufferLiveState {
  physicalBands?: {offsetBytes: number; bytes: number; stream?: StreamType; filled: boolean}[];
  buf: BufferRegionDef;
  status: 'reserved' | 'writing' | 'committed';
  progress: number;
  writeBytes?: number;
  /** Written prefix retained across writes to a logical slot. */
  logicalFilledBytes?: number;
  logicalColors?: ByteColor[];
  latestWrite: string;
  prevVersion: string;
  committedVersion: string;
  irLine: number | null;
  activeReaders: number;
  activeEvent: PipelineEvent | null;
}

export interface SyncLinkDef {
  id: 'aic_to_aiv0' | 'aic_to_aiv1';
  targetCore: 'AIV-0' | 'AIV-1';
  flagName: string;
  trackIdx: number;
  pts: [number, number][];
  badge: { x: number; y: number; w: number; h: number };
}

export type SyncSignalStatus = 'idle' | 'waiting' | 'pulsing' | 'acked';

export interface CrossCoreSyncState {
  id: 'aic_to_aiv0' | 'aic_to_aiv1';
  targetCore: 'AIV-0' | 'AIV-1';
  flagName: string;
  status: SyncSignalStatus;
  iterId: number | null;
  pulseProgress: number;
  waitDur: number;
  waitReason: string | null;
  producerEvent: PipelineEvent | null;
  waitEvent: PipelineEvent | null;
  consumerEvent: PipelineEvent | null;
  trackIdx: number;
}

export interface ActiveEventSample {
  ev: PipelineEvent;
  progress: number;
  payloadProgress: number;
  isStalled: boolean;
  stallProgress: number;
  stallLabel: string | null;
  stallWaitFor: string | null;
}

export interface GmAllocation {
  /** Only the named DMA operand was captured. It contributes no known allocation bytes. */
  operandOnly?: true;
  /** Native launch allocation. Its size can be known without a device address. */
  launchArgument?: number;
  localBuffer?: string;
  /** Union of observed address ranges, in bytes relative to baseAddress. sizeKiB is the address span. */
  accessRanges?: [number, number][];
  name: string;
  sizeKiB: number;
  stream: StreamType;
  detail: string;
  baseAddress?: number;
  parts?: GmAllocation[];
}

export interface GmAllocationGroup {
  title: string;
  allocations: GmAllocation[];
}

export interface GmTransferState {
  unlocatedActive?: {direction: 'read' | 'write'; progress: number; stream: StreamType}[];
  colors?: ByteColor[];
  /** Disjoint half-open byte ranges relative to this tensor, including progress at the playhead. */
  covered: [number, number][];
  active: { start: number; end: number; filledEnd: number }[];
  coveredBytes: number;
  readBytes: number;
  writeBytes: number;
}

export interface ByteColor {
  lo: number;
  hi: number;
  stream: StreamType;
}

export interface UbTensorRange {
  /** Current physical byte colors, including the allocation fallback in unobserved ranges. */
  colors?: ByteColor[];
  offsetBytes: number;
  sizeBytes: number;
  names: string[];
  start: number;
  end: number;
  stream: StreamType;
  /** Execution start after stalls, and cumulative bytes at instruction completion. */
  prefixWrites?: {event: PipelineEvent; begin: number; bytes: number}[];
  /** Contiguous operand ranges decoded from CAModel, including interior and partial writes. */
  rangeWrites?: {begin: number; end: number; offset: number; bytes: number}[];
}

export interface ModuleStat {
  vfProgressEstimated?: boolean;
  hasAddressHints?: boolean;
  liveTensors?: UbTensorRange[];
  activeAccessHints?: (NonNullable<RawPipelineEvent['localAccessHints']>[number] & {inferredBytes?: number})[];
  accessCells?: Map<number, {hint: LocalAccessHint; from: number; to: number}[]>;
  gmGroup?: GmAllocationGroup;
  addressMapped?: boolean;
  addressSlots?: { region: BufferRegionDef; filled: boolean; start: number; end: number; state?: BufferLiveState; dma?: PipelineEvent; readOnly?: boolean; tensorReserved?: boolean }[][];
  writtenKiB?: number;
  usedKiB: number;
  reservedKiB: number;
  regions: BufferRegionDef[];
}

export interface ChipEvaluation {
  time: number;
  bufStates: Map<string, BufferLiveState>;
  gmTransfers: Map<GmAllocation, GmTransferState>;
  activeEvents: ActiveEventSample[];
  modStats: Record<string, ModuleStat>;
  crossCoreSyncs: CrossCoreSyncState[];
}

export interface UnlocatedTransfer {
  ev: PipelineEvent;
  hint: LocalAccessHint;
  color?: string;
}

export type ChipHit =
  | { kind: 'surface'; id: string }
  | { kind: 'unlocatedTransfers'; mod: MemModuleDef; transfers: UnlocatedTransfer[] }
  | { kind: 'gmEmpty'; rowName: string; mod: MemModuleDef; gap?: boolean }
  | { kind: 'gmAllocation'; allocation: GmAllocation; mod: MemModuleDef }
  | {
      kind: 'slot';
      mod: MemModuleDef;
      row: number;
      col: number;
      accessHints?: ModuleStat['activeAccessHints'];
      tensor?: UbTensorRange;
      stream?: StreamType;
      dma?: PipelineEvent;
      accessEvent?: PipelineEvent;
      addressByte?: number;
      buf: BufferRegionDef | null;
      filled?: boolean;
      readOnly?: boolean;
      state: BufferLiveState | null;
    }
  | {
      kind: 'compute';
      card: ComputeCardDef;
      active: ActiveEventSample | null;
      trackIdx: number;
    }
  | {
      kind: 'port';
      port: PortBadgeDef;
      samples: ActiveEventSample[];
      active: ActiveEventSample | null;
      throughputGBs: number | null;
      bytesPerCyc: number | null;
      bwPct: number | null;
    }
  | {
      kind: 'subunit';
      subunit: AicSubunitDef;
      active: ActiveEventSample | null;
      trackIdx: number | null;
    }
  | {
      kind: 'bus';
      routeKey: string;
      samples: ActiveEventSample[];
      route: BusRouteDef;
      active: ActiveEventSample | null;
      payloadBytes: number | null;
      throughputGBs: number | null;
      bytesPerCyc: number | null;
      bwPct: number | null;
    }
  | {
      kind: 'sync';
      sync: CrossCoreSyncState;
    };

export interface LineageHop {
  id: string;
  label: string;
  kind: 'buf' | 'unit';
  stream: StreamType;
  isSeed: boolean;
  bufId?: string;
  unitId?: ComputeCardDef['id'];
  eventId?: number;
}

export interface DataLineageResult {
  title: string;
  seedType: 'event' | 'buf';
  iterId: number | null;
  slot: 'Ping' | 'Pong' | null;
  accentHex: string;
  bufIds: Set<string>;
  memIds: Set<string>;
  routeKeys: Set<string>;
  computeIds: Set<ComputeCardDef['id']>;
  portIds: Set<string>;
  subunitIds: Set<string>;
  eventIds: Set<number>;
  hops: LineageHop[];
}

export interface MemoryAllocation {
  id: string;
  memId: MemoryViewerBufferId;
  bufId: string;
  tensorName: string;
  stream: StreamType;
  iterId: number;
  slot: 'Ping' | 'Pong' | 'Shared' | 'Reserved' | 'Spill';
  kind: 'tensor' | 'reserved' | 'reload' | 'inferred';
  addrStartKiB: number;
  addrEndKiB: number;
  sizeKiB: number;
  birth: number;
  writeEnd: number;
  readStart: number;
  death: number;
  producerEventId: number | null;
  consumerEventIds: number[];
  consumerEndTimes?: number[];
  producerName: string;
  consumerName: string;
  irLine: number | null;
  reuseGap: number | null;
  prevAllocId: string | null;
  hasConflict: boolean;
  isSpilled?: boolean;
  spillId?: string;
}

export interface MemoryHole {
  id: string;
  memId: MemoryViewerBufferId;
  tStart: number;
  tEnd: number;
  addrStartKiB: number;
  addrEndKiB: number;
  sizeKiB: number;
  reason: string;
}

export interface MemoryConflict {
  id: string;
  memId: MemoryViewerBufferId;
  tStart: number;
  tEnd: number;
  addrStartKiB: number;
  addrEndKiB: number;
  overlapKiB: number;
  overlapDur: number;
  allocAId: string;
  allocBId: string;
  allocALabel: string;
  allocBLabel: string;
  reason: string;
}

export interface MemorySpillLink {
  id: string;
  memId: MemoryViewerBufferId;
  tensorName: string;
  iterId: number;
  sizeKiB: number;
  spillOutTime: number;
  reloadTime: number;
  fromAddrStartKiB: number;
  fromAddrEndKiB: number;
  toAddrStartKiB: number;
  toAddrEndKiB: number;
  fromAllocId: string;
  toAllocId: string;
  gmOffsetStr: string;
  penaltyCycles: number;
  reason: string;
}

export interface MemoryBufferStats {
  capKiB: number;
  peakUsedKiB: number;
  peakWatermarkKiB: number;
  peakWatermarkPct: number;
  peakFragKiB: number;
  avgFragPct: number;
  conflictCount: number;
  spillCount: number;
  totalSpillKiB: number;
  avgReuseGap: number | null;
  minReuseGap: number | null;
  tensorCount: number;
}

export interface MemoryBufferDataset {
  memId: MemoryViewerBufferId;
  title: string;
  subtitle: string;
  capKiB: number;
  allocations: MemoryAllocation[];
  accessRanges?: MemoryAccessRange[];
  holes: MemoryHole[];
  conflicts: MemoryConflict[];
  spills: MemorySpillLink[];
  stats: MemoryBufferStats;
  watermarkCurve: { t: number; usedKiB: number; highWaterKiB: number }[];
}

export interface MemoryAccessRange {
  eventId: number;
  start: number;
  end: number;
  offsetBytes: number;
  hint: LocalAccessHint;
}

export type MemoryHit =
  | { kind: 'access'; memId: MemoryViewerBufferId; range: MemoryAccessRange }
  | { kind: 'alloc'; memId: MemoryViewerBufferId; alloc: MemoryAllocation }
  | { kind: 'conflict'; memId: MemoryViewerBufferId; conflict: MemoryConflict }
  | { kind: 'hole'; memId: MemoryViewerBufferId; hole: MemoryHole }
  | { kind: 'spill'; memId: MemoryViewerBufferId; spill: MemorySpillLink };

export type TooltipState =
  | {
      kind: 'event';
      event: PipelineEvent;
      x: number;
      y: number;
    }
  | {
      kind: 'chip';
      hit: Exclude<ChipHit, { kind: 'surface' }>;
      x: number;
      y: number;
    }
  | {
      kind: 'memory';
      hit: MemoryHit;
      x: number;
      y: number;
    };

export type BottleneckKind = 'compute-bound' | 'mte-bound' | 'stall-bound' | 'balanced';

export interface UnitHeatmapStat {
  waitPct?: number | null;
  id: string;
  label: string;
  trackIdx: number;
  activePct: number | null;
  execPct: number | null;
  stallPct: number | null;
  idlePct: number | null;
  measuredGBs?: number | null;
  opCount: number;
  isBottleneck: boolean;
}

export interface ChannelHeatmapStat {
  waitPct?: number | null;
  trackIdx: number;
  dutyPct: number | null;
  execPct: number | null;
  stallPct: number | null;
  avgGBs: number | null;
  avgBandwidthMeasured?: boolean;
  activeGBs: number | null;
  peakGBs: number;
  bwUtilPct: number | null;
  heatPct: number;
  totalKiB: number | null;
  opCount: number;
  isBottleneck: boolean;
}

export interface BusHeatmapStat extends ChannelHeatmapStat {
  routeKey: string;
  name: string;
}

export interface PortHeatmapStat extends ChannelHeatmapStat {
  portId: string;
  label: string;
}

export type WindowHeatmapData = (
  | { windowSource: 'pmu'; totalCycles: number | null }
  | { windowSource: 'viewport' | 'range'; winStart: number; winEnd: number }
) & {
  verdict: BottleneckKind;
  verdictTitle: string;
  verdictDetail: string;
  bottleneckTarget: {
    label: string;
    trackIdx: number;
    pct: number;
    kind: 'compute' | 'mte' | 'stall';
  } | null;
  aggregateGmGBs: number | null;
  peakCompute: { label: string; pct: number; stallPct: number | null; trackIdx: number } | null;
  peakMte: { label: string; pct: number; stallPct: number | null; trackIdx: number } | null;
  computeStats: Record<'Cube' | 'FixPipe' | 'Vec0' | 'Vec1', UnitHeatmapStat>;
  scalarStat: UnitHeatmapStat;
  portStats: Record<string, PortHeatmapStat>;
  busStats: Record<string, BusHeatmapStat>;
}
