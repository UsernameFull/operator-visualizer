import type { GmAccess, GmAllocationGroup, PipeType, RawPipelineEvent, StreamType, WatermarkBufferId } from './pipeline';

export type CannCoreId = 'AIC-0' | 'AIV-0' | 'AIV-1';

export type CannDatasetProfileId = 'sim_full' | 'sim_no_debug' | 'onchip_pmu' | 'custom';

export type DataOrigin = 'measured' | 'compiler' | 'derived' | 'static_spec' | 'unavailable';

export interface CannSyncOpMeta {
  rawDetail?: string;
  peerCores?: CannCoreId[];
  kind: 'set_flag' | 'wait_flag' | 'sync_block_set' | 'sync_block_wait';
  srcPipe?: PipeType;
  dstPipe?: PipeType;
  eventId?: number;
  flagId?: string;
}

/**
 * Raw instruction-level trace record as emitted by `msprof op simulator` (CAModel `trace.json` / `instr_popped_log`).
 * Deliberately excludes human-authored semantics (iterId, Ping/Pong slot, version, routes, stallReason, sync edges).
 */
export interface LocalOperandAddress {
  addressEvidence?: 'probe' | 'inferred';
  mem: WatermarkBufferId; direction: 'read' | 'write'; buffer: string;
  baseBytes: number; sizeBytes: number; starts?: number[]; accessBytes?: number;
  burstCount?: number; strideBytes?: number;
  scopeFootprint?: boolean;
}

export interface CannSimTraceRecord {
  memoryInference?: string;
  timestampOnly?: boolean;
  gmAccess?: GmAccess;
  gmOperandName?: string;
  seq: number;
  coreId: CannCoreId;
  pipe: PipeType;
  pc: string;
  mnemonic: string;
  startCycle: number;
  endCycle: number;
  waitCycle: number;
  traceLane?: string;
  realStallCycles?: number;
  syncOp?: CannSyncOpMeta;
  /** Optional local buffer byte offset decoded from hardware operand (if available) */
  localAddrOffsetBytes?: number;
  /** Decoded on-chip operands for this instruction instance. */
  memoryOperands?: { reads: string[]; writes: string[] };
  localAccessHints?: RawPipelineEvent['localAccessHints'];
  /** Per-execution operand geometry when a shared PC uses different slots across iterations. */
  operandAddresses?: LocalOperandAddress[];
}

/**
 * Compiler `-g` / DWARF line-info & static operand binding table (`PC -> HIVM/PTO IR`).
 */
export interface CannPcIrBinding {
  pc: string;
  coreId: CannCoreId;
  irLine: number;
  opSymbol: string;
  opText?: string;
  pipe: PipeType;
  streamHint?: StreamType;
  srcBufId?: string;
  dstBufId?: string;
  auxBufId?: string;
  /** Transfer size derived from IR tensor shape * dtype */
  transferKiB?: number;
  /** True only when compiler Spill/Reload pass explicitly tagged this IR op */
  spillRole?: 'spill_out' | 'reload';
  spillGroupId?: string;
  spillGmOffset?: string;
}

/**
 * Compiler `PlanMemory` static on-chip buffer allocation table.
 */
export interface CannStaticBufferPlan {
  bufId: string;
  mem: 'GM_A' | 'GM_B' | 'GM_Y' | 'GM_Out' | 'L1' | 'L0A' | 'L0B' | 'L0C' | 'UB0' | 'UB1' | 'RF0' | 'RF1';
  offsetKiB: number;
  sizeKiB: number;
  stream: StreamType;
  alwaysCommitted?: boolean;
  reservedOnly?: boolean;
}

/**
 * Board-level real NPU `msprof op` PMU summary (no per-instruction timestamps).
 */
export interface PmuCounters {
  /** Board wait fraction of the task window, independent of active time. */
  waitPct?: number;
  activePct?: number;
  stallPct?: number;
  realizedGBs?: number;
  totalKiB?: number;
}

export interface CannOnChipPmuSummary {
  memoryBandwidth?: { core: string; counter: string; gbps: number }[];
  blockId?: number;
  /** ResourceConflictRatio.csv fractions keyed by block_id, sub_block_id and column. */
  resourceConflict?: Record<string, Record<string, Record<string, number>>>;
  socVersion: string;
  freqGHz?: number;
  totalCycles?: number;
  l2CacheHitRatePct?: number;
  gmReadGBs?: number;
  gmWriteGBs?: number;
  gmBandwidthSource?: 'derived_bytes_per_block_cycle';
  /** Measured PMU ratios per core+pipe track */
  pipeMetrics: (PmuCounters & { trackIdx: number })[];
  pathMetrics?: (PmuCounters & { routeKey: string })[];
  /** Optional measured peak watermark from hardware/profiler counters */
  peakBufferKiB?: Partial<Record<WatermarkBufferId, number>>;
}

export interface TritonSourceFile {
  fileName: string;
  lines: string[];
  /** One-based IR line to one-based Python source line. */
  irToSource: Record<number, number>;
  /** When present, the highlighted line is a caller; these are the inner debug frames. */
  irToCallsite?: Record<number, { file: string; line: number; column: number }[]>;
}

export interface TritonSource extends TritonSourceFile {
  frontend?: 'TileLang' | 'Triton';
  relatedFiles?: TritonSourceFile[];
}

export interface InstructionProfile {
  profile: string;
  binarySha256: string;
  blockId: number;
  byCore: Record<string, Record<string, {
    executions: number;
    CcuCycles?: number;
    ICacheCycles?: number;
    ScalarCycles?: number;
  }>>;
}

export interface VfAccessSite {
  scope: number;
  line: number;
  op: 'vlds' | 'vldsx2' | 'vsts' | 'vsstb';
  width: number;
  bursts?: number;
  stride?: number;
  outer: [number, number, number][];
  inner: [number, number, number][];
  samples: number[][];
  groups: {lane: number; blocks: number[]; iterations: number[]}[];
  hits: number;
}

export interface VfAccessCapture {
  baselineBinarySha256: string;
  mlirSha256: string;
  probeBinarySha256: string;
  readbackSha256: string;
  outputHashes: Record<string, string>;
  blocks: number;
  sites: VfAccessSite[];
  skipped: {scope: number; line: number; op: string; reason: string}[];
}

/** Complete minimal CANN raw artifact bundle accepted by the reconstruction engine. */
export interface CannArtifactBundle {
  vfAccessCapture?: VfAccessCapture;
  /** Independent run of an instrumented version of this kernel, with its own PC map and clock. */
  addressReplay?: CannArtifactBundle;
  memoryWave?: { file: string; binCycles: number; endCycle: number; ports: { name: string; active: number[] }[] };
  captureSource?: {
    baselineBinarySha256?: string;
    addressProbe?: {sites: number; resolvedIntervals: number; timelinePipes: string; outputsMatched: boolean};
    boardCore?: number;
    dataLoss?: boolean;
    traceFiles: string[];
    cycleOrigin: number | null;
    simulatorCore: number | null;
    pmuDir: string | null;
    frequencySource?: string;
    skippedLanes: Record<string, number>;
  };
  id: CannDatasetProfileId;
  label: string;
  shortLabel: string;
  description: string;
  collectionMode: 'camodel_full' | 'camodel_trace_only' | 'onchip_pmu_static' | 'board_instr';
  socVersion: string;
  freqGHz?: number;
  kernelName: string;
  /** Raw `msprof op simulator` trace records (empty in on-chip PMU mode) */
  simTrace: CannSimTraceRecord[];
  instructionProfile?: InstructionProfile;
  /** Optional BiSheng / HIVM / PTO compiler artifacts */
  compilerDump?: {
    lineTableSource?: {profiledBinarySha256?: string; mlirSha256?: string};
    ubTensorPlan?: {
      kernel: string;
      profiledBinarySha256: string;
      textSha256: string;
      reportSha256: string;
      allocations: { offsetBytes: number; sizeBytes: number; names: string[] }[];
    };
    kernelSource?: TritonSource;
    codeKind?: 'assembly' | 'mlir';
    operandAddresses?: Record<string, Record<string, LocalOperandAddress[]>>;
    operandAddressesByPc?: Record<string, Record<string, LocalOperandAddress[]>>;
    tritonSource?: TritonSource;
    irFileName: string;
    gmAllocations?: Partial<Record<'GM_A' | 'GM_B' | 'GM_Y' | 'GM_Out', GmAllocationGroup>>;
    memorySource?: {
      blockId?: number;
      deviceProfile?: string;
      simulatorProfile?: string;
      notes?: string;
      method?: string;
    };
    irTextLines: string[];
    pcToIrMap: CannPcIrBinding[];
    memoryPlan: CannStaticBufferPlan[];
  };
  /** Optional board `msprof op` PMU summary */
  onChipPmu?: CannOnChipPmuSummary;
}

export interface DerivationCapabilities {
  timestampOnly?: boolean;
  hasCycleTimeline: boolean;
  hasIrMapping: boolean;
  hasStaticMemoryPlan: boolean;
  hasSpillTags: boolean;
  hasOnChipPmu: boolean;
}

export interface DerivationAudit {
  profileId: CannDatasetProfileId;
  collectionMode: CannArtifactBundle['collectionMode'];
  rawMicroOpCount: number;
  syncInstructionCount: number;
  foldedEventCount: number;
  microOpFoldingRatio: number;
  inferredIterations: number;
  pairedIntraCoreEdges: number;
  pairedCrossCoreEdges: number;
  attributedWaitStalls: number;
  attributedBandwidthStalls: number;
  derivedAllocations: number;
  taggedSpills: number;
  capabilities: DerivationCapabilities;
  warnings: string[];
}

export interface ProvenanceRow {
  field: string;
  origin: DataOrigin;
  source: string;
  method: string;
}
