import { tokenizeIrLines } from '../data/cannDatasets';
import { STREAM_COLORS } from '../data/chipGeometry';
import { getBufferMemory } from './MemoryLifetimeAnalyzer';
import { resolveLocalRanges } from './AddressMemory';
import { vfSchedules } from './VfReplay';
import type {
  CannArtifactBundle,
  CannCoreId,
  CannPcIrBinding,
  CannSimTraceRecord,
  CannSyncOpMeta,
  CannStaticBufferPlan,
  DerivationAudit,
  DerivationCapabilities,
  LocalOperandAddress,
  ProvenanceRow,
} from '../types/cann';
import type {
  IRLine,
  PipeType,
  RawPipelineEvent,
  StreamType,
  SyncEdge,
} from '../types/pipeline';

export interface CannDerivationResult {
  bundle: CannArtifactBundle;
  rawEvents: RawPipelineEvent[];
  edges: SyncEdge[];
  irLines: IRLine[];
  bufferPlanMap: Map<string, CannStaticBufferPlan>;
  audit: DerivationAudit;
  provenance: ProvenanceRow[];
}

const CORE_PIPE_TO_TRACK: Record<CannCoreId, Partial<Record<PipeType, number>>> = {
  'AIC-0': { Scalar: 0, MTE2: 1, MTE1: 2, Cube: 3, FixP: 4 },
  'AIV-0': { Scalar: 5, MTE2: 6, Vector: 7, RF: 8, MTE3: 9 },
  'AIV-1': { Scalar: 10, MTE2: 11, Vector: 12, RF: 13, MTE3: 14 },
};

export function resolveTrackIdx(coreId: CannCoreId, pipe: PipeType): number {
  const idx = CORE_PIPE_TO_TRACK[coreId]?.[pipe];
  if (typeof idx === 'number') return idx;
  if (coreId === 'AIC-0') return 0;
  if (coreId === 'AIV-0') return 5;
  return 10;
}

function resolveTemplate(tpl: string | undefined, slotIdx: number): string | undefined {
  if (!tpl) return undefined;
  return tpl.replace(/\{s\}/g, String(slotIdx));
}

function inferStreamFallback(pipe: PipeType, mnemonic: string, coreId: CannCoreId): StreamType {
  if (pipe === 'Scalar') return 'Scalar';
  if (pipe === 'Cube') return 'C';
  if (pipe === 'FixP') return 'FixP';
  if (pipe === 'Vector') return 'Tmp';
  if (pipe === 'RF') return 'RF';
  if (pipe === 'MTE3') return 'Out';
  if (pipe === 'MTE1') {
    if (mnemonic.includes('cb') || mnemonic.includes('l0b')) return 'B';
    return 'A';
  }
  if (pipe === 'MTE2') {
    if (coreId === 'AIC-0') return 'A';
    return 'Y_in';
  }
  return 'Scalar';
}

function inferComputeUnit(
  coreId: CannCoreId,
  pipe: PipeType
): 'Cube' | 'FixPipe' | 'Vec0' | 'Vec1' | undefined {
  if (coreId === 'AIC-0' && pipe === 'Cube') return 'Cube';
  if (coreId === 'AIC-0' && pipe === 'FixP') return 'FixPipe';
  if (coreId === 'AIV-0' && pipe === 'Vector') return 'Vec0';
  if (coreId === 'AIV-1' && pipe === 'Vector') return 'Vec1';
  return undefined;
}

/**
 * Pure architectural topology rule table:
 * Maps (coreId, pipe, stream, srcBuf, dstBuf) -> chip bus routes[].
 * Never requires hardware route telemetry.
 */
function inferBusRoutes(
  coreId: CannCoreId,
  pipe: PipeType,
  stream: StreamType,
  dstBuf?: string,
  operands?: CannSimTraceRecord['memoryOperands'],
  mnemonic?: string,
  hints?: RawPipelineEvent['localAccessHints'],
): string[] {
  if (mnemonic === 'MOV_UB_TO_L1' && coreId !== 'AIC-0') return [`ub${coreId.slice(-1)}_to_l1`];
  if (mnemonic === 'FIX_L0C_TO_UB') {
    const dests = (hints ?? []).filter(h => h.direction === 'write' && h.mem.startsWith('UB'));
    return ['l0c_to_fixp', ...new Set(dests.map(h => `fixp_to_${h.mem.toLowerCase()}`))];
  }
  if (coreId === 'AIC-0') {
    if (pipe === 'MTE2') {
      if (dstBuf?.startsWith('L1/B') || stream === 'B') return ['gm_to_l1_b'];
      return ['gm_to_l1_a'];
    }
    if (pipe === 'MTE1') {
      if (dstBuf?.startsWith('L0B') || stream === 'B') return ['l1_to_l0b'];
      return ['l1_to_l0a'];
    }
    if (pipe === 'Cube') return ['l0a_to_cube', 'l0b_to_cube', 'cube_to_l0c'];
    if (pipe === 'FixP') return ['l0c_to_fixp', 'fixp_to_gm'];
  }

  if (pipe === 'Vector' && coreId !== 'AIC-0') {
    const n = coreId === 'AIV-0' ? 0 : 1;
    const routes: string[] = [];
    const implicit = !operands && !hints?.length && mnemonic !== 'VF';
    if (implicit || operands?.reads.length || hints?.some(h => h.direction === 'read')) routes.push(`ub${n}_to_vec${n}`);
    if (implicit || operands?.writes.length || hints?.some(h => h.direction === 'write')) routes.push(`vec${n}_to_ub${n}`);
    return routes;
  }
  if (coreId === 'AIV-0') {
    if (pipe === 'MTE2') return ['gm_to_ub0'];
    if (pipe === 'RF') return ['ub0_to_rf0', 'rf0_to_vec0', 'vec0_to_rf0', 'rf0_to_ub0'];
    if (pipe === 'MTE3') return ['ub0_to_gm'];
  }

  if (coreId === 'AIV-1') {
    if (pipe === 'MTE2') return ['gm_to_ub1'];
    if (pipe === 'RF') return ['ub1_to_rf1', 'rf1_to_vec1', 'vec1_to_rf1', 'rf1_to_ub1'];
    if (pipe === 'MTE3') return ['ub1_to_gm'];
  }

  return [];
}

const CONTROL_OPERATIONS = new Map([
  ['MOV_SPR_XN', '写特殊寄存器'],
  ['MOV_XD_SPR', '读特殊寄存器'],
  ['MOVEMASK', '设置向量掩码'],
  ['BAR', '流水屏障'],
]);

// A pipe identifies where an instruction issued. Register operations on a DMA pipe
// retain that lane and PC mapping but have no tensor operands or bus activity.
function instructionActivity(core: CannCoreId, pipe: PipeType, mnemonic: string, slot: number,
    binding?: CannPcIrBinding, rec?: CannSimTraceRecord, plan?: Map<string, CannStaticBufferPlan>) {
  const controlOperation = CONTROL_OPERATIONS.get(mnemonic.toUpperCase());
  if (controlOperation) return {controlOperation, stream: 'Scalar' as const, routes: []};
  const addresses = !rec || plan?.size ? binding : undefined;
  const srcBuf = rec?.memoryOperands?.reads[0] ?? resolveTemplate(addresses?.srcBufId, slot);
  const dstBuf = rec?.memoryOperands?.writes[0] ?? resolveTemplate(addresses?.dstBufId, slot);
  const auxBuf = rec?.memoryOperands?.reads[1] ?? resolveTemplate(addresses?.auxBufId, slot);
  const operand = pipe === 'MTE3' || pipe === 'FixP' ? srcBuf : dstBuf;
  let operandStream = rec?.memoryOperands && operand ? plan?.get(operand)?.stream : undefined;
  if (!operandStream && core === 'AIC-0' && pipe === 'MTE2' && plan && rec?.gmOperandName) {
    const destinations = rec.localAccessHints?.filter(h => h.direction === 'write' && h.mem === 'L1' && h.buffer)
      .map(h => 'L1/' + h.buffer) ?? [];
    const roles = new Set([...plan.values()].filter(p => destinations.some(id =>
      p.bufId === id || p.bufId.startsWith(id + '['))).map(p => p.stream));
    if (roles.size === 1) operandStream = [...roles][0];
  }
  const stream = (operandStream && Object.hasOwn(STREAM_COLORS, operandStream) ? operandStream : binding?.streamHint)
    ?? inferStreamFallback(pipe, mnemonic, core);
  // MOVEV broadcasts a scalar register. Older captures included its value as a candidate UB address.
  const scalarFill = pipe === 'Vector' && mnemonic === 'MOVEV' && !rec?.memoryOperands?.reads.length;
  const localAccessHints = scalarFill ? rec?.localAccessHints?.filter(h => h.direction === 'write') : rec?.localAccessHints;
  const routes = inferBusRoutes(core, pipe, stream, dstBuf, rec?.memoryOperands, mnemonic, localAccessHints);
  return {stream, srcBuf, dstBuf, auxBuf, routes: scalarFill ? routes.filter(r => r.startsWith('vec')) : routes,
    computeUnit: inferComputeUnit(core, pipe), memoryOperands: rec?.memoryOperands, localAccessHints,
    memoryInference: rec?.memoryInference,
    gmAccess: rec?.gmAccess, transferKiB: binding?.transferKiB, spillRole: binding?.spillRole,
    spillGroupId: binding?.spillGroupId, spillGmOffset: binding?.spillGmOffset};
}

function buildTagAndVersion(
  opSymbol: string,
  pipe: PipeType,
  stream: StreamType,
  coreId: CannCoreId,
  iterId: number,
  hasIr: boolean
): { tag: string; version: string } {
  if (!hasIr) {
    return {
      tag: `${opSymbol.slice(0, 6)}#${iterId}`,
      version: `${pipe}@k${iterId}`,
    };
  }
  if (pipe === 'Scalar') {
    if (coreId === 'AIC-0') return { tag: `k${iterId}`, version: `cfg@${iterId}` };
    return { tag: coreId === 'AIV-0' ? 'W0' : 'W1', version: `sync@${iterId}` };
  }
  if (coreId === 'AIC-0') {
    if (pipe === 'MTE2') return { tag: `${stream}@k${iterId}`, version: `${stream}@k${iterId}` };
    if (pipe === 'MTE1') return { tag: `L${stream}@${iterId}`, version: `L${stream}@k${iterId}` };
    if (pipe === 'Cube') return { tag: `C@k${iterId}`, version: `C@k${iterId}` };
    if (pipe === 'FixP') return { tag: `Y@k${iterId}`, version: `Y@k${iterId}` };
  }
  const aivIdx = coreId === 'AIV-0' ? '0' : '1';
  if (pipe === 'MTE2') return { tag: `Y${aivIdx}@${iterId}`, version: `Y${aivIdx}@n${iterId}` };
  if (pipe === 'Vector') return { tag: `T${aivIdx}@${iterId}`, version: `T${aivIdx}@n${iterId}` };
  if (pipe === 'RF') return { tag: `RF${aivIdx}@${iterId}`, version: `RF${aivIdx}@${iterId}` };
  if (pipe === 'MTE3') return { tag: `O${aivIdx}@${iterId}`, version: `O${aivIdx}@n${iterId}` };
  return { tag: `${opSymbol}@${iterId}`, version: `${opSymbol}@${iterId}` };
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid];
}

function buildStaticEventsFromCompiler(
  bundle: CannArtifactBundle,
  bindings: CannPcIrBinding[]
): { rawEvents: RawPipelineEvent[]; edges: SyncEdge[] } {
  const rawEvents: RawPipelineEvent[] = [];
  const edges: SyncEdge[] = [];
  // Built-in GEMM examples model eight iterations. A PC table alone only identifies static instructions.
  const example = bundle.id !== 'custom';
  const numIters = example ? 8 : 1;
  let nextId = 1;
  let stepCursor = 1;

  // Deduplicate bindings that represent split micro-ops of the same IR line
  const logicalTemplates: CannPcIrBinding[] = [];
  const seenKey = new Set<string>();
  for (const b of bindings) {
    if (example && (b.spillRole || b.opSymbol === 'SYNC_SET')) continue;
    const key = `${b.coreId}:${b.pipe}:${b.irLine}:${b.opSymbol}`;
    if (seenKey.has(key)) continue;
    seenKey.add(key);
    logicalTemplates.push(b);
  }

  for (let k = 0; k < numIters; k++) {
    const s = k % 2;
    const slot: 'Ping' | 'Pong' = s === 0 ? 'Ping' : 'Pong';
    const iterEventBySymbol = new Map<string, RawPipelineEvent>();

    for (const tpl of logicalTemplates) {
      const trackIdx = resolveTrackIdx(tpl.coreId, tpl.pipe);
      const activity = instructionActivity(tpl.coreId, tpl.pipe, tpl.opSymbol, s, tpl);
      const { tag, version } = buildTagAndVersion(tpl.opSymbol, tpl.pipe, activity.stream, tpl.coreId, k, true);
      const start = stepCursor;
      const end = stepCursor + 2.0;
      stepCursor += 2.2;

      const ev: RawPipelineEvent = {
        id: nextId++,
        trackIdx,
        pipe: tpl.pipe,
        ...activity,
        name: `${tpl.opSymbol}_${k}`,
        tag,
        opText: tpl.opText ? `${tpl.opText} · k=${k}` : undefined,
        iterId: k,
        slot,
        version,
        irLine: tpl.irLine,
        cycleStart: start * 10,
        cycleEnd: end * 10,
        stepStart: start,
        stepEnd: end,
        stallDur: 0,
        stallReason: null,
        pc: tpl.pc,
        mnemonic: tpl.opSymbol.toLowerCase(),
        microOpCount: 1,
        stallAttribution: 'none',
      };
      rawEvents.push(ev);
      iterEventBySymbol.set(tpl.opSymbol, ev);
    }

    // Only the built-in schedule defines these named synchronization pairs.
    if (!example) continue;
    const link = (fromSym: string, toSym: string, syncType: SyncEdge['syncType'], label: string) => {
      const a = iterEventBySymbol.get(fromSym);
      const b = iterEventBySymbol.get(toSym);
      if (a && b) edges.push({ fromEventId: a.id, toEventId: b.id, syncType, label });
    };
    link('LD_GM_A', 'L0A', 'EVENT_FLAG', 'L1_A');
    link('LD_GM_B', 'L0B', 'EVENT_FLAG', 'L1_B');
    link('L0A', 'MMAD_F16', 'EVENT_FLAG', 'L0_RDY');
    link('MMAD_F16', 'FIXP', 'EVENT_FLAG', 'L0C_RDY');
    link('FIXP', 'LD_UB0', 'CROSS_CORE', 'AIC→AIV0');
    link('FIXP', 'LD_UB1', 'CROSS_CORE', 'AIC→AIV1');
    link('LD_UB0', 'VEXP_VMUL', 'EVENT_FLAG', 'UB0_IN');
    link('VEXP_VMUL', 'ST_OUT0', 'EVENT_FLAG', 'UB0_OUT');
    link('LD_UB1', 'VEXP_VMUL1', 'EVENT_FLAG', 'UB1_IN');
    link('VEXP_VMUL1', 'ST_OUT1', 'EVENT_FLAG', 'UB1_OUT');
  }

  return { rawEvents, edges };
}

/**
 * Deterministic CANN Reconstruction Engine:
 * Converts minimal CANN raw artifacts (msprof simulator trace + optional compiler dump + optional PMU summary)
 * into complete timeline events, FIFO-reconstructed sync DAG, heuristic stall attributions, and provenance audit.
 */
export function deriveFromCannArtifacts(
  bundle: CannArtifactBundle,
  options: { foldMicroOps: boolean }
): CannDerivationResult {
  const compiler = bundle.compilerDump;
  const hasCycleTimeline = bundle.simTrace.length > 0;
  const hasIrMapping = Boolean(compiler?.irTextLines?.length && compiler.pcToIrMap?.length);
  const hasStaticMemoryPlan = Boolean(compiler?.memoryPlan?.length);
  const hasOnChipPmu = Boolean(bundle.onChipPmu);
  const timestampOnly = hasCycleTimeline && bundle.simTrace.every(rec => rec.timestampOnly);

  const irLines: IRLine[] = tokenizeIrLines(compiler?.irTextLines ?? []);
  const bufferPlanMap = new Map<string, CannStaticBufferPlan>(
    (compiler?.memoryPlan ?? []).map((p) => [p.bufId, p])
  );

  const pcLookup = new Map<string, CannPcIrBinding>();
  for (const b of compiler?.pcToIrMap ?? []) {
    pcLookup.set(`${b.coreId}:${b.pc.toLowerCase()}`, b);
  }

  const warnings: string[] = [];
  if (timestampOnly) {
    warnings.push('指令日志仅采集时间点，泳道标记的位置表示记录周期，执行结束时间和时长未采集。');
  }
  if (bundle.captureSource?.cycleOrigin != null) {
    warnings.push(`采集周期原点：${bundle.captureSource.cycleOrigin} cyc。各子核保留相对时差。`);
  }
  if (bundle.captureSource?.dataLoss) warnings.push('InstrTimeline 报告通道丢数，泳道显示已记录的指令区间。');
  if (!hasCycleTimeline) {
    warnings.push('真机 msprof op 无逐指令时间戳：时间轴自动切换为静态 IR 步进序，芯片热力图由板端 PMU Counter 直接驱动。');
  }
  if (!hasIrMapping) {
    warnings.push('未检测到编译期 -g 行号映射表：已降级为原始 PC + ISA 微指令视图，IR 双向联动暂不可用。');
  }
  if (!hasStaticMemoryPlan) {
    warnings.push('未检测到编译期 PlanMemory 静态地址表：2D 地址×时间布局与精确张量地址已降级为提示态。');
  }

  // Case A: On-Chip PMU mode (no raw simulator trace)
  if (!hasCycleTimeline) {
    const { rawEvents, edges } = buildStaticEventsFromCompiler(bundle, compiler?.pcToIrMap ?? []);
    const capabilities: DerivationCapabilities = {
      hasCycleTimeline: false,
      hasIrMapping,
      hasStaticMemoryPlan,
      hasSpillTags: false,
      hasOnChipPmu,
    };
    const audit: DerivationAudit = {
      profileId: bundle.id,
      collectionMode: bundle.collectionMode,
      rawMicroOpCount: 0,
      syncInstructionCount: 0,
      foldedEventCount: rawEvents.length,
      microOpFoldingRatio: 1,
      inferredIterations: bundle.id === 'custom' ? 0 : rawEvents.reduce((n, e) => Math.max(n, e.iterId + 1), 0),
      pairedIntraCoreEdges: edges.filter((e) => e.syncType === 'EVENT_FLAG').length,
      pairedCrossCoreEdges: edges.filter((e) => e.syncType === 'CROSS_CORE').length,
      attributedWaitStalls: 0,
      attributedBandwidthStalls: 0,
      derivedAllocations: rawEvents.filter((e) => getBufferMemory(e.dstBuf, bufferPlanMap)).length,
      taggedSpills: 0,
      capabilities,
      warnings,
    };
    return {
      bundle,
      rawEvents,
      edges,
      irLines,
      bufferPlanMap,
      audit,
      provenance: buildProvenanceRows(capabilities, options.foldMicroOps, bundle),
    };
  }

  // Case B: CAModel `msprof op simulator` raw trace reconstruction
  const sortedTrace = [...bundle.simTrace].sort(
    (a, b) => a.startCycle - b.startCycle || a.seq - b.seq
  );

  // Track occurrence counts per (coreId, pc) to derive iterId automatically
  const pcOccurrence = new Map<string, number>();

  // FIFO queues for hardware sync pairing
  interface PendingSetEntry {
    producerEventId: number;
    producerEvent: RawPipelineEvent;
    label: string;
    setCycle: number;
  }
  const intraSetQueues = new Map<string, PendingSetEntry[]>();
  const crossCoreQueues = new Map<string, PendingSetEntry[]>(); // key: `${targetCore}:${flagId}`

  interface PendingWaitBinding {
    fromEventId: number;
    fromEvent: RawPipelineEvent;
    syncType: SyncEdge['syncType'];
    label: string;
    waitCycle: number;
    waitStartCycle: number;
  }
  const pendingWaitForPipe = new Map<string, PendingWaitBinding[]>(); // key: `${coreId}:${pipe}`
  const pendingCrossCoreForLoad = new Map<string, PendingWaitBinding[]>(); // key: `${coreId}`
  const lastEventOnPipe = new Map<string, RawPipelineEvent>(); // key: `${coreId}:${pipe}`

  // Pre-scan fold buckets when foldMicroOps is enabled
  const rawEvents: RawPipelineEvent[] = [];
  const edges: SyncEdge[] = [];
  let nextEventId = 1;
  let stepCursor = 1;
  let syncInstructionCount = 0;
  const capturedFlags: { rec: CannSimTraceRecord; ev: RawPipelineEvent }[] = [];
  let attributedWaitStalls = 0;
  let taggedSpills = 0;

  const canFoldWithPrev = (
    prev: RawPipelineEvent | undefined,
    rec: CannSimTraceRecord,
    binding: CannPcIrBinding | undefined,
    iterId: number,
    trackIdx: number
  ): boolean => {
    if (rec.timestampOnly || prev?.timestampOnly || rec.operandAddresses || rec.memoryOperands || prev?.memoryOperands || rec.localAccessHints?.length || prev?.localAccessHints?.length || rec.gmAccess || prev?.gmAccess || rec.gmOperandName || prev?.gmOperandName || !options.foldMicroOps || !prev || !binding) return false;
    if (prev.trackIdx !== trackIdx) return false;
    if (prev.syncInstruction || CONTROL_OPERATIONS.get(rec.mnemonic.toUpperCase()) !== prev.controlOperation) return false;
    if (prev.irLine !== binding.irLine) return false;
    if (prev.iterId !== iterId) return false;
    if ((prev.spillRole ?? null) !== (binding.spillRole ?? null)) return false;
    // Must be temporally contiguous (within a few cycles)
    if (rec.startCycle - prev.cycleEnd > 12) return false;
    return true;
  };

  const siteHints = new Map<LocalOperandAddress[], NonNullable<RawPipelineEvent['localAccessHints']>>();
  const resolvedSites = new Map<LocalOperandAddress[], ReturnType<typeof resolveLocalRanges>>();
  const scheduleFor = vfSchedules(bundle);
  for (const original of sortedTrace) {
    let rec = original;
    // Older board exports contain the flag opcode and its interval, but no sync metadata.
    if (bundle.collectionMode === 'board_instr' && !rec.syncOp) {
      const flag = /^(SET|WAIT)_(FLAGI?|INTRA_BLOCK)(?:_V)?$/.exec(rec.mnemonic);
      if (flag) {
        const kind: CannSyncOpMeta['kind'] = flag[2] === 'INTRA_BLOCK'
          ? flag[1] === 'SET' ? 'sync_block_set' : 'sync_block_wait'
          : flag[1] === 'SET' ? 'set_flag' : 'wait_flag';
        rec = {...rec, syncOp: {kind, rawDetail: rec.mnemonic}};
      }
    }
    const corePipeKey = `${rec.coreId}:${rec.pipe}`;
    const binding = pcLookup.get(`${rec.coreId}:${rec.pc.toLowerCase()}`);

    // 1. Handle pure hardware sync instructions (`set_flag`, `wait_flag`, `sync_block_set`)
    if (rec.syncOp) {
      syncInstructionCount++;
      const sOp = rec.syncOp;
      if (sOp.rawDetail !== undefined) {
        const flag = sOp.flagId ?? (sOp.eventId == null ? '' : `EVENT_${sOp.eventId}`);
        const wait = sOp.kind === 'wait_flag' || sOp.kind === 'sync_block_wait';
        const duration = rec.endCycle - rec.startCycle;
        const stall = rec.realStallCycles;
        const measured = wait && typeof stall === 'number' && Number.isSafeInteger(stall) && stall >= 0 && stall <= duration ? stall : undefined;
        if (measured) attributedWaitStalls++;
        const ev: RawPipelineEvent = {
          id: nextEventId++, trackIdx: resolveTrackIdx(rec.coreId, rec.pipe), pipe: rec.pipe,
          syncInstruction: true, stream: 'Scalar', name: [rec.mnemonic, flag].filter(Boolean).join(' '),
          tag: [wait ? 'WAIT' : 'SET', sOp.flagId?.replace('FLAG_', '') ?? sOp.eventId].filter(x => x != null).join(' '),
          version: flag || '标志编号未知', iterId: 0, slot: 'Ping', irLine: binding?.irLine ?? 0,
          cycleStart: rec.startCycle, cycleEnd: rec.endCycle, stepStart: stepCursor, stepEnd: stepCursor + 2,
          timestampOnly: rec.timestampOnly,
          pc: rec.pc, mnemonic: rec.mnemonic, rawSeqRange: [rec.seq, rec.seq], microOpCount: 1,
          routes: [], opText: sOp.rawDetail, traceLane: rec.traceLane, stallDur: measured ?? 0,
          waitDurationCycles: wait && !rec.timestampOnly ? duration : undefined, realStallCycles: measured,
          stallAttribution: measured !== undefined ? 'hardware_counter' : 'none',
          stallReason: measured ? `硬件停顿 ${measured} cyc · ${flag}` : null,
        };
        stepCursor += 2.2;
        rawEvents.push(ev);
        capturedFlags.push({ rec, ev });
        continue;
      }

      if (sOp.kind === 'set_flag' && sOp.srcPipe && sOp.dstPipe) {
        const prod = lastEventOnPipe.get(`${rec.coreId}:${sOp.srcPipe}`);
        if (prod) {
          const qKey = `${rec.coreId}:${sOp.srcPipe}->${sOp.dstPipe}:${sOp.eventId ?? 0}`;
          const list = intraSetQueues.get(qKey) ?? [];
          const label = prod.dstBuf
            ? prod.dstBuf.replace(/\/\d$/, '').replace('/', '_').toUpperCase()
            : `EVT_${sOp.eventId ?? 0}`;
          list.push({
            producerEventId: prod.id,
            producerEvent: prod,
            label,
            setCycle: rec.endCycle,
          });
          intraSetQueues.set(qKey, list);
        }
        continue;
      }

      if (sOp.kind === 'wait_flag' && sOp.srcPipe && sOp.dstPipe) {
        const qKey = `${rec.coreId}:${sOp.srcPipe}->${sOp.dstPipe}:${sOp.eventId ?? 0}`;
        const list = intraSetQueues.get(qKey);
        const matched = list && list.length > 0 ? list.shift() : undefined;
        if (matched) {
          const dstKey = `${rec.coreId}:${sOp.dstPipe}`;
          const waitList = pendingWaitForPipe.get(dstKey) ?? [];
          waitList.push({
            fromEventId: matched.producerEventId,
            fromEvent: matched.producerEvent,
            syncType: 'EVENT_FLAG',
            label: matched.label,
            waitCycle: rec.waitCycle,
            waitStartCycle: rec.startCycle,
          });
          pendingWaitForPipe.set(dstKey, waitList);
        }
        continue;
      }

      if (sOp.kind === 'sync_block_set') {
        const prod =
          lastEventOnPipe.get(`${rec.coreId}:FixP`) ?? lastEventOnPipe.get(`${rec.coreId}:Cube`);
        if (prod) {
          const flagId = sOp.flagId ?? 'FLAG_0';
          for (const targetCore of ['AIV-0', 'AIV-1'] as const) {
            const qKey = `${targetCore}:${flagId}`;
            const list = crossCoreQueues.get(qKey) ?? [];
            list.push({
              producerEventId: prod.id,
              producerEvent: prod,
              label: `AIC→${targetCore.replace('-', '')}`,
              setCycle: rec.endCycle,
            });
            crossCoreQueues.set(qKey, list);
          }
        }
        continue;
      }

      // `sync_block_wait` is rendered on AIV Scalar track AND queues cross-core edge for the AIV MTE2 load
      if (sOp.kind === 'sync_block_wait') {
        const pcKey = `${rec.coreId}:${rec.pc.toLowerCase()}`;
        const iterId = pcOccurrence.get(pcKey) ?? 0;
        pcOccurrence.set(pcKey, iterId + 1);
        const slotIdx = iterId % 2;
        const slot: 'Ping' | 'Pong' = slotIdx === 0 ? 'Ping' : 'Pong';
        const trackIdx = resolveTrackIdx(rec.coreId, rec.pipe);
        const flagId = sOp.flagId ?? 'FLAG_0';
        const qKey = `${rec.coreId}:${flagId}`;
        const list = crossCoreQueues.get(qKey);
        const matched = list && list.length > 0 ? list.shift() : undefined;

        const waitReason =
          rec.waitCycle > 0
            ? matched
              ? `推算: 跨核等待 ${matched.producerEvent.name} 触发 ${flagId} (+${rec.waitCycle} cyc)`
              : `实测: CROSS_CORE Wait(${flagId}) (+${rec.waitCycle} cyc)`
            : null;
        if (rec.waitCycle > 0) attributedWaitStalls++;

        const evWait: RawPipelineEvent = {
          id: nextEventId++,
          trackIdx,
          pipe: 'Scalar',
          stream: 'Scalar',
          name: hasIrMapping ? `${binding?.opSymbol ?? 'WAIT'}_${iterId}` : `wait_flag_dev#${iterId}`,
          tag: rec.coreId === 'AIV-0' ? 'W0' : 'W1',
          iterId,
          slot,
          version: `sync@${iterId}`,
          irLine: binding?.irLine ?? 0,
          cycleStart: rec.startCycle,
          cycleEnd: rec.endCycle,
          stepStart: stepCursor,
          stepEnd: stepCursor + 2.0,
          stallDur: rec.waitCycle,
          stallReason: waitReason,
          pc: rec.pc,
          mnemonic: rec.mnemonic,
          microOpCount: 1,
          rawSeqRange: [rec.seq, rec.seq],
          stallAttribution:
            rec.waitCycle > 0 ? (matched ? 'measured_wait_paired' : 'raw_wait') : 'none',
        };
        stepCursor += 2.2;
        rawEvents.push(evWait);
        lastEventOnPipe.set(corePipeKey, evWait);

        if (matched) {
          const loadWaits = pendingCrossCoreForLoad.get(rec.coreId) ?? [];
          loadWaits.push({
            fromEventId: matched.producerEventId,
            fromEvent: matched.producerEvent,
            syncType: 'CROSS_CORE',
            label: matched.label,
            waitCycle: 0,
            waitStartCycle: rec.startCycle,
          });
          pendingCrossCoreForLoad.set(rec.coreId, loadWaits);
        }
        continue;
      }
    }

    // 2. Non-sync execution / DMA instruction
    const pcKey = `${rec.coreId}:${rec.pc.toLowerCase()}`;
    const iterId = pcOccurrence.get(pcKey) ?? 0;
    pcOccurrence.set(pcKey, iterId + 1);
    const slotIdx = iterId % 2;
    const slot: 'Ping' | 'Pong' = slotIdx === 0 ? 'Ping' : 'Pong';
    const trackIdx = resolveTrackIdx(rec.coreId, rec.pipe);

    // Check if this micro-op folds into the previous logical IR event on the same pipe
    const prevOnPipe = lastEventOnPipe.get(corePipeKey);
    if (canFoldWithPrev(prevOnPipe, rec, binding, iterId, trackIdx) && prevOnPipe) {
      prevOnPipe.cycleEnd = Math.max(prevOnPipe.cycleEnd, rec.endCycle);
      prevOnPipe.microOpCount = (prevOnPipe.microOpCount ?? 1) + 1;
      if (prevOnPipe.rawSeqRange) {
        (prevOnPipe.foldedSequences ??= [prevOnPipe.rawSeqRange[0]]).push(rec.seq);
        prevOnPipe.rawSeqRange = [prevOnPipe.rawSeqRange[0], rec.seq];
      }
      if (prevOnPipe.mnemonic && !prevOnPipe.mnemonic.includes(rec.mnemonic)) {
        prevOnPipe.mnemonic = `${prevOnPipe.mnemonic}+${rec.mnemonic}`;
      }
      continue;
    }

    let hints = rec.localAccessHints;
    let resolved;
    const site = rec.operandAddresses ?? compiler?.operandAddressesByPc?.[rec.coreId]?.[rec.pc]
      ?? (binding && compiler?.operandAddresses?.[rec.coreId]?.[binding.irLine]);
    if (site?.length) {
      if (!siteHints.has(site)) siteHints.set(site, site.map(({mem, direction, buffer, starts, accessBytes, burstCount, strideBytes, baseBytes, sizeBytes, scopeFootprint, addressEvidence}) => ({
        mem, direction, buffer, accessBytes, burstCount, strideBytes, addressEvidence, scopeFootprint: rec.mnemonic === 'VF' || scopeFootprint,
        allocation: starts?.length ? undefined : {start: baseBytes, bytes: sizeBytes},
        offsetBytes: starts?.length === 1 ? starts[0] : undefined,
        candidateOffsetsBytes: starts && starts.length > 1 ? starts : undefined,
      })));
      hints = siteHints.get(site);
      if (!resolvedSites.has(site)) resolvedSites.set(site, resolveLocalRanges(hints!, bufferPlanMap));
      resolved = resolvedSites.get(site);
    } else if (rec.mnemonic === 'VF' && hints) {
      hints = hints.map(h => ({...h, scopeFootprint: true}));
    }
    const activity = instructionActivity(rec.coreId, rec.pipe, rec.mnemonic, slotIdx, binding, site ? {...rec, localAccessHints: hints} : rec, bufferPlanMap);
    const schedule = scheduleFor && binding && site && rec.mnemonic === 'VF' && !rec.timestampOnly
      ? scheduleFor(binding, site) : undefined;
    if (schedule && resolved) resolved = {...resolved, localRanges: [
      ...resolved.localRanges.filter(r => r.direction !== 'write' || !schedule.buffers.has(r.bufId)), ...schedule.ranges,
    ]};
    const opSymbol = binding?.opSymbol ?? rec.mnemonic;
    const { tag, version } = buildTagAndVersion(
      opSymbol,
      rec.pipe,
      activity.stream,
      rec.coreId,
      iterId,
      hasIrMapping
    );

    // Attach any pending intra-core wait_flag bound to this pipe
    let cycleStart = rec.startCycle;
    let stallDur = rec.waitCycle;
    let stallReason: string | null = null;
    let stallAttribution: RawPipelineEvent['stallAttribution'] = 'none';

    const pendingWaits = pendingWaitForPipe.get(corePipeKey);
    const attachedWaits: PendingWaitBinding[] = [];
    if (pendingWaits && pendingWaits.length > 0 && !activity.spillRole) {
      while (pendingWaits.length > 0) {
        attachedWaits.push(pendingWaits.shift()!);
      }
      for (const w of attachedWaits) {
        if (w.waitCycle > 0) {
          cycleStart = Math.min(cycleStart, w.waitStartCycle);
          stallDur += w.waitCycle;
          const waitTarget = w.fromEvent.dstBuf
            ? `${w.fromEvent.dstBuf} (${w.fromEvent.name})`
            : `${w.fromEvent.name}`;
          stallReason = `推算: 等待 ${waitTarget} 就绪 (+${w.waitCycle} cyc)`;
          stallAttribution = 'measured_wait_paired';
          attributedWaitStalls++;
        }
      }
    }

    if (activity.spillRole) taggedSpills++;

    const ev: RawPipelineEvent = {
      ...activity,
      timestampOnly: rec.timestampOnly,
      gmOperandName: rec.gmOperandName,
      ...resolved,
      ...(schedule && {vfWrites:schedule.runs,
        memoryInference:'VF 写入按同构建实采地址与内层循环顺序推算。区间内各次访存使用等时权重，轮转地址有歧义时保留候选槽。'}),
      traceLane: rec.traceLane,
      id: nextEventId++,
      trackIdx,
      pipe: rec.pipe,
      name: hasIrMapping
        ? `${opSymbol}_${iterId}`
        : `${rec.mnemonic}@${rec.pc}#${iterId}`,
      tag: activity.controlOperation ? rec.mnemonic : activity.spillRole === 'spill_out'
        ? `SPL@${iterId}`
        : activity.spillRole === 'reload'
          ? `RLD@${iterId}`
          : tag,
      opText: binding?.opText ? `${binding.opText} · k=${iterId}` : undefined,
      iterId,
      slot,
      version,
      irLine: binding?.irLine ?? 0,
      cycleStart,
      cycleEnd: rec.endCycle,
      stepStart: stepCursor,
      stepEnd: stepCursor + 2.0,
      stallDur,
      stallReason,
      pc: rec.pc,
      mnemonic: rec.mnemonic,
      microOpCount: 1,
      rawSeqRange: [rec.seq, rec.seq],
      stallAttribution,
    };

    stepCursor += 2.2;
    rawEvents.push(ev);
    if (!activity.spillRole) {
      lastEventOnPipe.set(corePipeKey, ev);
    }

    // Emit FIFO-paired intra-core edges
    for (const w of attachedWaits) {
      edges.push({
        fromEventId: w.fromEventId,
        toEventId: ev.id,
        syncType: w.syncType,
        label: w.label,
      });
    }

    // Emit FIFO-paired cross-core edge on the AIV MTE2 consumer load
    if (rec.pipe === 'MTE2' && activity.routes.length && (rec.coreId === 'AIV-0' || rec.coreId === 'AIV-1') && !activity.spillRole) {
      const ccList = pendingCrossCoreForLoad.get(rec.coreId);
      if (ccList && ccList.length > 0) {
        const cc = ccList.shift()!;
        edges.push({
          fromEventId: cc.fromEventId,
          toEventId: ev.id,
          syncType: 'CROSS_CORE',
          label: cc.label,
        });
      }
    }
  }

  // A wait can issue before its sender. Match completed flags in FIFO order per directed channel.
  if (capturedFlags.length) {
    const queues = new Map<string, RawPipelineEvent[]>();
    const isWait = (rec: CannSimTraceRecord) =>
      rec.syncOp!.kind === 'wait_flag' || rec.syncOp!.kind === 'sync_block_wait';
    capturedFlags.sort((a, b) => a.rec.endCycle - b.rec.endCycle ||
      Number(isWait(a.rec)) - Number(isWait(b.rec)) || a.rec.seq - b.rec.seq);
    for (const {rec, ev} of capturedFlags) {
      const op = rec.syncOp!;
      const wait = isWait(rec);
      const cross = op.kind === 'sync_block_wait' || op.kind === 'sync_block_set';
      if (cross ? !op.flagId : !op.srcPipe || !op.dstPipe || op.eventId == null) continue;
      const peers = cross ? op.peerCores ?? [] : [rec.coreId];
      for (const peer of peers) {
        const label = cross ? op.flagId! : `${op.srcPipe}→${op.dstPipe} EVENT_${op.eventId}`;
        const channel = wait ? `${peer}>${rec.coreId}:${label}` : `${rec.coreId}>${peer}:${label}`;
        if (!wait) {
          const queue = queues.get(channel) ?? [];
          queue.push(ev);
          queues.set(channel, queue);
          continue;
        }
        const sender = queues.get(channel)?.shift();
        if (!sender) continue;
        edges.push({fromEventId: sender.id, toEventId: ev.id, syncType: cross ? 'CROSS_CORE' : 'EVENT_FLAG',
          label: cross ? `${peer}→${rec.coreId} ${label}` : label, toWaitEnd: true});
      }
    }
    // The step view serializes completions, including waits which issued early.
    const waits = new Set(capturedFlags.filter(f => isWait(f.rec)).map(f => f.ev.id));
    [...rawEvents].sort((a, b) => a.cycleEnd - b.cycleEnd ||
      Number(waits.has(a.id)) - Number(waits.has(b.id)) || a.id - b.id).forEach((ev, i) => {
      ev.stepStart = 1 + i * 2.2;
      ev.stepEnd = ev.stepStart + 2;
    });
  }

  // Pass 4B: Heuristic Bandwidth / HBM Congestion Attribution for DMA events without wait_flag stalls
  // Compare each MTE2/MTE3 event's actual duration against the per-(trackIdx, pc) median baseline.
  const dmaDurationsByKey = new Map<string, number[]>();
  for (const ev of rawEvents) {
    if (ev.routes?.length && (ev.pipe === 'MTE2' || ev.pipe === 'MTE3') && ev.stallDur === 0 && !ev.spillRole) {
      const key = `${ev.trackIdx}:${ev.pc ?? ev.name}`;
      const arr = dmaDurationsByKey.get(key) ?? [];
      arr.push(ev.cycleEnd - ev.cycleStart);
      dmaDurationsByKey.set(key, arr);
    }
  }

  let attributedBandwidthStalls = 0;
  for (const ev of rawEvents) {
    if (ev.routes?.length && (ev.pipe === 'MTE2' || ev.pipe === 'MTE3') && ev.stallDur === 0 && !ev.spillRole) {
      const key = `${ev.trackIdx}:${ev.pc ?? ev.name}`;
      const durs = dmaDurationsByKey.get(key);
      if (!durs || durs.length < 3) continue;
      const base = median(durs);
      const actual = ev.cycleEnd - ev.cycleStart;
      if (base > 4 && actual > base * 1.35) {
        const excess = Math.round(actual - base);
        const ratio = (actual / base).toFixed(1);
        ev.stallDur = excess;
        ev.stallReason = `推算: HBM_JITTER 访存拥塞 (耗时 ${Math.round(actual)} cyc, 超基线 ${ratio}×, +${excess} cyc)`;
        ev.stallAttribution = 'heuristic_bandwidth';
        attributedBandwidthStalls++;
      }
    }
  }

  const maxIter = rawEvents.reduce((m, e) => Math.max(m, e.iterId), -1);
  const capabilities: DerivationCapabilities = {
    hasCycleTimeline,
    timestampOnly,
    hasIrMapping,
    hasStaticMemoryPlan,
    hasSpillTags: taggedSpills > 0,
    hasOnChipPmu,
  };

  const nonSyncRawCount = bundle.simTrace.length - syncInstructionCount + capturedFlags.length;
  const audit: DerivationAudit = {
    profileId: bundle.id,
    collectionMode: bundle.collectionMode,
    rawMicroOpCount: bundle.simTrace.length,
    syncInstructionCount,
    foldedEventCount: rawEvents.length,
    microOpFoldingRatio:
      rawEvents.length > 0 ? Math.round((nonSyncRawCount / rawEvents.length) * 100) / 100 : 1,
    inferredIterations: maxIter + 1,
    pairedIntraCoreEdges: edges.filter((e) => e.syncType === 'EVENT_FLAG').length,
    pairedCrossCoreEdges: edges.filter((e) => e.syncType === 'CROSS_CORE').length,
    attributedWaitStalls,
    attributedBandwidthStalls,
    derivedAllocations: hasStaticMemoryPlan
      ? rawEvents.filter((e) => getBufferMemory(e.dstBuf, bufferPlanMap)).length
      : 0,
    taggedSpills: Math.floor(taggedSpills / 2),
    capabilities,
    warnings,
  };

  return {
    bundle,
    rawEvents,
    edges,
    irLines,
    bufferPlanMap,
    audit,
    provenance: buildProvenanceRows(capabilities, options.foldMicroOps, bundle),
  };
}

function buildProvenanceRows(
  cap: DerivationCapabilities,
  foldMicroOps: boolean,
  bundle: CannArtifactBundle
): ProvenanceRow[] {
  const boardInstructions = bundle.collectionMode === 'board_instr';
  const nativeMlir = boardInstructions && bundle.compilerDump?.codeKind === 'mlir';
  const memoryMethod = bundle.compilerDump?.memorySource?.method;
  const staticImport = !cap.hasCycleTimeline && bundle.id === 'custom';
  return [
    {
      field: cap.timestampOnly ? '指令记录周期' : '指令起止周期 (Start / End Cycle)',
      origin: cap.hasCycleTimeline ? 'measured' : 'unavailable',
      source: boardInstructions ? '真机 msprof op InstrTimeline' : cap.timestampOnly ? 'CAModel instr_log.dump' : cap.hasCycleTimeline ? 'msprof op simulator (trace.json)' : '真机 PMU 无逐指令时间戳',
      method: cap.timestampOnly ? '各子核按同一原点对齐，仅记录指令出现时刻' : cap.hasCycleTimeline
        ? foldMicroOps
          ? '按 (IR行号, 迭代) 折叠同源微指令区间'
          : '直接展开底层微指令 PC 周期'
        : '自动降级为编译期静态 IR 步进序',
    },
    {
      field: '循环迭代 iterId 与 Ping/Pong 槽位',
      origin: staticImport ? 'unavailable' : 'derived',
      source: cap.hasCycleTimeline ? '指令 Trace' : staticImport ? '编译期指令表' : '内置样例',
      method: cap.hasCycleTimeline ? '按同一 PC 在时间轴出现次数自动计数，依奇偶或偏移反推槽位'
        : staticImport ? '每个静态操作显示一次，运行时迭代次数未知' : '按内置样例的迭代顺序展示',
    },
    {
      field: '核内 / 跨核同步依赖边 (SyncEdge)',
      origin: staticImport ? 'unavailable' : 'derived',
      source: cap.hasCycleTimeline ? '原始 set_flag / wait_flag 指令流' : staticImport ? '缺少运行时同步记录' : '内置样例',
      method: cap.hasCycleTimeline
        ? '按 (Core, SrcPipe, DstPipe, EventID/FlagID) 做 FIFO 队列自动配对'
        : staticImport ? '仅有 PC 映射时无法配对同步指令' : '按内置样例的同步关系展示',
    },
    {
      field: '停顿归因 (Stall Reason)',
      origin: cap.hasCycleTimeline ? 'derived' : cap.hasOnChipPmu ? 'measured' : 'unavailable',
      source: cap.hasCycleTimeline ? 'waitCycle + DMA 耗时基线' : '板端 PMU Stall Ratio',
      method: cap.hasCycleTimeline
        ? 'Wait 停顿回溯上游配对 Producer；MTE 慢搬运按中位数基线 >1.35× 启发式判定 HBM 拥塞'
        : '直接展示板端 PMU 采集的 Pipe 停顿占比',
    },
    {
      field: '总线路由 (routes) 与数据血缘',
      origin: 'derived',
      source: '芯片拓扑静态规则表',
      method: '按 (Core, Pipe, 源/目的存储层级) 查表映射总线，遍历读写与同步图串联血缘',
    },
    {
      field: nativeMlir ? 'PTO MLIR 与 TileLang 源码联动' : boardInstructions ? '设备汇编与 TileLang 源码联动' : 'HIVM / PTO IR 源码双向联动',
      origin: cap.hasIrMapping ? 'compiler' : 'unavailable',
      source: nativeMlir ? 'PTOAS 编译输入、设备 ELF 和 TIR 源位置' : cap.hasIrMapping ? boardInstructions ? 'BiSheng ELF / DWARF' : 'BiShengIR -g (PC → IR 行号表)' : '缺少 -g 调试符号',
      method: nativeMlir ? '以离线单点替换核对 PC 和 MLIR，再由 TIR 源位置关联 Python' : boardInstructions ? '按子核和 PC 定位汇编，再按 DWARF 行号定位 Python 源文件' :
        cap.hasIrMapping ? '通过 PC 查表关联 IR 源码行并实时投影执行状态' : '降级为原始 PC 与 ISA 助记符展示',
    },
    {
      field: '2D 地址×时间、碎片空洞与水位曲线',
      origin: cap.hasStaticMemoryPlan ? 'derived' : 'unavailable',
      source: cap.hasStaticMemoryPlan ? memoryMethod ? '导入的地址段 + Trace 时间戳' : '编译期 PlanMemory 静态偏移 + Trace 时间戳' : '缺少片上地址段',
      method: cap.hasStaticMemoryPlan
        ? memoryMethod ?? '合成 [offset, size] × [birth, death]，2D 扫描线计算空洞/冲突/6 路水位'
        : '需导入编译期 PlanMemory 静态表以重建地址视图',
    },
    {
      field: 'Spill / Reload 换出重载弧线',
      origin: cap.hasSpillTags ? 'compiler' : 'unavailable',
      source: cap.hasSpillTags ? '编译器 Spill Pass 属性标记' : '无显式 Spill 标记',
      method: cap.hasSpillTags
        ? '配对带 spill_out / reload 标记的 MTE3 与 MTE2 指令'
        : '纯硬件 Trace 无法区分普通写回与溢出，不伪造弧线',
    },
    {
      field: '窗口热力图与带宽 (GB/s)',
      origin: cap.hasOnChipPmu ? 'measured' : 'derived',
      source: cap.hasOnChipPmu ? '真机 msprof op (PipeUtilization / Memory)' : 'Trace 占空比 + IR 搬运字节',
      method: cap.hasOnChipPmu
        ? '展示板端计数器记录的占比。由搬运字节数和 Block 周期换算的带宽标为推算'
        : bundle.freqGHz
          ? `时间区间合并求利用率，按搬运字节、净执行周期及 ${bundle.freqGHz} GHz 换算带宽`
          : '时间区间合并求利用率。缺少时钟频率，带宽无法换算',
    },
  ];
}
