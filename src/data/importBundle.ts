import type { CannArtifactBundle, LocalOperandAddress } from '../types/cann';
import { resolveHardwareProfile } from './hardwareProfiles';
import { validFrequency } from '../engine/TimeDisplay';
import { relocateLegacyVf, validVfCapture } from '../engine/VfAccessCapture';

export interface CapturePackage {
  label: string;
  stages: { id: string; profile: CannArtifactBundle }[];
}

export function importCapture(input: unknown, fallbackSoc: string): CapturePackage {
  if (!input || typeof input !== 'object' || !('stages' in input)) {
    const profile = importBundle(input, fallbackSoc);
    return { label: profile.label, stages: [{ id: profile.kernelName, profile }] };
  }
  if (!Array.isArray(input.stages) || !input.stages.length) throw new Error('数据包至少需要包含一个函数。');
  const seen = new Set<string>();
  const stages = input.stages.map((stage, index) => {
    if (typeof stage?.id !== 'string' || !stage.id.trim() || seen.has(stage.id)) {
      throw new Error(`第 ${index + 1} 个函数的标识缺失或重复。`);
    }
    seen.add(stage.id);
    try {
      return { id: stage.id as string, profile: importBundle(stage.profile, fallbackSoc) };
    } catch (error) {
      throw new Error(`${stage.id}：${error instanceof Error ? error.message : '采集数据无效'}`);
    }
  });
  const label = 'label' in input && typeof input.label === 'string' && input.label.trim() ? input.label : '算子采集包';
  return { label, stages };
}

export function importBundle(input: unknown, fallbackSoc: string): CannArtifactBundle {
  const parsed = input as Partial<CannArtifactBundle> & {
    addressReplay?: CannArtifactBundle;
    vfSource?: {irTextLines: string[]};
  };
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('JSON 根节点必须是对象。');
  }
  if (parsed.addressReplay !== undefined) {
    const replay = parsed.addressReplay;
    if (!replay || typeof replay !== 'object' || 'addressReplay' in replay || !replay.simTrace?.length ||
        replay.kernelName !== parsed.kernelName || replay.socVersion !== parsed.socVersion) {
      throw new Error('地址实采回放的内核或设备不匹配。');
    }
    return importBundle({...replay, ...(!replay.vfAccessCapture && parsed.vfAccessCapture && {
      vfAccessCapture: parsed.vfAccessCapture, vfSource: parsed.compilerDump,
    })}, fallbackSoc);
  }
  if (parsed.simTrace != null && !Array.isArray(parsed.simTrace)) throw new Error('simTrace 应为指令数组。');
  const simTrace = parsed.simTrace ?? [];
  for (const [i, row] of simTrace.entries()) {
    if (!row || typeof row.pc !== 'string' || typeof row.mnemonic !== 'string' ||
        !Number.isFinite(row.startCycle) || !Number.isFinite(row.endCycle) || row.endCycle < row.startCycle) {
      throw new Error(`simTrace 第 ${i + 1} 条指令的 PC、助记符或起止周期无效。`);
    }
    if (row.memoryOperands && [row.memoryOperands.reads, row.memoryOperands.writes].some(
      ids => !Array.isArray(ids) || !ids.every(id => typeof id === 'string'))) {
      throw new Error(`simTrace 第 ${i + 1} 条指令的读写缓冲区列表无效。`);
    }
    if (row.localAccessHints != null && (!Array.isArray(row.localAccessHints) ||
        row.localAccessHints.some(hint => !hint || typeof hint.mem !== 'string' || !['read', 'write'].includes(hint.direction) ||
          (hint.copyBlockBytes !== undefined && (row.mnemonic !== 'VCOPY' || hint.direction !== 'read' ||
            hint.copyBlockBytes !== 32 || !hint.bytes || hint.bytes % 32 !== 0)) ||
          (hint.bytes !== undefined && (!Number.isSafeInteger(hint.bytes) || hint.bytes <= 0 ||
            !Number.isSafeInteger(hint.offsetBytes) || hint.offsetBytes! < 0 || hint.offsetBytes! + hint.bytes > 2 ** 24))))) {
      throw new Error(`simTrace 第 ${i + 1} 条指令的片上访问记录无效。`);
    }
  }
  const pmu = parsed.onChipPmu;
  if (pmu != null && (typeof pmu !== 'object' || Array.isArray(pmu) ||
      (pmu.pipeMetrics != null && (!Array.isArray(pmu.pipeMetrics) || pmu.pipeMetrics.some(row => !row || !Number.isInteger(row.trackIdx)))) ||
      (pmu.pathMetrics != null && (!Array.isArray(pmu.pathMetrics) || pmu.pathMetrics.some(row => !row || typeof row.routeKey !== 'string'))))) {
    throw new Error('PMU 流水或搬运路径计数表无效。');
  }
  const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
  if (pmu?.resourceConflict != null && (!record(pmu.resourceConflict) ||
      Object.values(pmu.resourceConflict).some(cores => !record(cores) || Object.values(cores).some(row => !record(row))))) {
    throw new Error('PMU 的 Block 或子核冲突计数表无效。');
  }
  const dump = parsed.compilerDump;
  const probe = parsed.captureSource?.addressProbe;
  if (probe !== undefined && (!record(probe) || !Number.isSafeInteger(probe.sites) || probe.sites < 1 ||
      !Number.isSafeInteger(probe.resolvedIntervals) || probe.resolvedIntervals < 0 || probe.resolvedIntervals > simTrace.length ||
      typeof probe.timelinePipes !== 'string' || probe.outputsMatched !== true)) throw new Error('地址探针覆盖信息无效。');
  const caps = resolveHardwareProfile(parsed.socVersion ?? pmu?.socVersion ?? fallbackSoc).bufferCaps;
  let vf = parsed.vfAccessCapture;
  if (vf && parsed.vfSource) {
    vf = relocateLegacyVf(vf, parsed.vfSource.irTextLines, dump?.irTextLines ?? []);
  }
  if (vf !== undefined && !validVfCapture(vf, dump, Math.min(caps.UB0, caps.UB1) * 1024)) {
    throw new Error('VF 实采地址、循环记录或 IR 位置无效。');
  }
  function validOperand(op: LocalOperandAddress) {
    if (!op || !Object.hasOwn(caps, op.mem) || typeof op.buffer !== 'string' || !op.buffer ||
        !['read', 'write'].includes(op.direction) || !Number.isSafeInteger(op.baseBytes) ||
        op.baseBytes < 0 || !Number.isSafeInteger(op.sizeBytes) || op.sizeBytes <= 0 ||
        op.baseBytes + op.sizeBytes > caps[op.mem] * 1024) return false;
    const {accessBytes = 1, burstCount = 1, strideBytes = 0} = op;
    if (!Number.isSafeInteger(accessBytes) || accessBytes <= 0 || !Number.isSafeInteger(burstCount) ||
        burstCount < 1 || burstCount > 4095 || !Number.isSafeInteger(strideBytes) || strideBytes < 0 ||
        (burstCount > 1 && strideBytes < accessBytes)) return false;
    const extent = accessBytes + (burstCount - 1) * strideBytes;
    if (op.addressEvidence !== undefined &&
        !(op.addressEvidence === 'probe' && op.starts?.length === 1 && !op.scopeFootprint ||
          op.addressEvidence === 'inferred' && op.starts?.length)) return false;
    return extent <= op.sizeBytes && (op.starts === undefined || Array.isArray(op.starts) &&
      op.starts.every(n => Number.isSafeInteger(n) && n >= op.baseBytes && n + extent <= op.baseBytes + op.sizeBytes));
  }
  for (const table of [dump?.operandAddresses, dump?.operandAddressesByPc]) {
    if (table !== undefined && (!record(table) || Object.values(table).some(sites => !record(sites) ||
      Object.values(sites).some(ops => !Array.isArray(ops) || !ops.every(validOperand))))) {
      throw new Error('片上操作数的槽位、步长或地址范围无效。');
    }
  }
  if (parsed.simTrace?.some(r => r.operandAddresses !== undefined &&
      (!Array.isArray(r.operandAddresses) || !r.operandAddresses.length || !r.operandAddresses.every(validOperand)))) {
    throw new Error('指令实例的片上操作数地址范围无效。');
  }
  if (dump && (typeof dump !== 'object' ||
      [dump.memoryPlan, dump.irTextLines, dump.pcToIrMap].some(rows => rows != null && !Array.isArray(rows)))) {
    throw new Error('compilerDump 的内存分配、IR 行和 PC 映射表应为数组。');
  }
  if (dump?.irTextLines?.some(line => typeof line !== 'string') ||
      dump?.pcToIrMap?.some(row => !row || typeof row.pc !== 'string' || typeof row.opSymbol !== 'string') ||
      dump?.memoryPlan?.some(row => !row || typeof row.bufId !== 'string' || typeof row.mem !== 'string')) {
    throw new Error('compilerDump 包含无效的 IR 行、PC 映射或分配记录。');
  }
  const plan = parsed.compilerDump?.ubTensorPlan;
  if (plan && (plan.kernel !== parsed.kernelName || !Array.isArray(plan.allocations) ||
      plan.allocations.some(a => !a || !Number.isSafeInteger(a.offsetBytes) || a.offsetBytes < 0 ||
        !Number.isSafeInteger(a.sizeBytes) || a.sizeBytes <= 0 || !Array.isArray(a.names) ||
        !a.names.every(n => typeof n === 'string')))) throw new Error('UB 张量分配表无效。');
  const bandwidth = parsed.onChipPmu?.memoryBandwidth;
  if (bandwidth != null && (!Array.isArray(bandwidth) || bandwidth.some(row =>
    !row || typeof row.core !== 'string' || typeof row.counter !== 'string' ||
    !Number.isFinite(row.gbps) || row.gbps < 0))) throw new Error('内存带宽计数器无效。');
  const wave = parsed.memoryWave;
  if (wave) {
    if (!Number.isSafeInteger(wave.binCycles) || wave.binCycles < 1 ||
        !Number.isSafeInteger(wave.endCycle) || wave.endCycle < 1 || !Array.isArray(wave.ports) ||
        !wave.ports.length || wave.ports.some(port => !port || typeof port.name !== 'string' ||
          !Array.isArray(port.active) || port.active.length !== Math.ceil(wave.endCycle / wave.binCycles) ||
          port.active.some((n, i) => !Number.isInteger(n) || n < 0 || n > Math.min(wave.binCycles, wave.endCycle - i * wave.binCycles)))) {
      throw new Error('内存波形窗口与采集周期不匹配。');
    }
  }
  const source = dump?.kernelSource ?? dump?.tritonSource;
  if (source != null) {
    const irLength = parsed.compilerDump?.irTextLines?.length ?? 0;
    if (source.relatedFiles != null && !Array.isArray(source.relatedFiles)) throw new Error('Triton 源文件列表无效。');
    const seen = new Set<string>();
    for (const file of [source, ...(source.relatedFiles ?? [])]) {
      if (!file || typeof file.fileName !== 'string' || !Array.isArray(file.lines) || !file.lines.every(line => typeof line === 'string') ||
          !file.irToSource || typeof file.irToSource !== 'object' || Array.isArray(file.irToSource)) {
        throw new Error('Triton 源码格式无效，请检查 compilerDump.tritonSource。');
      }
      for (const [ir, line] of Object.entries(file.irToSource)) {
        if (!/^[1-9]\d*$/.test(ir) || Number(ir) > irLength || !Number.isInteger(line) ||
            line < 1 || line > file.lines.length || seen.has(ir)) throw new Error('Triton 源码行号无效或有歧义。');
        seen.add(ir);
      }
      if (file.irToCallsite !== undefined) {
        const sites = file.irToCallsite;
        if (!sites || typeof sites !== 'object' || Array.isArray(sites) || Object.entries(sites).some(([ir, stack]) =>
          !Object.hasOwn(file.irToSource, ir) || !Array.isArray(stack) || stack.length === 0 || stack.some(frame =>
            !frame || typeof frame.file !== 'string' || !frame.file || !Number.isInteger(frame.line) || frame.line < 1 ||
            !Number.isInteger(frame.column) || frame.column < 0))) throw new Error('Triton 调用点格式无效。');
      }
    }
  }
  if (simTrace.length === 0 && !parsed.compilerDump && !parsed.onChipPmu) {
    throw new Error('至少需要提供 simTrace、compilerDump 或 onChipPmu 之一。');
  }

  const mode: CannArtifactBundle['collectionMode'] =
    simTrace.length === 0
      ? 'onchip_pmu_static'
      : parsed.compilerDump
        ? 'camodel_full'
        : 'camodel_trace_only';

  const captureSource = parsed.captureSource && {...parsed.captureSource};
  if (captureSource && 'baselineBinarySha256' in captureSource) delete captureSource.baselineBinarySha256;
  return {
    id: 'custom',
    label: parsed.label || '自定义 CANN 数据包',
    shortLabel: parsed.shortLabel || '自定义导入',
    description: parsed.description || '用户导入的 CANN 原始产物，经前端推算引擎实时重建。',
    collectionMode: parsed.collectionMode || mode,
    socVersion: parsed.socVersion || parsed.onChipPmu?.socVersion || fallbackSoc,
    freqGHz: [parsed.freqGHz, parsed.onChipPmu?.freqGHz].find(validFrequency),
    kernelName: parsed.kernelName || 'custom_kernel',
    simTrace,
    memoryWave: wave,
    vfAccessCapture: vf && {probeBinarySha256: vf.probeBinarySha256, readbackSha256: vf.readbackSha256,
      outputHashes: vf.outputHashes, blocks: vf.blocks, sites: vf.sites, skipped: vf.skipped},
    captureSource,
    instructionProfile: parsed.instructionProfile,
    compilerDump: dump && { ...dump, memoryPlan: dump.memoryPlan ?? [], irTextLines: dump.irTextLines ?? [], pcToIrMap: dump.pcToIrMap ?? [] },
    onChipPmu: parsed.onChipPmu,
  };
}
