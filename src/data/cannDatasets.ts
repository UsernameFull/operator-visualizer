import type {
  CannArtifactBundle,
  CannDatasetProfileId,
  CannOnChipPmuSummary,
  CannPcIrBinding,
  CannSimTraceRecord,
  CannStaticBufferPlan,
} from '../types/cann';
import type { HardwareProfileId } from './hardwareProfiles';
import type { IRLine, IRToken } from '../types/pipeline';

/**
 * Compiler static IR text (`fused_gemm_vec_950.mlir`) dumped by BiShengIR / HIVM / PTO.
 */
export const DEFAULT_IR_TEXT_LINES: readonly string[] = [
  '// Ascend 950 Fused GEMM + Vector (1 AIC + 2 AIV)',
  'func.func @fused_gemm_vec_950(%A_gm, %B_gm, %Out_gm) {',
  '  scf.for %k = %c0 to %c8 step %c1 {',
  '    %s = arith.andi %k, %c1 : index',
  '    // [AIC MTE2] GM -> L1 (Matrix A & B Double Buffer)',
  '    hivm.hir.load %A_gm[%k] to %L1_A[%s] : memref<85.3KiB, #L1>',
  '    hivm.hir.load %B_gm[%k] to %L1_B[%s] : memref<85.3KiB, #L1>',
  '    // [AIC MTE1] L1 -> L0A / L0B Fractal Load',
  '    pto.tload_l0a %L1_A[%s] to %L0A[%s] : memref<32KiB, #L0A>',
  '    pto.tload_l0b %L1_B[%s] to %L0B[%s] : memref<32KiB, #L0B>',
  '    // [AIC Cube] MMAD FP16 -> L0C FP32',
  '    pto.tmma %L0A[%s], %L0B[%s] acc(%L0C[%s]) : memref<128KiB, #L0C>',
  '    // [AIC FixPipe] L0C -> GM[Y] & Cross-Core Sync',
  '    hivm.hir.fixpipe %L0C[%s] to %Y_gm[%s] {cast = f16}',
  '    hivm.hir.sync_block_set [AIC -> AIV0,AIV1], FLAG_0',
  '    // [AIV-0] Wait -> MTE2 -> Vector -> VF/RF -> MTE3',
  '    hivm.hir.sync_block_wait [AIC -> AIV0], FLAG_0',
  '    hivm.hir.load %Y_gm[%s] to %UB0_In[%s] : memref<32KiB, #UB0>',
  '    hivm.hir.vexp_vmul %UB0_In[%s] outs(%UB0_Tmp[%s]) {spill_hint = "ub0_tmp"}',
  '    pto.vf_stage %UB0_RF <-> %RF0[%s] outs(%UB0_Out[%s])',
  '    hivm.hir.store %UB0_Out[%s] to %Out_gm[%k, 0] : memref<16KiB, #GM>',
  '    // [AIV-1] Wait -> MTE2 -> Vector -> VF/RF -> MTE3',
  '    hivm.hir.load %Y_gm[%s] to %UB1_In[%s] : memref<32KiB, #UB1>',
  '    hivm.hir.vexp_vmul %UB1_In[%s] outs(%UB1_Tmp[%s])',
  '    pto.vf_stage %UB1_RF <-> %RF1[%s] outs(%UB1_Out[%s])',
  '    hivm.hir.store %UB1_Out[%s] to %Out_gm[%k, 1] : memref<16KiB, #GM>',
  '  }',
  '}',
];

/**
 * Lightweight deterministic tokenizer for HIVM / PTO / MLIR text lines.
 */
export function tokenizeIrLines(lines: readonly string[]): IRLine[] {
  const keywords = new Set(['func.func', 'scf.for', 'to', 'step', 'acc', 'outs', 'if', 'else']);
  return lines.map((raw, idx) => {
    const tokens: IRToken[] = [];
    const commentIdx = raw.indexOf('//');
    const codePart = commentIdx >= 0 ? raw.slice(0, commentIdx) : raw;
    const commentPart = commentIdx >= 0 ? raw.slice(commentIdx) : '';

    const regex =
      /(%[A-Za-z0-9_]+|@[A-Za-z0-9_]+|\b(?:hivm|pto|arith|scf|func)\.[A-Za-z0-9_.]+\b|\b(?:memref<[^>]+>|index|f16|f32|AIC|AIV0|AIV1|FLAG_\d+)\b|\b(?:to|step|acc|outs)\b)/g;

    let lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = regex.exec(codePart)) !== null) {
      if (match.index > lastIndex) {
        tokens.push({ kind: 'plain', text: codePart.slice(lastIndex, match.index) });
      }
      const word = match[0];
      if (word.startsWith('%')) {
        tokens.push({ kind: 'var', text: word });
      } else if (word.startsWith('@') || word.includes('.')) {
        tokens.push({ kind: keywords.has(word) ? 'kw' : 'op', text: word });
      } else if (keywords.has(word)) {
        tokens.push({ kind: 'kw', text: word });
      } else {
        tokens.push({ kind: 'ty', text: word });
      }
      lastIndex = regex.lastIndex;
    }
    if (lastIndex < codePart.length) {
      tokens.push({ kind: 'plain', text: codePart.slice(lastIndex) });
    }
    if (commentPart) {
      tokens.push({ kind: 'cm', text: commentPart });
    }
    return { line: idx + 1, tokens };
  });
}

/**
 * Compiler `PlanMemory` static allocation table.
 * In CANN/BiShengIR, on-chip L1/L0/UB/RF offsets are statically planned at compile time.
 */
export const DEFAULT_MEMORY_PLAN: readonly CannStaticBufferPlan[] = [
  { bufId: 'GM/A_gm',   mem: 'GM_A',   offsetKiB: 0,     sizeKiB: 512,   stream: 'A',    alwaysCommitted: true },
  { bufId: 'GM/B_gm',   mem: 'GM_B',   offsetKiB: 512,   sizeKiB: 512,   stream: 'B',    alwaysCommitted: true },
  { bufId: 'GM/Y_gm',   mem: 'GM_Y',   offsetKiB: 1024,  sizeKiB: 512,   stream: 'FixP' },
  { bufId: 'GM/Out_gm', mem: 'GM_Out', offsetKiB: 1536,  sizeKiB: 512,   stream: 'Out' },

  { bufId: 'L1/A0',     mem: 'L1',     offsetKiB: 0,     sizeKiB: 85.3,  stream: 'A' },
  { bufId: 'L1/A1',     mem: 'L1',     offsetKiB: 85.3,  sizeKiB: 85.3,  stream: 'A' },
  { bufId: 'L1/B0',     mem: 'L1',     offsetKiB: 170.6, sizeKiB: 85.4,  stream: 'B' },
  { bufId: 'L1/B1',     mem: 'L1',     offsetKiB: 256.0, sizeKiB: 85.3,  stream: 'B' },
  { bufId: 'L1/Rsv',    mem: 'L1',     offsetKiB: 341.3, sizeKiB: 128.0, stream: 'Rsv',  reservedOnly: true },

  { bufId: 'L0A/0',     mem: 'L0A',    offsetKiB: 0,     sizeKiB: 32,    stream: 'A' },
  { bufId: 'L0A/1',     mem: 'L0A',    offsetKiB: 32,    sizeKiB: 32,    stream: 'A' },
  { bufId: 'L0B/0',     mem: 'L0B',    offsetKiB: 0,     sizeKiB: 32,    stream: 'B' },
  { bufId: 'L0B/1',     mem: 'L0B',    offsetKiB: 32,    sizeKiB: 32,    stream: 'B' },
  { bufId: 'L0C/0',     mem: 'L0C',    offsetKiB: 0,     sizeKiB: 128,   stream: 'C' },
  { bufId: 'L0C/1',     mem: 'L0C',    offsetKiB: 128,   sizeKiB: 128,   stream: 'C' },

  { bufId: 'UB0/In0',   mem: 'UB0',    offsetKiB: 0,     sizeKiB: 32,    stream: 'Y_in' },
  { bufId: 'UB0/In1',   mem: 'UB0',    offsetKiB: 32,    sizeKiB: 32,    stream: 'Y_in' },
  { bufId: 'UB0/Tmp0',  mem: 'UB0',    offsetKiB: 64,    sizeKiB: 32,    stream: 'Tmp' },
  { bufId: 'UB0/Tmp1',  mem: 'UB0',    offsetKiB: 96,    sizeKiB: 32,    stream: 'Tmp' },
  { bufId: 'UB0/Out0',  mem: 'UB0',    offsetKiB: 128,   sizeKiB: 16,    stream: 'Out' },
  { bufId: 'UB0/Out1',  mem: 'UB0',    offsetKiB: 144,   sizeKiB: 16,    stream: 'Out' },
  { bufId: 'UB0/RF',    mem: 'UB0',    offsetKiB: 160,   sizeKiB: 16,    stream: 'RF' },
  { bufId: 'UB0/Rsv',   mem: 'UB0',    offsetKiB: 192,   sizeKiB: 48,    stream: 'Rsv',  reservedOnly: true },
  { bufId: 'RF0/0',     mem: 'RF0',    offsetKiB: 0,     sizeKiB: 4,     stream: 'RF' },
  { bufId: 'RF0/1',     mem: 'RF0',    offsetKiB: 4,     sizeKiB: 4,     stream: 'RF' },

  { bufId: 'UB1/In0',   mem: 'UB1',    offsetKiB: 0,     sizeKiB: 32,    stream: 'Y_in' },
  { bufId: 'UB1/In1',   mem: 'UB1',    offsetKiB: 32,    sizeKiB: 32,    stream: 'Y_in' },
  { bufId: 'UB1/Tmp0',  mem: 'UB1',    offsetKiB: 64,    sizeKiB: 32,    stream: 'Tmp' },
  { bufId: 'UB1/Tmp1',  mem: 'UB1',    offsetKiB: 96,    sizeKiB: 32,    stream: 'Tmp' },
  { bufId: 'UB1/Out0',  mem: 'UB1',    offsetKiB: 128,   sizeKiB: 16,    stream: 'Out' },
  { bufId: 'UB1/Out1',  mem: 'UB1',    offsetKiB: 144,   sizeKiB: 16,    stream: 'Out' },
  { bufId: 'UB1/RF',    mem: 'UB1',    offsetKiB: 160,   sizeKiB: 16,    stream: 'RF' },
  { bufId: 'UB1/Rsv',   mem: 'UB1',    offsetKiB: 192,   sizeKiB: 48,    stream: 'Rsv',  reservedOnly: true },
  { bufId: 'RF1/0',     mem: 'RF1',    offsetKiB: 0,     sizeKiB: 4,     stream: 'RF' },
  { bufId: 'RF1/1',     mem: 'RF1',    offsetKiB: 4,     sizeKiB: 4,     stream: 'RF' },
];

/**
 * Compiler `-g` / DWARF PC -> HIVM/PTO IR binding table.
 * Notice how Ping/Pong buffer templates (`L1/A{s}`) are bound statically via `%s = k & 1`,
 * and multiple micro-op PCs (e.g. `0x10020`/`0x10024` or `0x20040`/`0x20044`) map to the same IR line.
 */
export const DEFAULT_PC_TO_IR_MAP: readonly CannPcIrBinding[] = [
  // AIC-0
  { pc: '0x10010', coreId: 'AIC-0', irLine: 4,  opSymbol: 'CTRL',      pipe: 'Scalar', streamHint: 'Scalar' },
  { pc: '0x10020', coreId: 'AIC-0', irLine: 6,  opSymbol: 'LD_GM_A',   pipe: 'MTE2',   streamHint: 'A',    srcBufId: 'GM/A_gm',  dstBufId: 'L1/A{s}',  transferKiB: 85.3 },
  { pc: '0x10024', coreId: 'AIC-0', irLine: 6,  opSymbol: 'LD_GM_A',   pipe: 'MTE2',   streamHint: 'A',    srcBufId: 'GM/A_gm',  dstBufId: 'L1/A{s}',  transferKiB: 85.3 },
  { pc: '0x10030', coreId: 'AIC-0', irLine: 7,  opSymbol: 'LD_GM_B',   pipe: 'MTE2',   streamHint: 'B',    srcBufId: 'GM/B_gm',  dstBufId: 'L1/B{s}',  transferKiB: 85.3 },
  { pc: '0x10034', coreId: 'AIC-0', irLine: 7,  opSymbol: 'LD_GM_B',   pipe: 'MTE2',   streamHint: 'B',    srcBufId: 'GM/B_gm',  dstBufId: 'L1/B{s}',  transferKiB: 85.3 },
  { pc: '0x10040', coreId: 'AIC-0', irLine: 9,  opSymbol: 'L0A',       pipe: 'MTE1',   streamHint: 'A',    srcBufId: 'L1/A{s}',  dstBufId: 'L0A/{s}',  transferKiB: 32 },
  { pc: '0x10048', coreId: 'AIC-0', irLine: 10, opSymbol: 'L0B',       pipe: 'MTE1',   streamHint: 'B',    srcBufId: 'L1/B{s}',  dstBufId: 'L0B/{s}',  transferKiB: 32 },
  { pc: '0x10050', coreId: 'AIC-0', irLine: 12, opSymbol: 'MMAD_F16',  pipe: 'Cube',   streamHint: 'C',    srcBufId: 'L0A/{s}',  dstBufId: 'L0C/{s}',  opText: 'MMAD FP16', transferKiB: 128 },
  { pc: '0x10054', coreId: 'AIC-0', irLine: 12, opSymbol: 'MMAD_F16',  pipe: 'Cube',   streamHint: 'C',    srcBufId: 'L0A/{s}',  dstBufId: 'L0C/{s}',  opText: 'MMAD FP16', transferKiB: 128 },
  { pc: '0x10060', coreId: 'AIC-0', irLine: 14, opSymbol: 'FIXP',      pipe: 'FixP',   streamHint: 'FixP', srcBufId: 'L0C/{s}',  dstBufId: 'GM/Y_gm',  opText: 'FP32→FP16 Cast', transferKiB: 64 },
  { pc: '0x10068', coreId: 'AIC-0', irLine: 15, opSymbol: 'SYNC_SET',  pipe: 'Scalar', streamHint: 'Scalar' },

  // AIV-0
  { pc: '0x20010', coreId: 'AIV-0', irLine: 17, opSymbol: 'WAIT0',     pipe: 'Scalar', streamHint: 'Scalar' },
  { pc: '0x20020', coreId: 'AIV-0', irLine: 18, opSymbol: 'LD_UB0',    pipe: 'MTE2',   streamHint: 'Y_in', srcBufId: 'GM/Y_gm',  dstBufId: 'UB0/In{s}',  transferKiB: 32 },
  { pc: '0x20030', coreId: 'AIV-0', irLine: 19, opSymbol: 'VEXP_VMUL', pipe: 'Vector', streamHint: 'Tmp',  srcBufId: 'UB0/In{s}', dstBufId: 'UB0/Tmp{s}', opText: 'VEXP + VMUL', transferKiB: 32 },
  { pc: '0x20034', coreId: 'AIV-0', irLine: 19, opSymbol: 'VEXP_VMUL', pipe: 'Vector', streamHint: 'Tmp',  srcBufId: 'UB0/In{s}', dstBufId: 'UB0/Tmp{s}', opText: 'VEXP + VMUL', transferKiB: 32 },
  { pc: '0x20038', coreId: 'AIV-0', irLine: 19, opSymbol: 'SPILL_OUT_UB0', pipe: 'MTE3', streamHint: 'Tmp', srcBufId: 'UB0/Tmp{s}', dstBufId: 'GM/Out_gm', transferKiB: 32, spillRole: 'spill_out', spillGroupId: 'spill_ub0_tmp', spillGmOffset: 'GM+0x2B0000' },
  { pc: '0x2003c', coreId: 'AIV-0', irLine: 19, opSymbol: 'RELOAD_UB0',    pipe: 'MTE2', streamHint: 'Tmp', srcBufId: 'GM/Out_gm',  dstBufId: 'UB0/Tmp{s}', transferKiB: 32, spillRole: 'reload',    spillGroupId: 'spill_ub0_tmp', spillGmOffset: 'GM+0x2B0000' },
  { pc: '0x20040', coreId: 'AIV-0', irLine: 20, opSymbol: 'VF_RF0',    pipe: 'RF',     streamHint: 'RF',   srcBufId: 'UB0/RF',   dstBufId: 'RF0/{s}', auxBufId: 'UB0/Out{s}', transferKiB: 16 },
  { pc: '0x20044', coreId: 'AIV-0', irLine: 20, opSymbol: 'VF_RF0',    pipe: 'RF',     streamHint: 'RF',   srcBufId: 'UB0/RF',   dstBufId: 'RF0/{s}', auxBufId: 'UB0/Out{s}', transferKiB: 16 },
  { pc: '0x20050', coreId: 'AIV-0', irLine: 21, opSymbol: 'ST_OUT0',   pipe: 'MTE3',   streamHint: 'Out',  srcBufId: 'UB0/Out{s}', dstBufId: 'GM/Out_gm', transferKiB: 16 },

  // AIV-1
  { pc: '0x30010', coreId: 'AIV-1', irLine: 17, opSymbol: 'WAIT1',     pipe: 'Scalar', streamHint: 'Scalar' },
  { pc: '0x30020', coreId: 'AIV-1', irLine: 23, opSymbol: 'LD_UB1',    pipe: 'MTE2',   streamHint: 'Y_in', srcBufId: 'GM/Y_gm',  dstBufId: 'UB1/In{s}',  transferKiB: 32 },
  { pc: '0x30030', coreId: 'AIV-1', irLine: 24, opSymbol: 'VEXP_VMUL1', pipe: 'Vector', streamHint: 'Tmp', srcBufId: 'UB1/In{s}', dstBufId: 'UB1/Tmp{s}', opText: 'RMSNorm Vec', transferKiB: 32 },
  { pc: '0x30034', coreId: 'AIV-1', irLine: 24, opSymbol: 'VEXP_VMUL1', pipe: 'Vector', streamHint: 'Tmp', srcBufId: 'UB1/In{s}', dstBufId: 'UB1/Tmp{s}', opText: 'RMSNorm Vec', transferKiB: 32 },
  { pc: '0x30040', coreId: 'AIV-1', irLine: 25, opSymbol: 'VF_RF1',    pipe: 'RF',     streamHint: 'RF',   srcBufId: 'UB1/RF',   dstBufId: 'RF1/{s}', auxBufId: 'UB1/Out{s}', transferKiB: 16 },
  { pc: '0x30044', coreId: 'AIV-1', irLine: 25, opSymbol: 'VF_RF1',    pipe: 'RF',     streamHint: 'RF',   srcBufId: 'UB1/RF',   dstBufId: 'RF1/{s}', auxBufId: 'UB1/Out{s}', transferKiB: 16 },
  { pc: '0x30050', coreId: 'AIV-1', irLine: 26, opSymbol: 'ST_OUT1',   pipe: 'MTE3',   streamHint: 'Out',  srcBufId: 'UB1/Out{s}', dstBufId: 'GM/Out_gm', transferKiB: 16 },
];

/**
 * Generates realistic `msprof op simulator` raw micro-instruction trace (`trace.json`).
 * Notice: ZERO hand-coded iterId, slot, version, routes, stallReason, or sync edges!
 * Every high-level visual concept is reconstructed purely from these raw hardware records + compiler tables.
 */
function buildRawSimTrace(): CannSimTraceRecord[] {
  const records: CannSimTraceRecord[] = [];
  let seq = 1;
  const pipeEnd = new Array<number>(15).fill(0);

  const emit = (rec: Omit<CannSimTraceRecord, 'seq'>) => {
    records.push({ seq: seq++, ...rec });
  };

  for (let k = 0; k < 8; k++) {
    const s = k % 2;
    const jitter = ((k * 17) % 11) - 5;

    // --- AIC-0 Scalar control ---
    const s0 = Math.max(pipeEnd[0] + 10, k === 0 ? 8 : pipeEnd[1] - 78);
    const e0 = s0 + 18;
    pipeEnd[0] = e0;
    emit({
      coreId: 'AIC-0', pipe: 'Scalar', pc: '0x10010', mnemonic: 's_loop_cfg',
      startCycle: s0, endCycle: e0, waitCycle: 0,
    });

    // --- AIC-0 MTE2 Matrix A (split into 2 micro-ops; Iter 6-7 experiences raw HBM latency inflation) ---
    const hbmDelay = k === 6 ? 120 : k === 7 ? 38 : 0;
    const s1a = Math.max(pipeEnd[1] + 5, e0 + 4);
    const dur1a = 46 + jitter + hbmDelay;
    const mid1a = s1a + Math.round(dur1a * 0.52);
    const e1a = s1a + dur1a;
    pipeEnd[1] = e1a;
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10020', mnemonic: 'copy_gm_to_cbuf',
      startCycle: s1a, endCycle: mid1a, waitCycle: 0,
      localAddrOffsetBytes: Math.round((s === 0 ? 0 : 85.3) * 1024),
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10024', mnemonic: 'copy_gm_to_cbuf',
      startCycle: mid1a + 1, endCycle: e1a, waitCycle: 0,
      localAddrOffsetBytes: Math.round((s === 0 ? 42.6 : 127.9) * 1024),
    });
    // Hardware set_flag(MTE2 -> MTE1, event_id = s)
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10028', mnemonic: 'set_flag',
      startCycle: e1a, endCycle: e1a + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'MTE2', dstPipe: 'MTE1', eventId: s },
    });

    // --- AIC-0 MTE2 Matrix B (split into 2 micro-ops) ---
    const s1b = e1a + 4;
    const e1b = s1b + 42;
    const mid1b = s1b + 21;
    pipeEnd[1] = e1b;
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10030', mnemonic: 'copy_gm_to_cbuf',
      startCycle: s1b, endCycle: mid1b, waitCycle: 0,
      localAddrOffsetBytes: Math.round((s === 0 ? 170.6 : 256.0) * 1024),
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10034', mnemonic: 'copy_gm_to_cbuf',
      startCycle: mid1b + 1, endCycle: e1b, waitCycle: 0,
      localAddrOffsetBytes: Math.round((s === 0 ? 213.3 : 298.6) * 1024),
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE2', pc: '0x10038', mnemonic: 'set_flag',
      startCycle: e1b, endCycle: e1b + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'MTE2', dstPipe: 'MTE1', eventId: 2 + s },
    });

    // --- AIC-0 MTE1 L0A (preceded by wait_flag) ---
    const m1Wait = k === 6 ? 64 : k === 7 ? 30 : 0;
    const ready2a = Math.max(pipeEnd[2] + 5, e1a + 4);
    const s2a = ready2a - m1Wait;
    const e2a = ready2a + 34;
    pipeEnd[2] = e2a;
    emit({
      coreId: 'AIC-0', pipe: 'MTE1', pc: '0x1003c', mnemonic: 'wait_flag',
      startCycle: s2a, endCycle: ready2a, waitCycle: m1Wait,
      syncOp: { kind: 'wait_flag', srcPipe: 'MTE2', dstPipe: 'MTE1', eventId: s },
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE1', pc: '0x10040', mnemonic: 'load_cbuf_to_ca',
      startCycle: ready2a, endCycle: e2a, waitCycle: 0,
      localAddrOffsetBytes: s * 32 * 1024,
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE1', pc: '0x10044', mnemonic: 'set_flag',
      startCycle: e2a, endCycle: e2a + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'MTE1', dstPipe: 'Cube', eventId: s },
    });

    // --- AIC-0 MTE1 L0B ---
    const s2b = Math.max(e2a + 3, e1b + 4);
    const e2b = s2b + 32;
    pipeEnd[2] = e2b;
    emit({
      coreId: 'AIC-0', pipe: 'MTE1', pc: '0x10046', mnemonic: 'wait_flag',
      startCycle: s2b, endCycle: s2b + 1, waitCycle: 0,
      syncOp: { kind: 'wait_flag', srcPipe: 'MTE2', dstPipe: 'MTE1', eventId: 2 + s },
    });
    emit({
      coreId: 'AIC-0', pipe: 'MTE1', pc: '0x10048', mnemonic: 'load_cbuf_to_cb',
      startCycle: s2b, endCycle: e2b, waitCycle: 0,
      localAddrOffsetBytes: s * 32 * 1024,
    });

    // --- AIC-0 Cube MMAD (split into 2 mad_f16 micro-ops + upstream wait_flag) ---
    const cWait = k === 6 ? 78 : k === 7 ? 36 : 0;
    const ready3 = Math.max(pipeEnd[3] + 5, e2b + 4);
    const s3 = ready3 - cWait;
    const dur3 = 86 + jitter;
    const mid3 = ready3 + Math.round(dur3 * 0.5);
    const e3 = ready3 + dur3;
    pipeEnd[3] = e3;
    emit({
      coreId: 'AIC-0', pipe: 'Cube', pc: '0x1004c', mnemonic: 'wait_flag',
      startCycle: s3, endCycle: ready3, waitCycle: cWait,
      syncOp: { kind: 'wait_flag', srcPipe: 'MTE1', dstPipe: 'Cube', eventId: s },
    });
    emit({
      coreId: 'AIC-0', pipe: 'Cube', pc: '0x10050', mnemonic: 'mad_f16',
      startCycle: ready3, endCycle: mid3, waitCycle: 0,
      localAddrOffsetBytes: s * 128 * 1024,
    });
    emit({
      coreId: 'AIC-0', pipe: 'Cube', pc: '0x10054', mnemonic: 'mad_f16',
      startCycle: mid3 + 1, endCycle: e3, waitCycle: 0,
      localAddrOffsetBytes: s * 128 * 1024,
    });
    emit({
      coreId: 'AIC-0', pipe: 'Cube', pc: '0x10058', mnemonic: 'set_flag',
      startCycle: e3, endCycle: e3 + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'Cube', dstPipe: 'FixP', eventId: s },
    });

    // --- AIC-0 FixPipe + Cross-Core Sync Set ---
    const s4 = Math.max(pipeEnd[4] + 5, e3 + 4);
    const e4 = s4 + 48;
    pipeEnd[4] = e4;
    emit({
      coreId: 'AIC-0', pipe: 'FixP', pc: '0x1005c', mnemonic: 'wait_flag',
      startCycle: s4, endCycle: s4 + 1, waitCycle: 0,
      syncOp: { kind: 'wait_flag', srcPipe: 'Cube', dstPipe: 'FixP', eventId: s },
    });
    emit({
      coreId: 'AIC-0', pipe: 'FixP', pc: '0x10060', mnemonic: 'fixpipe_l0c_to_gm',
      startCycle: s4, endCycle: e4, waitCycle: 0,
    });
    emit({
      coreId: 'AIC-0', pipe: 'FixP', pc: '0x10068', mnemonic: 'ffts_cross_core_sync',
      startCycle: e4, endCycle: e4 + 2, waitCycle: 0,
      syncOp: { kind: 'sync_block_set', flagId: 'FLAG_0' },
    });

    // ==================== AIV-0 ====================
    const w0Stall = k === 2 ? 26 : k === 6 ? 48 : 0;
    const ready5 = Math.max(pipeEnd[5] + 6, e4 + 4);
    const s5 = ready5 - w0Stall;
    const e5 = ready5 + 18;
    pipeEnd[5] = e5;
    emit({
      coreId: 'AIV-0', pipe: 'Scalar', pc: '0x20010', mnemonic: 'wait_flag_dev',
      startCycle: s5, endCycle: e5, waitCycle: w0Stall,
      syncOp: { kind: 'sync_block_wait', flagId: 'FLAG_0' },
    });

    const s6 = Math.max(pipeEnd[6] + 5, e5 + 3);
    const e6 = s6 + 44;
    pipeEnd[6] = e6;
    emit({
      coreId: 'AIV-0', pipe: 'MTE2', pc: '0x20020', mnemonic: 'copy_gm_to_ubuf',
      startCycle: s6, endCycle: e6, waitCycle: 0,
      localAddrOffsetBytes: s * 32 * 1024,
    });
    emit({
      coreId: 'AIV-0', pipe: 'MTE2', pc: '0x20024', mnemonic: 'set_flag',
      startCycle: e6, endCycle: e6 + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'MTE2', dstPipe: 'Vector', eventId: s },
    });

    const v0Stall = k === 2 ? 22 : k === 6 ? 38 : 0;
    const ready7 = Math.max(pipeEnd[7] + 5, e6 + 3);
    const s7 = ready7 - v0Stall;
    const mid7 = ready7 + 34;
    const e7 = ready7 + 68;
    pipeEnd[7] = e7;
    emit({
      coreId: 'AIV-0', pipe: 'Vector', pc: '0x2002c', mnemonic: 'wait_flag',
      startCycle: s7, endCycle: ready7, waitCycle: v0Stall,
      syncOp: { kind: 'wait_flag', srcPipe: 'MTE2', dstPipe: 'Vector', eventId: s },
    });
    emit({
      coreId: 'AIV-0', pipe: 'Vector', pc: '0x20030', mnemonic: 'vexp',
      startCycle: ready7, endCycle: mid7, waitCycle: 0,
      localAddrOffsetBytes: (64 + s * 32) * 1024,
    });
    emit({
      coreId: 'AIV-0', pipe: 'Vector', pc: '0x20034', mnemonic: 'vmul',
      startCycle: mid7 + 1, endCycle: e7, waitCycle: 0,
      localAddrOffsetBytes: (64 + s * 32) * 1024,
    });
    emit({
      coreId: 'AIV-0', pipe: 'Vector', pc: '0x20036', mnemonic: 'set_flag',
      startCycle: e7, endCycle: e7 + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'Vector', dstPipe: 'MTE3', eventId: s },
    });

    // Compiler-inserted Spill/Reload during Iter 6 UB pressure (real MTE3/MTE2 ops tagged in pcToIrMap)
    if (k === 6) {
      const spStart = ready7 + 22;
      const spEnd = spStart + 16;
      const rlStart = e7 - 22;
      const rlEnd = rlStart + 14;
      emit({
        coreId: 'AIV-0', pipe: 'MTE3', pc: '0x20038', mnemonic: 'copy_ubuf_to_gm',
        startCycle: spStart, endCycle: spEnd, waitCycle: 0,
        localAddrOffsetBytes: (64 + s * 32) * 1024,
      });
      emit({
        coreId: 'AIV-0', pipe: 'MTE2', pc: '0x2003c', mnemonic: 'copy_gm_to_ubuf',
        startCycle: rlStart, endCycle: rlEnd, waitCycle: 0,
        localAddrOffsetBytes: (64 + s * 32) * 1024,
      });
    }

    const s8 = Math.max(pipeEnd[8] + 5, e7 - 24);
    const mid8 = s8 + 20;
    const e8 = s8 + 42;
    pipeEnd[8] = e8;
    emit({
      coreId: 'AIV-0', pipe: 'RF', pc: '0x20040', mnemonic: 'vf_load',
      startCycle: s8, endCycle: mid8, waitCycle: 0,
    });
    emit({
      coreId: 'AIV-0', pipe: 'RF', pc: '0x20044', mnemonic: 'vf_store',
      startCycle: mid8 + 1, endCycle: e8, waitCycle: 0,
    });

    const s9 = Math.max(pipeEnd[9] + 5, e8 + 4);
    const e9 = s9 + 44;
    pipeEnd[9] = e9;
    emit({
      coreId: 'AIV-0', pipe: 'MTE3', pc: '0x2004c', mnemonic: 'wait_flag',
      startCycle: s9, endCycle: s9 + 1, waitCycle: 0,
      syncOp: { kind: 'wait_flag', srcPipe: 'Vector', dstPipe: 'MTE3', eventId: s },
    });
    emit({
      coreId: 'AIV-0', pipe: 'MTE3', pc: '0x20050', mnemonic: 'copy_ubuf_to_gm',
      startCycle: s9, endCycle: e9, waitCycle: 0,
      localAddrOffsetBytes: (128 + s * 16) * 1024,
    });

    // ==================== AIV-1 ====================
    const w1Stall = k === 6 ? 32 : 0;
    const ready10 = Math.max(pipeEnd[10] + 6, e4 + 10);
    const s10 = ready10 - w1Stall;
    const e10 = ready10 + 18;
    pipeEnd[10] = e10;
    emit({
      coreId: 'AIV-1', pipe: 'Scalar', pc: '0x30010', mnemonic: 'wait_flag_dev',
      startCycle: s10, endCycle: e10, waitCycle: w1Stall,
      syncOp: { kind: 'sync_block_wait', flagId: 'FLAG_0' },
    });

    const s11 = Math.max(pipeEnd[11] + 5, e10 + 3);
    const e11 = s11 + 44;
    pipeEnd[11] = e11;
    emit({
      coreId: 'AIV-1', pipe: 'MTE2', pc: '0x30020', mnemonic: 'copy_gm_to_ubuf',
      startCycle: s11, endCycle: e11, waitCycle: 0,
      localAddrOffsetBytes: s * 32 * 1024,
    });
    emit({
      coreId: 'AIV-1', pipe: 'MTE2', pc: '0x30024', mnemonic: 'set_flag',
      startCycle: e11, endCycle: e11 + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'MTE2', dstPipe: 'Vector', eventId: s },
    });

    const v1Stall = k === 6 ? 26 : 0;
    const ready12 = Math.max(pipeEnd[12] + 5, e11 + 3);
    const s12 = ready12 - v1Stall;
    const mid12 = ready12 + 34;
    const e12 = ready12 + 68;
    pipeEnd[12] = e12;
    emit({
      coreId: 'AIV-1', pipe: 'Vector', pc: '0x3002c', mnemonic: 'wait_flag',
      startCycle: s12, endCycle: ready12, waitCycle: v1Stall,
      syncOp: { kind: 'wait_flag', srcPipe: 'MTE2', dstPipe: 'Vector', eventId: s },
    });
    emit({
      coreId: 'AIV-1', pipe: 'Vector', pc: '0x30030', mnemonic: 'vexp',
      startCycle: ready12, endCycle: mid12, waitCycle: 0,
      localAddrOffsetBytes: (64 + s * 32) * 1024,
    });
    emit({
      coreId: 'AIV-1', pipe: 'Vector', pc: '0x30034', mnemonic: 'vmul',
      startCycle: mid12 + 1, endCycle: e12, waitCycle: 0,
      localAddrOffsetBytes: (64 + s * 32) * 1024,
    });
    emit({
      coreId: 'AIV-1', pipe: 'Vector', pc: '0x30036', mnemonic: 'set_flag',
      startCycle: e12, endCycle: e12 + 1, waitCycle: 0,
      syncOp: { kind: 'set_flag', srcPipe: 'Vector', dstPipe: 'MTE3', eventId: s },
    });

    const s13 = Math.max(pipeEnd[13] + 5, e12 - 22);
    const mid13 = s13 + 20;
    const e13 = s13 + 42;
    pipeEnd[13] = e13;
    emit({
      coreId: 'AIV-1', pipe: 'RF', pc: '0x30040', mnemonic: 'vf_load',
      startCycle: s13, endCycle: mid13, waitCycle: 0,
    });
    emit({
      coreId: 'AIV-1', pipe: 'RF', pc: '0x30044', mnemonic: 'vf_store',
      startCycle: mid13 + 1, endCycle: e13, waitCycle: 0,
    });

    const s14 = Math.max(pipeEnd[14] + 5, e13 + 4);
    const e14 = s14 + 44;
    pipeEnd[14] = e14;
    emit({
      coreId: 'AIV-1', pipe: 'MTE3', pc: '0x3004c', mnemonic: 'wait_flag',
      startCycle: s14, endCycle: s14 + 1, waitCycle: 0,
      syncOp: { kind: 'wait_flag', srcPipe: 'Vector', dstPipe: 'MTE3', eventId: s },
    });
    emit({
      coreId: 'AIV-1', pipe: 'MTE3', pc: '0x30050', mnemonic: 'copy_ubuf_to_gm',
      startCycle: s14, endCycle: e14, waitCycle: 0,
      localAddrOffsetBytes: (128 + s * 16) * 1024,
    });
  }

  return records;
}

const RAW_SIM_TRACE = buildRawSimTrace();

const ONCHIP_PMU_SUMMARY: CannOnChipPmuSummary = {
  socVersion: 'Ascend950',
  freqGHz: 1.8,
  totalCycles: 1296,
  l2CacheHitRatePct: 84.6,
  gmReadGBs: 1380,
  gmWriteGBs: 690,
  pipeMetrics: [
    { trackIdx: 0,  activePct: 14, stallPct: 0 },
    { trackIdx: 1,  activePct: 72, stallPct: 12, realizedGBs: 1290, totalKiB: 1364.8 },
    { trackIdx: 2,  activePct: 54, stallPct: 7,  realizedGBs: 1840, totalKiB: 512 },
    { trackIdx: 3,  activePct: 68, stallPct: 9 },
    { trackIdx: 4,  activePct: 36, stallPct: 0,  realizedGBs: 1180, totalKiB: 512 },
    { trackIdx: 5,  activePct: 19, stallPct: 6 },
    { trackIdx: 6,  activePct: 33, stallPct: 0,  realizedGBs: 920,  totalKiB: 256 },
    { trackIdx: 7,  activePct: 51, stallPct: 5 },
    { trackIdx: 8,  activePct: 30, stallPct: 0,  realizedGBs: 1240, totalKiB: 128 },
    { trackIdx: 9,  activePct: 31, stallPct: 0,  realizedGBs: 740,  totalKiB: 128 },
    { trackIdx: 10, activePct: 16, stallPct: 3 },
    { trackIdx: 11, activePct: 33, stallPct: 0,  realizedGBs: 910,  totalKiB: 256 },
    { trackIdx: 12, activePct: 49, stallPct: 2 },
    { trackIdx: 13, activePct: 30, stallPct: 0,  realizedGBs: 1220, totalKiB: 128 },
    { trackIdx: 14, activePct: 31, stallPct: 0,  realizedGBs: 735,  totalKiB: 128 },
  ],
  peakBufferKiB: {
    L1: 469,
    L0A: 64,
    L0B: 64,
    L0C: 256,
    UB0: 240,
    UB1: 240,
  },
};

export const CANN_DATASET_PRESETS: Record<Exclude<CannDatasetProfileId, 'custom'>, CannArtifactBundle> = {
  sim_full: {
    id: 'sim_full',
    label: 'CAModel 仿真 + 编译静态表',
    shortLabel: 'CAModel + 编译表',
    description:
      '输入 msprof op simulator 原始微指令流 + BiShengIR HIVM/PTO 源码与 PlanMemory 静态偏移表，全量推算迭代、同步边、停顿归因、数据血缘与 2D 内存生命周期。',
    collectionMode: 'camodel_full',
    socVersion: 'Ascend950',
    freqGHz: 1.8,
    kernelName: 'fused_gemm_vec_950',
    simTrace: RAW_SIM_TRACE,
    compilerDump: {
      irFileName: 'fused_gemm_vec_950.mlir',
      irTextLines: [...DEFAULT_IR_TEXT_LINES],
      pcToIrMap: [...DEFAULT_PC_TO_IR_MAP],
      memoryPlan: [...DEFAULT_MEMORY_PLAN],
    },
  },
  sim_no_debug: {
    id: 'sim_no_debug',
    label: '仅仿真 Trace（无 -g / 无 PlanMemory）',
    shortLabel: '仅 Trace (无符号)',
    description:
      '模拟未开启编译期 -g 行号与 PlanMemory 导出的真实降级场景：保留原始 PC 微指令泳道、FIFO 同步依赖边与 Pipe 热力图，诚实标注缺失的 IR 与精确地址视图。',
    collectionMode: 'camodel_trace_only',
    socVersion: 'Ascend950',
    freqGHz: 1.8,
    kernelName: 'fused_gemm_vec_950 (stripped)',
    simTrace: RAW_SIM_TRACE,
    compilerDump: undefined,
  },
  onchip_pmu: {
    id: 'onchip_pmu',
    label: '真机 msprof op (PMU 聚合 + 静态 IR)',
    shortLabel: '真机 PMU + 静态 IR',
    description:
      '真实板端 NPU Profiling 无逐指令时间戳：时间轴自动切换为静态 IR 步进序，芯片架构热力图与带宽指标由板端实测 PMU Counter (PipeUtilization / Memory) 直接驱动。',
    collectionMode: 'onchip_pmu_static',
    socVersion: 'Ascend950',
    freqGHz: 1.8,
    kernelName: 'fused_gemm_vec_950',
    simTrace: [],
    compilerDump: {
      irFileName: 'fused_gemm_vec_950.mlir',
      irTextLines: [...DEFAULT_IR_TEXT_LINES],
      pcToIrMap: [...DEFAULT_PC_TO_IR_MAP],
      memoryPlan: [...DEFAULT_MEMORY_PLAN],
    },
    onChipPmu: ONCHIP_PMU_SUMMARY,
  },
};

const A3_SIM_TRACE: CannSimTraceRecord[] = RAW_SIM_TRACE.filter((r) => r.pipe !== 'RF').map(
  (r, idx) => ({ ...r, seq: idx + 1 })
);

const A3_MEMORY_PLAN: CannStaticBufferPlan[] = DEFAULT_MEMORY_PLAN.filter(
  (b) => b.mem !== 'RF0' && b.mem !== 'RF1'
).map((b) => {
  if (b.mem === 'L0C') {
    return {
      ...b,
      offsetKiB: b.offsetKiB >= 128 ? 64 : 0,
      sizeKiB: 64,
    };
  }
  return b;
});

const A3_PC_TO_IR_MAP: CannPcIrBinding[] = DEFAULT_PC_TO_IR_MAP.filter(
  (p) => p.pipe !== 'RF'
);

const A3_ONCHIP_PMU_SUMMARY: CannOnChipPmuSummary = {
  ...ONCHIP_PMU_SUMMARY,
  socVersion: 'Ascend910_93',
  freqGHz: 1.85,
  gmReadGBs: 920,
  gmWriteGBs: 460,
  pipeMetrics: ONCHIP_PMU_SUMMARY.pipeMetrics.map((m) =>
    m.trackIdx === 8 || m.trackIdx === 13
      ? { ...m, activePct: 0, stallPct: 0, realizedGBs: 0, totalKiB: 0 }
      : m
  ),
  peakBufferKiB: {
    L1: 469,
    L0A: 64,
    L0B: 64,
    L0C: 128,
    UB0: 184,
    UB1: 184,
  },
};

export const ASCEND_A3_DATASET_PRESETS: Record<
  Exclude<CannDatasetProfileId, 'custom'>,
  CannArtifactBundle
> = {
  sim_full: {
    ...CANN_DATASET_PRESETS.sim_full,
    socVersion: 'Ascend910_93',
    freqGHz: 1.85,
    kernelName: 'fused_gemm_vec_a3',
    simTrace: A3_SIM_TRACE,
    compilerDump: {
      irFileName: 'fused_gemm_vec_a3.mlir',
      irTextLines: DEFAULT_IR_TEXT_LINES.map((l) =>
        l.replace('Ascend 950', 'Ascend A3 (910C)').replace('fused_gemm_vec_950', 'fused_gemm_vec_a3')
      ),
      pcToIrMap: A3_PC_TO_IR_MAP,
      memoryPlan: A3_MEMORY_PLAN,
    },
  },
  sim_no_debug: {
    ...CANN_DATASET_PRESETS.sim_no_debug,
    socVersion: 'Ascend910_93',
    freqGHz: 1.85,
    kernelName: 'fused_gemm_vec_a3 (stripped)',
    simTrace: A3_SIM_TRACE,
    compilerDump: undefined,
  },
  onchip_pmu: {
    ...CANN_DATASET_PRESETS.onchip_pmu,
    socVersion: 'Ascend910_93',
    freqGHz: 1.85,
    kernelName: 'fused_gemm_vec_a3',
    simTrace: [],
    compilerDump: {
      irFileName: 'fused_gemm_vec_a3.mlir',
      irTextLines: DEFAULT_IR_TEXT_LINES.map((l) =>
        l.replace('Ascend 950', 'Ascend A3 (910C)').replace('fused_gemm_vec_950', 'fused_gemm_vec_a3')
      ),
      pcToIrMap: A3_PC_TO_IR_MAP,
      memoryPlan: A3_MEMORY_PLAN,
    },
    onChipPmu: A3_ONCHIP_PMU_SUMMARY,
  },
};

export function getCannDatasetPresets(
  hwProfileId: HardwareProfileId
): Record<Exclude<CannDatasetProfileId, 'custom'>, CannArtifactBundle> {
  return hwProfileId === 'ascend_a3' ? ASCEND_A3_DATASET_PRESETS : CANN_DATASET_PRESETS;
}
