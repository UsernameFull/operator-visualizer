import memoryCapacities from '../../tools/memory-capacities.json';
import {
  AIC_SUBUNITS as ASCEND950_AIC_SUBUNITS,
  BUFFER_REGIONS as ASCEND950_BUFFER_REGIONS,
  BUS_ROUTES as ASCEND950_BUS_ROUTES,
  COMPUTE_CARDS as ASCEND950_COMPUTE_CARDS,
  MEM_MODULES as ASCEND950_MEM_MODULES,
  PORT_BADGES as ASCEND950_PORT_BADGES,
  WATERMARK_BUFFERS as ASCEND950_WATERMARK_BUFFERS,
} from './chipGeometry';
import type {
  AicSubunitDef,
  BufferRegionDef,
  BusRouteDef,
  ComputeCardDef,
  MemModuleDef,
  PortBadgeDef,
  WatermarkBufferDef,
  WatermarkBufferId,
} from '../types/pipeline';

export type HardwareProfileId = 'ascend950' | 'ascend_a3' | 'ascend910b3';

export interface HardwareSpecItem {
  label: string;
  value: string;
  note?: string;
}

export interface ChipHardwareProfile {
  id: HardwareProfileId;
  badgeText: string;
  shortName: string;
  name: string;
  socVersion: string;
  socAliases: readonly string[];
  archLabel: string;
  canvasTagline: string;
  freqGHz: number;
  hasSimdRf: boolean;
  /** Optional architectural note rendered inside AIV-0 / AIV-1 footer when no SIMD RF module is present */
  aivFooterNote?: string;
  /** Default single-tile L0C size in KiB for fallback heuristics */
  l0cTileKiB: number;
  /** System & SoC-level hardware configuration specs */
  systemSpecs: readonly HardwareSpecItem[];
  /** Per-core microarchitecture & on-chip memory configuration specs */
  coreSpecs: readonly HardwareSpecItem[];
  /** Per-bus peak bandwidth specs for UI comparison */
  busSpecs: readonly HardwareSpecItem[];
  watermarkBuffers: readonly WatermarkBufferDef[];
  bufferCaps: Record<WatermarkBufferId, number>;
  memModules: Record<string, MemModuleDef>;
  bufferRegions: readonly BufferRegionDef[];
  computeCards: Record<'Cube' | 'FixPipe' | 'Vec0' | 'Vec1', ComputeCardDef>;
  aicSubunits: readonly AicSubunitDef[];
  portBadges: readonly PortBadgeDef[];
  busRoutes: Record<string, BusRouteDef>;
}

const ASCEND950_PROFILE: ChipHardwareProfile = {
  id: 'ascend950',
  badgeText: '950',
  shortName: 'Ascend 950',
  name: 'Ascend 950 (DaVinci Next)',
  socVersion: 'Ascend950',
  socAliases: ['ascend950', '950'],
  archLabel: 'DaVinci Next · 1 AIC + 2 AIV · SIMD RF',
  canvasTagline: 'Ascend 950 · 1.80 GHz · L1 512K · L0C 256K · UB 256K · SIMD RF 8K',
  freqGHz: 1.8,
  hasSimdRf: true,
  l0cTileKiB: 128,
  systemSpecs: [
    { label: '芯片 / SoC 代号', value: 'Ascend 950', note: '新一代达芬奇片上架构' },
    { label: '核心组织比例', value: '1 AIC : 2 AIV', note: 'Cube 与双 Vector 核解耦协作' },
    { label: 'AI Core 主频', value: '1.80 GHz', note: 'Cycle ↔ 时间换算基准' },
    { label: 'Vector 向量架构', value: '256B SIMD + 8 KiB RF', note: '支持 VF/RF 独立寄存器流水阶段' },
    { label: '片上累加精度', value: 'FP16/BF16 → FP32', note: 'FixPipe 随路量化与类型转换' },
    { label: 'GM↔L1 端口峰值', value: '1600 GB/s', note: '单核组 MTE2 理论吞吐上限' },
  ],
  coreSpecs: [
    { label: 'L1 Buffer', value: '512 KiB', note: 'A/B 双缓冲驻留 + 预留区' },
    { label: 'L0A / L0B', value: '64 KiB / 64 KiB', note: 'Ping/Pong 2 × 32 KiB 分形输入' },
    { label: 'L0C (FP32 Acc)', value: '256 KiB', note: 'Ping/Pong 2 × 128 KiB 累加器' },
    { label: 'Unified Buffer (UB)', value: '256 KiB × 2 AIV', note: '每 Vector 核独立 256 KiB' },
    { label: 'SIMD RF', value: '8 KiB × 2 AIV', note: 'Ping/Pong 2 × 4 KiB 向量寄存器文件' },
    { label: 'BiasTable / FP Buffer', value: '16 KiB / 16 KiB', note: 'Cube 偏置表 & FixPipe 参数缓冲' },
    { label: 'AIC DCache', value: '32 KiB', note: 'Scalar 标量一级数据缓存' },
    { label: 'Cube 矩阵阵列', value: '16×16×16 FP16 MAC', note: '每拍矩阵乘累加阵列' },
  ],
  busSpecs: [
    { label: 'GM → L1 (MTE2)', value: '1600 GB/s', note: '85.3 KiB 标称分块' },
    { label: 'L1 → L0A/L0B (MTE1)', value: '2400 GB/s', note: '32 KiB 分形搬运' },
    { label: 'L0A/L0B → Cube', value: '3200 GB/s', note: '矩阵操作数供给' },
    { label: 'Cube → L0C', value: '4096 GB/s', note: 'FP32 累加写回' },
    { label: 'L0C → FixPipe → GM', value: '3200 / 1600 GB/s', note: 'FP32→FP16 随路写回' },
    { label: 'GM ↔ UB (MTE2/MTE3)', value: '1200 / 1000 GB/s', note: 'AIV-0 / AIV-1 独立通道' },
    { label: 'UB ↔ Vec / RF', value: '2400 / 1600 GB/s', note: '含 VF_Load / VF_Store' },
  ],
  watermarkBuffers: ASCEND950_WATERMARK_BUFFERS,
  bufferCaps: memoryCapacities.ascend950,
  memModules: ASCEND950_MEM_MODULES,
  bufferRegions: ASCEND950_BUFFER_REGIONS,
  computeCards: ASCEND950_COMPUTE_CARDS,
  aicSubunits: ASCEND950_AIC_SUBUNITS,
  portBadges: ASCEND950_PORT_BADGES,
  busRoutes: ASCEND950_BUS_ROUTES,
};

const ASCEND_A3_WATERMARK_BUFFERS: readonly WatermarkBufferDef[] = [
  { id: 'L1',  label: 'L1',  capKiB: 512, color: '#2563eb', defaultVisible: true },
  { id: 'L0A', label: 'L0A', capKiB: 64,  color: '#0891b2', defaultVisible: false },
  { id: 'L0B', label: 'L0B', capKiB: 64,  color: '#0284c7', defaultVisible: false },
  { id: 'L0C', label: 'L0C', capKiB: 128, color: '#6366f1', defaultVisible: false },
  { id: 'UB0', label: 'UB0', capKiB: 192, color: '#059669', defaultVisible: true },
  { id: 'UB1', label: 'UB1', capKiB: 192, color: '#7c3aed', defaultVisible: true },
];

const ASCEND_A3_MEM_MODULES: Record<string, MemModuleDef> = {
  GM_A:   { id: 'GM_A',   title: 'A_gm (HBM2e)',   capKiB: 512, cols: 12, rows: 3, x: 34,   y: 62,  w: 182, h: 164, vp: { x: 46,   y: 112, w: 158, h: 102 } },
  GM_B:   { id: 'GM_B',   title: 'B_gm (HBM2e)',   capKiB: 512, cols: 12, rows: 3, x: 34,   y: 238, w: 182, h: 164, vp: { x: 46,   y: 288, w: 158, h: 102 } },
  GM_Y:   { id: 'GM_Y',   title: 'Y_gm (HBM2e)',   capKiB: 512, cols: 12, rows: 3, x: 34,   y: 414, w: 182, h: 164, vp: { x: 46,   y: 464, w: 158, h: 102 } },
  GM_Out: { id: 'GM_Out', title: 'Out_gm (HBM2e)', capKiB: 512, cols: 12, rows: 3, x: 34,   y: 590, w: 182, h: 164, vp: { x: 46,   y: 640, w: 158, h: 102 } },
  L1:     { id: 'L1',     title: 'L1',             capKiB: 512, cols: 32, rows: 6, x: 320,  y: 54,  w: 364, h: 204, vp: { x: 332,  y: 108, w: 340, h: 138 } },
  L0A:    { id: 'L0A',    title: 'L0A',            capKiB: 64,  cols: 16, rows: 3, x: 754,  y: 54,  w: 210, h: 96,  vp: { x: 766,  y: 96,  w: 186, h: 42  } },
  L0B:    { id: 'L0B',    title: 'L0B',            capKiB: 64,  cols: 16, rows: 3, x: 754,  y: 162, w: 210, h: 96,  vp: { x: 766,  y: 204, w: 186, h: 42  } },
  L0C:    { id: 'L0C',    title: 'L0C',            capKiB: 128, cols: 16, rows: 4, x: 1286, y: 54,  w: 308, h: 204, vp: { x: 1298, y: 108, w: 284, h: 138 } },
  UB0:    { id: 'UB0',    title: 'UB',             capKiB: 192, cols: 32, rows: 6, x: 320,  y: 468, w: 356, h: 244, vp: { x: 332,  y: 524, w: 332, h: 174 } },
  UB1:    { id: 'UB1',    title: 'UB',             capKiB: 192, cols: 32, rows: 6, x: 1010, y: 468, w: 356, h: 244, vp: { x: 1022, y: 524, w: 332, h: 174 } },
};

const ASCEND_A3_BUFFER_REGIONS: readonly BufferRegionDef[] = [
  { id: 'GM/A_gm',   mem: 'GM_A',   group: 'gm',   stream: 'A',    r0: 0, r1: 2, c0: 0,  c1: 11, bytesStr: '[0, 512K) B',       alwaysCommitted: true },
  { id: 'GM/B_gm',   mem: 'GM_B',   group: 'gm',   stream: 'B',    r0: 0, r1: 2, c0: 0,  c1: 11, bytesStr: '[512K, 1024K) B',   alwaysCommitted: true },
  { id: 'GM/Y_gm',   mem: 'GM_Y',   group: 'gm',   stream: 'FixP', r0: 0, r1: 2, c0: 0,  c1: 11, bytesStr: '[1024K, 1536K) B' },
  { id: 'GM/Out_gm', mem: 'GM_Out', group: 'gm',   stream: 'Out',  r0: 0, r1: 2, c0: 0,  c1: 11, bytesStr: '[1536K, 2048K) B' },

  { id: 'L1/A0',     mem: 'L1',     group: 'aic',  stream: 'A',    r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 85.3K) B' },
  { id: 'L1/A1',     mem: 'L1',     group: 'aic',  stream: 'A',    r0: 0, r1: 1, c0: 16, c1: 31, bytesStr: '[85.3K, 170.6K) B' },
  { id: 'L1/B0',     mem: 'L1',     group: 'aic',  stream: 'B',    r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[170.6K, 256K) B' },
  { id: 'L1/B1',     mem: 'L1',     group: 'aic',  stream: 'B',    r0: 2, r1: 3, c0: 16, c1: 31, bytesStr: '[256K, 341.3K) B' },
  { id: 'L1/Rsv',    mem: 'L1',     group: 'aic',  stream: 'Rsv',  r0: 4, r1: 5, c0: 0,  c1: 23, bytesStr: '[341.3K, 469.3K) B', reservedOnly: true },

  { id: 'L0A/0',     mem: 'L0A',    group: 'aic',  stream: 'A',    r0: 0, r1: 2, c0: 0,  c1: 7,  bytesStr: '[0, 32K) B' },
  { id: 'L0A/1',     mem: 'L0A',    group: 'aic',  stream: 'A',    r0: 0, r1: 2, c0: 8,  c1: 15, bytesStr: '[32K, 64K) B' },
  { id: 'L0B/0',     mem: 'L0B',    group: 'aic',  stream: 'B',    r0: 0, r1: 2, c0: 0,  c1: 7,  bytesStr: '[0, 32K) B' },
  { id: 'L0B/1',     mem: 'L0B',    group: 'aic',  stream: 'B',    r0: 0, r1: 2, c0: 8,  c1: 15, bytesStr: '[32K, 64K) B' },

  // Ascend A3 (Ascend910_93) L0C = 128 KiB (2 × 64 KiB double buffer)
  { id: 'L0C/0',     mem: 'L0C',    group: 'aic',  stream: 'C',    r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 64K) B' },
  { id: 'L0C/1',     mem: 'L0C',    group: 'aic',  stream: 'C',    r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[64K, 128K) B' },

  // Ascend A3 (Ascend910_93) UB = 192 KiB per AIV (32 × 6 = 192 slots, 1 KiB/slot; Direct UB Vector, no RF)
  { id: 'UB0/In0',   mem: 'UB0',    group: 'aiv0', stream: 'Y_in', r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 32K) B' },
  { id: 'UB0/In1',   mem: 'UB0',    group: 'aiv0', stream: 'Y_in', r0: 0, r1: 1, c0: 16, c1: 31, bytesStr: '[32K, 64K) B' },
  { id: 'UB0/Tmp0',  mem: 'UB0',    group: 'aiv0', stream: 'Tmp',  r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[64K, 96K) B' },
  { id: 'UB0/Tmp1',  mem: 'UB0',    group: 'aiv0', stream: 'Tmp',  r0: 2, r1: 3, c0: 16, c1: 31, bytesStr: '[96K, 128K) B' },
  { id: 'UB0/Out0',  mem: 'UB0',    group: 'aiv0', stream: 'Out',  r0: 4, r1: 4, c0: 0,  c1: 15, bytesStr: '[128K, 144K) B' },
  { id: 'UB0/Out1',  mem: 'UB0',    group: 'aiv0', stream: 'Out',  r0: 4, r1: 4, c0: 16, c1: 31, bytesStr: '[144K, 160K) B' },
  { id: 'UB0/Rsv',   mem: 'UB0',    group: 'aiv0', stream: 'Rsv',  r0: 5, r1: 5, c0: 0,  c1: 23, bytesStr: '[160K, 184K) B', reservedOnly: true },

  { id: 'UB1/In0',   mem: 'UB1',    group: 'aiv1', stream: 'Y_in', r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 32K) B' },
  { id: 'UB1/In1',   mem: 'UB1',    group: 'aiv1', stream: 'Y_in', r0: 0, r1: 1, c0: 16, c1: 31, bytesStr: '[32K, 64K) B' },
  { id: 'UB1/Tmp0',  mem: 'UB1',    group: 'aiv1', stream: 'Tmp',  r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[64K, 96K) B' },
  { id: 'UB1/Tmp1',  mem: 'UB1',    group: 'aiv1', stream: 'Tmp',  r0: 2, r1: 3, c0: 16, c1: 31, bytesStr: '[96K, 128K) B' },
  { id: 'UB1/Out0',  mem: 'UB1',    group: 'aiv1', stream: 'Out',  r0: 4, r1: 4, c0: 0,  c1: 15, bytesStr: '[128K, 144K) B' },
  { id: 'UB1/Out1',  mem: 'UB1',    group: 'aiv1', stream: 'Out',  r0: 4, r1: 4, c0: 16, c1: 31, bytesStr: '[144K, 160K) B' },
  { id: 'UB1/Rsv',   mem: 'UB1',    group: 'aiv1', stream: 'Rsv',  r0: 5, r1: 5, c0: 0,  c1: 23, bytesStr: '[160K, 184K) B', reservedOnly: true },
];

const ASCEND_A3_COMPUTE_CARDS: Record<'Cube' | 'FixPipe' | 'Vec0' | 'Vec1', ComputeCardDef> = {
  Cube:    { id: 'Cube',    title: 'Cube',         spec: '16×16×16 FP16/BF16 矩阵乘累加阵列 (DaVinci v2)', coreGroup: 'AIC-0', trackIdx: 3,  x: 1026, y: 58,  w: 192, h: 100, activeBg: '#6366f1' },
  FixPipe: { id: 'FixPipe', title: 'FIXPIPE Cast', spec: 'L0C(128K) FP32→FP16 随路量化与写回单元',           coreGroup: 'AIC-0', trackIdx: 4,  x: 1026, y: 172, w: 192, h: 84,  activeBg: '#d97706' },
  Vec0:    { id: 'Vec0',    title: 'Vector',       spec: '256B SIMD 向量引擎 · 直连 UB (AIV-0)',             coreGroup: 'AIV-0', trackIdx: 7,  x: 758,  y: 492, w: 160, h: 196, activeBg: '#059669' },
  Vec1:    { id: 'Vec1',    title: 'Vector',       spec: '256B SIMD 向量引擎 · 直连 UB (AIV-1)',             coreGroup: 'AIV-1', trackIdx: 12, x: 1448, y: 492, w: 160, h: 196, activeBg: '#059669' },
};

const ASCEND_A3_AIC_SUBUNITS: readonly AicSubunitDef[] = [
  { id: 'BT',     label: 'BT · BiasTable', cap: '0.5/1 KiB', desc: 'Cube 偏置表缓冲 (Ascend910_93: 1 KiB)',        trackIdx: null, x: 320,  y: 318, w: 298, h: 48 },
  { id: 'FPBuf',  label: 'FP Buffer',      cap: '3/7 KiB',   desc: 'FixPipe 量化/激活参数缓冲 (Ascend910_93: 7 KiB)', trackIdx: null, x: 636,  y: 318, w: 298, h: 48 },
  { id: 'Scalar', label: 'Scalar',         cap: '控制流水',   desc: 'AIC 标量控制与循环发射单元 (1.85 GHz)',         trackIdx: 0,    x: 952,  y: 318, w: 304, h: 48 },
  { id: 'DCache', label: 'AIC · DCache',   cap: '12/32 KiB', desc: 'Scalar 数据一级缓存',                           trackIdx: null, x: 1274, y: 318, w: 320, h: 48 },
];

const ASCEND_A3_PORT_BADGES: readonly PortBadgeDef[] = [
  { id: 'aic_mte2',  title: 'MTE2', subtitle: 'HBM2e GM → L1 矩阵加载引擎', coreGroup: 'AIC-0', pipe: 'MTE2', trackIdx: 1,  routes: ['gm_to_l1_a', 'gm_to_l1_b'], nominalKiB: 85.3, peakGBs: 1024, x: 240, y: 136, w: 52, h: 34 },
  { id: 'aiv0_mte2', title: 'MTE2', subtitle: 'HBM2e GM → UB0 向量加载引擎', coreGroup: 'AIV-0', pipe: 'MTE2', trackIdx: 6,  routes: ['gm_to_ub0'],                nominalKiB: 32,   peakGBs: 800,  x: 240, y: 505, w: 52, h: 34 },
  { id: 'aiv0_mte3', title: 'MTE3', subtitle: 'UB0 → HBM2e GM 向量写回引擎', coreGroup: 'AIV-0', pipe: 'MTE3', trackIdx: 9,  routes: ['ub0_to_gm'],                nominalKiB: 16,   peakGBs: 640,  x: 240, y: 585, w: 52, h: 34 },
  { id: 'aiv1_mte2', title: 'MTE2', subtitle: 'HBM2e GM → UB1 向量加载引擎', coreGroup: 'AIV-1', pipe: 'MTE2', trackIdx: 11, routes: ['gm_to_ub1'],                nominalKiB: 32,   peakGBs: 800,  x: 930, y: 505, w: 52, h: 34 },
  { id: 'aiv1_mte3', title: 'MTE3', subtitle: 'UB1 → HBM2e GM 向量写回引擎', coreGroup: 'AIV-1', pipe: 'MTE3', trackIdx: 14, routes: ['ub1_to_gm'],                nominalKiB: 16,   peakGBs: 640,  x: 930, y: 585, w: 52, h: 34 },
];

const ASCEND_A3_BUS_ROUTES: Record<string, BusRouteDef> = {
  gm_to_l1_a:  { name: 'GM → L1 (Matrix A · HBM2e)', srcLabel: 'GM/A_gm', dstLabel: 'L1/A',      pipe: 'MTE2',   trackIdx: 1,  nominalKiB: 85.3, peakGBs: 1024, pts: [[228, 128], [320, 128]], dashed: false },
  gm_to_l1_b:  { name: 'GM → L1 (Matrix B · HBM2e)', srcLabel: 'GM/B_gm', dstLabel: 'L1/B',      pipe: 'MTE2',   trackIdx: 1,  nominalKiB: 85.3, peakGBs: 1024, pts: [[228, 178], [320, 178]], dashed: false },
  l1_to_l0a:   { name: 'L1 → L0A (MTE1 分形加载)',    srcLabel: 'L1/A',    dstLabel: 'L0A',       pipe: 'MTE1',   trackIdx: 2,  nominalKiB: 32,   peakGBs: 1600, pts: [[684, 102], [754, 102]], dashed: false, capsule: { text: 'MTE1', x: 719, y: 86 } },
  l1_to_l0b:   { name: 'L1 → L0B (MTE1 分形加载)',    srcLabel: 'L1/B',    dstLabel: 'L0B',       pipe: 'MTE1',   trackIdx: 2,  nominalKiB: 32,   peakGBs: 1600, pts: [[684, 210], [754, 210]], dashed: false, capsule: { text: 'MTE1', x: 719, y: 194 } },
  l0a_to_cube: { name: 'L0A → Cube 左矩阵输入',       srcLabel: 'L0A',     dstLabel: 'Cube',      pipe: 'Cube',   trackIdx: 3,  nominalKiB: 32,   peakGBs: 2048, pts: [[964, 96], [1026, 96]], dashed: false },
  l0b_to_cube: { name: 'L0B → Cube 右矩阵输入',       srcLabel: 'L0B',     dstLabel: 'Cube',      pipe: 'Cube',   trackIdx: 3,  nominalKiB: 32,   peakGBs: 2048, pts: [[964, 202], [994, 202], [994, 134], [1026, 134]], dashed: false },
  cube_to_l0c: { name: 'Cube → L0C FP32 累加写',      srcLabel: 'Cube',    dstLabel: 'L0C',       pipe: 'Cube',   trackIdx: 3,  nominalKiB: 64,   peakGBs: 2560, pts: [[1218, 108], [1286, 108]], dashed: false },
  l0c_to_fixp: { name: 'L0C → FixPipe (FP32 读出)',   srcLabel: 'L0C',     dstLabel: 'FixPipe',   pipe: 'FixP',   trackIdx: 4,  nominalKiB: 64,   peakGBs: 2048, pts: [[1286, 208], [1218, 208]], dashed: false, label: { text: 'FP32', x: 1252, y: 198 } },
  fixp_to_gm:  { name: 'FixPipe → GM[Y] 随路量化写回', srcLabel: 'FixPipe', dstLabel: 'GM/Y_gm',   pipe: 'FixP',   trackIdx: 4,  nominalKiB: 32,   peakGBs: 1024, pts: [[1122, 256], [1122, 398], [266, 398], [266, 468], [228, 468]], dashed: true, label: { text: 'FIXPIPE → GM[Y]', x: 690, y: 391 } },
  gm_to_ub0:   { name: 'GM[Y] → UB0 (AIV-0 加载)',    srcLabel: 'GM/Y_gm', dstLabel: 'UB0/In',    pipe: 'MTE2',   trackIdx: 6,  nominalKiB: 32,   peakGBs: 800,  pts: [[228, 522], [320, 522]], dashed: false },
  ub0_to_gm:   { name: 'UB0 → GM[Out] (AIV-0 写回)',  srcLabel: 'UB0/Out', dstLabel: 'GM/Out_gm', pipe: 'MTE3',   trackIdx: 9,  nominalKiB: 16,   peakGBs: 640,  pts: [[320, 602], [228, 602]], dashed: false },
  ub0_to_vec0: { name: 'UB0 → Vec0 (Direct UB 读)',   srcLabel: 'UB0/In',  dstLabel: 'Vec0',      pipe: 'Vector', trackIdx: 7,  nominalKiB: 32,   peakGBs: 1600, pts: [[676, 550], [758, 550]], dashed: false, capsule: { text: 'UB直读', x: 717, y: 530 } },
  vec0_to_ub0: { name: 'Vec0 → UB0 (Direct UB 写)',   srcLabel: 'Vec0',    dstLabel: 'UB0/Out',   pipe: 'Vector', trackIdx: 7,  nominalKiB: 32,   peakGBs: 1600, pts: [[758, 624], [676, 624]], dashed: false, capsule: { text: 'UB直写', x: 717, y: 646 } },
  gm_to_ub1:   { name: 'GM[Y] → UB1 (AIV-1 加载)',    srcLabel: 'GM/Y_gm', dstLabel: 'UB1/In',    pipe: 'MTE2',   trackIdx: 11, nominalKiB: 32,   peakGBs: 800,  pts: [[228, 444], [280, 444], [280, 408], [964, 408], [964, 522], [1010, 522]], dashed: false },
  ub1_to_gm:   { name: 'UB1 → GM[Out] (AIV-1 写回)',  srcLabel: 'UB1/Out', dstLabel: 'GM/Out_gm', pipe: 'MTE3',   trackIdx: 14, nominalKiB: 16,   peakGBs: 640,  pts: [[1010, 602], [964, 602], [964, 804], [266, 804], [266, 662], [228, 662]], dashed: false },
  ub1_to_vec1: { name: 'UB1 → Vec1 (Direct UB 读)',   srcLabel: 'UB1/In',  dstLabel: 'Vec1',      pipe: 'Vector', trackIdx: 12, nominalKiB: 32,   peakGBs: 1600, pts: [[1366, 550], [1448, 550]], dashed: false, capsule: { text: 'UB直读', x: 1407, y: 530 } },
  vec1_to_ub1: { name: 'Vec1 → UB1 (Direct UB 写)',   srcLabel: 'Vec1',    dstLabel: 'UB1/Out',   pipe: 'Vector', trackIdx: 12, nominalKiB: 32,   peakGBs: 1600, pts: [[1448, 624], [1366, 624]], dashed: false, capsule: { text: 'UB直写', x: 1407, y: 646 } },
};

const ASCEND_A3_PROFILE: ChipHardwareProfile = {
  id: 'ascend_a3',
  badgeText: 'A3',
  shortName: 'Ascend A3',
  name: 'Ascend A3 (910C · Ascend910_93)',
  socVersion: 'Ascend910_93',
  socAliases: ['ascend910_93', 'ascend_a3', 'ascenda3', '910c', '910_93', 'a3', 'atlas a3'],
  archLabel: 'DaVinci v2 · 1 AIC : 2 AIV · Dual-Die 910C',
  canvasTagline: 'Ascend A3 (910C) · 1.85 GHz · L1 512K · L0C 128K · UB 192K · Direct UB SIMD',
  freqGHz: 1.85,
  hasSimdRf: false,
  aivFooterNote: 'AIV Scalar · 256B Direct-UB Vector 流水（Ascend910_93 无独立 SIMD RF）',
  l0cTileKiB: 64,
  systemSpecs: [
    { label: '芯片 / SoC 代号', value: 'Ascend 910C (Ascend910_93)', note: '双 Die 合封 OAM 模组 · Atlas A3' },
    { label: 'AI Core 规模', value: '48 AIC + 96 AIV / NPU', note: '单 Die 24 AIC + 48 AIV (1:2 分离式)' },
    { label: '稠密算力 (FP16 / BF16)', value: '~750–800 TFLOPS / NPU', note: 'Atlas 800T/I A3 八卡节点 ~6.0 PFLOPS' },
    { label: '整型算力 (INT8)', value: '~1500–1600 TOPS / NPU', note: '推理/量化计算峰值' },
    { label: '片外内存 (HBM2e)', value: '128 GB · 3.2 TB/s', note: '单 Die 64 GB HBM2e · 1.6 TB/s' },
    { label: 'Scale-Up 高速互联', value: '784 GB/s 双向 HCCS / 灵衢', note: 'Atlas 900 A3 SuperPoD 最大 384 NPU 超节点' },
    { label: '标准整机节点', value: 'Atlas 800T A3 / 800I A3', note: '8× 昇腾 A3 NPU + 4× 鲲鹏 920 + 400G RoCE' },
    { label: 'AI Core 主频', value: '1.85 GHz', note: 'DaVinci v2 标称核心频率' },
  ],
  coreSpecs: [
    { label: 'L1 Buffer', value: '512 KiB', note: 'Matrix A/B 双缓冲驻留与预留区' },
    { label: 'L0A / L0B', value: '64 KiB / 64 KiB', note: 'Ping/Pong 2 × 32 KiB 分形输入' },
    { label: 'L0C (FP32 Acc)', value: '128 KiB', note: 'Ping/Pong 2 × 64 KiB（较 950 减半）' },
    { label: 'Unified Buffer (UB)', value: '192 KiB × 2 AIV', note: '每 Vector 核 192 KiB（更紧凑，易触发 Spill）' },
    { label: 'SIMD RF', value: '无独立 SIMD RF', note: 'Vector 256B SIMD 直接读写 UB' },
    { label: 'BiasTable (BT)', value: '1 KiB', note: 'CANN Ascend910_93 偏置表缓冲规格' },
    { label: 'FixPipe Buffer (FB)', value: '7 KiB', note: 'FixPipe 随路量化 / 激活参数缓冲' },
    { label: 'AIC DCache', value: '32 KiB', note: 'Scalar 标量一级数据缓存' },
  ],
  busSpecs: [
    { label: 'HBM2e GM → L1 (MTE2)', value: '1024 GB/s', note: '单核组 MTE2 有效峰值带宽' },
    { label: 'L1 → L0A/L0B (MTE1)', value: '1600 GB/s', note: '32 KiB 分形搬运通路' },
    { label: 'L0A/L0B → Cube', value: '2048 GB/s', note: '16×16×16 MAC 矩阵操作数供给' },
    { label: 'Cube → L0C', value: '2560 GB/s', note: '64 KiB/tile FP32 累加写回' },
    { label: 'L0C → FixPipe → GM', value: '2048 / 1024 GB/s', note: 'FP32→FP16 随路写回 HBM2e' },
    { label: 'GM ↔ UB (MTE2/MTE3)', value: '800 / 640 GB/s', note: 'AIV-0 / AIV-1 独立访存端口' },
    { label: 'UB ↔ Vec (Direct UB)', value: '1600 GB/s', note: '256B SIMD 直连 UB 读写' },
  ],
  watermarkBuffers: ASCEND_A3_WATERMARK_BUFFERS,
  bufferCaps: memoryCapacities.directUB,
  memModules: ASCEND_A3_MEM_MODULES,
  bufferRegions: ASCEND_A3_BUFFER_REGIONS,
  computeCards: ASCEND_A3_COMPUTE_CARDS,
  aicSubunits: ASCEND_A3_AIC_SUBUNITS,
  portBadges: ASCEND_A3_PORT_BADGES,
  busRoutes: ASCEND_A3_BUS_ROUTES,
};

export const HARDWARE_PROFILES: Record<HardwareProfileId, ChipHardwareProfile> = {
  ascend910b3: {
    ...ASCEND_A3_PROFILE, id: 'ascend910b3', badgeText: '910B3', shortName: 'Ascend 910B3',
    name: 'Ascend 910B3', socVersion: 'Ascend910B3', socAliases: ['ascend910b3'],
    archLabel: 'Ascend 910B3 · 1 AIC : 2 AIV', canvasTagline: 'Ascend 910B3 · L1 512 KiB · UB 192 KiB',
    aivFooterNote: 'AIV · UB', freqGHz: 1.8,
    systemSpecs: [{label: 'AI Core', value: '20 Cube + 40 Vector', note: 'Ascend910B3.ini'}],
    coreSpecs: [{label: 'L1 / L0A / L0B / L0C / UB', value: '512 / 64 / 64 / 128 / 192 KiB', note: 'Ascend910B3.ini'}],
    busSpecs: [], aicSubunits: [],
  },
  ascend950: ASCEND950_PROFILE,
  ascend_a3: ASCEND_A3_PROFILE,
};

export const HARDWARE_PROFILE_LIST: readonly ChipHardwareProfile[] = [
  ASCEND950_PROFILE,
  ASCEND_A3_PROFILE,
];

export function resolveHardwareProfile(socVersion?: string): ChipHardwareProfile {
  if (!socVersion) return ASCEND950_PROFILE;
  const normalized = socVersion.trim().toLowerCase();
  if (normalized === 'ascend910b3') return HARDWARE_PROFILES.ascend910b3;
  for (const profile of HARDWARE_PROFILE_LIST) {
    if (profile.socVersion.toLowerCase() === normalized) return profile;
    if (profile.socAliases.some((a) => normalized.includes(a))) return profile;
  }
  return ASCEND950_PROFILE;
}
