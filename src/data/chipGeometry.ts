import { hsl } from 'd3';
import type {
  AicSubunitDef,
  BufferRegionDef,
  BusRouteDef,
  ComputeCardDef,
  IRLine,
  MemModuleDef,
  PipeType,
  PortBadgeDef,
  StreamColorSpec,
  BaseStream,
  StreamType,
  SyncLinkDef,
  WatermarkBufferDef,
} from '../types/pipeline';

export const STREAM_COLORS: Record<BaseStream, StreamColorSpec> = {
  A:      { hex: '#2563eb', name: 'Matrix A' },
  B:      { hex: '#0891b2', name: 'Matrix B' },
  C:      { hex: '#6366f1', name: 'Cube Acc (L0C)' },
  FixP:   { hex: '#d97706', name: 'FixPipe Cast' },
  Y_in:   { hex: '#7c3aed', name: 'AIV Load' },
  Tmp:    { hex: '#059669', name: 'Vector Compute' },
  RF:     { hex: '#ea580c', name: 'SIMD RF' },
  Out:    { hex: '#e11d48', name: 'Out' },
  Rsv:    { hex: '#0f766e', name: 'Reserved' },
  Unknown: { hex: '#737987', name: '用途未解析' },
  Scalar: { hex: '#64748b', name: 'Scalar Ctrl' },
};

const TENSOR_HUES = ['#ad6200', '#a12aae', '#007b86', '#594dbc', '#9c4532', '#3d792a', '#ad3471', '#3975ac'];

export function streamColor(stream: StreamType | undefined): StreamColorSpec {
  if (!stream) return STREAM_COLORS.Scalar;
  if (!stream.startsWith('tensor/')) return STREAM_COLORS[stream as BaseStream] ?? STREAM_COLORS.Tmp;
  const end = stream.indexOf('/', 7);
  const index = Number(stream.slice(7, end));
  // Large kernels can have more distinct IR results than the curated palette.
  const hex = TENSOR_HUES[index] ??= hsl((index * 137.508) % 360, 0.64, 0.40).formatHex();
  return {hex, name: stream.slice(end + 1)};
}

export const UB_ACCESS_COLORS = { read: '#1676b5', write: '#bd5114' } as const;

export function vectorUbAccess(route: BusRouteDef) {
  if (route.pipe !== 'Vector') return;
  if (route.srcLabel.startsWith('UB') && route.dstLabel.startsWith('Vec')) return 'read';
  if (route.dstLabel.startsWith('UB') && route.srcLabel.startsWith('Vec')) return 'write';
}

export const PIPE_COLORS: Record<PipeType, string> = {
  Scalar: '#64748b',
  MTE2:   '#2563eb',
  MTE1:   '#0891b2',
  Cube:   '#6366f1',
  FixP:   '#d97706',
  Vector: '#059669',
  RF:     '#ea580c',
  MTE3:   '#e11d48',
};

export const ITER_COLORS: readonly string[] = [
  '#2563eb', '#7c3aed', '#0891b2', '#059669',
  '#d97706', '#e11d48', '#6366f1', '#ea580c',
];

export const WATERMARK_BUFFERS: readonly WatermarkBufferDef[] = [
  { id: 'L1',  label: 'L1',  capKiB: 512, color: '#2563eb', defaultVisible: true },
  { id: 'L0A', label: 'L0A', capKiB: 64,  color: '#0891b2', defaultVisible: false },
  { id: 'L0B', label: 'L0B', capKiB: 64,  color: '#0284c7', defaultVisible: false },
  { id: 'L0C', label: 'L0C', capKiB: 256, color: '#6366f1', defaultVisible: false },
  { id: 'UB0', label: 'UB0', capKiB: 256, color: '#059669', defaultVisible: true },
  { id: 'UB1', label: 'UB1', capKiB: 256, color: '#7c3aed', defaultVisible: true },
];

export function hexToRgba(hex: string, alpha: number): string {
  const h = hex.replace('#', '');
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

export const CHIP_W = 1640;
export const CHIP_H = 820;

export const MEM_MODULES: Record<string, MemModuleDef> = {
  GM_A:   { id: 'GM_A',   title: 'A_gm',         capKiB: 512, cols: 12, rows: 3, x: 34,   y: 62,  w: 182, h: 164, vp: { x: 46,   y: 112, w: 158, h: 102 } },
  GM_B:   { id: 'GM_B',   title: 'B_gm',         capKiB: 512, cols: 12, rows: 3, x: 34,   y: 238, w: 182, h: 164, vp: { x: 46,   y: 288, w: 158, h: 102 } },
  GM_Y:   { id: 'GM_Y',   title: 'Y_gm',         capKiB: 512, cols: 12, rows: 3, x: 34,   y: 414, w: 182, h: 164, vp: { x: 46,   y: 464, w: 158, h: 102 } },
  GM_Out: { id: 'GM_Out', title: 'Out_gm',       capKiB: 512, cols: 12, rows: 3, x: 34,   y: 590, w: 182, h: 164, vp: { x: 46,   y: 640, w: 158, h: 102 } },
  L1:     { id: 'L1',     title: 'L1',           capKiB: 512, cols: 32, rows: 6, x: 320,  y: 54,  w: 364, h: 204, vp: { x: 332,  y: 108, w: 340, h: 138 } },
  L0A:    { id: 'L0A',    title: 'L0A',          capKiB: 64,  cols: 16, rows: 3, x: 754,  y: 54,  w: 210, h: 96,  vp: { x: 766,  y: 96,  w: 186, h: 42  } },
  L0B:    { id: 'L0B',    title: 'L0B',          capKiB: 64,  cols: 16, rows: 3, x: 754,  y: 162, w: 210, h: 96,  vp: { x: 766,  y: 204, w: 186, h: 42  } },
  L0C:    { id: 'L0C',    title: 'L0C',          capKiB: 256, cols: 16, rows: 4, x: 1286, y: 54,  w: 308, h: 204, vp: { x: 1298, y: 108, w: 284, h: 138 } },
  UB0:    { id: 'UB0',    title: 'UB',           capKiB: 256, cols: 32, rows: 8, x: 320,  y: 458, w: 356, h: 204, vp: { x: 332,  y: 514, w: 332, h: 136 } },
  RF0:    { id: 'RF0',    title: 'SIMD RF 上限',  capKiB: 8,   cols: 8,  rows: 1, x: 694,  y: 682, w: 224, h: 98,  vp: { x: 706,  y: 738, w: 200, h: 28  } },
  UB1:    { id: 'UB1',    title: 'UB',           capKiB: 256, cols: 32, rows: 8, x: 1010, y: 458, w: 356, h: 204, vp: { x: 1022, y: 514, w: 332, h: 136 } },
  RF1:    { id: 'RF1',    title: 'SIMD RF 上限',  capKiB: 8,   cols: 8,  rows: 1, x: 1384, y: 682, w: 224, h: 98,  vp: { x: 1396, y: 738, w: 200, h: 28  } },
};

export const BUFFER_REGIONS: readonly BufferRegionDef[] = [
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
  { id: 'L0C/0',     mem: 'L0C',    group: 'aic',  stream: 'C',    r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 128K) B' },
  { id: 'L0C/1',     mem: 'L0C',    group: 'aic',  stream: 'C',    r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[128K, 256K) B' },
  { id: 'UB0/In0',   mem: 'UB0',    group: 'aiv0', stream: 'Y_in', r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 32K) B' },
  { id: 'UB0/In1',   mem: 'UB0',    group: 'aiv0', stream: 'Y_in', r0: 0, r1: 1, c0: 16, c1: 31, bytesStr: '[32K, 64K) B' },
  { id: 'UB0/Tmp0',  mem: 'UB0',    group: 'aiv0', stream: 'Tmp',  r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[64K, 96K) B' },
  { id: 'UB0/Tmp1',  mem: 'UB0',    group: 'aiv0', stream: 'Tmp',  r0: 2, r1: 3, c0: 16, c1: 31, bytesStr: '[96K, 128K) B' },
  { id: 'UB0/Out0',  mem: 'UB0',    group: 'aiv0', stream: 'Out',  r0: 4, r1: 4, c0: 0,  c1: 15, bytesStr: '[128K, 144K) B' },
  { id: 'UB0/Out1',  mem: 'UB0',    group: 'aiv0', stream: 'Out',  r0: 4, r1: 4, c0: 16, c1: 31, bytesStr: '[144K, 160K) B' },
  { id: 'UB0/RF',    mem: 'UB0',    group: 'aiv0', stream: 'RF',   r0: 5, r1: 5, c0: 0,  c1: 15, bytesStr: '[160K, 176K) B' },
  { id: 'UB0/Rsv',   mem: 'UB0',    group: 'aiv0', stream: 'Rsv',  r0: 6, r1: 7, c0: 0,  c1: 23, bytesStr: '[192K, 240K) B', reservedOnly: true },
  { id: 'RF0/0',     mem: 'RF0',    group: 'aiv0', stream: 'RF',   r0: 0, r1: 0, c0: 0,  c1: 3,  bytesStr: '[0, 4K) B' },
  { id: 'RF0/1',     mem: 'RF0',    group: 'aiv0', stream: 'RF',   r0: 0, r1: 0, c0: 4,  c1: 7,  bytesStr: '[4K, 8K) B' },
  { id: 'UB1/In0',   mem: 'UB1',    group: 'aiv1', stream: 'Y_in', r0: 0, r1: 1, c0: 0,  c1: 15, bytesStr: '[0, 32K) B' },
  { id: 'UB1/In1',   mem: 'UB1',    group: 'aiv1', stream: 'Y_in', r0: 0, r1: 1, c0: 16, c1: 31, bytesStr: '[32K, 64K) B' },
  { id: 'UB1/Tmp0',  mem: 'UB1',    group: 'aiv1', stream: 'Tmp',  r0: 2, r1: 3, c0: 0,  c1: 15, bytesStr: '[64K, 96K) B' },
  { id: 'UB1/Tmp1',  mem: 'UB1',    group: 'aiv1', stream: 'Tmp',  r0: 2, r1: 3, c0: 16, c1: 31, bytesStr: '[96K, 128K) B' },
  { id: 'UB1/Out0',  mem: 'UB1',    group: 'aiv1', stream: 'Out',  r0: 4, r1: 4, c0: 0,  c1: 15, bytesStr: '[128K, 144K) B' },
  { id: 'UB1/Out1',  mem: 'UB1',    group: 'aiv1', stream: 'Out',  r0: 4, r1: 4, c0: 16, c1: 31, bytesStr: '[144K, 160K) B' },
  { id: 'UB1/RF',    mem: 'UB1',    group: 'aiv1', stream: 'RF',   r0: 5, r1: 5, c0: 0,  c1: 15, bytesStr: '[160K, 176K) B' },
  { id: 'UB1/Rsv',   mem: 'UB1',    group: 'aiv1', stream: 'Rsv',  r0: 6, r1: 7, c0: 0,  c1: 23, bytesStr: '[192K, 240K) B', reservedOnly: true },
  { id: 'RF1/0',     mem: 'RF1',    group: 'aiv1', stream: 'RF',   r0: 0, r1: 0, c0: 0,  c1: 3,  bytesStr: '[0, 4K) B' },
  { id: 'RF1/1',     mem: 'RF1',    group: 'aiv1', stream: 'RF',   r0: 0, r1: 0, c0: 4,  c1: 7,  bytesStr: '[4K, 8K) B' },
];

export const COMPUTE_CARDS: Record<'Cube' | 'FixPipe' | 'Vec0' | 'Vec1', ComputeCardDef> = {
  Cube:    { id: 'Cube',    title: 'Cube',         spec: '16×16×16 FP16 矩阵乘累加阵列', coreGroup: 'AIC-0', trackIdx: 3,  x: 1026, y: 58,  w: 192, h: 100, activeBg: '#6366f1' },
  FixPipe: { id: 'FixPipe', title: 'FIXPIPE Cast', spec: 'L0C FP32→FP16 后处理与写回单元', coreGroup: 'AIC-0', trackIdx: 4,  x: 1026, y: 172, w: 192, h: 84,  activeBg: '#d97706' },
  Vec0:    { id: 'Vec0',    title: 'Vector',       spec: '256B SIMD 向量算术引擎 (AIV-0)', coreGroup: 'AIV-0', trackIdx: 7,  x: 758,  y: 474, w: 160, h: 132, activeBg: '#059669' },
  Vec1:    { id: 'Vec1',    title: 'Vector',       spec: '256B SIMD 向量算术引擎 (AIV-1)', coreGroup: 'AIV-1', trackIdx: 12, x: 1448, y: 474, w: 160, h: 132, activeBg: '#059669' },
};

export const AIC_SUBUNITS: readonly AicSubunitDef[] = [
  { id: 'BT',     label: 'BT · BiasTable', cap: '8/16 KiB',  desc: 'Cube 偏置表高速缓存',         trackIdx: null, x: 320,  y: 318, w: 298, h: 48 },
  { id: 'FPBuf',  label: 'FP Buffer',      cap: '6/16 KiB',  desc: 'FixPipe 量化/激活参数缓冲',    trackIdx: null, x: 636,  y: 318, w: 298, h: 48 },
  { id: 'Scalar', label: 'Scalar',         cap: '控制流水',   desc: 'AIC 标量控制与循环发射单元',    trackIdx: 0,    x: 952,  y: 318, w: 304, h: 48 },
  { id: 'DCache', label: 'AIC · DCache',   cap: '12/32 KiB', desc: 'Scalar 数据一级缓存',          trackIdx: null, x: 1274, y: 318, w: 320, h: 48 },
];

export const PORT_BADGES: readonly PortBadgeDef[] = [
  { id: 'aic_mte2',  title: 'MTE2', subtitle: 'GM → L1 矩阵加载引擎',     coreGroup: 'AIC-0', pipe: 'MTE2', trackIdx: 1,  routes: ['gm_to_l1_a', 'gm_to_l1_b'], nominalKiB: 85.3, peakGBs: 1600, x: 240, y: 136, w: 52, h: 34 },
  { id: 'aiv0_mte2', title: 'MTE2', subtitle: 'GM → UB0 向量加载引擎',    coreGroup: 'AIV-0', pipe: 'MTE2', trackIdx: 6,  routes: ['gm_to_ub0'],                nominalKiB: 32,   peakGBs: 1200, x: 240, y: 497, w: 52, h: 34 },
  { id: 'aiv0_mte3', title: 'MTE3', subtitle: 'UB0 → GM 向量写回引擎',    coreGroup: 'AIV-0', pipe: 'MTE3', trackIdx: 9,  routes: ['ub0_to_gm'],                nominalKiB: 16,   peakGBs: 1000, x: 240, y: 569, w: 52, h: 34 },
  { id: 'aiv1_mte2', title: 'MTE2', subtitle: 'GM → UB1 向量加载引擎',    coreGroup: 'AIV-1', pipe: 'MTE2', trackIdx: 11, routes: ['gm_to_ub1'],                nominalKiB: 32,   peakGBs: 1200, x: 930, y: 497, w: 52, h: 34 },
  { id: 'aiv1_mte3', title: 'MTE3', subtitle: 'UB1 → GM 向量写回引擎',    coreGroup: 'AIV-1', pipe: 'MTE3', trackIdx: 14, routes: ['ub1_to_gm'],                nominalKiB: 16,   peakGBs: 1000, x: 930, y: 569, w: 52, h: 34 },
];

export const BUS_ROUTES: Record<string, BusRouteDef> = {
  gm_to_l1_a:  { name: 'GM → L1 (Matrix A)',      srcLabel: 'GM/A_gm', dstLabel: 'L1/A',     pipe: 'MTE2',   trackIdx: 1,  nominalKiB: 85.3, peakGBs: 1600, pts: [[228, 128], [320, 128]], dashed: false },
  gm_to_l1_b:  { name: 'GM → L1 (Matrix B)',      srcLabel: 'GM/B_gm', dstLabel: 'L1/B',     pipe: 'MTE2',   trackIdx: 1,  nominalKiB: 85.3, peakGBs: 1600, pts: [[228, 178], [320, 178]], dashed: false },
  l1_to_l0a:   { name: 'L1 → L0A (MTE1 分形加载)', srcLabel: 'L1/A',    dstLabel: 'L0A',      pipe: 'MTE1',   trackIdx: 2,  nominalKiB: 32,   peakGBs: 2400, pts: [[684, 102], [754, 102]], dashed: false, capsule: { text: 'MTE1', x: 719, y: 86 } },
  l1_to_l0b:   { name: 'L1 → L0B (MTE1 分形加载)', srcLabel: 'L1/B',    dstLabel: 'L0B',      pipe: 'MTE1',   trackIdx: 2,  nominalKiB: 32,   peakGBs: 2400, pts: [[684, 210], [754, 210]], dashed: false, capsule: { text: 'MTE1', x: 719, y: 194 } },
  l0a_to_cube: { name: 'L0A → Cube 左矩阵输入',    srcLabel: 'L0A',     dstLabel: 'Cube',     pipe: 'Cube',   trackIdx: 3,  nominalKiB: 32,   peakGBs: 3200, pts: [[964, 96], [1026, 96]], dashed: false },
  l0b_to_cube: { name: 'L0B → Cube 右矩阵输入',    srcLabel: 'L0B',     dstLabel: 'Cube',     pipe: 'Cube',   trackIdx: 3,  nominalKiB: 32,   peakGBs: 3200, pts: [[964, 202], [994, 202], [994, 134], [1026, 134]], dashed: false },
  cube_to_l0c: { name: 'Cube → L0C FP32 累加写',   srcLabel: 'Cube',    dstLabel: 'L0C',      pipe: 'Cube',   trackIdx: 3,  nominalKiB: 128,  peakGBs: 4096, pts: [[1218, 108], [1286, 108]], dashed: false },
  l0c_to_fixp: { name: 'L0C → FixPipe (FP32 读出)', srcLabel: 'L0C',    dstLabel: 'FixPipe',  pipe: 'FixP',   trackIdx: 4,  nominalKiB: 128,  peakGBs: 3200, pts: [[1286, 208], [1218, 208]], dashed: false, label: { text: 'FP32', x: 1252, y: 198 } },
  fixp_to_gm:  { name: 'FixPipe → GM[Y] 量化写回',  srcLabel: 'FixPipe', dstLabel: 'GM/Y_gm',  pipe: 'FixP',   trackIdx: 4,  nominalKiB: 64,   peakGBs: 1600, pts: [[1122, 256], [1122, 398], [266, 398], [266, 468], [228, 468]], dashed: true, label: { text: 'FIXPIPE → GM[Y]', x: 690, y: 391 } },
  gm_to_ub0:   { name: 'GM[Y] → UB0 (AIV-0 加载)', srcLabel: 'GM/Y_gm', dstLabel: 'UB0/In',   pipe: 'MTE2',   trackIdx: 6,  nominalKiB: 32,   peakGBs: 1200, pts: [[228, 514], [320, 514]], dashed: false },
  ub0_to_gm:   { name: 'UB0 → GM[Out] (AIV-0 写回)', srcLabel: 'UB0/Out', dstLabel: 'GM/Out_gm', pipe: 'MTE3', trackIdx: 9,  nominalKiB: 16,   peakGBs: 1000, pts: [[320, 586], [228, 586]], dashed: false },
  ub0_to_vec0: { name: 'UB0 → Vec0 (聚合读)',      srcLabel: 'UB0/In',  dstLabel: 'Vec0',     pipe: 'Vector', trackIdx: 7,  nominalKiB: 32,   peakGBs: 2400, pts: [[676, 518], [758, 518]], dashed: false, capsule: { text: '聚合读', x: 717, y: 500 } },
  vec0_to_ub0: { name: 'Vec0 → UB0 (聚合写)',      srcLabel: 'Vec0',    dstLabel: 'UB0/Tmp',  pipe: 'Vector', trackIdx: 7,  nominalKiB: 32,   peakGBs: 2400, pts: [[758, 568], [676, 568]], dashed: false, capsule: { text: '聚合写', x: 717, y: 588 } },
  ub0_to_rf0:  { name: 'UB0 → RF0 (VF_Load)',     srcLabel: 'UB0/RF',  dstLabel: 'RF0',      pipe: 'RF',     trackIdx: 8,  nominalKiB: 16,   peakGBs: 1600, pts: [[608, 662], [608, 718], [694, 718]], dashed: true, label: { text: 'VF_Load', x: 648, y: 710 } },
  rf0_to_ub0:  { name: 'RF0 → UB0 (VF_Store)',    srcLabel: 'RF0',     dstLabel: 'UB0/Out',  pipe: 'RF',     trackIdx: 8,  nominalKiB: 16,   peakGBs: 1600, pts: [[694, 756], [562, 756], [562, 662]], dashed: true, label: { text: 'VF_Store', x: 626, y: 748 } },
  rf0_to_vec0: { name: 'RF0 → Vec0 (RF 操作数)',   srcLabel: 'RF0',     dstLabel: 'Vec0',     pipe: 'RF',     trackIdx: 8,  nominalKiB: 4,    peakGBs: 2048, pts: [[800, 682], [800, 606]], dashed: true, label: { text: 'RF 操作数', x: 764, y: 645 } },
  vec0_to_rf0: { name: 'Vec0 → RF0 (RF 结果)',     srcLabel: 'Vec0',    dstLabel: 'RF0',      pipe: 'RF',     trackIdx: 8,  nominalKiB: 4,    peakGBs: 2048, pts: [[862, 606], [862, 682]], dashed: true, label: { text: 'RF 结果', x: 892, y: 645 } },
  gm_to_ub1:   { name: 'GM[Y] → UB1 (AIV-1 加载)', srcLabel: 'GM/Y_gm', dstLabel: 'UB1/In',   pipe: 'MTE2',   trackIdx: 11, nominalKiB: 32,   peakGBs: 1200, pts: [[228, 444], [280, 444], [280, 408], [964, 408], [964, 514], [1010, 514]], dashed: false },
  ub1_to_gm:   { name: 'UB1 → GM[Out] (AIV-1 写回)', srcLabel: 'UB1/Out', dstLabel: 'GM/Out_gm', pipe: 'MTE3', trackIdx: 14, nominalKiB: 16,   peakGBs: 1000, pts: [[1010, 586], [964, 586], [964, 804], [266, 804], [266, 662], [228, 662]], dashed: false },
  ub1_to_vec1: { name: 'UB1 → Vec1 (聚合读)',      srcLabel: 'UB1/In',  dstLabel: 'Vec1',     pipe: 'Vector', trackIdx: 12, nominalKiB: 32,   peakGBs: 2400, pts: [[1366, 518], [1448, 518]], dashed: false, capsule: { text: '聚合读', x: 1407, y: 500 } },
  vec1_to_ub1: { name: 'Vec1 → UB1 (聚合写)',      srcLabel: 'Vec1',    dstLabel: 'UB1/Tmp',  pipe: 'Vector', trackIdx: 12, nominalKiB: 32,   peakGBs: 2400, pts: [[1448, 568], [1366, 568]], dashed: false, capsule: { text: '聚合写', x: 1407, y: 588 } },
  ub1_to_rf1:  { name: 'UB1 → RF1 (VF_Load)',     srcLabel: 'UB1/RF',  dstLabel: 'RF1',      pipe: 'RF',     trackIdx: 13, nominalKiB: 16,   peakGBs: 1600, pts: [[1298, 662], [1298, 718], [1384, 718]], dashed: true, label: { text: 'VF_Load', x: 1338, y: 710 } },
  rf1_to_ub1:  { name: 'RF1 → UB1 (VF_Store)',    srcLabel: 'RF1',     dstLabel: 'UB1/Out',  pipe: 'RF',     trackIdx: 13, nominalKiB: 16,   peakGBs: 1600, pts: [[1384, 756], [1252, 756], [1252, 662]], dashed: true, label: { text: 'VF_Store', x: 1316, y: 748 } },
  rf1_to_vec1: { name: 'RF1 → Vec1 (RF 操作数)',   srcLabel: 'RF1',     dstLabel: 'Vec1',     pipe: 'RF',     trackIdx: 13, nominalKiB: 4,    peakGBs: 2048, pts: [[1490, 682], [1490, 606]], dashed: true, label: { text: 'RF 操作数', x: 1454, y: 645 } },
  vec1_to_rf1: { name: 'Vec1 → RF1 (RF 结果)',     srcLabel: 'Vec1',    dstLabel: 'RF1',      pipe: 'RF',     trackIdx: 13, nominalKiB: 4,    peakGBs: 2048, pts: [[1552, 606], [1552, 682]], dashed: true, label: { text: 'RF 结果', x: 1582, y: 645 } },
};

// Paths used by 950 kernels with inter-core tile transfers. The capture provides no link peak.
export const LOCAL_TILE_ROUTES: Record<string, BusRouteDef> = {
  ub0_to_l1: {name: 'UB0 → L1', srcLabel: 'UB0', dstLabel: 'L1', pipe: 'MTE3', trackIdx: 9,
    nominalKiB: 0, peakGBs: 0, dashed: true, pts: [[438,458],[438,422],[309,422],[309,274],[410,274],[410,258]]},
  ub1_to_l1: {name: 'UB1 → L1', srcLabel: 'UB1', dstLabel: 'L1', pipe: 'MTE3', trackIdx: 14,
    nominalKiB: 0, peakGBs: 0, dashed: true, pts: [[1090,458],[1090,418],[304,418],[304,269],[428,269],[428,258]]},
  fixp_to_ub0: {name: 'FixPipe → UB0', srcLabel: 'FixPipe', dstLabel: 'UB0', pipe: 'FixP', trackIdx: 4,
    nominalKiB: 0, peakGBs: 0, dashed: true, pts: [[1060,256],[1060,402],[548,402],[548,458]]},
  fixp_to_ub1: {name: 'FixPipe → UB1', srcLabel: 'FixPipe', dstLabel: 'UB1', pipe: 'FixP', trackIdx: 4,
    nominalKiB: 0, peakGBs: 0, dashed: true, pts: [[1080,256],[1080,404],[1160,404],[1160,458]]},
};

/** AIC bottom-rail inter-core sync transmitter node */
export const SYNC_EMITTER_BOX = { x: 1144, y: 374, w: 72, h: 18, anchorX: 1180, anchorY: 392 } as const;

/** Cross-Core Sync Flag signal lines & AIV receiver flag badges (AIC -> AIV-0 / AIV-1) */
export const CROSS_CORE_SYNC_LINKS: readonly SyncLinkDef[] = [
  {
    id: 'aic_to_aiv0',
    targetCore: 'AIV-0',
    flagName: 'FLAG_0',
    trackIdx: 5,
    pts: [
      [1180, 392],
      [826, 392],
      [826, 426],
    ],
    badge: { x: 742, y: 426, w: 168, h: 24 },
  },
  {
    id: 'aic_to_aiv1',
    targetCore: 'AIV-1',
    flagName: 'FLAG_0',
    trackIdx: 10,
    pts: [
      [1180, 392],
      [1516, 392],
      [1516, 426],
    ],
    badge: { x: 1432, y: 426, w: 168, h: 24 },
  },
];

export function samplePolyline(pts: [number, number][], u: number): { x: number; y: number } {
  let total = 0;
  const segs: { x0: number; y0: number; dx: number; dy: number; len: number }[] = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const dx = pts[i + 1][0] - pts[i][0];
    const dy = pts[i + 1][1] - pts[i][1];
    const len = Math.hypot(dx, dy);
    segs.push({ x0: pts[i][0], y0: pts[i][1], dx, dy, len });
    total += len;
  }
  if (total <= 0) return { x: pts[0][0], y: pts[0][1] };
  let target = Math.max(0, Math.min(1, u)) * total;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (target <= s.len || i === segs.length - 1) {
      const r = s.len > 0 ? target / s.len : 0;
      return { x: s.x0 + s.dx * r, y: s.y0 + s.dy * r };
    }
    target -= s.len;
  }
  return { x: pts[0][0], y: pts[0][1] };
}

export const IR_LINES: readonly IRLine[] = [
  { line: 1, tokens: [{ kind: 'cm', text: '// Ascend 950 Fused GEMM + Vector (1 AIC + 2 AIV)' }] },
  {
    line: 2,
    tokens: [
      { kind: 'kw', text: 'func.func' }, { kind: 'plain', text: ' ' },
      { kind: 'op', text: '@fused_gemm_vec_950' }, { kind: 'plain', text: '(' },
      { kind: 'var', text: '%A_gm' }, { kind: 'plain', text: ', ' },
      { kind: 'var', text: '%B_gm' }, { kind: 'plain', text: ', ' },
      { kind: 'var', text: '%Out_gm' }, { kind: 'plain', text: ') {' },
    ],
  },
  {
    line: 3,
    tokens: [
      { kind: 'plain', text: '  ' }, { kind: 'kw', text: 'scf.for' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%k' }, { kind: 'plain', text: ' = ' }, { kind: 'var', text: '%c0' },
      { kind: 'plain', text: ' ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%c8' }, { kind: 'plain', text: ' ' }, { kind: 'kw', text: 'step' },
      { kind: 'plain', text: ' ' }, { kind: 'var', text: '%c1' }, { kind: 'plain', text: ' {' },
    ],
  },
  {
    line: 4,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'var', text: '%s' }, { kind: 'plain', text: ' = ' },
      { kind: 'op', text: 'arith.andi' }, { kind: 'plain', text: ' ' }, { kind: 'var', text: '%k' },
      { kind: 'plain', text: ', ' }, { kind: 'var', text: '%c1' }, { kind: 'plain', text: ' : ' },
      { kind: 'ty', text: 'index' },
    ],
  },
  { line: 5, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIC MTE2] GM -> L1 (Matrix A & B Double Buffer)' }] },
  {
    line: 6,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.load' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%A_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%k' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L1_A' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] : ' }, { kind: 'ty', text: 'memref<#L1>' },
    ],
  },
  {
    line: 7,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.load' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%B_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%k' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L1_B' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] : ' }, { kind: 'ty', text: 'memref<#L1>' },
    ],
  },
  { line: 8, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIC MTE1] L1 -> L0A / L0B Fractal Load' }] },
  {
    line: 9,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'pto.tload_l0a' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L1_A' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L0A' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: ']' },
    ],
  },
  {
    line: 10,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'pto.tload_l0b' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L1_B' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L0B' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: ']' },
    ],
  },
  { line: 11, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIC Cube] MMAD FP16 -> L0C FP32' }] },
  {
    line: 12,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'pto.tmma' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L0A' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '], ' }, { kind: 'var', text: '%L0B' }, { kind: 'plain', text: '[' },
      { kind: 'var', text: '%s' }, { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'acc' },
      { kind: 'plain', text: '(' }, { kind: 'var', text: '%L0C' }, { kind: 'plain', text: '[' },
      { kind: 'var', text: '%s' }, { kind: 'plain', text: '])' },
    ],
  },
  { line: 13, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIC FixPipe] L0C -> GM[Y] & Cross-Core Sync' }] },
  {
    line: 14,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.fixpipe' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%L0C' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%Y_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] {cast = ' }, { kind: 'ty', text: 'f16' }, { kind: 'plain', text: '}' },
    ],
  },
  {
    line: 15,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.sync_block_set' }, { kind: 'plain', text: ' [' },
      { kind: 'ty', text: 'AIC' }, { kind: 'plain', text: ' -> ' }, { kind: 'ty', text: 'AIV0,AIV1' },
      { kind: 'plain', text: '], ' }, { kind: 'var', text: 'FLAG_0' },
    ],
  },
  { line: 16, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIV-0] Wait -> MTE2 -> Vector -> VF/RF -> MTE3' }] },
  {
    line: 17,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.sync_block_wait' }, { kind: 'plain', text: ' [' },
      { kind: 'ty', text: 'AIC' }, { kind: 'plain', text: ' -> ' }, { kind: 'ty', text: 'AIV0' },
      { kind: 'plain', text: '], ' }, { kind: 'var', text: 'FLAG_0' },
    ],
  },
  {
    line: 18,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.load' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%Y_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB0_In' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: ']' },
    ],
  },
  {
    line: 19,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.vexp_vmul' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB0_In' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'outs' }, { kind: 'plain', text: '(' },
      { kind: 'var', text: '%UB0_Tmp' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '])' },
    ],
  },
  {
    line: 20,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'pto.vf_stage' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB0_RF' }, { kind: 'plain', text: ' <-> ' }, { kind: 'var', text: '%RF0' },
      { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' }, { kind: 'plain', text: '] ' },
      { kind: 'kw', text: 'outs' }, { kind: 'plain', text: '(' }, { kind: 'var', text: '%UB0_Out' },
      { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' }, { kind: 'plain', text: '])' },
    ],
  },
  {
    line: 21,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.store' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB0_Out' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%Out_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%k' },
      { kind: 'plain', text: ', 0]' },
    ],
  },
  { line: 22, tokens: [{ kind: 'plain', text: '    ' }, { kind: 'cm', text: '// [AIV-1] Wait -> MTE2 -> Vector -> VF/RF -> MTE3' }] },
  {
    line: 23,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.load' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%Y_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB1_In' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: ']' },
    ],
  },
  {
    line: 24,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.vexp_vmul' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB1_In' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'outs' }, { kind: 'plain', text: '(' },
      { kind: 'var', text: '%UB1_Tmp' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '])' },
    ],
  },
  {
    line: 25,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'pto.vf_stage' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB1_RF' }, { kind: 'plain', text: ' <-> ' }, { kind: 'var', text: '%RF1' },
      { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' }, { kind: 'plain', text: '] ' },
      { kind: 'kw', text: 'outs' }, { kind: 'plain', text: '(' }, { kind: 'var', text: '%UB1_Out' },
      { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' }, { kind: 'plain', text: '])' },
    ],
  },
  {
    line: 26,
    tokens: [
      { kind: 'plain', text: '    ' }, { kind: 'op', text: 'hivm.hir.store' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%UB1_Out' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%s' },
      { kind: 'plain', text: '] ' }, { kind: 'kw', text: 'to' }, { kind: 'plain', text: ' ' },
      { kind: 'var', text: '%Out_gm' }, { kind: 'plain', text: '[' }, { kind: 'var', text: '%k' },
      { kind: 'plain', text: ', 1]' },
    ],
  },
  { line: 27, tokens: [{ kind: 'plain', text: '  }' }] },
  { line: 28, tokens: [{ kind: 'plain', text: '}' }] },
];
