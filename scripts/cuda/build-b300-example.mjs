import fs from 'node:fs/promises';
import {compileExecution} from '../../observable/src/components/execution-model.js';
import {loadHardware} from '../check.mjs';

const ptx = 'https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html';
const computeCapabilities = 'https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html';
const cutlass = 'https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907';
const tutorial = 'https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu';
const sources = {
  alloc: 'tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit',
  tma: 'data-movement-and-conversion-instructions-cp-async-bulk-tensor',
  mma: 'tcgen05-matrix-shape',
  mmaToLoad: 'tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread',
  load: 'tcgen05-instructions-tcgen05-ld',
  wait: 'tcgen05-instructions-tcgen05-wait',
  globalLoad: 'data-movement-and-conversion-instructions-ld',
  add: 'floating-point-instructions-add',
  store: 'data-movement-and-conversion-instructions-st'
};
const KiB = 1024;
const m = 128;
const n = 256;
const k = 64;
const instructionK = 16;
const warp = 32;
const aBytes = m * k * 2;
const bBytes = n * k * 2;
const accumulatorBytes = m * n * 4;
const tmemReservation = 512 * 128 * 4;
const sliceBytes = warp * 4;

const spec = {
  version: 3,
  kind: 'execution',
  id: 'b300-tcgen05-mma',
  hardware: 'cuda-sm103-b300',
  timeBasis: 'demo',
  title: 'B300 · BF16 MMA 与 TMEM 读回',
  subtitle: 'sm_103a · 单 CTA · MMA 128×256×64 · epilogue 32×1 分片',
  description: 'TMA 搬运 A/B，四条 tcgen05.mma 生成 FP32 累加 tile。一个 warp 加上 C 的分片并写回 32 个结果。',
  notes: [
    'PTX ISA 9.3 已记录 sm_100f 家族指令在 sm_103a 上的适用性。此教学计划使用 .cta_group::1.kind::f16，A/B 为 BF16，D 为 FP32。',
    '按 CUTLASS SM100 教程的单 CTA 顺序建模，使用 B300 的 sm_103a 目标和 BF16 输入。教程提供算法顺序。',
    'TMEM 采用 CUTLASS SM103 1SM 参考路径支持的单 CTA 分配模型，512 列 × 128 lanes × 32 bit = 256 KiB。B300 的物理总容量和多 CTA 配额尚未验证。',
    '四条 MMA 更新同一分配中的 256 列（128 KiB）。单 warp 交还分配许可后释放 512 列，回放有效值归零，固定槽仍标示本例的逻辑预留。',
    'A/B 的逻辑字节范围按 K16 分片排列。C 和 D 只投影第 0 列的前 32 行。屏障与 TMEM 地址元数据、缓存事务、共享内存 swizzle 和其余输出分片超出回放范围。事件时长为演示值。'
  ],
  metadata: {
    scope: 'DGX B300 单颗 GPU · sm_103a · 单 CTA · MMA 128×256×64 · 演示时间',
    sourceArchitecture: 'sm_103a',
    referenceAlgorithm: {label: 'CUTLASS SM100 tutorial · 单 CTA 顺序', url: tutorial + '#L286-L369'},
    sources: [
      {label: 'CUDA GPU 表 · B300 CC 10.3', url: 'https://developer.nvidia.com/cuda-gpus'},
      {label: 'DGX B300 指南 · 2026-11-10 · 单颗 GPU', url: 'https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html#feature-summary'},
      {label: 'CUDA Programming Guide 13.5 · 表 34 · CC 10.3 SMEM 与寄存器', url: `${computeCapabilities}#compute-capabilities-table-memory-information-per-compute-capability`},
      {label: 'CUDA Programming Guide 13.5 · 表 33 · CC 10.3 驻留上限', url: `${computeCapabilities}#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability`},
      {label: 'PTX ISA 9.3 · TMEM 分配、交还许可与释放', url: `${ptx}#${sources.alloc}`},
      {label: 'CUTLASS v4.5.1 · SM103 1SM 分配调用', url: `${cutlass}/include/cutlass/gemm/kernel/sm103_blockscaled_gemm_tma_warpspecialized.hpp#L870-L879`},
      {label: 'CUTLASS v4.5.1 · Allocator1Sm 的 512 列常量与 PTX 映射', url: `${cutlass}/include/cute/arch/tmem_allocator_sm100.hpp#L60-L110`}
    ],
    boundary: {
      inputs: [{key: 'a', version: 'gm-a'}, {key: 'b', version: 'gm-b'}, {key: 'c-slice', version: 'gm-c'}],
      outputs: [{key: 'd-slice', version: 'gm-d'}]
    }
  },
  tensors: [
    {id: 'a', label: 'A', dtype: 'BF16', shape: [m, k], color: '#3180b6'},
    {id: 'b', label: 'B', dtype: 'BF16', shape: [k, n], color: '#6e56a8'},
    {id: 'acc', label: '累加 tile', dtype: 'FP32', shape: [m, n], color: '#ac762e'},
    {id: 'c', label: 'C 分片', dtype: 'FP32', shape: [warp, 1], color: '#31867e'},
    {id: 'd', label: 'D 分片', dtype: 'FP32', shape: [warp, 1], color: '#0e805d'}
  ],
  slots: [
    {id: 'gm-a', memory: 'hbm', offsetBytes: 0, bytes: aBytes, label: 'A tile'},
    {id: 'gm-b', memory: 'hbm', offsetBytes: aBytes, bytes: bBytes, label: 'B tile'},
    {id: 'gm-c', memory: 'hbm', offsetBytes: aBytes + bBytes, bytes: sliceBytes, label: 'C 分片'},
    {id: 'gm-d', memory: 'hbm', offsetBytes: aBytes + bBytes + KiB, bytes: sliceBytes, label: 'D 分片'},
    {id: 'smem-a', memory: 'smem', offsetBytes: 0, bytes: aBytes, label: 'A tile'},
    {id: 'smem-b', memory: 'smem', offsetBytes: aBytes, bytes: bBytes, label: 'B tile'},
    {id: 'tmem-acc', memory: 'tmem', offsetBytes: 0, bytes: tmemReservation, label: '512 列演示预留'},
    {id: 'rf-c-d', memory: 'rf', offsetBytes: 0, bytes: sliceBytes, label: 'C / D 分片'},
    {id: 'rf-acc', memory: 'rf', offsetBytes: KiB, bytes: sliceBytes, label: '累加值分片'}
  ].map(slot => ({...slot, allocation: 'logical'})),
  versions: [
    {id: 'gm-a', tensor: 'a', slot: 'gm-a', initial: true},
    {id: 'gm-b', tensor: 'b', slot: 'gm-b', initial: true},
    {id: 'gm-c', tensor: 'c', slot: 'gm-c', initial: true},
    {id: 'smem-a', tensor: 'a', slot: 'smem-a'},
    {id: 'smem-b', tensor: 'b', slot: 'smem-b'},
    {id: 'rf-acc', tensor: 'acc', slot: 'rf-acc', bytes: sliceBytes, shape: [warp, 1]},
    {id: 'rf-c', tensor: 'c', slot: 'rf-c-d'},
    {id: 'rf-d', tensor: 'd', slot: 'rf-c-d'},
    {id: 'gm-d', tensor: 'd', slot: 'gm-d'}
  ],
  events: []
};

function addEvent(id, label, kind, resource, after, source, details = {}) {
  spec.events.push({id, label, kind, ...(resource ? {resource} : {}), after,
    durationMs: 250, evidence: [{kind: 'official', label, url: `${ptx}#${sources[source]}`}], ...details});
  return id;
}

function sync(id, label, after, source) {
  return addEvent(id, label, 'sync', 'sync', after, source);
}

const ref = (version, bytes, offsetBytes = 0) => ({version, bytes, offsetBytes});
const allocate = sync('tmem-alloc', 'warp 0 分配 512 列 TMEM · CTA 同步', [], 'alloc');
const barriers = sync('barrier-init', '初始化 TMA 与 MMA 的 mbarrier · CTA 同步', [allocate], 'tma');
const expect = sync('tma-expect', 'mbarrier · 期望 TMA 搬运 48 KiB', [barriers], 'tma');
const packets = [];
for (const [operand, bytes] of [['a', aBytes], ['b', bBytes]]) {
  for (let offset = 0; offset < bytes; offset += KiB) {
    const packet = offset / KiB + 1;
    packets.push(addEvent(`tma-${operand}-${packet}`, `TMA · ${operand.toUpperCase()} · ${packet}/${bytes / KiB}`,
      'transfer', 'tma', [expect], 'tma', {durationMs: 65,
        reads: [ref(`gm-${operand}`, KiB, offset)], writes: [ref(`smem-${operand}`, KiB, offset)]
      }));
  }
}

const sharedReady = sync('tma-wait', '等待 TMA 完成 · A/B 已到 SMEM', packets, 'tma');
const mmaCount = k / instructionK;
const aFragment = m * instructionK * 2;
const bFragment = n * instructionK * 2;
let previous = sharedReady;
for (let step = 0; step < mmaCount; step++) {
  const accumulator = `acc-${step}`;
  spec.versions.push({id: accumulator, tensor: 'acc', slot: 'tmem-acc'});
  const reads = [ref('smem-a', aFragment, step * aFragment), ref('smem-b', bFragment, step * bFragment)];
  if (step > 0) reads.push(ref(`acc-${step - 1}`, accumulatorBytes));
  previous = addEvent(`mma-${step}`, `tcgen05.mma · BF16 × BF16 → FP32 · K16 · ${step + 1}/${mmaCount}`,
    'compute', 'tensor', [previous], 'mma', {reads, writes: [ref(accumulator, accumulatorBytes)], durationMs: 620});
}
const accumulator = `acc-${mmaCount - 1}`;
const commit = sync('mma-commit', 'tcgen05.commit · 提交 MMA 完成信号', [previous], 'mmaToLoad');
const tmemReady = sync('mma-wait', 'warp 等待 MMA mbarrier · tcgen05.fence::after_thread_sync', [commit], 'mmaToLoad');
const cLoad = addEvent('lsu-c', 'ld.global · C 分片 · 128 B', 'transfer', 'lsu', [tmemReady], 'globalLoad', {
  reads: [ref('gm-c', sliceBytes)], writes: [ref('rf-c', sliceBytes)], durationMs: 520
});
const load = addEvent('tmem-load', 'tcgen05.ld · 32×32b · 128 B', 'transfer', 'tmem-ls', [tmemReady], 'load', {
  reads: [ref(accumulator, sliceBytes)], writes: [ref('rf-acc', sliceBytes)], durationMs: 650
});
const rfReady = sync('tmem-load-wait', 'tcgen05.wait::ld · RF 就绪', [load], 'wait');
const epilogue = addEvent('epilogue', 'add.f32 · D = Acc + C', 'compute', 'cuda', [rfReady, cLoad], 'add', {
  reads: [ref('rf-acc', sliceBytes), ref('rf-c', sliceBytes)], writes: [ref('rf-d', sliceBytes)], durationMs: 650
});
const store = addEvent('lsu-d', 'st.global · D 分片 · 128 B', 'transfer', 'lsu', [epilogue], 'store', {
  reads: [ref('rf-d', sliceBytes)], writes: [ref('gm-d', sliceBytes)], durationMs: 650
});
const relinquish = sync('tmem-relinquish', 'CTA 同步 · warp 0 交还 TMEM 分配许可', [store], 'alloc');
const release = addEvent('tmem-free', 'warp 0 释放 512 列 TMEM', 'release', null, [relinquish], 'alloc', {
  releases: [accumulator]
});

const plan = compileExecution(spec, await loadHardware(spec.hardware));
const checkpoints = [
  ['TMEM 已分配', allocate], ['A/B 已到 SMEM', sharedReady], ['TMEM 累加值可读', tmemReady],
  ['累加分片已到 RF', rfReady], ['D 分片已写回', store], ['TMEM 已释放', release]
];
spec.checkpoints = checkpoints.map(([label, id]) => ({label, timeMs: plan.events.find(event => event.id === id).endMs}));
await fs.writeFile(new URL('../../examples/executions/b300-tcgen05-mma.json', import.meta.url), JSON.stringify(spec, null, 2) + '\n');
