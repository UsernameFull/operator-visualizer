import fs from 'node:fs/promises';
import {compileExecution} from '../../observable/src/components/execution-model.js';
import {loadHardware} from '../check.mjs';

const revision = '5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee';
const cutlass = 'https://github.com/NVIDIA/cutlass/blob/' + revision
  + '/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu';
const ptx = 'https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html';
const KiB = 1024;
const m = 128, n = 256, k = 64, instructionK = 16, warp = 32;
const elementBytes = 2, resultBytes = 4;
const aBytes = m * k * elementBytes, bBytes = n * k * elementBytes;
const accumulatorBytes = m * n * resultBytes, stripeBytes = warp * resultBytes;
const tmemReservation = 512 * 128 * resultBytes;

const spec = {
  version: 3, kind: 'execution', id: 'b200-tcgen05-mma', hardware: 'cuda-sm100-b200', timeBasis: 'demo',
  title: 'B200 · TMA、tcgen05 MMA 与 TMEM',
  subtitle: '一个 SM / CTA · MMA 128×256×64 · epilogue 仅一个 32×1 分片',
  description: 'TMA 载入完整 A、B tile，四次 MMA 写 TMEM。随后回放 warp 0 在第 0 列的 32 个 FP32 结果与 C 的 axpby 写回。',
  notes: [
    '只投影 CUTLASS 教程中两个输入矩阵的一个 K tile，以及 128×256 累加 tile 的第 0 列、lane 0–31 的 epilogue。',
    'TMA 搬运 48 KiB。四次 K16 MMA 的每次写入是 128 KiB 有效累加值，位于同一个 TMEM 分配中。后续 MMA 读取上一版本。TMEM 分配 512 列，共 256 KiB；释放使当前版本失效，固定槽仍展示该方案的预留。',
    'C 读、TMEM→RF 读、D 写各 128 B。所有字节均为所建模的数据范围；缓存事务、布局 swizzle、硬件占用和周期未测。',
    'CUTE 的 FP32 epilogue 在寄存器内读入 C、计算 axpby、覆盖寄存器输出槽。这里把 tcgen05.wait::ld 的 ISA 就绪约束记为一个同步事件。',
    cutlass
  ],
  metadata: {scope: 'B200 SM100 · 单 CTA · MMA 128×256×64 · epilogue 32×1 · 演示时间', sourceRevision: revision},
  tensors: [
    {id:'a', label:'A', dtype:'FP16', shape:[m,k], color:'#3180b6'},
    {id:'b', label:'B', dtype:'FP16', shape:[n,k], color:'#6e56a8'},
    {id:'acc', label:'累加 tile', dtype:'FP32', shape:[m,n], color:'#ac762e'},
    {id:'c', label:'C 分片', dtype:'FP32', shape:[warp,1], color:'#31867e'},
    {id:'d', label:'D 分片', dtype:'FP32', shape:[warp,1], color:'#0e805d'}
  ],
  slots: [],
  versions: [],
  events: []
};

function slot(id, memory, offsetBytes, bytes, label) {
  spec.slots.push({id, memory, offsetBytes, bytes, label, allocation:'logical'});
}
function version(id, tensor, slot, extra = {}) {
  spec.versions.push({id, tensor, slot, ...extra});
}
function ref(version, bytes, offsetBytes = 0) {
  return {version, bytes, offsetBytes};
}
function event(id, label, kind, resource, after, reads, writes, durationMs, url, extra = {}) {
  spec.events.push({
    id, label, kind, ...(resource ? {resource} : {}), after, reads, writes, durationMs,
    evidence: [{kind:'official', label, url}], ...extra
  });
  return id;
}
function sync(id, label, after, url) {
  return event(id, label, 'sync', 'sync', after, [], [], 230, url);
}

slot('gm-a', 'hbm', 0, aBytes, 'A tile');
slot('gm-b', 'hbm', aBytes, bBytes, 'B tile');
slot('gm-c', 'hbm', aBytes + bBytes, stripeBytes, 'C 分片');
slot('gm-d', 'hbm', aBytes + bBytes + KiB, stripeBytes, 'D 分片');
slot('smem-a', 'smem', 0, aBytes, 'A tile');
slot('smem-b', 'smem', aBytes, bBytes, 'B tile');
slot('tmem-acc', 'tmem', 0, tmemReservation, '512 列预留 · 256 列累加值');
slot('rf-c-d', 'rf', 0, stripeBytes, 'C / D 分片');
slot('rf-acc', 'rf', KiB, stripeBytes, '累加值分片');

for (const operand of ['a', 'b', 'c']) version('gm-'+operand, operand, 'gm-'+operand, {initial:true});
version('gm-d', 'd', 'gm-d');
for (const operand of ['a', 'b']) version('smem-'+operand, operand, 'smem-'+operand);
version('rf-c', 'c', 'rf-c-d');
version('rf-d', 'd', 'rf-c-d');
version('rf-acc', 'acc', 'rf-acc', {bytes:stripeBytes});

const allocated = sync('tmem-alloc', 'warp 0 分配 512 列 TMEM · CTA 同步', [], cutlass+'#L237-L243');
const barriers = sync('barrier-init', '初始化 TMA 和 MMA barrier · CTA 同步', [allocated], cutlass+'#L286-L294');
const expectTma = sync('tma-expect', 'TMA barrier 预期 48 KiB', [barriers], cutlass+'#L305-L312');
const packets = [];
for (const [operand, bytes] of [['a',aBytes], ['b',bBytes]]) {
  for (let offset = 0; offset < bytes; offset += KiB) {
    packets.push(event('tma-'+operand+'-'+offset/KiB, 'TMA · '+operand.toUpperCase()+' · '+(offset/KiB+1)+'/'+bytes/KiB,
      'transfer', 'tma', [expectTma], [ref('gm-'+operand,KiB,offset)], [ref('smem-'+operand,KiB,offset)],
      65, cutlass+(operand==='a' ? '#L311' : '#L312')));
  }
}
const tmaReady = sync('tma-wait', '等待 TMA 完成 · A / B 已到 SMEM', packets, cutlass+'#L315-L319');

let previous = tmaReady;
const mmaCount = k / instructionK;
for (let step = 0; step < mmaCount; step++) {
  const aChunk = m * instructionK * elementBytes, bChunk = n * instructionK * elementBytes;
  const reads = [ref('smem-a', aChunk, step*aChunk), ref('smem-b', bChunk, step*bChunk)];
  if (step) reads.push(ref('acc-'+(step-1), accumulatorBytes));
  version('acc-'+step, 'acc', 'tmem-acc');
  previous = event('mma-'+step, 'tcgen05.mma · K16 · '+(step+1)+'/'+mmaCount,
    'compute', 'tensor', [previous], reads, [ref('acc-'+step,accumulatorBytes)], 620, cutlass+'#L322-L328');
}
const committed = sync('mma-commit','umma_arrive · 提交 MMA 完成信号',[previous],cutlass+'#L329-L333');
const mmaReady = sync('mma-wait','等待 MMA 完成 · TMEM 累加器可读',[committed],cutlass+'#L334-L337');
const loadC = event('lsu-c', 'ld.global · C 分片 · 128 B', 'transfer', 'lsu', [mmaReady],
  [ref('gm-c',stripeBytes)], [ref('rf-c',stripeBytes)], 620, cutlass+'#L342-L348');
const loadAccumulator = event('tmem-load', 'tcgen05.ld · 32×32b · 128 B', 'transfer', 'tmem-ls', [loadC],
  [ref('acc-'+(mmaCount-1),stripeBytes)], [ref('rf-acc',stripeBytes)], 620, cutlass+'#L349-L355');
const registerReady = sync('tmem-load-wait','tcgen05.wait::ld · RF 就绪',[loadAccumulator],ptx+'#tcgen05-instructions-tcgen05-wait');
const axpby = event('axpby', 'axpby · D = α × Acc + β × C', 'compute', 'cuda', [registerReady],
  [ref('rf-acc',stripeBytes),ref('rf-c',stripeBytes)], [ref('rf-d',stripeBytes)], 720, cutlass+'#L357-L358');
const store = event('lsu-d','st.global · D 分片 · 128 B','transfer','lsu',[axpby],
  [ref('rf-d',stripeBytes)], [ref('gm-d',stripeBytes)], 620, cutlass+'#L359-L360');
const ctaDone = sync('cta-done','CTA 同步 · epilogue 结束',[store],cutlass+'#L362');
const released = event('tmem-free','warp 0 释放分配权与 512 列 TMEM','release',null,[ctaDone],[],[],350,
  cutlass+'#L364-L369', {releases:['acc-'+(mmaCount-1)]});

const plan = compileExecution(spec, await loadHardware(spec.hardware));
const checkpoints = [
  ['TMEM 已分配', allocated], ['A / B 已到 SMEM', tmaReady], ['TMEM 累加器可读', mmaReady],
  ['累加分片已到 RF', registerReady], ['D 分片已写回', store], ['TMEM 已释放', released]
];
spec.checkpoints = checkpoints.map(([label,id]) => ({label, timeMs:plan.events.find(event=>event.id===id).endMs}));
await fs.writeFile(new URL('../../examples/executions/b200-tcgen05-mma.json', import.meta.url), JSON.stringify(spec,null,2)+'\n');
