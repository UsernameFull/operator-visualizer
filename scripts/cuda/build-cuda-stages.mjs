import {bindExecutionSources} from '../source-root.mjs';
/** Source-derived CUDA SM90 KDA stages: kernel1 (prepare) and kernel2 (recurrence).
 * One CTA, one CHUNK=16 x D=128 tile; phases and bytes follow csrc/smxx/*.cuh. */
import fs from 'node:fs/promises';
import {compileExecution} from '../../observable/src/components/execution-model.js';
import {loadHardware} from '../check.mjs';
import {executionWorkflowManifest} from '../../observable/src/components/execution-workflow-model.js';

const KiB = 1024;
const K1 = 'csrc/smxx/fwd_kernel1.cuh';
const K2 = 'csrc/smxx/fwd_kernel2.cuh';
const UTILS = 'csrc/smxx/utils.cuh';
const CHUNK = 16, D = 128;
const source = (file, line, label) => ({kind:'source', path:file, line, label});
const demo = {kind:'assumption', label:'演示时长；按源码阶段顺序排布，不是 profiler 测量或硬件周期'};
const palette = ['#197a65','#6b59b3','#c08723','#3f83c5','#aa6baf','#dd784d','#468e75','#7b69ce'];

function builder(id, title, stage, description) {
  const spec = {version:3, kind:'execution', hardware:'cuda-sm90', id, title, description, timeBasis:'demo',
    comparisonGroup:`cuda-sm90-kda-${stage}`, metadata:{stage, architecture:'sm90'}};
  const tensors = new Map(), slots = new Map(), versions = new Map(), events = [];
  const cursor = {smem:0, rf:0, hbm:0};
  const tensor = (t, label, dtype, shape) => {
    if (tensors.has(t)) return t;
    tensors.set(t, {id:t, label, dtype, shape, bytes:shape.reduce((n, dim) => n * dim, dtype === 'FP32' ? 4 : 2),
      color:palette[tensors.size % palette.length]});
    return t;
  };
  const slot = (memory, bytes, label) => {
    const slotId = `${memory}-${slots.size}`;
    slots.set(slotId, {id:slotId, memory, offsetBytes:cursor[memory], bytes, label, allocation:'logical'});
    cursor[memory] += bytes;
    return slotId;
  };
  const version = (vid, t, slotId, options = {}) => {
    versions.set(vid, {id:vid, tensor:t, slot:slotId, bytes:options.bytes ?? tensors.get(t).bytes,
      ...(options.initial ? {initial:true} : {}), ...(options.tile !== undefined ? {tile:options.tile} : {})});
    return vid;
  };
  const ref = (vid, offsetBytes = 0, bytes = versions.get(vid).bytes - offsetBytes) => ({version:vid, offsetBytes, bytes});
  let chain = [];
  const event = (eid, label, kind, resource, after, reads, writes, evidence, durationMs, extra = {}) => {
    events.push({id:eid, label, kind, ...(resource ? {resource} : {}), after:[...new Set(after.filter(Boolean))],
      reads, writes, releases:[], durationMs, timeBasis:'demo', evidence:[...evidence, demo], ...extra});
    chain = [eid];
    return eid;
  };
  /** Split a copy into explicit 1 KiB display packets; returns the last event id. */
  const copy = (prefix, label, resource, from, to, file, line, options = {}) => {
    const total = options.bytes ?? versions.get(from).bytes;
    const packet = options.packet ?? KiB, duration = options.duration ?? 40;
    let previous;
    for (let offset = 0, index = 0; offset < total; offset += packet, index++) {
      const length = Math.min(packet, total - offset);
      const eid = `${prefix}-p${index}`;
      event(eid, `${label} · ${index + 1}/${Math.ceil(total / packet)} 包`, 'transfer', resource,
        offset ? [previous] : chain, [ref(from, (options.fromOffset ?? 0) + offset, length)],
        [ref(to, (options.toOffset ?? 0) + offset, length)], [source(file, line, label)], duration,
        {metadata:{stage, packetBytes:length}});
      previous = eid;
    }
    return previous;
  };
  const compute = (eid, label, resource, after, reads, writes, file, line, duration = 140, extra = {}) => {
    const id2 = event(eid, label, 'compute', resource, after, reads, writes, [source(file, line, label)], duration, extra);
    return id2;
  };
  return {spec, tensor, slot, version, ref, copy, compute, event, events, tensors, slots, versions,
    start(ids) { chain = ids; }, get chain() { return chain; }, set chain(value) { chain = value; }};
}

async function buildPrepare() {
  const b = builder('kda-cuda-prepare', 'CUDA SM90（H200）· KDA Prepare（kernel1）', 'prepare',
    '一个 CTA、一个 16×128 chunk：TMA 装载 q/k/g/beta/dt_bias → L2 归一化 → gate 前缀和 → decay → Gram → 三角 mask → 16×16 求逆 → TMA 写回 6 个 workspace。');
  b.spec.metadata.formulas = {
    normalize:'q̂=q/√(Σq²+ε)，k̂=k/√(Σk²+ε)：每行 D=128 内做 warp 归约。',
    gate:'g = cumsum(gate_scale·σ(exp(A_log)·(g_bf16+dt_bias)))。workspace g_total 写入 exp₂(g[last])。',
    decay:'q_d=BF16(q̂·scale·exp₂(g))，k_d=BF16(k̂·exp₂(g))，k_r=BF16(k̂·exp₂(−g)·exp₂(g[last]))，k_i=BF16(k̂·exp₂(−g))。',
    gram:'L=k_d·k_i^T（16×16 FP32），Mqk=q_d·k_i^T（16×16 BF16），均由 mma.sync 完成。',
    inverse:'L 取严格下三角并按 β 掩码后，8×8 前向代入 + 16×16 HMMA merge 得到 INV=(I+L)^{-1}。',
    store:'TMA 写回 ws_kd / ws_qd / ws_kr / ws_gt / ws_inv / ws_mqk。'
  };
  b.spec.metadata.process = [
    {title:'TMA 装载',detail:'thread 0 一次性发起 q、k、g_bf16、β、dt_bias 到 SMEM 并 arrive_and_expect_tx（fwd_kernel1.cuh:200–255）'},
    {title:'等待 + L2 归一化',detail:'transaction barrier 等待后，256 线程按每行 16 线程做 warp 归约并把 FP32 归一化因子写入 SMEM（:267–302）'},
    {title:'gate 激活 + 前缀和',detail:'线程 0–127 逐列做 σ 激活与 cumsum，线程 128–255 把 tail 行 k 清零（:304–337）'},
    {title:'decay',detail:'寄存器里读 q/k/g/g_total，写出 q_d、k_d、k_r、k_i 四个 16×128 BF16 tile（:351–474）'},
    {title:'两次 Gram MMA',detail:'warp 0 算 L=k_d·k_i^T（FP32），warp 1 算 Mqk=q_d·k_i^T（BF16）（:479–485）'},
    {title:'三角 mask + β',detail:'L 上三角清零、下三角乘 sigmoid(β)；Mqk 严格上三角置 0（:491–506）'},
    {title:'求逆',detail:'8×8 前向代入与 16×16 HMMA merge 融合，写 SMEM INV（:508–512）'},
    {title:'TMA 写回',detail:'6 个 workspace 的 TMA store，然后 tma_store_wait<0>（:515–582）'}
  ];
  b.spec.metadata.handoffNote = '一个 CTA · 一个 16×128 chunk · 输入来自 HBM/L2 · 演示时间';
  b.spec.notes = [
    '一个 CTA 负责一个 (head, chunk) tile；CHUNK=16、D=128、256 线程来自 fwd_launch.cu:29–35,149。',
    'Phase A（q/k/g）与 Phase B（k_d/q_d/k_i/L/INV/Mqk）共享 SMEM union，源码注明节省约 14 KiB（fwd_kernel1.cuh:54–71）。',
    '槽位采用逻辑排布。此图选全长 tile，A_log 标量读取、尾块清零以及实际 SMEM union 复用留作范围之外。',
    'mma.sync 的操作数与累加器都在寄存器：图中用 LSU 把 SMEM tile 读入 RF，再进 Tensor Core，累加器写回 RF 后 st.shared 落回 SMEM。',
    '演示时长只用于观察流水，不是 profiler 测量。'
  ];

  for (const [t, label, dtype, shape] of [
    ['q','q', 'BF16', [CHUNK, D]], ['k','k', 'BF16', [CHUNK, D]],
    ['qn','q normalization scale','FP32',[CHUNK]], ['kn','k normalization scale','FP32',[CHUNK]], ['g','g', 'FP32', [CHUNK, D]],
    ['gbf','g_bf16', 'BF16', [CHUNK, D]], ['beta','β', 'BF16', [32]], ['dt','dt_bias', 'FP32', [D]],
    ['kd','k_decayed', 'BF16', [CHUNK, D]], ['qd','q_decayed', 'BF16', [CHUNK, D]],
    ['kr','k_restored', 'BF16', [CHUNK, D]], ['ki','k_inv', 'BF16', [CHUNK, D]],
    ['L','L', 'FP32', [CHUNK, CHUNK]], ['Mqk','Mqk', 'BF16', [CHUNK, CHUNK]],
    ['INV','INV', 'BF16', [CHUNK, CHUNK]], ['gt','g_total', 'FP32', [D]]
  ]) b.tensor(t, label, dtype, shape);

  const smem = {};
  for (const [key, t, bytes] of [
    ['q','q',4*KiB], ['k','k',4*KiB], ['qn','qn',64], ['kn','kn',64], ['g','g',8*KiB], ['gbf','gbf',4*KiB], ['beta','beta',64], ['dt','dt',512],
    ['kd','kd',4*KiB], ['qd','qd',4*KiB], ['kr','kr',4*KiB], ['ki','ki',4*KiB],
    ['L','L',KiB], ['Mqk','Mqk',512], ['INV','INV',512], ['gt','gt',512]
  ]) { const id = b.slot('smem', bytes, `${t} · SMEM ${bytes >= KiB ? `${bytes / KiB} KiB` : `${bytes} B`}`); smem[key] = id; }
  const gmIn = {};
  for (const [key, t, bytes] of [['q','q',4*KiB], ['k','k',4*KiB], ['g','gbf',4*KiB], ['beta','beta',64], ['dt','dt',512]])
    gmIn[key] = b.slot('hbm', bytes, `${t} (H,T,D)`);
  const gmOut = {};
  for (const [key, t, bytes] of [['kd','kd',4*KiB], ['qd','qd',4*KiB], ['kr','kr',4*KiB], ['gt','gt',512], ['inv','INV',512], ['mqk','Mqk',512]])
    gmOut[key] = b.slot('hbm', bytes, `ws_${key}`);
  const rf = {
    a:b.slot('rf', 8*KiB, 'RF · A 操作数'), b:b.slot('rf', 8*KiB, 'RF · B 操作数'), c:b.slot('rf', 4*KiB, 'RF · 累加器'),
    l:b.slot('rf', 4*KiB, 'RF · L'), m:b.slot('rf', 4*KiB, 'RF · Mqk'), i:b.slot('rf', 4*KiB, 'RF · INV'),
    q:b.slot('rf', 4*KiB, 'RF · q 行块'), k:b.slot('rf', 4*KiB, 'RF · k 行块'),
    qn:b.slot('rf',64,'RF · q FP32 归一化因子'), kn:b.slot('rf',64,'RF · k FP32 归一化因子'), g:b.slot('rf', 8*KiB, 'RF · g 行块'),
    gbf:b.slot('rf', 4*KiB, 'RF · g_bf16'), dt:b.slot('rf', KiB, 'RF · dt_bias'), beta:b.slot('rf', KiB, 'RF · β'),
    gt:b.slot('rf', KiB, 'RF · g_total'), qd:b.slot('rf', 4*KiB, 'RF · q_d'), kd:b.slot('rf', 4*KiB, 'RF · k_d'),
    kr:b.slot('rf', 4*KiB, 'RF · k_r'), ki:b.slot('rf', 4*KiB, 'RF · k_i')
  };

  const input = {
    q:b.version('q-in','q',gmIn.q,{initial:true, tile:'chunk'}),
    k:b.version('k-in','k',gmIn.k,{initial:true, tile:'chunk'}),
    g:b.version('g-in','gbf',gmIn.g,{initial:true, tile:'chunk'}),
    beta:b.version('beta-in','beta',gmIn.beta,{initial:true, tile:'chunk'}),
    dt:b.version('dt-in','dt',gmIn.dt,{initial:true, tile:'chunk'})
  };
  const s = {};
  for (const key of Object.keys(smem)) s[key] = b.version(`${key}-smem`, key === 'gbf' ? 'gbf' : key, smem[key], {tile:'chunk'});
  const rfA = b.version('rf-kd','kd',rf.a,{tile:'chunk'});
  const rfB = b.version('rf-ki','ki',rf.b,{tile:'chunk'});
  const rfC = b.version('rf-L','L',rf.c,{tile:'chunk'});
  const rfQ = b.version('rf-qd','qd',rf.a,{tile:'chunk'});
  const rfI = b.version('rf-ki2','ki',rf.b,{tile:'chunk'});
  const rfM = b.version('rf-mqk','Mqk',rf.c,{tile:'chunk'});
  const rfL = b.version('rf-L2','L',rf.l,{tile:'chunk'});
  const rfM2 = b.version('rf-Mqk2','Mqk',rf.m,{tile:'chunk'});
  const rfINV = b.version('rf-INV','INV',rf.i,{tile:'chunk'});
  // Every arithmetic unit works on registers: SMEM tiles are staged into RF first.
  const rq = b.version('rf-q','q',rf.q,{tile:'chunk'});
  const rk = b.version('rf-k','k',rf.k,{tile:'chunk'});
  const rqn = b.version('rf-qn','qn',rf.qn,{tile:'chunk'});
  const rkn = b.version('rf-kn','kn',rf.kn,{tile:'chunk'});
  const rg = b.version('rf-g','g',rf.g,{tile:'chunk'});
  const rgbf = b.version('rf-gbf','gbf',rf.gbf,{tile:'chunk'});
  const rdt = b.version('rf-dt','dt',rf.dt,{tile:'chunk'});
  const rbeta = b.version('rf-beta','beta',rf.beta,{tile:'chunk'});
  const rgt = b.version('rf-gt','gt',rf.gt,{tile:'chunk'});
  const rqd = b.version('rf-qd2','qd',rf.qd,{tile:'chunk'});
  const rkd = b.version('rf-kd2','kd',rf.kd,{tile:'chunk'});
  const rkr = b.version('rf-kr2','kr',rf.kr,{tile:'chunk'});
  const rki = b.version('rf-ki3','ki',rf.ki,{tile:'chunk'});
  const load = (id, label, from, to, line) => b.copy(id, label, 'lsu', from, to, K1, line);
  const store = (id, label, from, to, line) => b.copy(id, label, 'lsu', from, to, K1, line);
  /** One CUDA-core phase: SMEM → RF, elementwise in registers, RF → SMEM. */
  const phase = (id, label, reads, writes, line, duration, readLine = line, writeLine = line) => {
    let last = b.chain.at(-1);
    for (const item of reads) last = load(`${id}-ld-${item[0]}`, `ld.shared · ${item[0]}`, item[1], item[2], readLine);
    last = b.compute(id, label, 'cuda', [last], reads.map(item => b.ref(item[2])), writes.map(item => b.ref(item[2])), K1, line, duration);
    for (const item of writes) last = store(`${id}-st-${item[0]}`, `st.shared · ${item[0]}`, item[2], item[1], writeLine);
    return last;
  };
  const out = {
    kd:b.version('ws-kd','kd',gmOut.kd), qd:b.version('ws-qd','qd',gmOut.qd), kr:b.version('ws-kr','kr',gmOut.kr),
    gt:b.version('ws-gt','gt',gmOut.gt), inv:b.version('ws-inv','INV',gmOut.inv), mqk:b.version('ws-mqk','Mqk',gmOut.mqk)
  };

  b.chain = [];
  let last = b.copy('tma-q','TMA · q → SMEM','tma',input.q,s.q,K1,233);
  last = b.copy('tma-k','TMA · k → SMEM','tma',input.k,s.k,K1,235);
  last = b.copy('tma-beta','TMA · β → SMEM','tma',input.beta,s.beta,K1,237);
  last = b.copy('tma-g','TMA · g → SMEM','tma',input.g,s.gbf,K1,245);
  last = b.copy('tma-dt','TMA · dt_bias → SMEM','tma',input.dt,s.dt,K1,255);
  last = b.event('tma-wait','transaction barrier 等待 · 5 路 TMA','sync','sync',[last],[],[],[source(K1,263,'tma_load_barrier.wait(0)')],0);
  b.chain = [last];
  last = phase('qk-norm','L2 归一化因子 · FP32',
    [['q',s.q,rq],['k',s.k,rk]], [['q_norm',s.qn,rqn],['k_norm',s.kn,rkn]], 294, 220, 282, 298);
  last = phase('gate-cumsum','gate_scale × sigmoid(exp(A_log) × (g+dt)) · 行前缀和',
    [['g_bf16',s.gbf,rgbf],['dt_bias',s.dt,rdt]], [['g',s.g,rg],['g_total',s.gt,rgt]], 321, 260, 319, 326);
  b.events.find(event => event.id === 'gate-cumsum').evidence.push(source(UTILS,50,'sigmoid_approx_f32'));
  last = phase('gate-exp-total','exp₂(g_total) · FP32',
    [['g_total',s.gt,rgt]], [['exp₂(g_total)',s.gt,rgt]], 354, 80, 353, 354);
  last = phase('decay-apply','FP32 归一化与 decay → 4 个 BF16 MMA 操作数',
    [['q',s.q,rq],['k',s.k,rk],['q_norm',s.qn,rqn],['k_norm',s.kn,rkn],['g',s.g,rg],['exp₂(g_total)',s.gt,rgt]],
    [['q_d',s.qd,rqd],['k_d',s.kd,rkd],['k_r',s.kr,rkr],['k_i',s.ki,rki]], 449, 300, 406, 468);
  last = b.copy('lsu-kd','ldmatrix · k_d → RF','lsu',s.kd,rfA,K1,481);
  last = b.copy('lsu-ki','ldmatrix · k_i → RF','lsu',s.ki,rfB,K1,481);
  last = b.compute('mma-L','mma.sync · L = k_d·k_iᵀ（16×16 FP32）','tensor',[last],[b.ref(rfA),b.ref(rfB)],[b.ref(rfC)],K1,481,160,{metadata:{stage:'prepare',shape:[16,16,128]}});
  last = b.copy('lsu-L','st.shared · L → SMEM','lsu',rfC,s.L,K1,481);
  last = b.copy('lsu-qd','ldmatrix · q_d → RF','lsu',s.qd,rfQ,K1,483);
  last = b.copy('lsu-ki2','ldmatrix · k_i → RF','lsu',s.ki,rfI,K1,483);
  last = b.compute('mma-Mqk','mma.sync · Mqk = q_d·k_iᵀ（16×16 BF16）','tensor',[last],[b.ref(rfQ),b.ref(rfI)],[b.ref(rfM)],K1,483,150,{metadata:{stage:'prepare',shape:[16,16,128]}});
  last = b.copy('lsu-mqk','st.shared · Mqk → SMEM','lsu',rfM,s.Mqk,K1,483);
  last = b.event('gram-ready','Gram 的两个 warps 完成','sync','sync',[last],[],[],[source(K1,485,'__syncthreads()')],0);
  last = phase('tril-mask','严格三角 mask + β 缩放',
    [['L',s.L,rfL],['Mqk',s.Mqk,rfM2],['β',s.beta,rbeta]],
    [['L',s.L,rfL],['Mqk',s.Mqk,rfM2]], 500, 120, 497, 503);
  b.events.find(event => event.id === 'tril-mask').evidence.push(source(UTILS,50,'sigmoid_approx_f32'));
  last = b.event('mask-ready','三角 mask 完成','sync','sync',[last],[],[],[source(K1,506,'__syncthreads()')],0);
  last = b.copy('inverse-ld-L','FP32 L → RF','lsu',s.L,rfL,K1,509);
  last = b.compute('inverse','前向代入 + HMMA merge → INV（16×16）','tensor',[last],[b.ref(rfL)],[b.ref(rfINV)],K1,509,240,{metadata:{stage:'prepare',operation:'inverse'}});
  last = b.copy('lsu-INV','st.shared · INV → SMEM','lsu',rfINV,s.INV,K1,509);
  last = b.event('workspace-ready','workspace 对 TMA 可见','sync','sync',[last],[],[],[source(K1,511,'fence_view_async_shared()')],0);
  last = b.copy('tma-store-kd','TMA store · k_decayed','tma',s.kd,out.kd,K1,523,{duration:30});
  last = b.copy('tma-store-qd','TMA store · q_decayed','tma',s.qd,out.qd,K1,534,{duration:30});
  last = b.copy('tma-store-kr','TMA store · k_restored','tma',s.kr,out.kr,K1,545,{duration:30});
  last = b.copy('tma-store-gt','TMA store · g_total','tma',s.gt,out.gt,K1,556,{duration:30,bytes:512,packet:512});
  last = b.copy('tma-store-inv','TMA store · INV','tma',s.INV,out.inv,K1,567,{duration:30,bytes:512,packet:512});
  last = b.copy('tma-store-mqk','TMA store · Mqk','tma',s.Mqk,out.mqk,K1,578,{duration:30,bytes:512,packet:512});
  b.event('tma-store-wait','tma_store_wait<0> · 6 路写回完成','sync','sync',[last],[],[],[source(K1,582,'tma_store_wait<0>()')],0);

  b.spec.metadata.boundary = {inputs:[
    {key:'q',version:input.q},{key:'k',version:input.k},{key:'g',version:input.g},
    {key:'beta',version:input.beta},{key:'dt_bias',version:input.dt}
  ], outputs:[
    {key:'kd',version:out.kd},{key:'qd',version:out.qd},{key:'kr',version:out.kr},
    {key:'gt',version:out.gt},{key:'inv',version:out.inv},{key:'mqk',version:out.mqk}
  ]};
  return finish(b, [['TMA 装载完成','tma-wait'],['decay 写出','decay-apply'],['求逆完成','inverse']]);
}

async function buildRecurrence() {
  const b = builder('kda-cuda-recurrence', 'CUDA SM90（H200）· KDA Recurrence（kernel2）', 'recurrence',
    '一个 CTA 的一个 chunk：TMA 装载 v/β/workspace 与初始 state → fused MMA（v_sub、U=INV·v、out=q·S+Mqk·U、S=S·decay+k_rᵀ·U）→ 写回 out 与最终 state。');
  b.spec.metadata.formulas = {
    rhs:'R16 = BF16((V − k_d·S16) × sigmoid(β))。',
    U:'U16 = BF16(INV·R16)，乘积先以 FP32 累加。',
    out:'O16 = BF16(q_d·S16 + Mqk·U16)，两项在 FP32 累加。',
    state:'S32 ← fma(S32, exp₂(g_total), k_rᵀ·U16)，S16 为同一状态的 BF16 投影。'
  };
  b.spec.metadata.process = [
    {title:'初始 state',detail:'TMA 装载完整 128×128 FP32 矩阵，保留 FP32 RF carry 及 BF16 SMEM MMA 投影（fwd_kernel2.cuh:271–354）'},
    {title:'TMA 装载',detail:'LOAD warp 发出 V、β 和六组 workspace，MMA warp 等待输入流水（:385–470）'},
    {title:'残差与 U',detail:'先用 BF16 state 计算 k_d·S16 和 q_d·S16，再构造 BF16 R、求 U 并将 U 舍入作 MMA 操作数（:558–639）'},
    {title:'输出与状态',detail:'先累加输出并舍入 BF16，再以 FP32 FMA 更新 carry，单独生成 BF16 投影（:642–726）'},
    {title:'写回',detail:'TMA 写回 BF16 输出，流水排空后从 RF 暂存 FP32 carry 到 SMEM 并用 TMA 写回（:744–845）'}
  ];
  b.spec.metadata.handoffNote = '一个 CTA · 一个完整 CHUNK16 · workspace 由 kernel1 写入 HBM · 初末态 FP32';
  b.spec.notes = [
    '一个 CTA 负责一个 head/序列。输入有三级流水，输出有两级。图中展开一个完整 chunk。',
    'SMEM 暂存复用为逻辑视图，合并展示 warp 子块与等价的搬运，使用 demo 时长。',
    '官方也有 BF16 初末态、无初态、TMA 禁用和尾块分支，本方案选取全长 FP32 初末态及 TMA 路径。'
  ];

  for (const [name, label, dtype, shape] of [
    ['v','V','BF16',[CHUNK,D]], ['beta','β logits','BF16',[32]],
    ['kd','k_decayed','BF16',[CHUNK,D]], ['qd','q_decayed','BF16',[CHUNK,D]],
    ['kr','k_restored','BF16',[CHUNK,D]], ['gt','exp₂(g_total)','FP32',[D]],
    ['INV','INV','BF16',[CHUNK,CHUNK]], ['Mqk','Mqk','BF16',[CHUNK,CHUNK]],
    ['state','state carry','FP32',[D,D]], ['state16','state MMA projection','BF16',[D,D]],
    ['stateDelta','state delta','FP32',[D,D]], ['ks','k_d·S16','FP32',[CHUNK,D]],
    ['rhs','(V − k_d·S16) × sigmoid(β)','BF16',[CHUNK,D]],
    ['u32','U accumulator','FP32',[CHUNK,D]], ['u','U operand','BF16',[CHUNK,D]],
    ['out32','out accumulator','FP32',[CHUNK,D]], ['out','out','BF16',[CHUNK,D]]
  ]) b.tensor(name, label, dtype, shape);

  const value = (id, tensor, memory, initial = false) =>
    b.version(id, tensor, b.slot(memory, b.tensors.get(tensor).bytes, id), {initial});
  const inputs = new Map([
    ['v','v'], ['beta','beta'], ['kd','kd'], ['qd','qd'], ['kr','kr'],
    ['gt','gt'], ['inv','INV'], ['mqk','Mqk'], ['state','state']
  ]);
  const gm = {}, smem = {}, rf = {};
  for (const [key, tensor] of inputs) {
    gm[key] = value(key + '-gm-in', tensor, 'hbm', true);
    smem[key] = value(key + '-smem', tensor, 'smem');
  }
  smem.state16 = value('state16-smem', 'state16', 'smem');
  smem.out = value('out-smem', 'out', 'smem');
  for (const key of ['state','state16','kd','qd','v','beta','INV','Mqk','kr','gt','ks','rhs','u32','u','out32','out','stateDelta']) {
    rf[key] = value(key + '-rf', key, 'rf');
  }
  const result = {
    out: value('out-gm', 'out', 'hbm'),
    state: value('state-gm-out', 'state', 'hbm')
  };

  const copy = (id, label, resource, from, to, line) => b.copy(id, label, resource, from, to, K2, line);
  const compute = (id, label, resource, reads, writes, line, duration) =>
    b.compute(id, label, resource, b.chain, reads.map(key => b.ref(rf[key])),
      writes.map(key => b.ref(rf[key])), K2, line, duration);
  const sync = (id, label, line) => b.event(id, label, 'sync', 'sync', b.chain, [], [], [source(K2,line,label)], 0);

  copy('tma-state', 'FP32 initial state · HBM → SMEM', 'tma', gm.state, smem.state, 293);
  sync('state-tma-wait', '等待 initial state 的 TMA barrier', 300);
  copy('lsu-state', 'FP32 initial state · SMEM → RF', 'lsu', smem.state, rf.state, 350);
  compute('initial-projection', 'FP32 initial state → BF16 MMA 投影', 'cuda', ['state'], ['state16'], 304, 180);
  copy('lsu-state16-seed', 'BF16 MMA 投影 · RF → SMEM', 'lsu', rf.state16, smem.state16, 306);
  sync('state-input-ready', '取完初始 state 后才复用流水缓冲区', 354);

  for (const [key, line] of [
    ['v',391], ['beta',400], ['kd',409], ['qd',417], ['kr',425], ['gt',433], ['inv',441], ['mqk',449]
  ]) copy('tma-' + key, 'TMA load · ' + key, 'tma', gm[key], smem[key], line);
  sync('tma-wait', '等待输入流水级，八路 TMA 数据可读', 470);
  copy('lsu-state16', 'ldmatrix · BF16 state → RF', 'lsu', smem.state16, rf.state16, 562);
  copy('lsu-kd', 'ldmatrix · k_decayed → RF', 'lsu', smem.kd, rf.kd, 580);
  copy('lsu-qd', 'ldmatrix · q_decayed → RF', 'lsu', smem.qd, rf.qd, 582);
  compute('mma-ks', 'mma.sync · k_d·S16 → FP32', 'tensor', ['kd','state16'], ['ks'], 574, 200);
  compute('mma-out-q', 'mma.sync · q_d·S16 → FP32', 'tensor', ['qd','state16'], ['out32'], 575, 200);
  copy('lsu-v', 'ldmatrix · V → RF', 'lsu', smem.v, rf.v, 599);
  copy('lsu-INV', 'ldmatrix · INV → RF', 'lsu', smem.inv, rf.INV, 602);
  copy('lsu-beta', 'ld.shared · β logits → RF', 'lsu', smem.beta, rf.beta, 605);
  compute('v-sub', 'BF16((V − k_d·S16) × sigmoid(β)) · RF', 'cuda', ['v','ks','beta'], ['rhs'], 620, 150);
  b.events.at(-1).evidence.push(source(UTILS,50,'sigmoid_approx_f32'));
  compute('mma-U', 'mma.sync · INV·rhs → FP32', 'tensor', ['INV','rhs'], ['u32'], 637, 180);
  compute('round-U', 'U → BF16 MMA 操作数 · RF', 'cuda', ['u32'], ['u'], 639, 80);
  copy('lsu-Mqk', 'ldmatrix · Mqk → RF', 'lsu', smem.mqk, rf.Mqk, 643);
  compute('mma-out-mqk', 'mma.sync · out32 += Mqk·U', 'tensor', ['out32','Mqk','u'], ['out32'], 661, 160);
  compute('round-out', 'out32 → BF16 输出 · RF', 'cuda', ['out32'], ['out'], 662, 80);
  copy('lsu-out', 'st.shared · BF16 out → SMEM', 'lsu', rf.out, smem.out, 669);
  copy('lsu-kr', 'ldmatrix · k_restored → RF', 'lsu', smem.kr, rf.kr, 687);
  copy('lsu-gt', 'ld.shared · exp₂(g_total) → RF', 'lsu', smem.gt, rf.gt, 690);
  compute('mma-state-delta', 'mma.sync · k_rᵀ·U → FP32', 'tensor', ['kr','u'], ['stateDelta'], 704, 300);
  compute('mma-state', 'FP32 FMA · S ← S × decay + ΔS', 'cuda', ['state','gt','stateDelta'], ['state'], 722, 150);
  compute('round-state', 'FP32 carry → BF16 下个 chunk 的 MMA 投影', 'cuda', ['state'], ['state16'], 723, 120);
  copy('lsu-state16-next', 'st.shared · BF16 MMA 投影 → SMEM', 'lsu', rf.state16, smem.state16, 726);
  sync('output-commit', '输出流水级提交，数据对 TMA 可见', 735);
  copy('tma-out', 'TMA store · BF16 out', 'tma', smem.out, result.out, 772);
  sync('tma-out-wait', '等待 BF16 输出 TMA 完成', 779);
  sync('final-state-stage', '所有 warps 完成，释放流水缓冲区', 807);
  copy('lsu-state-out', 'FP32 final state · RF → SMEM', 'lsu', rf.state, smem.state, 816);
  sync('final-state-ready', 'FP32 final state 对 TMA 可见', 820);
  copy('tma-state-out', 'TMA store · FP32 final state', 'tma', smem.state, result.state, 833);
  sync('tma-store-wait', '等待 final state 的 TMA 完成', 843);

  b.spec.metadata.boundary = {
    inputs: [...inputs.keys()].map(key => ({key, version: gm[key],
      ...(['v','beta','state'].includes(key) ? {external: true} : {})})),
    outputs: [{key: 'out', version: result.out}, {key: 'state', version: result.state}]
  };
  return finish(b, [['输入就绪','tma-wait'],['U 完成','round-U'],['state 更新','mma-state']]);
}

async function finish(b, checkpoints) {
  b.spec.tensors = [...b.tensors.values()];
  b.spec.slots = [...b.slots.values()];
  b.spec.versions = [...b.versions.values()];
  b.spec.events = b.events;
  await bindExecutionSources(b.spec);
  const plan = compileExecution(b.spec, await loadHardware('cuda-sm90'));
  const byId = new Map(plan.events.map(event => [event.id, event]));
  b.spec.checkpoints = checkpoints.map(([label, id]) => ({label, timeMs:byId.get(id).endMs}));
  b.spec.checkpoints.push({label:'阶段结束', timeMs:plan.durationMs});
  b.spec.metadata.derivedSummary = {...(b.spec.metadata.derivedSummary ?? {}), events:plan.events.length,
    smemBytes:b.spec.slots.filter(slot => slot.memory === 'smem').reduce((sum, slot) => sum + slot.bytes, 0),
    rfBytes:b.spec.slots.filter(slot => slot.memory === 'rf').reduce((sum, slot) => sum + slot.bytes, 0)};
  return b.spec;
}

async function write(spec) {
  const target = new URL(`../../examples/executions/${spec.id}.json`, import.meta.url);
  const temporary = new URL(`.${spec.id}.json.tmp`, target);
  await fs.writeFile(temporary, JSON.stringify(spec, null, 2) + '\n', 'utf8');
  await fs.rename(temporary, target);
  console.log(`${spec.id}: ${spec.events.length} events, ${spec.metadata.boundary.outputs.length} GM outputs`);
}

const stages = [await buildPrepare(), await buildRecurrence()];
const workflow = executionWorkflowManifest(stages, await loadHardware('cuda-sm90'));
for (const spec of stages) await write(spec);
console.log('cuda-sm90: ' + workflow.edges.length + ' verified stage handoffs');
