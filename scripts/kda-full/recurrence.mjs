import {bindExecutionSources} from '../source-root.mjs';
/** Complete, source-derived M64 recurrence for two resident slots and two chunks.
 * Times are demonstration units. Slots describe the selected kernel's allocations.
 */
import {compileExecution} from '../../observable/src/components/execution-model.js';
import {loadHardware} from '../check.mjs';

const KiB = 1024, M = 64, D = 128, BV = 64, HEADS = 2, CHUNKS = 2;
const paths = {
  a3: 'flash_kda_npu/csrc/ascendc/fwd_kernel2_persistent.cpp',
  '950': 'flash_kda_npu/csrc/ascendc950/fwd_kernel2_cv.cpp',
  cv: 'flash_kda_npu/csrc/ascendc950/common.h',
  vf: 'flash_kda_npu/csrc/ascendc950/state.h'
};
const source = (key, line, label) => ({kind: 'source', path: paths[key], line, label});
const demo = {kind: 'assumption', label: '演示时长；来自源码偏序的可行排布，不是 profiler 时序或硬件周期'};

export async function buildKdaRecurrence(arch) {
  if (!['a3', '950'].includes(arch)) throw new Error(`Unsupported KDA architecture ${arch}`);
  const direct = arch === '950';
  const spec = {
    version: 3, kind: 'execution', id: `kda-${arch}-recurrence`,
    title: `KDA · ${direct ? '950 片上 CV' : 'A3 GM 交接'} · 完整递推`,
    description: 'M64/D128；两个 resident head 槽，连续两个 chunk，FP32 初始及最终 state。',
    comparisonGroup: 'kda-recurrence',
    timeBasis: 'demo', hardware: direct ? 'ascend-950' : 'ascend-a3',
    tensors: [], slots: [], versions: [], events: [],
    notes: ['输入 W/U 来自 Solve，Qg/Aqk/Kg/Decay 来自 Pre；这是完整前向的独立递推阶段。',
      'H0/H1 是 resident 槽，实际 head id 未从 trace 读取；两个 AIV 处理同一个 head 的两个 value 半片。',
      '1 KiB 是展示包上限，计算按源码 API/循环段合并；所有时长均为 demo。',
      direct ? '默认 STATE_PACK_VF=0：Cast 与 PackNzUb 分开；UpdateStateVF 仍启用。D4 上半借用固定四槽中的下一 RX。'
        : 'FP32 state 常驻 UB；S16、Vt 与 D1–D4 通过 GM 交接，各 head 的槽跨 chunk 复用。'],
    metadata: {
      stage: 'recurrence', architecture: arch, tensorEvidence: 'source-derived', measuredProfile: null,
      comparisonGroup: 'kda-full-m64-d128-two-resident-slots-two-chunks-fp32-state-v1',
      comparisonScope: '相同完整递推逻辑边界的源码字节可比较；demo 总时长不表示设备性能。',
      selection: {M, keyDim: D, valueDim: D, chunks: [0, 1], residentHeadSlots: [0, 1], actualHeadIds: null,
        actualHeadIdRule: 'headMap[block*4+s]；无 map 时 block+s*NBLK', subcores: [0, 1],
        valueChannels: [[0, 64], [64, 128]], initialState: 'FP32', finalState: 'FP32'},
      buildVariant: direct ? 'M64 direct CV; STATE_PACK_VF=0; RESIDUAL_VF=0; UpdateStateVF enabled' : 'M64 persistent GM handoff; NV=2',
      scope: '完整两个 resident 槽 × 连续两个 chunk；含初始化、D1/D2、残差、D3/D4、输出、FP32 状态更新和 final。',
      omitted: ['其他 block/head/chunk', 'SIMD/SIMT 寄存器实际分配', '真实周期、带宽和耗时预测'],
      slotNote: direct ? '片上 slot 使用源码显式偏移；保留 MAXH=4 的预留区，仅前两个 state 有效。GM 为逻辑展示位。'
        : 'TPipe 声明区按不重叠逻辑位置展示，包含 MAXH=4 的 state 预留；不推断运行时物理地址。',
      packetBytes: KiB, boundary: {inputs: [], outputs: []},
      computation: 'D1=W16·S16ᵀ；D2=Qg16·S16ᵀ；R16=BF16(U32−D1)；D3=Aqk16·R16；D4=R16ᵀ·Kg16；O=BF16(scale·D2+D3)；S32←S32⊙Decay+D4。',
      outputCoverage: '两个 resident 槽各两个完整 chunk 的 BF16 输出；两个槽各两个 value 半片的 FP32 final_state 完整写回。',
      layoutNote: 'L0C 为 NZ。D4 的 32 行 Fixpipe 切片逐列块读取真实 NZ 区间；GM 与 UB 接收值按 row-major 逻辑 tile 呈现。'
    }
  };
  const tensors = new Map(), versions = new Map(), slots = new Map();
  const colors = {state: '#197a65', state16: '#40a491', W: '#6b59b3', Qg: '#aa6baf', U: '#c08723',
    Aqk: '#a06338', Kg: '#468e75', decay: '#627b45', D1: '#3f83c5', D2: '#7b69ce', D3: '#ba6685',
    D4: '#4789a4', R32: '#dd784d', R16: '#e19158', output32: '#d56b58', output: '#c65042'};
  function tensor(id, dtype, shape, label = id) {
    const bytes = shape.reduce((n, size) => n * size, dtype === 'FP32' ? 4 : 2);
    const item = {id, label, dtype, shape, bytes, color: colors[id]}; tensors.set(id, item); spec.tensors.push(item);
  }
  tensor('state', 'FP32', [BV, D], 'S32 · 常驻状态'); tensor('state16', 'BF16', [BV, D], 'S16 · 乘法副本');
  for (const id of ['W', 'Qg', 'Kg']) tensor(id, 'BF16', [M, D]);
  tensor('U', 'FP32', [M, D]); tensor('Aqk', 'BF16', [M, M]); tensor('decay', 'FP32', [D], 'Decay');
  for (const id of ['D1', 'D2', 'D3', 'R32', 'output32']) tensor(id, 'FP32', [M, BV]);
  tensor('D4', 'FP32', [D, D]); tensor('R16', 'BF16', [BV, M]); tensor('output', 'BF16', [M, BV], 'out');
  function slot(id, memoryId, offset, bytes, label) {
    if (slots.has(id)) return id;
    const item = {id, label, memory: memoryId, offsetBytes: offset, bytes, allocation: direct && memoryId !== 'gm' ? 'physical' : 'logical'};
    slots.set(id, item); spec.slots.push(item); return id;
  }
  let gmCursor = 0;
  function gmSlot(id, bytes, label = id) { const result = slot(id, 'gm', gmCursor, bytes, label); gmCursor += bytes; return result; }
  function version(id, tensorId, slotId, options = {}) {
    const item = {id, tensor: tensorId, slot: slotId, shape: options.shape ?? tensors.get(tensorId).shape,
      bytes: options.bytes ?? tensors.get(tensorId).bytes, ...options};
    versions.set(id, item); spec.versions.push(item); return id;
  }
  const ref = (id, offsetBytes = 0, bytes = versions.get(id).bytes - offsetBytes) => ({version: id, offsetBytes, bytes});
  function event(id, label, kind, resource, after, reads, writes, evidence, durationMs = 0, extra = {}) {
    spec.events.push({id, label, kind, ...(resource ? {resource} : {}), after: [...new Set(after.filter(Boolean))], reads, writes,
      durationMs, timeBasis: 'demo', evidence: [...evidence, demo], ...extra}); return id;
  }
  const sync = (id, label, after, evidence) => event(id, label, 'sync', null, after, [], [], evidence);
  const compute = (id, label, resource, after, reads, writes, evidence, durationMs = 140) => event(id, label, 'compute', resource, after, reads, writes, evidence, durationMs);
  const release = (id, after, values, evidence) => event(id, '释放已消费的 staging / 操作数', 'release', null, after, [], [], evidence, 0, {releases: values});
  function transfer(id, label, resource, after, from, to, evidence, options = {}) {
    const bytes = options.bytes ?? Math.min(versions.get(from).bytes, versions.get(to).bytes);
    let previous;
    for (let offset = 0; offset < bytes; offset += KiB) {
      const length = Math.min(KiB, bytes - offset);
      const reads = [], writes = [];
      const strided = options.sourceStride !== undefined;
      const step = options.segmentBytes ?? (strided ? 256 : length);
      for (let inner = 0; inner < length; inner += step) {
        const at = offset + inner, count = Math.min(step, length - inner);
        const sourceOffset = strided ? Math.floor(at / 256) * 512 + options.sourceStride * 256 + at % 256
          : (options.fromMap ? options.fromMap(at) : (options.fromOffset ?? 0) + at);
        const targetOffset = options.toMap ? options.toMap(at) : (options.toOffset ?? 0) + at;
        reads.push(ref(from, sourceOffset, count)); writes.push(ref(to, targetOffset, count));
      }
      previous = event(`${id}-p${offset / KiB}`, label, 'transfer', resource, previous ? [previous] : after, reads, writes, evidence, 5,
        {route: {from: slots.get(versions.get(from).slot).memory, to: slots.get(versions.get(to).slot).memory, label},
          metadata: {packetBytes: length, packetOffsetBytes: offset, group: id}});
    }
    return previous;
  }
  const ev = (a3Line, cvLine, label) => [source(arch, direct ? cvLine : a3Line, label)];
  function input(key, tensorId, shape, bytes) {
    const id = `${key}-gm`, value = version(id, tensorId, gmSlot(`gm-${key}`, bytes ?? tensors.get(tensorId).bytes), {initial: true, ...(shape ? {shape} : {}), ...(bytes ? {bytes} : {}),
      origin: key.includes('initialState') ? 'public FP32 initial_state' : /\.(W|U)$/.test(key) ? 'Solve stage output' : 'Pre stage output'});
    spec.metadata.boundary.inputs.push({key, version: value, ...(key.includes('initialState') ? {external: true} : {})}); return value;
  }
  // Fixed source allocations. Alias values share a reservation and use distinct versions.
  slot('l1-w', 'l1', direct ? 256 * KiB : 0, 16 * KiB, 'W');
  slot('l1-q', 'l1', direct ? 272 * KiB : 16 * KiB, 16 * KiB, 'Qg');
  slot('l1-aq', 'l1', direct ? 288 * KiB : 64 * KiB, 8 * KiB, 'Aqk');
  slot('l1-kg', 'l1', direct ? 296 * KiB : 104 * KiB, 16 * KiB, 'Kg');
  slot('l0a', 'l0a', 0, 32 * KiB, '复用 L0A 操作数'); slot('l0b', 'l0b', 0, 32 * KiB, '复用 L0B 操作数');
  slot('l0c-main', 'l0c', 0, 96 * KiB, 'D1/D2 → D4/D3 复用');
  const gmInputs = {}, states = [[], []], published = [[], []], initialDone = [[], []];
  const stateL1 = [[], []], stateGM = [[], []], stateReady = [[], []];
  const outputGM = {}, finalGM = [[], []];
  for (let h = 0; h < 4; h++) {
    if (direct) slot(`l0c-hold-d2-h${h}`, 'l0c', (96 + h * 32) * KiB, 32 * KiB, `slot${h} D2 hold`);
    for (let iv = 0; iv < 2; iv++) {
      const ub = `ub${iv}`;
      slot(`${ub}-state-h${h}`, ub, (direct ? h * 32 : 56.5 + h * 32) * KiB, 32 * KiB, `slot${h} FP32 state`);
      if (direct) slot(`${ub}-rx-h${h}`, ub, (128 + h * 16) * KiB, 16 * KiB, `RX${h} · D13 / packed S / 邻槽D4上半`);
      if (direct || h === 0) slot(direct ? `l1-state-h${h}-iv${iv}` : `l1-state-iv${iv}`, 'l1', (direct ? h * 32 + iv * 16 : 32 + iv * 16) * KiB, 16 * KiB, `S16 slot${h} iv${iv}`);
    }
    if (direct || h === 0) {
      slot(direct ? `l1-ra-h${h}` : 'l1-ra', 'l1', (direct ? 128 + h * 16 : 72) * KiB, 16 * KiB, 'residual A');
      slot(direct ? `l1-rb-h${h}` : 'l1-rb', 'l1', (direct ? 192 + h * 16 : 88) * KiB, 16 * KiB, 'residual B');
    }
  }
  for (let iv = 0; iv < 2; iv++) {
    const ub = `ub${iv}`;
    slot(`${ub}-work`, ub, (direct ? 192 : 0) * KiB, 16 * KiB, 'U/R32 → D2 / output32');
    if (direct) {
      slot(`${ub}-tx`, ub, 208 * KiB, 16 * KiB, 'TX · Cast / Pack / out16 / Decay');
      slot(`${ub}-d4low`, ub, 224 * KiB, 16 * KiB, 'D4 下32行');
    } else {
      slot(`${ub}-s16`, ub, 16 * KiB, 8 * KiB, 'S16 暂存'); slot(`${ub}-out`, ub, 24 * KiB, 8 * KiB, 'out BF16');
      slot(`${ub}-vb-d4`, ub, 32 * KiB, 8 * KiB, 'vb → D4 quarter'); slot(`${ub}-rxpack`, ub, 40 * KiB, 16 * KiB, 'D1/sc/vt → D2');
      slot(`${ub}-decay`, ub, 56 * KiB, 512, 'Decay');
    }
  }
  for (let c = 0; c < CHUNKS; c++) for (let h = 0; h < HEADS; h++) {
    const key = `h${h}c${c}`; gmInputs[key] = {};
    for (const t of ['W', 'U', 'Qg', 'Aqk', 'Kg', 'decay']) gmInputs[key][t] = input(`${key}.${t}`, t);
    for (let iv = 0; iv < 2; iv++) {
      const outKey = `${key}.output.iv${iv}`;
      outputGM[outKey] = version(`${outKey}-gm`, 'output', gmSlot(`gm-${outKey}`, 8 * KiB), {tile: key});
      spec.metadata.boundary.outputs.push({key: outKey, version: outputGM[outKey]});
    }
  }
  for (let iv = 0; iv < 2; iv++) for (let h = 0; h < HEADS; h++) {
    const t = `h${h}-iv${iv}`, ub = `ub${iv}`;
    const initial = input(`h${h}.initialState.iv${iv}`, 'state');
    states[iv][h] = version(`state-initial-${t}`, 'state', `${ub}-state-h${h}`);
    let done = transfer(`initial-load-${t}`, `H${h} AIV${iv} FP32 initial → UB`, `aiv${iv}-mte2`, h ? [initialDone[iv][h - 1]] : [], initial, states[iv][h], ev(409, 183, 'FP32 初始 state 加载'));
    done = publishState(h, 0, iv, states[iv][h], done, true);
    initialDone[iv][h] = sync(`initial-done-${t}`, 'PIPE_ALL · 初始化发布排空', [done], ev(433, 200, '初始化工作区排空'));
    finalGM[iv][h] = version(`final-h${h}-iv${iv}-gm`, 'state', gmSlot(`gm-final-h${h}-iv${iv}`, 32 * KiB));
    spec.metadata.boundary.outputs.push({key: `h${h}.finalState.iv${iv}`, version: finalGM[iv][h]});
  }
  function publishState(h, c, iv, state, after, initial = false) {
    const t = `h${h}c${c}-iv${iv}`, ub = `ub${iv}`;
    stateL1[iv][h] ??= [];
    stateL1[iv][h][c] = version(`s16-${t}-l1`, 'state16', direct ? `l1-state-h${h}-iv${iv}` : `l1-state-iv${iv}`, {layout: 'NZ'});
    let ready = after;
    if (direct) {
      const dense = version(`s16-${t}-dense`, 'state16', `${ub}-tx`);
      const packed = version(`s16-${t}-packed`, 'state16', `${ub}-rx-h${h}`, {layout: 'NZ'});
      ready = compute(`state-cast-${t}`, 'FP32 state → BF16 RINT', `aiv${iv}`, [ready], [ref(state)], [ref(dense)], ev(421, initial ? 192 : 289, 'STATE_PACK_VF=0：独立 Cast'));
      ready = compute(`state-pack-${t}`, 'PackNzUb · 独立打包', `aiv${iv}`, [ready], [ref(dense)], [ref(packed)], [source('950', initial ? 194 : 291, 'PackNzUb<BV,D>'), source('cv', 51, 'NZ column-block 重排')]);
      ready = transfer(`state-publish-${t}`, 'S16 UB → L1', `aiv${iv}-mte3`, [ready], packed, stateL1[iv][h][c], ev(426, initial ? 198 : 295, '发布 BF16 乘法副本'));
      ready = sync(`state-publish-drain-${t}`, 'MTE3_V · packed 源已被消费', [ready], ev(433, initial ? 200 : 297, 'MTE3→V 保护 RX 源复用'));
    } else {
      stateGM[iv][h] ??= [];
      const sg = gmSlot(`gm-s16-h${h}-iv${iv}`, 16 * KiB);
      stateGM[iv][h][c] = version(`s16-${t}-gm`, 'state16', sg);
      for (let half = 0; half < 2; half++) {
        const staged = version(`s16-${t}-half${half}`, 'state16', `${ub}-s16`, {bytes: 8 * KiB, shape: [32, D]});
        ready = compute(`state-cast-${t}-half${half}`, 'FP32 state 半片 → BF16 RINT', `aiv${iv}`, [ready], [ref(state, half * 16 * KiB, 16 * KiB)], [ref(staged)], ev(416, 192, '两个半片发布；复用前等待 store'));
        ready = transfer(`state-publish-${t}-half${half}`, 'S16 半片 UB → GM', `aiv${iv}-mte3`, [ready], staged, stateGM[iv][h][c], ev(426, 198, 'DataCopy S16'), {bytes: 8 * KiB, toOffset: half * 8 * KiB});
      }
    }
    published[iv][h] ??= []; published[iv][h][c] = ready; return ready;
  }
  for (let h = 0; h < HEADS; h++) stateReady[h][0] = sync(`state-ready-h${h}c0`, direct ? `STATE_READY+${h}` : 'FL_R(3)',
    direct ? [published[0][h][0], published[1][h][0]] : [initialDone[0][1], initialDone[1][1]], ev(437, 199, '两个 AIV 状态发布握手'));
  let previousAic;
  const previousVector = [initialDone[0][1], initialDone[1][1]], checkpointIds = [];
  for (let c = 0; c < CHUNKS; c++) {
    const products = [], residualReady = [], ra = [], rb = [], residualGM = [[], []], d1gm = [[], []], d2gm = [[], []], d2hold = [[], []];
    const d1ub = [[], []], residualEnd = [[], []];
    // Phase 1 visits every resident slot before phase 2.
    for (let h = 0; h < HEADS; h++) {
      const tag = `h${h}c${c}`, inputs = gmInputs[tag];
      const w = version(`${tag}-w-l1`, 'W', 'l1-w', {layout: 'NZ'}), q = version(`${tag}-q-l1`, 'Qg', 'l1-q', {layout: 'NZ'});
      let ready = transfer(`w-load-${tag}`, 'W GM → L1', 'aic-mte2', [previousAic], inputs.W, w, ev(132, 96, 'W 独立预取'));
      ready = transfer(`q-load-${tag}`, 'Qg GM → L1', 'aic-mte2', [ready], inputs.Qg, q, ev(134, 97, 'Qg 独立预取'));
      ready = sync(`state-wait-${tag}`, '等待状态发布', [ready, stateReady[h][c]], ev(137, 98, 'FL_R / STATE_READY wait'));
      if (!direct) for (let iv = 0; iv < 2; iv++) ready = transfer(`state-load-${tag}-iv${iv}`, 'S16 GM → L1', 'aic-mte2', [ready], stateGM[iv][h][c], stateL1[iv][h][c], ev(140, 103, '状态副本加载'));
      const wa = version(`${tag}-w-l0`, 'W', 'l0a'), qa = version(`${tag}-q-l0`, 'Qg', 'l0a', {offsetBytes: 16 * KiB});
      ready = transfer(`w-l0-${tag}`, 'W L1 → L0A', 'aic-mte1', [ready], w, wa, ev(155, 100, 'MTE2_MTE1 / LoadData'));
      ready = transfer(`q-l0-${tag}`, 'Qg L1 → L0A', 'aic-mte1', [ready], q, qa, ev(157, 101, 'LoadData'));
      const bs = [], d1 = [], d2 = [];
      for (let iv = 0; iv < 2; iv++) {
        bs[iv] = version(`${tag}-s-l0-iv${iv}`, 'state16', 'l0b', {offsetBytes: iv * 16 * KiB, shape: [D, BV], layout: 'ZN'});
        ready = transfer(`state-l0-${tag}-iv${iv}`, 'S16 L1 → L0B', 'aic-mte1', [ready], stateL1[iv][h][c], bs[iv], ev(162, 103, '两个 value 半片的 B 逻辑视图'));
        d1[iv] = version(`${tag}-d1-l0-iv${iv}`, 'D1', 'l0c-main', {offsetBytes: iv * 16 * KiB, layout: 'NZ'});
        d2[iv] = version(`${tag}-d2-l0-iv${iv}`, 'D2', direct ? `l0c-hold-d2-h${h}` : 'l0c-main', {offsetBytes: (direct ? iv * 16 : 32 + iv * 16) * KiB, layout: 'NZ'});
        d2hold[iv][h] = d2[iv];
      }
      ready = compute(`products-${tag}`, 'Cube · D1=W·S16ᵀ / D2=Qg·S16ᵀ', 'aic', [ready], [ref(wa), ref(qa), ...bs.map(id => ref(id))],
        [...d1, ...d2].map(id => ref(id)), ev(168, 106, 'MTE1_M 后四次 MMAD'), 520);
      const ends = [];
      for (let iv = 0; iv < 2; iv++) {
        if (direct) {
          d1ub[iv][h] = version(`${tag}-d1-ub-iv${iv}`, 'D1', `ub${iv}-rx-h${h}`);
          ends[iv] = transfer(`d1-fix-${tag}-iv${iv}`, 'D1 L0C → UB · NoQuant', 'fixpipe', [ready], d1[iv], d1ub[iv][h], ev(180, 111, 'Fixpipe 定向 AIV'));
        } else {
          d1gm[iv][h] = version(`${tag}-d1-gm-iv${iv}`, 'D1', gmSlot(`gm-d1-h${h}-iv${iv}`, 16 * KiB));
          d2gm[iv][h] = version(`${tag}-d2-gm-iv${iv}`, 'D2', gmSlot(`gm-d2-h${h}-iv${iv}`, 16 * KiB));
          ends[iv] = transfer(`d1-fix-${tag}-iv${iv}`, 'D1 L0C → GM FP32', 'fixpipe', [ready], d1[iv], d1gm[iv][h], ev(180, 111, 'Fixpipe NoQuant'));
          ends[iv] = transfer(`d2-fix-${tag}-iv${iv}`, 'D2 L0C → GM FP32', 'fixpipe', [ends[iv]], d2[iv], d2gm[iv][h], ev(184, 107, 'D2 保留 FP32'));
        }
      }
      products[h] = sync(`products-ready-${tag}`, direct ? `PRODUCTS_READY+${h}` : 'FL_C1(0)', ends, ev(196, 113, '历史项生产完成'));
      previousAic = release(`phase1-reuse-${tag}`, [products[h]], [wa, qa, ...bs, ...d1, ...(!direct ? d2 : []), w, q], ev(186, 95, 'FIX_M / M_MTE1 或下一 head PIPE_ALL 保护复用'));
    }
    for (let h = 0; h < HEADS; h++) {
      const tag = `h${h}c${c}`;
      ra[h] = version(`${tag}-ra-l1`, 'R16', direct ? `l1-ra-h${h}` : 'l1-ra', {bytes: 16 * KiB, shape: [D, M], layout: 'NZ'});
      rb[h] = [0, 1].map(iv => version(`${tag}-rb-l1-iv${iv}`, 'R16', direct ? `l1-rb-h${h}` : 'l1-rb', {offsetBytes: iv * 8 * KiB, layout: 'NZ'}));
    }
    for (let iv = 0; iv < 2; iv++) {
      let previous = previousVector[iv]; const ub = `ub${iv}`;
      for (let h = 0; h < HEADS; h++) {
        const tag = `h${h}c${c}`, t = `${tag}-iv${iv}`;
        const work = version(`${t}-u-ub`, 'U', `${ub}-work`, {shape: [M, BV], bytes: 16 * KiB});
        let ready = transfer(`u-load-${t}`, 'U 本 value 半片 GM → UB', `aiv${iv}-mte2`, [previous], gmInputs[tag].U, work, ev(454, 210, 'strided 读取 U 的本 value 半片'), {bytes: 16 * KiB, sourceStride: iv});
        if (!direct) {
          d1ub[iv][h] = version(`${t}-d1-ub`, 'D1', `${ub}-rxpack`);
          ready = transfer(`d1-load-${t}`, 'D1 GM → UB', `aiv${iv}-mte2`, [ready, products[h]], d1gm[iv][h], d1ub[iv][h], ev(456, 211, '等待 FL_C1 后读取 D1'));
        }
        const r32 = version(`${t}-r32`, 'R32', `${ub}-work`), vb = version(`${t}-r16`, 'R16', direct ? `${ub}-rx-h${h}` : `${ub}-vb-d4`);
        ready = compute(`residual-sub-${t}`, 'R32 = U32 − D1', `aiv${iv}`, [ready, products[h]], [ref(work), ref(d1ub[iv][h])], [ref(r32)], ev(460, 218, 'FP32 Sub'), 620);
        ready = compute(`residual-cast-${t}`, 'R16 = BF16 RINT(R32)', `aiv${iv}`, [ready], [ref(r32)], [ref(vb)], ev(462, 221, '原舍入边界'));
        const packed = version(`${t}-packed`, 'R16', direct ? `${ub}-tx` : `${ub}-rxpack`, {layout: 'packed 16×16'});
        const transposed = version(`${t}-transpose`, 'R16', direct ? `${ub}-tx` : `${ub}-rxpack`, {offsetBytes: 8 * KiB, layout: 'NZ 16×16 transpose'});
        ready = compute(`residual-pack-${t}`, 'UB 16×16 打包', `aiv${iv}`, [ready], [ref(vb)], [ref(packed)], ev(468, 223, 'UB DataCopy 重排循环'));
        ready = compute(`residual-transpose-${t}`, '16×16 Transpose', `aiv${iv}`, [ready], [ref(packed)], [ref(transposed)], ev(476, 229, '打包的转置片'));
        if (direct) {
          ready = transfer(`residual-publish-a-${t}`, '残差 UB → L1 A 行片', `aiv${iv}-mte3`, [ready], transposed, ra[h], ev(484, 234, '两个 AIV 填同一 NZ A 矩阵的不同 value 行片'),
            {bytes: 8 * KiB, toMap: at => Math.floor(at / (2 * KiB)) * 4 * KiB + iv * 2 * KiB + at % (2 * KiB)});
          ready = transfer(`residual-publish-b-${t}`, '残差 UB → L1 B', `aiv${iv}-mte3`, [ready], transposed, rb[h][iv], ev(484, 235, '第二 L1 消费视图'));
        } else {
          residualGM[iv][h] = version(`${t}-vt-gm`, 'R16', gmSlot(`gm-vt-h${h}-iv${iv}`, 8 * KiB), {layout: 'packed fractal transpose'});
          ready = transfer(`residual-publish-${t}`, 'Vt UB → GM 单副本', `aiv${iv}-mte3`, [ready], transposed, residualGM[iv][h], ev(484, 235, '发布 Vt'));
        }
        residualEnd[iv][h] = ready;
        previous = release(`residual-reuse-${t}`, [ready], [work, r32, vb, packed, transposed, d1ub[iv][h]], ev(450, 237, 'MTE3_V / V_MTE2 或 PIPE_ALL 保护 staging'));
      }
      previousVector[iv] = previous;
    }
    for (let h = 0; h < HEADS; h++) residualReady[h] = sync(`residual-ready-h${h}c${c}`, direct ? `RESID_READY+${h}` : 'FL_V(1)',
      [residualEnd[0][h], residualEnd[1][h]], ev(485, 236, '两个 AIV 残差均已发布'));
    let updateCredit = direct ? sync(`update-free-initial-c${c}`, 'UPDATE_FREE 初始 credit · 所有 residual 已停止用 WORK', previousVector, ev(496, 242, '全部 head residual 后才发布接收区空闲')) : null;
    const chunkUpdateEnds = [], vectorPrior = [...previousVector];
    for (let h = 0; h < HEADS; h++) {
      const tag = `h${h}c${c}`, aq = version(`${tag}-aq-l1`, 'Aqk', 'l1-aq'), kg = version(`${tag}-kg-l1`, 'Kg', 'l1-kg');
      let ready = transfer(`aq-load-${tag}`, 'Aqk GM → L1', 'aic-mte2', [previousAic], gmInputs[tag].Aqk, aq, ev(214, 128, 'phase2 独立预取'));
      ready = transfer(`kg-load-${tag}`, 'Kg GM → L1', 'aic-mte2', [ready], gmInputs[tag].Kg, kg, ev(220, 130, 'Kg 16 行 bands'));
      ready = sync(`residual-wait-${tag}`, '等待完整残差 / MTE2_MTE1', [ready, residualReady[h]], ev(223, 131, 'FL_V / RESID_READY wait'));
      if (!direct) for (let iv = 0; iv < 2; iv++) {
        ready = transfer(`residual-load-a-${tag}-iv${iv}`, 'Vt GM → L1 A', 'aic-mte2', [ready], residualGM[iv][h], ra[h], ev(236, 133, '同一 GM 副本的 A 视图'), {bytes: 8 * KiB, toOffset: iv * 8 * KiB});
        ready = transfer(`residual-load-b-${tag}-iv${iv}`, 'Vt GM → L1 B', 'aic-mte2', [ready], residualGM[iv][h], rb[h][iv], ev(238, 139, 'block stride 派生 B 视图'));
      }
      const va = version(`${tag}-va-l0`, 'R16', 'l0a', {bytes: 16 * KiB, shape: [D, M]}), aa = version(`${tag}-aq-l0`, 'Aqk', 'l0a', {offsetBytes: 16 * KiB});
      const kb = version(`${tag}-kg-l0`, 'Kg', 'l0b', {shape: [M, D], layout: 'ZN transposed Kg'}), vb = [];
      ready = transfer(`residual-a-l0-${tag}`, '残差 A L1 → L0A', 'aic-mte1', [ready], ra[h], va, ev(261, 133, '完整128行 residual A'));
      ready = transfer(`aq-l0-${tag}`, 'Aqk L1 → L0A', 'aic-mte1', [ready], aq, aa, ev(266, 134, 'Aqk'));
      ready = transfer(`kg-l0-${tag}`, 'Kg L1 → L0B · 转置', 'aic-mte1', [ready], kg, kb, ev(272, 136, 'LoadDataWithTranspose'));
      for (let iv = 0; iv < 2; iv++) {
        vb[iv] = version(`${tag}-vb-l0-iv${iv}`, 'R16', 'l0b', {offsetBytes: (16 + iv * 8) * KiB});
        ready = transfer(`residual-b-l0-${tag}-iv${iv}`, '残差 B L1 → L0B', 'aic-mte1', [ready], rb[h][iv], vb[iv], ev(276, 139, '两个 value 半片'));
      }
      const d4 = version(`${tag}-d4-l0`, 'D4', 'l0c-main', {layout: 'NZ [N/16,M,16]'});
      const d3 = [0, 1].map(iv => version(`${tag}-d3-l0-iv${iv}`, 'D3', 'l0c-main', {offsetBytes: (64 + iv * 16) * KiB, layout: 'NZ'}));
      ready = compute(`local-products-${tag}`, 'Cube · D4=R16ᵀ·Kg / D3=Aqk·R16', 'aic', [ready], [ref(va), ref(aa), ref(kb), ...vb.map(id => ref(id))], [ref(d4), ...d3.map(id => ref(id))], ev(283, 142, '一次 D4 + 两次 D3 MMAD'), 620);
      const received = [[], []], d2ub = [], d3ub = [], d4low = [], d4high = [];
      let d4gm;
      if (!direct) {
        d4gm = version(`${tag}-d4-gm`, 'D4', gmSlot(`gm-d4-h${h}`, 64 * KiB), {layout: 'row-major [value,key]'});
        ready = transfer(`d4-fix-${tag}`, 'D4 L0C → GM FP32', 'fixpipe', [ready], d4, d4gm, ev(294, 150, '完整 D4 row-major Fixpipe'));
      }
      for (let iv = 0; iv < 2; iv++) {
        const t = `${tag}-iv${iv}`, ub = `ub${iv}`;
        if (direct) {
          d2ub[iv] = version(`${t}-d2-ub`, 'D2', `${ub}-work`);
          d3ub[iv] = version(`${t}-d3-ub`, 'D3', `${ub}-rx-h${h}`);
          d4low[iv] = version(`${t}-d4-low`, 'D4', `${ub}-d4low`, {bytes: 16 * KiB, shape: [32, D]});
          d4high[iv] = version(`${t}-d4-high`, 'D4', `${ub}-rx-h${(h + 1) % 4}`, {bytes: 16 * KiB, shape: [32, D], borrowedResidentSlot: (h + 1) % 4});
          let end = transfer(`d2-fix-${t}`, 'D2 hold L0C → WORK', 'fixpipe', [ready, updateCredit], d2hold[iv][h], d2ub[iv], ev(184, 149, 'UPDATE_FREE 保护共享 WORK'));
          // Each 64 B segment represents sixteen FP32 keys. Target packets
          // follow ND rows; their source segments select the actual NZ bands.
          const nzRows = row => at => Math.floor((at % 512) / 64) * 8 * KiB + (row + Math.floor(at / 512)) * 64 + at % 64;
          end = transfer(`d4-low-fix-${t}`, 'D4 下32行 NZ → 专用 UB', 'fixpipe', [end], d4, d4low[iv], ev(505, 150, 'L0cToUb<32,128,128>：真实 NZ 列块切片'), {bytes: 16 * KiB, fromMap: nzRows(iv * BV), segmentBytes: 64});
          end = transfer(`d4-high-fix-${t}`, `D4 上32行 NZ → 邻 RX${(h + 1) % 4}`, 'fixpipe', [end], d4, d4high[iv], ev(505, 151, '固定 modulo 4；不是 modulo resident head 数'), {bytes: 16 * KiB, fromMap: nzRows(iv * BV + 32), segmentBytes: 64});
          received[iv] = transfer(`d3-fix-${t}`, 'D3 L0C → 自己 RX', 'fixpipe', [end], d3[iv], d3ub[iv], ev(504, 152, 'FP32 NoQuant 定向 AIV'));
        } else {
          d3ub[iv] = version(`${t}-d3-gm`, 'D3', gmSlot(`gm-d3-h${h}-iv${iv}`, 16 * KiB));
          received[iv] = transfer(`d3-fix-${t}`, 'D3 L0C → GM FP32', 'fixpipe', [ready], d3[iv], d3ub[iv], ev(301, 152, 'FP32 NoQuant'));
        }
      }
      const updateReady = sync(`update-ready-${tag}`, direct ? 'UPDATE_READY(12)' : 'FL_C2(2)', received, ev(314, 154, '局部输出及状态增量可读'));
      previousAic = release(`phase2-reuse-${tag}`, [updateReady], [va, aa, kb, ...vb, d4, ...d3, aq, kg, ra[h], ...rb[h], ...(direct ? [d2hold[0][h], d2hold[1][h]] : [])], ev(305, 126, 'Fixpipe 完成后 PIPE_ALL / M_MTE1 保护下个 head 操作数'));
      const drain = [], statePublication = [];
      for (let iv = 0; iv < 2; iv++) {
        const t = `${tag}-iv${iv}`, ub = `ub${iv}`, stateOld = states[iv][h];
        const dec = version(`${t}-decay-ub`, 'decay', direct ? `${ub}-tx` : `${ub}-decay`, {offsetBytes: direct ? 8 * KiB : 0});
        let vector = transfer(`decay-load-${t}`, 'Decay GM → UB', `aiv${iv}-mte2`, [vectorPrior[iv]], gmInputs[tag].decay, dec, ev(502, 253, 'V_MTE2 保护 DEC 与 TX 别名'));
        if (!direct) {
          d2ub[iv] = version(`${t}-d2-ub`, 'D2', `${ub}-rxpack`);
          const localD3 = version(`${t}-d3-ub`, 'D3', `${ub}-work`);
          vector = transfer(`d2-load-${t}`, 'D2 GM → UB', `aiv${iv}-mte2`, [vector], d2gm[iv][h], d2ub[iv], ev(501, 149, 'D2 独立预取'));
          vector = transfer(`d3-load-${t}`, 'D3 GM → UB', `aiv${iv}-mte2`, [vector, updateReady], d3ub[iv], localD3, ev(504, 152, '等待 FL_C2 后读取 D3')); d3ub[iv] = localD3;
        }
        const scaled = version(`${t}-d2-scaled`, 'D2', direct ? `${ub}-work` : `${ub}-rxpack`);
        vector = compute(`output-scale-${t}`, 'scale × D2 · FP32', `aiv${iv}`, [vector, updateReady], [ref(d2ub[iv])], [ref(scaled)], ev(509, 256, 'Muls，保持 FP32'));
        const out32 = version(`${t}-output32`, 'output32', direct ? `${ub}-rx-h${h}` : `${ub}-work`);
        vector = compute(`output-add-${t}`, 'D3 + scale·D2 · FP32', `aiv${iv}`, [vector], [ref(d3ub[iv]), ref(scaled)], [ref(out32)], ev(510, 257, '最后一次加法后再舍入'));
        const out16 = version(`${t}-output16`, 'output', direct ? `${ub}-tx` : `${ub}-out`);
        vector = compute(`output-cast-${t}`, 'out = BF16 RINT', `aiv${iv}`, [vector], [ref(out32)], [ref(out16)], ev(511, 258, 'Cast out'));
        const stateNext = version(`${t}-state-next`, 'state', `${ub}-state-h${h}`);
        let outputStore;
        if (direct) {
          outputStore = transfer(`output-store-${t}`, 'out UB → 公共布局 GM', `aiv${iv}-mte3`, [vector], out16, outputGM[`${tag}.output.iv${iv}`], ev(542, 263, 'strided 公共 [B,T,H,D] 写出'));
          vector = compute(`state-update-${t}`, 'UpdateStateVF · S32 = S32⊙Decay + D4', `aiv${iv}`, [vector, updateReady], [ref(stateOld), ref(dec), ref(d4low[iv]), ref(d4high[iv])], [ref(stateNext)],
            [source('950', 275, 'STATE_PACK_VF=0 仍执行 UpdateStateVF'), source('vf', 39, '两次独立 FP32 Mul/Add；前后32行分别读 dedicated/borrowed RX')], 420);
          drain[iv] = sync(`update-drain-${t}`, 'PIPE_ALL · VF 与输出 DMA 均已排空', [vector, outputStore], ev(574, 282, '只有排空后才能返还 UPDATE_FREE'));
        } else {
          let quarter = vector;
          let sg;
          if (c + 1 < CHUNKS) {
            sg = gmSlot(`gm-s16-h${h}-iv${iv}`, 16 * KiB);
            stateGM[iv][h][c + 1] = version(`s16-h${h}c${c + 1}-iv${iv}-gm`, 'state16', sg);
            stateL1[iv][h][c + 1] = version(`s16-h${h}c${c + 1}-iv${iv}-l1`, 'state16', `l1-state-iv${iv}`, {layout: 'NZ'});
          }
          for (let qtr = 0; qtr < 4; qtr++) {
            const delta = version(`${t}-d4-q${qtr}`, 'D4', `${ub}-vb-d4`, {bytes: 8 * KiB, shape: [16, D]});
            quarter = transfer(`d4-load-${t}-q${qtr}`, 'D4 quarter GM → UB', `aiv${iv}-mte2`, [quarter, updateReady], d4gm, delta, ev(505, 150, '每次仅暂存16行 D4'), {bytes: 8 * KiB, fromOffset: (iv * 32 + qtr * 8) * KiB});
            quarter = compute(`state-update-${t}-q${qtr}`, 'FP32 state quarter · Mul + Add', `aiv${iv}`, [quarter], [ref(stateOld, qtr * 8 * KiB, 8 * KiB), ref(dec), ref(delta)], [ref(stateNext, qtr * 8 * KiB, 8 * KiB)], ev(526, 275, 'FP32 主 state 不经过 BF16'), 180);
            if (qtr === 0) outputStore = transfer(`output-store-${t}`, 'out UB → 公共布局 GM', `aiv${iv}-mte3`, [quarter], out16, outputGM[`${tag}.output.iv${iv}`], ev(542, 263, 'strided 公共输出写出'));
            if (c + 1 < CHUNKS) {
              const s16 = version(`${t}-state-q${qtr}-bf16`, 'state16', `${ub}-s16`, {bytes: 4 * KiB, shape: [16, D]});
              quarter = compute(`state-cast-next-${t}-q${qtr}`, '下一 chunk state quarter → BF16', `aiv${iv}`, [quarter], [ref(stateNext, qtr * 8 * KiB, 8 * KiB)], [ref(s16)], ev(530, 289, '仅发布乘法副本'));
              quarter = transfer(`state-publish-next-${t}-q${qtr}`, 'S16 quarter UB → GM', `aiv${iv}-mte3`, [quarter], s16, stateGM[iv][h][c + 1], ev(549, 295, '下一 chunk 使用同一个 S16 GM 槽'), {bytes: 4 * KiB, toOffset: qtr * 4 * KiB});
              quarter = sync(`quarter-drain-${t}-q${qtr}`, 'MTE3_V · S16 源可重用', [quarter], ev(523, 297, '防 Cast 提前覆盖 store 源'));
            }
          }
          drain[iv] = sync(`update-drain-${t}`, 'state 更新与输出完成', [quarter, outputStore], ev(564, 282, '下一 chunk 前更新/发布完成'));
        }
        states[iv][h] = stateNext;
        if (direct && c + 1 < CHUNKS) statePublication[iv] = publishState(h, c + 1, iv, stateNext, drain[iv]);
        else statePublication[iv] = drain[iv];
        vectorPrior[iv] = statePublication[iv];
      }
      updateCredit = direct ? sync(`update-free-${tag}`, 'UPDATE_FREE(13) · 双 AIV 排空后回收', drain, ev(564, 283, 'PIPE_ALL 保护共享接收区与邻 RX')) : null;
      if (c + 1 < CHUNKS) stateReady[h][c + 1] = sync(`state-ready-h${h}c${c + 1}`, direct ? `STATE_READY+${h}` : 'FL_R(3)', statePublication, ev(564, 296, '下一 chunk 状态副本已发布'));
      chunkUpdateEnds.push(...drain);
    }
    previousVector[0] = vectorPrior[0]; previousVector[1] = vectorPrior[1];
    if (direct) previousAic = sync(`chunk-tail-c${c}`, 'AIC 等最后 UPDATE_FREE', [previousAic, updateCredit], ev(564, 156, '下一 chunk 前防 RX 被过早覆盖'));
    checkpointIds.push({label: `chunk${c} 历史项`, id: `products-h0c${c}`, edge: 'end'},
      {label: `chunk${c} 残差已发布`, id: `residual-ready-h1c${c}`, edge: 'end'},
      {label: `chunk${c} 输出 / state 更新`, id: `update-drain-h1c${c}-iv1`, edge: 'end'});
  }
  const finalEnds = [];
  for (let iv = 0; iv < 2; iv++) {
    let ready = previousVector[iv];
    for (let h = 0; h < HEADS; h++) {
      ready = transfer(`final-store-h${h}-iv${iv}`, 'FP32 final state UB → GM', `aiv${iv}-mte3`, [ready], states[iv][h], finalGM[iv][h], ev(571, 310, '从常驻 FP32 state 直接写 final，无 BF16 舍入'));
    }
    finalEnds.push(ready);
  }
  const final = sync('recurrence-complete', 'PIPE_ALL · 两 chunk 完整递推及 final 完成', [...finalEnds, previousAic], ev(574, 313, '返回前排空'));
  const plan = compileExecution(spec, await loadHardware(spec.hardware));
  const at = id => plan.events.find(item => item.id === id);
  spec.checkpoints = [{label: '初始状态已发布', timeMs: at('state-ready-h1c0').endMs},
    ...checkpointIds.map(item => ({label: item.label, timeMs: at(item.id).endMs})), {label: 'FP32 final_state 完成', timeMs: at(final).endMs}];
  spec.metadata.derivedSummary = {events: plan.events.length, transferPackets: plan.metrics.transferEvents,
    gmReadBytes: plan.metrics.gmReadBytes, gmWriteBytes: plan.metrics.gmWriteBytes};
  await bindExecutionSources(spec);
  return spec;
}
