/** Default shared Pre-Gram kernel, projected onto one AIC and its two AIVs. */
import {createKdaStage} from './builder.mjs';

const PRE = 'flash_kda_npu/csrc/ascendc/fwd_kernel1_pre_gram.cpp';
const PRE_950 = 'flash_kda_npu/csrc/ascendc950/pre_gram.h';
const M = 64, D = 128, MT = 16, BAND = 32;

export async function buildKdaPregram(arch) {
  const b = createKdaStage(arch, 'pregram', `KDA · ${arch === '950' ? '950' : 'A3'} · Pre-Gram`,
    'gate / β → prefix → Q/K 归一化与 BF16 边界 → 稳定分段 Gram → mask / round。两个 head、各两个完整 M64 chunk。');
  const {spec, KiB, tensor, slot, version, gm, ref, compute, sync, release, transfer,
    source, boundaryInput, boundaryOutput, checkpoint} = b;
  const direct = arch === '950';
  const ev = (line, label) => [source(PRE, line, label)];
  const gev = (line, label, a3line = line) => [source(direct ? PRE_950 : PRE, direct ? line : a3line, label)];
  spec.stage = 'pregram';
  spec.metadata.buildVariant = direct
    ? 'M64 / D128；PREFIX_VF=1，ROW_VF=1，PRE_CV=0；默认 GM Gram 交接'
    : 'M64 / D128；常规 Vector prefix / row；GM Gram 交接';
  spec.metadata.selection = {...spec.metadata.selection,
    inputGateDtype: 'BF16', validRows: 64, biasPresent: true,
    aivOwnership: 'Pre-Gram 的两个 AIV 分别处理同一 head 的 chunk0 / chunk1；各自覆盖完整 D128，和 K2 的 value 半片分工不同。',
    projection: '只投影四个 chunk-head 工作项；不声称四个工作项来自真实完整工作负载的同一实际 block。'};
  spec.metadata.computation = {
    beta: 'β = sigmoid(beta_logit)',
    gate: 'ell = lower_bound * sigmoid(exp(A_log) * (g + bias)); G2 = cumsum_rows(ell) / ln(2)',
    normalize: 'Qn/Kn = FP32(BF16_RINT(x * rsqrt(sum(x*x)+1e-6)))',
    public: 'Qg=BF16(Qn*exp(G2*ln2)); Rk=BF16((Kn*exp(G2*ln2))*β); Rv=BF16(V*β); Kg=BF16(Kn*exp((G2_last-G2)*ln2))',
    gram: '每个 32-row band 使用其中间行 reference=16/48；Ga=BF16(Qn*exp((G2-ref)*ln2)), Gk=BF16((Kn*exp((G2-ref)*ln2))*β), Gb=BF16(Kn*exp(-(G2-ref)*ln2))',
    crossBand: '重发 band0 的 K，使用 band1 的 reference48 得到 Gx；Ga/Gk[32:64] @ Gx.T 覆写 Gram 的 [32:64,0:32]',
    output: 'Aqk16=BF16_RINT(scale*Select(lower_inclusive,Ga@Gb.T,0)); L32=Select(strict_lower,Gk@Gb.T,0); decay=exp(G2_last*ln2)'
  };
  spec.notes = [
    '源码推导的完整 Pre-Gram 阶段；所有时长用于演示，不是 profiler trace 或性能预测。',
    '示例选择 BF16 Q/K/V/g、非空 bias、64 个有效行；g 在 UB 转 FP32 后激活。内核也支持其他 gate dtype，此处不展开。',
    '950 默认 PRE_CV 关闭，Ga/Gk/Gb/Gx 与 Cube 结果仍通过 GM 交接；不将 950 K2 的片上交接套用到此阶段。',
    'TPipe 动态槽使用逻辑展示位置；保留源码所有固定 UB / 队列预留，不能把未画出的临时版本当作空闲容量。',
    '两轮 READY8 / DONE9 是 mode-2 双 AIV 握手；上一轮 post / DONE 完成后才能再次 READY。'
  ];
  tensor('q', 'Q 原始输入', 'BF16', [M, D]); tensor('k', 'K 原始输入', 'BF16', [M, D]);
  tensor('v', 'V 原始输入', 'BF16', [M, D]); tensor('gate16', 'g 原始输入', 'BF16', [M, D]);
  tensor('gate', 'g32 / activated ell / G2', 'FP32', [M, D]);
  tensor('beta', 'β logits / sigmoid', 'FP32', [M]); tensor('betaBroadcast', 'β 每行广播块', 'FP32', [M, 8]);
  tensor('alog', 'A_log / -exp(A_log)', 'FP32', [1]); tensor('bias', 'gate bias', 'FP32', [D]);
  tensor('norm32', '归一化 Q/K · FP32', 'FP32', [MT, D]);
  tensor('norm16', '归一化 Q/K · BF16 RINT', 'BF16', [MT, D]);
  for (const name of ['Qg', 'Kg', 'Rk', 'Rv', 'Ga', 'Gk', 'Gb']) tensor(name, `${name}16`, 'BF16', [M, D]);
  tensor('Gx', 'Gx · band0 keys / ref48', 'BF16', [BAND, D]);
  tensor('decay', 'chunk decay', 'FP32', [D]);
  tensor('gram', 'raw Gram FP32', 'FP32', [M, M]);
  tensor('L', 'L32 · 严格下三角', 'FP32', [M, M]); tensor('Aqk', 'Aqk16 · 含对角下三角', 'BF16', [M, M]);
  tensor('mask', '三角 mask FP32', 'FP32', [M, M]);
  tensor('gramPair', '16-row Aqk32 + L32 队列', 'FP32', [2, MT, M]);
  tensor('maskBits', '缓存双三角 mask bits', 'UINT8', [2 * M * M / 8]);

  // TPipe offsets are logical. Every InitBuffer remains reserved, including
  // queue depth two and scratch used inside aggregated vector operations.
  const ubBuffers = [
    ['qf', 8 * KiB], ['kf', 8 * KiB], ['gate', 32 * KiB], ['t2', 8 * KiB],
    ['ef', 8 * KiB], ['red', 384 * 4], ['qnb', 4 * KiB], ['knb', 4 * KiB],
    ['rkb', 4 * KiB], ['rvb', 4 * KiB], ['qgb', 4 * KiB], ['kgb', 4 * KiB],
    ['bias', D * 4], ['beta', M * 4], ['betaIndex', M * 4], ['bb', M * 8 * 4], ['alog', 32],
    ['zz', 8 * KiB], ['gef', 8 * KiB], ['gateBf16', 16 * KiB], ['rvo', 4 * KiB],
    ['gin0', 8 * KiB], ['gin1', 8 * KiB], ['gmk', 8 * KiB],
    ['gout0', 8 * KiB], ['gout1', 8 * KiB], ['go160', 2 * KiB], ['go161', 2 * KiB],
    ['maskBits', 2 * M * M / 8 + 64], ['pga', 4 * KiB], ['pgk', 4 * KiB], ['pgb', 4 * KiB]
  ];
  for (const iv of [0, 1]) {
    let offset = 0;
    for (const [name, bytes] of ubBuffers) {
      slot(`ub${iv}-${name}`, `ub${iv}`, offset, bytes, `${name} · 源码固定预留`);
      offset += bytes;
    }
    spec.metadata[`ub${iv}ReservedBytes`] = offset;
  }
  const tileData = new Map();
  const masks = ['S', 'L'].map(name => boundaryInput(`mask.${name}`,
    gm(`gm-mask-${name}`, 'mask', 'invariant', {initial: true})));
  const maskCache = [0, 1].map(iv => version(`ub${iv}-cached-mask`, 'maskBits', `ub${iv}-maskBits`, `AIV${iv}`));
  const aicSlots = {l1: [], l0: []};
  for (const c of [0, 1]) {
    if (direct && c === 1) break;
    for (const [j, name] of ['Ga', 'Gk', 'Gb', 'Gx'].entries()) {
      if (direct && name === 'Gx') continue;
      const bytes = name === 'Gx' ? 8 * KiB : 16 * KiB;
      const l1offset = direct ? j * 16 * KiB
        : name === 'Ga' ? c * 32 * KiB : name === 'Gk' ? (c * 32 + 16) * KiB
          : name === 'Gb' ? (64 + c * 16) * KiB : (128 + c * 8) * KiB;
      aicSlots.l1.push(slot(`l1-${name}-c${c}`, 'l1', l1offset, bytes, `${name} · item${c}`));
      const memory = ['Ga', 'Gk'].includes(name) ? 'l0a' : 'l0b';
      const offset = direct ? j * 16 * KiB : name === 'Ga' ? c * 32 * KiB
        : name === 'Gk' ? (c * 32 + 16) * KiB : name === 'Gb' ? c * 16 * KiB : (32 + c * 8) * KiB;
      // Gb is the sole B operand on 950, so it starts at byte zero.
      aicSlots.l0.push(slot(`l0-${name}-c${c}`, memory, direct && name === 'Gb' ? 0 : offset,
        bytes, `${name} · item${c}`, direct));
    }
  }
  if (!direct) slot('l1-qb-unused', 'l1', 96 * KiB, 32 * KiB, 'qb 深度4：其余两个固定队列槽');
  slot('l0c-aq', 'l0c', 0, 16 * KiB, 'Aqk32 / cross-band result', direct);
  slot('l0c-l', 'l0c', 16 * KiB, 16 * KiB, 'L32 / cross-band result', direct);

  for (const h of [0, 1]) {
    const alog = gm(`h${h}-alog`, 'alog', `H${h}`, {initial: true});
    const bias = gm(`h${h}-bias`, 'bias', `H${h}`, {initial: true});
    for (const c of [0, 1]) {
      const key = `h${h}c${c}`, data = {key, h, c, input: {}, output: {}, gram: {}};
      for (const name of ['q', 'k', 'v', 'gate', 'beta']) data.input[name] = boundaryInput(`${key}.${name}`,
        gm(`${key}-${name}-gm`, name === 'gate' ? 'gate16' : name, key, {initial: true}));
      data.input.alog = boundaryInput(`${key}.Alog`, alog); data.input.bias = boundaryInput(`${key}.bias`, bias);
      for (const name of ['Qg', 'Kg', 'Rk', 'Rv', 'decay', 'Aqk']) data.output[name] = boundaryOutput(`${key}.${name}`,
        gm(`${key}-${name}-gm`, name, key));
      for (const name of ['Ga', 'Gk', 'Gb', 'Gx']) data.gram[name] = gm(`${key}-${name}-gm`, name, key);
      data.rawAq = gm(`${key}-raw-aq-gm`, 'gram', key);
      data.rawL = gm(`${key}-raw-l-gm`, 'gram', key);
      data.output.L = boundaryOutput(`${key}.L`, version(`${key}-L-gm`, 'L', b.versions.get(data.rawL).slot, key));
      tileData.set(key, data);
    }
  }

  function prepare(data, after) {
    const {key, c: iv, input, output, gram} = data, ub = `ub${iv}`, vector = `aiv${iv}`;
    const local = (suffix, name, buffer, options = {}) => version(`${key}-${suffix}`, name, `${ub}-${buffer}`, key, options);
    const gate16 = local('gate16-ub', 'gate16', 'gateBf16');
    const gate = local('gate-ub', 'gate', 'gate'), betaRaw = local('beta-raw', 'beta', 'beta');
    const alog = local('alog-ub', 'alog', 'alog'), bias = local('bias-ub', 'bias', 'bias');
    let ready = transfer(`${key}-gate-load`, `${key} BF16 g GM → UB`, `${vector}-mte2`, [after], input.gate, gate16, ev(553, 'BF16 gate 的 strided DataCopyPad 到 gnb landing tile'));
    ready = transfer(`${key}-alog-load`, `${key} A_log GM → UB`, `${vector}-mte2`, [ready], input.alog, alog, ev(561, 'head 改变时只加载 A_log 标量'));
    ready = transfer(`${key}-beta-load`, `${key} beta GM → UB`, `${vector}-mte2`, [ready], input.beta, betaRaw, ev(565, '读取 head-major 的 M 个 beta'));
    ready = transfer(`${key}-bias-load`, `${key} bias GM → UB`, `${vector}-mte2`, [ready], input.bias, bias, ev(605, 'head 改变时加载 D128 bias'));
    ready = compute(`${key}-gate-upcast`, `${key} g BF16 → FP32 · gate chunk-wide`, vector, [ready], [ref(gate16)], [ref(gate)],
      ev(575, 'gateBf16 分支 CAST_NONE：从 gnb 上转到 gf，后续激活与 prefix 使用 FP32'), 100);
    const beta = local('beta-sigmoid', 'beta', 'beta'), bb = local('beta-broadcast', 'betaBroadcast', 'bb');
    ready = compute(`${key}-beta-sigmoid`, `${key} β = sigmoid(beta) · 每行广播`, vector, [ready], [ref(betaRaw)], [ref(beta), ref(bb)], ev(593, 'Exp / Div 得到 beta sigmoid，再 Brcb 每行8 FP32'), 100);
    const ell = local('gate-activated', 'gate', 'gate');
    ready = compute(`${key}-gate-activation`, `${key} ell = lower_bound · sigmoid(exp(A_log) · (g+bias))`, vector,
      [ready], [ref(gate), ref(alog), ref(bias)], [ref(ell)], ev(609, 'bias 加法；aexp=-exp(A_log)，四个16-row sigmoid passes'), 200);
    const prefix = local('gate-prefix', 'gate', 'gate');
    ready = compute(`${key}-prefix`, `${key} chunk-wide prefix ${direct ? '· GatePrefixVF' : '· radix-8 Vector scan'}`,
      vector, [ready], [ref(ell)], [ref(prefix)], direct ? [source(PRE_950, 154, 'GatePrefixVF 在寄存器完成 radix8 prefix，复用原 gate UB')]
        : ev(649, '8-row 内扫描、块末尾扫描、向块内分发累计值'), 260);
    checkpoint(`${key} · gate prefix`, ready, 'middle');
    const g2 = local('gate-log2', 'gate', 'gate'), decay = local('decay-ub', 'decay', 't2');
    ready = compute(`${key}-gate-log2-decay`, `${key} G2=prefix/ln2；decay=exp(last)`, vector, [ready], [ref(prefix)],
      [ref(g2), ref(decay)], ev(675, 'prefix 乘 RCP_LN2；最后一行乘 LN2 后 Exp'), 100);
    ready = transfer(`${key}-decay-store`, `${key} decay UB → GM`, `${vector}-mte3`, [ready], decay, output.decay, ev(680, '保存 FP32[D128] decay；MTE3_V 保护 t2 复用'));
    for (let p = 0; p < 4; ++p) {
      const pass = `${key}-p${p}`, locals = [], fullOffset = p * MT * D * 2;
      const v = local(`v-p${p}`, 'v', 'rvb', {shape: [MT, D]}); locals.push(v);
      const raw = {}, normalized = {};
      let loaded = ready;
      for (const name of ['q', 'k']) {
        raw[name] = local(`${name}-load-p${p}`, name, name === 'q' ? 'qnb' : 'knb', {shape: [MT, D]}); locals.push(raw[name]);
        loaded = transfer(`${pass}-${name}-load`, `${key} rows ${p * MT}:${(p + 1) * MT} ${name.toUpperCase()} GM → UB`, `${vector}-mte2`,
          [loaded], input[name], raw[name], ev(name === 'q' ? 698 : 702, '16-row strided DataCopyPad，保留完整 D128'), {fromOffset: fullOffset, bytes: 4 * KiB});
      }
      loaded = transfer(`${pass}-v-load`, `${key} rows ${p * MT}:${(p + 1) * MT} V GM → UB`, `${vector}-mte2`, [loaded], input.v, v,
        ev(706, '16-row V 读取到 rvb landing tile'), {fromOffset: fullOffset, bytes: 4 * KiB});
      for (const name of ['q', 'k']) {
        const norm = local(`${name}-norm32-p${p}`, 'norm32', `${name}f`);
        const round = local(`${name}-norm16-p${p}`, 'norm16', name === 'q' ? 'qnb' : 'knb');
        normalized[name] = local(`${name}-rounded32-p${p}`, 'norm32', `${name}f`); locals.push(norm, round, normalized[name]);
        loaded = compute(`${pass}-${name}-normalize`, `${key} ${name.toUpperCase()} FP32 · square / row-sum / +1e-6 / rsqrt / multiply`, vector,
          [loaded], [ref(raw[name])], [ref(norm)], ev(name === 'q' ? 715 : 739, 'Cast FP32，RowReduce 后 EPS / Rsqrt，按行缩放；内部 scratch 固定预留'), 180);
        loaded = compute(`${pass}-${name}-round`, `${key} ${name.toUpperCase()} 归一化边界 · BF16 RINT`, vector, [loaded], [ref(norm)], [ref(round)],
          ev(name === 'q' ? 729 : 752, '显式 CAST_RINT，后续行处理使用已舍入 Q/K'), 60);
        loaded = compute(`${pass}-${name}-upcast`, `${key} ${name.toUpperCase()} BF16 → FP32`, vector, [loaded], [ref(round)], [ref(normalized[name])],
          ev(name === 'q' ? 731 : 754, 'CAST_NONE 上转已舍入 Q/K'), 40);
      }
      const pub = Object.fromEntries([['Qg', 'qgb'], ['Kg', 'kgb'], ['Rk', 'rkb'], ['Rv', 'rvo']].map(([name, buf]) =>
        [name, local(`${name}-p${p}`, name, buf, {shape: [MT, D]})]));
      locals.push(...Object.values(pub));
      const publicDone = compute(`${pass}-public-rows`, `${key} rows ${p * MT}:${(p + 1) * MT} · Qg / Kg / Rk / Rv ${direct ? 'PublicRowsVF' : 'Vector'}`,
        vector, [loaded], [ref(normalized.q), ref(normalized.k), ref(v), ref(g2, p * 8 * KiB, 8 * KiB), ref(g2, 63 * D * 4, D * 4), ref(bb, p * MT * 8 * 4, MT * 8 * 4)],
        Object.values(pub).map(id => ref(id)), direct ? [source(PRE_950, 91, 'PublicRowsVF；每次 Mul 保留独立 FP32 rounding，BF16 RINT 输出')]
          : ev(776, '行级 Exp、分离 Mul、CAST_RINT；Kg 使用 chunk last 减当前 prefix'), 220);
      let stores = publicDone;
      for (const name of ['Qg', 'Kg', 'Rk', 'Rv']) stores = transfer(`${pass}-${name}-store`, `${key} ${name} UB → GM`, `${vector}-mte3`, [stores], pub[name], output[name],
        ev(826, '公共结果及早写 GM，与独立 Gram 准备允许重叠'), {toOffset: fullOffset, bytes: 4 * KiB});
      const operands = Object.fromEntries([['Ga', 'pga'], ['Gk', 'pgk'], ['Gb', 'pgb']].map(([name, buf]) =>
        [name, local(`${name}-p${p}`, name, buf, {shape: [MT, D]})])); locals.push(...Object.values(operands));
      const reference = p < 2 ? 16 : 48;
      let operandDone = compute(`${pass}-gram-rows`, `${key} rows ${p * MT}:${(p + 1) * MT} · 稳定重心 ref${reference} · Ga/Gk/Gb`, vector,
        [publicDone], [ref(normalized.q), ref(normalized.k), ref(g2, p * 8 * KiB, 8 * KiB), ref(g2, reference * D * 4, D * 4), ref(bb, p * MT * 8 * 4, MT * 8 * 4)],
        Object.values(operands).map(id => ref(id)), direct ? [source(PRE_950, 124, 'GramRowsVF：减同一 band reference，正/负指数配对并 BF16 RINT')]
          : ev(844, '以 G2-ref 构建稳定正负指数与 BF16 Gram operands'), 180);
      for (const name of ['Ga', 'Gk', 'Gb']) operandDone = transfer(`${pass}-${name}-store`, `${key} ${name} UB → GM`, `${vector}-mte3`, [operandDone, stores], operands[name], gram[name],
        ev(871, '每16行发布 Ga/Gk/Gb；MTE3_V drain 后才重写 staging'), {toOffset: fullOffset, bytes: 4 * KiB});
      if (p < 2) {
        const cross = local(`Gx-p${p}`, 'Gx', 'rvo', {shape: [MT, D]}); locals.push(cross);
        operandDone = compute(`${pass}-crossband-keys`, `${key} band0 K 使用 ref48 重心 · 复用已消费 Rv staging`, vector, [operandDone],
          [ref(normalized.k), ref(g2, p * 8 * KiB, 8 * KiB), ref(g2, 48 * D * 4, D * 4)], [ref(cross)],
          ev(882, 'Gx=BF16(Kn*exp(-(G2-ref48)*ln2))；使用第二 band 的同一重心'), 120);
        operandDone = transfer(`${pass}-Gx-store`, `${key} Gx UB → GM`, `${vector}-mte3`, [operandDone], cross, gram.Gx,
          ev(895, '独立 MTE3_V 保护晚发生的 cross-band store'), {toOffset: fullOffset, bytes: 4 * KiB});
      }
      ready = release(`${pass}-staging-free`, `${key} pass${p} · MTE3_V / V_MTE2 后释放临时版本`, [operandDone, stores], locals,
        ev(876, 'MTE3_V 防止覆写未消费源；V_MTE2 防止下一 pass landing 覆写向量仍在读取的数据'));
    }
    return release(`${key}-producer-done`, `${key} 全部行结果及 Gram operands 已到 GM`, [ready], [gate16, gate, betaRaw, alog, bias, beta, bb, ell, prefix, g2, decay],
      ev(902, '准备下一对之前完成所有行 staging 的最后读写；post 使用独立队列'));
  }

  function loadCube(data, after, cross = false) {
    const {key, c} = data, s = direct ? 0 : c, local = {}, width = cross ? BAND : M;
    let ready = after;
    for (const name of cross ? ['Ga', 'Gk', 'Gx'] : ['Ga', 'Gk', 'Gb', ...(!direct ? ['Gx'] : [])]) {
      const use = direct && cross && name === 'Gx' ? 'Gb' : name;
      const rows = name === 'Gx' ? BAND : width, bytes = rows * D * 2;
      const lv = version(`${key}-${cross ? 'cross-' : ''}${name}-l1`, name, `l1-${use}-c${s}`, key, {shape: [rows, D], layout: 'NZ'});
      const l0 = version(`${key}-${cross ? 'cross-' : ''}${name}-l0`, name, `l0-${use}-c${s}`, key, {shape: [rows, D], layout: ['Ga', 'Gk'].includes(name) ? 'ZZ' : 'ZN · transpose B'});
      local[name] = {lv, l0};
      ready = transfer(`${key}-${cross ? 'cross-' : ''}${name}-to-l1`, `${key} ${name}${cross && name !== 'Gx' ? '[32:64]' : ''} GM → L1`, 'aic-mte2', [ready], data.gram[name], lv,
        gev((cross ? 56 : 44) + ['Ga', 'Gk', cross ? 'Gx' : 'Gb'].indexOf(name), 'ND → NZ，GM Gram operands 读取到 L1', name === 'Gx' ? 214 : 190),
        {fromOffset: cross && name !== 'Gx' ? BAND * D * 2 : 0, bytes});
    }
    return {data, local, ready, cross};
  }
  function moveCube(item, after = item.ready) {
    let ready = after;
    for (const [name, {lv, l0}] of Object.entries(item.local)) ready = transfer(`${item.data.key}-${item.cross ? 'cross-' : ''}${name}-to-l0`,
      `${item.data.key} ${name} L1 → ${['Ga', 'Gk'].includes(name) ? 'L0A' : 'L0B'}`, 'aic-mte1', [ready], lv, l0,
      gev(item.cross ? 60 : 48, direct ? 'LoadNz（LoadData2DParamsV2），MTE1/M 前等待搬运完成' : 'LoadData；B 操作数按转置布局进入 L0B', 252));
    return {...item, ready};
  }
  function multiply(data, item, after, cross = false) {
    const {key} = data, rows = cross ? BAND : M, size = rows * rows * 4;
    const aq = version(`${key}-${cross ? 'cross' : 'full'}-aq-l0c`, 'gram', 'l0c-aq', key, {shape: [rows, rows], layout: 'NZ · CO1 [N/16,M,16]'});
    const l = version(`${key}-${cross ? 'cross' : 'full'}-l-l0c`, 'gram', 'l0c-l', key, {shape: [rows, rows], layout: 'NZ · CO1 [N/16,M,16]'});
    const a = item.local.Ga.l0, k = item.local.Gk.l0, g = item.local[cross ? 'Gx' : 'Gb'].l0;
    let ready = compute(`${key}-${cross ? 'crossband' : 'full'}-gram`, `${key} Cube · ${cross ? '32×32 跨 band 覆写' : '64×64 全 Gram'} · QK + KK`, 'aic',
      [after], [ref(a, cross && !direct ? BAND * D * 2 : 0, rows * D * 2), ref(k, cross && !direct ? BAND * D * 2 : 0, rows * D * 2), ref(g)],
      [ref(aq), ref(l)], gev(cross ? 62 : 50, '两个顺序 MMAD：Ga @ Gb.T / Gk @ Gb.T；跨 band 使用 Gx', cross ? 341 : 317), cross ? 200 : 400);
    checkpoint(`${key} · ${cross ? '稳定跨 band Gram' : 'Cube Gram'}`, ready, 'middle');
    for (const [name, from, to] of [['Aqk32', aq, data.rawAq], ['L32', l, data.rawL]]) {
      if (cross) {
        // A CO1 row is split between the two N16 blocks. Keep the 32-row
        // source stride distinct from the parent 64-column GM stride.
        for (let row = 0; row < BAND; ++row) for (let nb = 0; nb < BAND / 16; ++nb) {
          ready = transfer(`${key}-cross-${name}-row${row}-nb${nb}`, `${key} ${name}[${BAND + row},${nb * 16}:${(nb + 1) * 16}] L0C NZ → GM ND`, 'fixpipe', [ready], from, to,
            gev(name === 'Aqk32' ? 65 : 66, 'Fixpipe NZ→ND：src=N16*32*16+r*16；dst 保留 parent stride64，覆盖下左32×32', 345),
            {fromOffset: nb * BAND * 16 * 4 + row * 16 * 4, toOffset: ((BAND + row) * M + nb * 16) * 4, bytes: 16 * 4});
        }
      } else ready = transfer(`${key}-full-${name}-store`, `${key} raw ${name} L0C → GM · NoQuant`, 'fixpipe', [ready], from, to,
        gev(53, 'FP32 Fixpipe NoQuant，保留 raw Gram 供 post', 326), {bytes: size});
    }
    return release(`${key}-${cross ? 'cross' : 'full'}-acc-free`, `${key} FIX_M / PIPE_ALL 后可复用 L0C`, [ready], [aq, l],
      gev(cross ? 67 : 54, 'Fixpipe drain 完成，之后才允许重用 accumulator', 328));
  }
  function cubePair(h, after) {
    let ready = after;
    if (direct) {
      for (const c of [0, 1]) {
        const data = tileData.get(`h${h}c${c}`);
        let item = moveCube(loadCube(data, ready));
        ready = multiply(data, item, item.ready);
        const cross = moveCube(loadCube(data, ready, true));
        ready = multiply(data, cross, cross.ready, true);
        ready = release(`${data.key}-cube-operands-free`, `${data.key} 单 live transaction 完成`, [ready],
          [...Object.values(item.local), ...Object.values(cross.local)].flatMap(v => [v.lv, v.l0]), gev(67, '950 单 live transaction，下一 item 顺序复用三组 L1 槽'));
      }
    } else {
      const items = [];
      for (const c of [0, 1]) {
        const item = loadCube(tileData.get(`h${h}c${c}`), ready); items.push(item); ready = item.ready;
      }
      for (let index = 0; index < items.length; ++index) {items[index] = moveCube(items[index], ready); ready = items[index].ready;}
      for (const item of items) {
        ready = multiply(item.data, item, ready);
        ready = multiply(item.data, item, ready, true);
      }
      ready = release(`h${h}-cube-operands-free`, `H${h} 两 item 队列回收`, [ready],
        items.flatMap(item => Object.values(item.local).flatMap(v => [v.lv, v.l0])), ev(353, '释放两 tile 的 qa/qb/qx 队列；L0 operands 不再使用'));
    }
    return sync(`h${h}-done9`, `H${h} DONE9 · 两个 Gram item 均已写回 GM`, [ready],
      direct ? [source(PRE_950, 70, '两个 item 完成后 CrossCoreSetFlag<2,PIPE_FIX>(9)')] : ev(363, '两个 item 完成后 mode-2 DONE9'));
  }

  function post(data, after) {
    const {key, c: iv, h} = data, ub = `ub${iv}`, vector = `aiv${iv}`;
    let ready = after;
    for (let p = 0; p < 4; ++p) {
      const q = p % 2, prefix = `${key}-post-p${p}`;
      const pair = version(`${prefix}-input`, 'gramPair', `${ub}-gin${q}`, key);
      const out = version(`${prefix}-output`, 'gramPair', `${ub}-gout${q}`, key);
      const aq16 = version(`${prefix}-aq16`, 'Aqk', `${ub}-go16${q}`, key, {shape: [MT, M]});
      ready = transfer(`${prefix}-aq-load`, `${key} post rows ${p * MT}:${(p + 1) * MT} Aqk32 GM → UB`, `${vector}-mte2`, [ready], data.rawAq, pair,
        ev(71, 'post 等待 DONE9 后从 raw FP32 Aqk32 读取16行'), {fromOffset: p * MT * M * 4, bytes: 4 * KiB});
      ready = transfer(`${prefix}-l-load`, `${key} post rows ${p * MT}:${(p + 1) * MT} L32 GM → UB`, `${vector}-mte2`, [ready], data.rawL, pair,
        ev(72, '与 Aqk32 共用 8KiB input queue，下一 band 可用第二队列槽预取'), {fromOffset: p * MT * M * 4, toOffset: 4 * KiB, bytes: 4 * KiB});
      let mask;
      if (h === 0) {
        mask = version(`${prefix}-mask`, 'gramPair', `${ub}-gmk`, key);
        for (const [index, input] of masks.entries()) ready = transfer(`${prefix}-mask${index}-load`, `${key} 三角 mask${index} GM → UB`, `${vector}-mte2`, [ready], input, mask,
          ev(91, '每个 AIV 首 tile 构建 invariant mask bits，后续 tile 复用'), {fromOffset: p * MT * M * 4, toOffset: index * 4 * KiB, bytes: 4 * KiB});
        ready = compute(`${prefix}-mask-cache`, `${key} Compares · 缓存16-row双三角 bits`, vector, [ready], [ref(mask)],
          [ref(maskCache[iv], p * MT * M / 8, MT * M / 8), ref(maskCache[iv], M * M / 8 + p * MT * M / 8, MT * M / 8)],
          ev(107, '两份 FP32 mask 比较到 bMfull 的独立 bit ranges'), 70);
      }
      ready = compute(`${prefix}-select-scale`, `${key} Select→0：Aqk 含对角 / L 严格下三角；Aqk×scale`, vector, [ready],
        [ref(pair), ref(maskCache[iv], p * MT * M / 8, MT * M / 8), ref(maskCache[iv], M * M / 8 + p * MT * M / 8, MT * M / 8)],
        [ref(out)], ev(112, '使用 Select 而非乘零，屏蔽 Inf/NaN；不回写 masked Aqk32'), 140);
      ready = compute(`${prefix}-round`, `${key} Aqk16 · BF16 RINT`, vector, [ready], [ref(out, 0, 4 * KiB)], [ref(aq16)], ev(118, 'masked/scaled Aqk32 显式 BF16 RINT'), 60);
      ready = transfer(`${prefix}-l-store`, `${key} masked L32 UB → GM 原 L 区域`, `${vector}-mte3`, [ready], out, data.output.L,
        ev(126, '严格下三角 FP32 L 覆盖原 L GM handoff'), {fromOffset: 4 * KiB, toOffset: p * MT * M * 4, bytes: 4 * KiB});
      ready = transfer(`${prefix}-aq-store`, `${key} Aqk16 UB → GM`, `${vector}-mte3`, [ready], aq16, data.output.Aqk,
        ev(127, '保留 raw Aqk32，供下游消费的只有 Aqk16'), {toOffset: p * MT * M * 2, bytes: 2 * KiB});
      ready = release(`${prefix}-queue-free`, `${key} post band${p} 队列回收`, [ready], [pair, out, aq16, ...(mask ? [mask] : [])], ev(128, 'FreeTensor 释放 input/output/mask 队列项'));
    }
    checkpoint(`${key} · mask / round 结果`, ready, 'end');
    return ready;
  }

  const prepared = [[], []], posted = [[], []], done = [];
  for (const h of [0, 1]) {
    for (const c of [0, 1]) prepared[h][c] = prepare(tileData.get(`h${h}c${c}`), h ? prepared[h - 1][c] : undefined);
    if (h) for (const c of [0, 1]) posted[h - 1][c] = post(tileData.get(`h${h - 1}c${c}`),
      sync(`h${h - 1}c${c}-post-wait`, `H${h - 1}c${c} 等 DONE9；已准备下一 tile`, [prepared[h][c], done[h - 1]], ev(902, '下一 tile 行处理后才 post cprev')));
    const ready = sync(`h${h}-ready8`, `H${h} READY8 · 两 AIV 全部 Gram operands 已到 GM`,
      [...prepared[h], ...(h ? posted[h - 1] : [])], ev(907, '上一 DONE/post 完成后发布 READY8，mode-2 等待合并两个 AIV，flag 不是计数器'));
    done[h] = cubePair(h, ready);
  }
  for (const c of [0, 1]) posted[1][c] = post(tileData.get(`h1c${c}`), done[1]);
  sync('pregram-complete', 'Pre-Gram 完成 · 四个 tile 的 Qg/Kg/Rk/Rv/decay/L/Aqk 已在 GM', posted.flat(), ev(915, '排空最后一次 post_gram，保留完整下游边界'));
  return b.finish();
}
