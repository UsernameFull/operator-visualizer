import type { GmAllocation, PipelineEvent, StreamType, TensorStream } from '../types/pipeline';

const OPERATION_LABELS: Record<string, string> = {
  'arith.extf': '浮点升精度', 'arith.truncf': '浮点降精度', 'arith.mulf': '乘积',
  'arith.addf': '求和', 'arith.subf': '差值', 'arith.divf': '商',
  'arith.cmpf': '比较掩码', 'arith.cmpi': '比较掩码', 'arith.select': '选择结果',
  'linalg.reduce': '归约', 'linalg.fill': '填充值', 'math.exp': '指数', 'math.log': '对数',
  'linalg.matmul': '矩阵乘积', 'linalg.batch_matmul': '批量矩阵乘积',
};
const CONVENTIONAL_NAMES: Record<string, StreamType> = {A: 'A', input: 'A', B: 'B', Out: 'Out', output: 'Out'};

/** Resolve only direct memref views of kernel arguments. A DMA mapped to an
 * arithmetic IR line may be a spill/reload of that SSA result. */
function indexIR(lines: readonly string[]) {
  const argumentsByView = new Map<string, string>();
  let scope = '';
  return lines.map(line => {
    const fn = line.match(/\bfunc\.func\s+(?:private\s+)?@([\w.$-]+)/);
    if (fn) {
      scope = fn[1];
      argumentsByView.clear();
      for (const arg of line.matchAll(/(%[\w.$-]+)\s*:\s*memref</g)) argumentsByView.set(arg[1], arg[1]);
    }
    const view = line.match(/^\s*(%[\w.$-]+)\s*=\s*memref\.(?:subview|cast|reinterpret_cast|collapse_shape|expand_shape)\s+(%[\w.$-]+)/);
    const base = view && argumentsByView.get(view[2]);
    if (view && base) argumentsByView.set(view[1], base);
    const copy = line.match(/^\s*memref\.copy\s+(%[\w.$-]+)\s*,\s*(%[\w.$-]+)/);
    const dest = line.match(/\bmaterialize_in_destination\s+%[\w.$-]+\s+in\s+(?:writable\s+)?(%[\w.$-]+)/);
    const readArg = copy ? argumentsByView.get(copy[1]) : base;
    const writeArg = copy ? argumentsByView.get(copy[2]) : dest && argumentsByView.get(dest[1]);
    const result = /\btensor</.test(line) && line.trim().match(/^(%[\w.$-]+)\s*=\s*([\w.]+)(?:\s+@([\w.$-]+))?/);
    let label: string | undefined;
    if (result) {
      const [, ssa, op, callee] = result;
      const name = callee && /(?:^|_)cumsum(?:_|$)/i.test(callee) ? '前缀和' : callee ?? OPERATION_LABELS[op] ?? op;
      label = `${name} ${ssa}`;
    }
    return {scope, label, readArg, writeArg};
  });
}

export function tensorRoles(events: PipelineEvent[], lines: readonly string[]) {
  const ir = indexIR(lines);
  const roles = new Map<string, TensorStream>();
  function identify(key: string, name: string) {
    let stream = roles.get(key);
    if (!stream) {
      stream = `tensor/${roles.size}/${name}`;
      roles.set(key, stream);
    }
    return stream;
  }
  function result(ev: PipelineEvent) {
    const line = ir[ev.irLine - 1];
    if (line?.label) return identify('ir/' + ev.irLine, line.label);
  }
  const gmRoles = new Map<PipelineEvent, StreamType>();
  const allocationRoles = new Map<GmAllocation, Set<StreamType>>();
  const allocations = new Set(events.flatMap(ev => ev.gmTensor ? [ev.gmTensor] : []));
  const names = new Set([...allocations].map(gm => gm.name));
  for (const ev of events) {
    const gm = ev.gmTensor;
    if (!gm || !ev.gmAccess) continue;
    let stream: StreamType | undefined;
    if (!/^GM@0x/i.test(gm.name)) {
      const conventional = Object.hasOwn(CONVENTIONAL_NAMES, gm.name) ? CONVENTIONAL_NAMES[gm.name] : undefined;
      stream = conventional && (gm.name === conventional || !names.has(conventional)) ? conventional : identify('tensor/' + gm.name, gm.name);
    } else {
      const line = ir[ev.irLine - 1];
      const arg = ev.gmAccess.direction === 'read' ? line?.readArg : line?.writeArg;
      if (arg) stream = identify(line.scope + '/' + arg, '张量参数 ' + arg);
      else stream = result(ev);
    }
    if (!stream) continue;
    gmRoles.set(ev, stream);
    if (!allocationRoles.has(gm)) allocationRoles.set(gm, new Set());
    allocationRoles.get(gm)!.add(stream);
  }
  for (const gm of allocations) {
    const streams = allocationRoles.get(gm);
    gm.stream = streams?.size === 1 ? [...streams][0] : 'Unknown';
  }
  return {identify, result, gmRoles};
}
