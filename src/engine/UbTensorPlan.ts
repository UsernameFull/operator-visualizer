import type { CannArtifactBundle } from '../types/cann';
import type { BufferRegionDef, PipelineEvent, UbTensorRange } from '../types/pipeline';

export function ubTensorLiveAt(tensor: UbTensorRange, time: number) {
  return tensor.start <= time && (time < tensor.end || time === tensor.end &&
    (tensor.rangeWrites?.some(w => w.end === time) || tensor.prefixWrites?.at(-1)?.event.end === time));
}

export function ubOperandBytes(ev: PipelineEvent, hint: NonNullable<PipelineEvent['localAccessHints']>[number]) {
  if (hint.bytes !== undefined) return hint.bytes;
  const bytes = ev.inferredUbBytes;
  return hint.direction === 'read' && hint.offsetBytes !== undefined ? bytes?.readAt?.[hint.offsetBytes] ?? bytes?.read : bytes?.[hint.direction];
}

function matchesTensorType(allocation: UbTensorRange, type: RegExpMatchArray) {
  const elements = type[1].slice(0, -1).split('x').reduce((n, d) => n * Number(d), 1);
  return allocation.sizeBytes === elements * Number(type[2].match(/\d+/)![0]) / 8 &&
    allocation.names.some(name => {
      const shape = name.split(/\s+/).at(-1);
      if (!shape) return false;
      const packed = (s: string) => s.split('x').filter(d => d !== '1').join('x');
      return shape === elements + 'x' + type[2] || packed(shape) === packed(type[1] + type[2]);
    });
}

function coversAllocation(b: BufferRegionDef | undefined, mem: string, a: UbTensorRange) {
  return b?.mem === mem && b.addressKiB?.[0] === a.offsetBytes / 1024 &&
    b.addressKiB[1] === (a.offsetBytes + a.sizeBytes) / 1024;
}

const ELEMENTWISE: Record<string, string> = {VMUL: 'arith.mulf', VADD: 'arith.addf', VSUB: 'arith.subf', VDIV: 'arith.divf'};

// Match the two SSA operands separately. A broadcast reads its smaller source tile.
function binaryInputTypes(ir: string, lines: string[], line: number, type: RegExpMatchArray) {
  const args = ir.match(/\barith\.\w+\s+(%[\w.$-]+),\s*(%[\w.$-]+)\s*:/);
  return args?.slice(1).map(arg => {
    for (let i = line - 2; i >= 0 && !/\bfunc\.func\b/.test(lines[i]); i--) {
      const definition = lines[i].trimStart();
      if (!definition.startsWith(arg + ' = ')) continue;
      if (!definition.includes(' = linalg.broadcast ')) break;
      const input = definition.match(/\bins\([^)]*tensor<((?:[1-9]\d*x)+)(bf16|f16|f32|f64)>\)/);
      if (input && input[2] === type[2] && definition.match(/\bouts\([^)]*:\s*(tensor<[^>]+>)\)/)?.[1] === type[0]) return input;
      break;
    }
    return type;
  });
}

// Infer a contiguous write only when the dynamic operands and the typed compiler
// allocation agree. A base register alone says nothing about byte coverage.
function inferVectorWrites(mem: string, active: Map<number, UbTensorRange>, events: PipelineEvent[],
    buffers: Map<string, BufferRegionDef>, lines: string[], stallSpan: (ev: PipelineEvent) => number) {
  if (!active.size || !lines.length) return;
  const byLine = new Map<number, PipelineEvent[]>();
  const unit = mem === 'UB0' ? 'Vec0' : 'Vec1';
  const accesses = events.filter(e => !e.controlOperation && !e.syncInstruction && (
    e.localAccessHints?.some(h => h.mem === mem) || e.memoryOperands?.reads.some(id => buffers.get(id)?.mem === mem) ||
    e.memoryOperands?.writes.some(id => buffers.get(id)?.mem === mem)
  )).sort((a, b) => a.cycleStart - b.cycleStart || a.id - b.id);
  for (const ev of events) {
    if (ev.computeUnit !== unit || !ev.irLine || ev.syncInstruction || ev.controlOperation) continue;
    const group = byLine.get(ev.irLine) ?? [];
    group.push(ev);
    byLine.set(ev.irLine, group);
  }
  for (const [line, group] of byLine) {
    const ir = lines[line - 1] ?? '';
    group.sort((a, b) => a.cycleStart - b.cycleStart || a.id - b.id);
    if (group.some(e => e.timestampOnly || e.cycleEnd <= e.cycleStart || e.start + stallSpan(e) >= e.end || (e.microOpCount ?? 1) > 1 ||
        e.memoryOperands || !e.localAccessHints?.length ||
        e.localAccessHints.some(h => h.mem !== mem || !Number.isSafeInteger(h.offsetBytes)))) continue;
    const operands = (e: PipelineEvent, dir: 'read' | 'write') =>
      e.localAccessHints!.filter(h => h.direction === dir).map(h => h.offsetBytes!);
    const first = group[0], reads = operands(first, 'read'), writes = operands(first, 'write');
    const types = [...ir.matchAll(/tensor<((?:[1-9]\d*x)+)(bf16|f16|f32|f64|i16|i32|i64)>/g)];
    const opcode = first.mnemonic ?? '';
    // exp2 lowers to scaling by ln(2) followed by exp. Both instructions
    // update the same dense tile, including on each loop iteration.
    if (types.length === 1 && ir.includes(' = math.exp2 ') && group.length % 2 === 0 &&
        group.every((e, i) => {
          const addr = operands(e, 'write'), src = operands(e, 'read'), tile = active.get(addr[0]);
          return e.mnemonic === (i % 2 ? 'VEXP' : 'VMULS') && addr.length === 1 && src.length === 1 &&
            addr[0] === src[0] && tile && matchesTensorType(tile, types[0]) &&
            (i % 2 === 0 || (operands(group[i - 1], 'write')[0] === addr[0] && group[i - 1].cycleEnd <= e.cycleStart));
        })) {
      for (const e of group) {
        const size = active.get(operands(e, 'write')[0])!.sizeBytes;
        e.inferredUbBytes = {read: size, write: size};
      }
      continue;
    }
    const conversion = opcode === 'VCONV' && /\barith\.(extf|truncf)\b/.test(ir) && types.length === 2 && types[0][1] === types[1][1];
    const binary = types.length === 1 && ELEMENTWISE[opcode] && ir.includes(' = ' + ELEMENTWISE[opcode] + ' ');
    const fill = opcode === 'MOVEV' && /\blinalg\.fill ins\([^:]+:\s*(?:bf16|f16|f32|i16|i32)\)/.test(ir) &&
      types.length === 2 && types[0][0] === types[1][0];
    const reduce = opcode === 'VCADD' && /\blinalg\.reduce\b/.test(ir) && types.length === 2 &&
      types[0][1].split('x').length === 3 && types[1][1] === types[0][1].split('x')[0] + 'x' &&
      types[0][2] === types[1][2] && ir.includes('dimensions = [1]') && /\barith\.addf\b/.test(lines[line + 1] ?? '');
    const loopArgs = ir.match(/\bscf\.for\b.*?\biter_args\(([^)]+)\)\s*->\s*\(([^)]+)\)/);
    const initialValues = loopArgs?.[1].split(',').map(arg => arg.split('=')[1]?.trim());
    // The compiler copies the same initialized tile once per loop-carried value.
    const loopCopies = opcode === 'MOV_UB_TO_UB' && initialValues?.length === group.length &&
      initialValues.every(v => v && v === initialValues[0]) && types.length === group.length &&
      types.every(t => t[0] === types[0][0]) && group.every(e => e.mnemonic === opcode &&
        operands(e, 'read').length === 1 && operands(e, 'read')[0] === reads[0]) &&
      new Set(group.map(e => operands(e, 'write')[0])).size === group.length;
    if (loopCopies || ((conversion || binary || fill || reduce) && first.pc && group.every(e => e.pc === first.pc && e.mnemonic === opcode))) {
      const inputTypes = binary ? binaryInputTypes(ir, lines, line, types[0]) : fill ? [] : [types[0]];
      const outputType = types.at(-1)!;
      if (!group.every(e => {
        const write = operands(e, 'write'), dst = active.get(write[0]);
        return write.length === 1 && dst && matchesTensorType(dst, outputType);
      })) continue;
      for (const event of group) {
        const write = operands(event, 'write'), read = fill ? [] : operands(event, 'read');
        const dst = active.get(write[0]);
        if (write.length !== 1 || !dst || !matchesTensorType(dst, outputType) || !inputTypes || read.length !== inputTypes.length) continue;
        const inputs = read.map(at => active.get(at));
        if (!inputs.every((src, i) => src && matchesTensorType(src, inputTypes[i]))) continue;
        const src = inputs[0];
        if (loopCopies && (!src?.prefixWrites || src.prefixWrites.at(-1)!.event.cycleEnd > event.cycleStart ||
            src.prefixWrites.at(-1)!.bytes !== src.sizeBytes || src === dst)) continue;
        if (conversion && (!src || !events.some(e => !e.timestampOnly && e.cycleEnd > e.cycleStart && e.cycleEnd <= event.cycleStart &&
            e.gmAccess?.direction === 'read' && e.gmAccess.bytes === src.sizeBytes && e.memoryOperands?.writes.length === 1 &&
            coversAllocation(buffers.get(e.memoryOperands.writes[0]), mem, src)))) continue;
        event.inferredUbBytes = {read: src?.sizeBytes ?? 0, write: dst.sizeBytes};
        if (inputs.some(a => a!.sizeBytes !== src!.sizeBytes)) {
          event.inferredUbBytes.readAt = Object.fromEntries(inputs.map(a => [a!.offsetBytes, a!.sizeBytes]));
        }
        const begin = event.start + stallSpan(event);
        // Rewriting already initialized bytes changes their hue, not their occupied size.
        if (!dst.prefixWrites || begin < dst.prefixWrites[0].begin) dst.prefixWrites = [{event, begin, bytes: dst.sizeBytes}];
      }
      continue;
    }
    if (reads.length !== 1 || writes.length !== 1) continue;
    const src = active.get(reads[0]), dst = active.get(writes[0]);
    const begin = first.start + stallSpan(first);
    if (!src || !dst) continue;
    if (src === dst) {
      // One scalar multiply lowers the whole typed operation. Require the next UB
      // access to consume that exact tile before treating a base register as a width.
      if (group.length !== 1 || first.mnemonic !== 'VMULS' || !/\barith\.mulf\b/.test(ir) ||
          types.length !== 1 || !matchesTensorType(dst, types[0])) continue;
      const next = accesses[accesses.indexOf(first) + 1];
      if (next && !next.timestampOnly && next.cycleStart >= first.cycleEnd && next.cycleEnd > next.cycleStart &&
          next.gmAccess?.direction === 'write' && next.gmAccess.bytes === dst.sizeBytes &&
          next.memoryOperands?.reads.length === 1 && coversAllocation(buffers.get(next.memoryOperands.reads[0]), mem, dst)) {
        first.inferredUbBytes = {read: src.sizeBytes, write: dst.sizeBytes};
      }
      continue;
    }
    if (dst.start !== begin || dst.prefixWrites) continue;
    if (types.length !== 2 || types[0][1] !== types[1][1]) continue;
    const shape = types[0][1].slice(0, -1).split('x').map(Number);
    if (!matchesTensorType(src, types[0]) || !matchesTensorType(dst, types[1])) continue;
    // A row-wise inclusive scan starts by copying row zero. Each subsequent
    // addition must read the preceding output row and the corresponding input.
    const scan = ir.match(/\bcall\s+@triton_cumsum\(\s*%[\w.$-]+\s*,\s*(%[\w.$-]+)\s*,\s*(%[\w.$-]+)\s*\)/);
    if (!scan || shape.length !== 2 || shape[0] < 2 || types[0][2] !== types[1][2] ||
        group.length !== shape[0] || first.mnemonic !== 'MOV_UB_TO_UB') continue;
    const constants = new Map<string, string>();
    for (let i = line - 2; i >= 0 && !/\bfunc\.func\b/.test(lines[i]); i--) {
      const def = lines[i].match(/^\s*(%[\w.$-]+)\s*=\s*arith\.constant\s+(0|false)(?:\s|$)/);
      if (def) constants.set(def[1], def[2]);
    }
    if (constants.get(scan[1]) !== '0' || constants.get(scan[2]) !== 'false') continue;
    const rowBytes = dst.sizeBytes / shape[0];
    const contiguous = group.slice(1).every((e, j) => {
      const i = j + 1, r = operands(e, 'read'), w = operands(e, 'write');
      return e.mnemonic === 'VADD' && e.cycleStart >= group[j].cycleEnd && w.length === 1 &&
        w[0] === dst.offsetBytes + i * rowBytes && r.length === 2 &&
        r.includes(dst.offsetBytes + j * rowBytes) && r.includes(src.offsetBytes + i * rowBytes);
    });
    if (contiguous) dst.prefixWrites = group.map((event, i) => {
      event.inferredUbBytes = {read: rowBytes, write: rowBytes};
      return {event, begin: event.start + stallSpan(event), bytes: (i + 1) * rowBytes};
    });
  }
}

/** Bound each physical allocation by the first and last observed access on its own subcore. */
export function ubTensorLifetimes(bundle: CannArtifactBundle, events: PipelineEvent[], buffers: Map<string, BufferRegionDef>,
    capacities: Record<string, { capKiB: number }>, stallSpan: (ev: PipelineEvent) => number) {
  const result: Record<string, UbTensorRange[]> = {};
  const plan = bundle.compilerDump?.ubTensorPlan;
  for (const mem of ['UB0', 'UB1']) {
    if (!capacities[mem]) continue;
    const capacity = capacities[mem].capKiB * 1024;
    const allocations = (plan?.kernel === bundle.kernelName ? plan?.allocations ?? [] : [])
      .filter(a => a.offsetBytes + a.sizeBytes <= capacity);
    // A reused address with competing extents cannot identify a tensor from a register alone.
    const unique = allocations.filter(a => !allocations.some(b => a !== b &&
      a.offsetBytes < b.offsetBytes + b.sizeBytes && b.offsetBytes < a.offsetBytes + a.sizeBytes));
    // An executed, decoded operand also bounds physical bytes when the compiler
    // has no plan. Split overlapping observed extents at their actual edges.
    const observed = new Map<string, [number, number]>();
    for (const ev of events) for (const h of ev.localAccessHints ?? []) {
      if (h.mem !== mem || h.offsetBytes === undefined || !h.bytes || h.offsetBytes + h.bytes > capacity) continue;
      const lo = h.offsetBytes, hi = lo + h.bytes;
      observed.set(lo + '/' + hi, [lo, hi]);
    }
    if (!unique.length && !observed.size) continue;
    const extents = [...observed.values()];
    const edges = [...new Set([...extents.flat(), ...unique.flatMap(a => [a.offsetBytes, a.offsetBytes + a.sizeBytes])])].sort((a,b) => a-b);
    for (let i = 1; i < edges.length; i++) {
      const lo = edges[i - 1], hi = edges[i];
      if (extents.some(([a,b]) => a <= lo && hi <= b) && !unique.some(a => a.offsetBytes <= lo && hi <= a.offsetBytes + a.sizeBytes)) {
        unique.push({offsetBytes: lo, sizeBytes: hi - lo, names: []});
      }
    }
    const active = new Map<number, UbTensorRange>();
    for (const ev of events) {
      if (ev.timestampOnly || ev.syncInstruction || ev.end <= ev.start) continue;
      const begin = ev.start + stallSpan(ev);
      if (begin >= ev.end) continue;
      const touch = (offset: number, length: number, decodedWrite = false) => {
        for (const a of unique) {
          if (offset >= a.offsetBytes + a.sizeBytes || a.offsetBytes >= offset + length) continue;
          let life = active.get(a.offsetBytes);
          if (life) {
            life.start = Math.min(life.start, begin);
            life.end = Math.max(life.end, ev.end);
          } else {
            life = { ...a, start: begin, end: ev.end, stream: ev.stream };
            active.set(a.offsetBytes, life);
          }
          if (decodedWrite) (life.rangeWrites ??= []).push({begin, end: ev.end, offset, bytes: length});
        }
      };
      for (const h of ev.localAccessHints ?? []) {
        if (h.mem === mem && Number.isSafeInteger(h.offsetBytes)) touch(h.offsetBytes!, h.bytes ?? 1, h.bytes !== undefined && h.direction === 'write');
      }
      if (ev.memoryOperands) for (const id of [...ev.memoryOperands.reads, ...ev.memoryOperands.writes]) {
        const b = buffers.get(id);
        if (b?.mem === mem && b.addressKiB) {
          const [lo, hi] = b.addressKiB;
          touch(lo * 1024, (hi - lo) * 1024);
        }
      }
    }
    inferVectorWrites(mem, active, events, buffers, bundle.compilerDump?.irTextLines ?? [], stallSpan);
    // A dynamic mask may cover less than the IR type. Reject that fallback
    // for the instruction and for any cumulative scan inferred from it.
    for (const ev of events) if (ev.inferredUbBytes && ev.localAccessHints?.some(h => h.mem === mem && h.bytes !== undefined &&
        h.bytes !== (h.direction === 'read' ? ev.inferredUbBytes!.readAt?.[h.offsetBytes!] ?? ev.inferredUbBytes!.read : ev.inferredUbBytes!.write))) {
      delete ev.inferredUbBytes;
    }
    for (const a of active.values()) if (a.prefixWrites?.some(w => !w.event.inferredUbBytes)) delete a.prefixWrites;
    result[mem] = [...active.values()];
  }
  return result;
}
