import type { BufferRegionDef, ByteColor, GmAllocation, PipelineEvent, StreamType, UbTensorRange } from '../types/pipeline';
import { tensorRoles } from './TensorRoles';
import { gmAddressRuns } from './GmTransfers';
import { executionProgress } from './ReplayProgress';
import { ubOperandBytes } from './UbTensorPlan';

type Value = { stream: StreamType; named: boolean };
// A measured write replaces a growing byte prefix. An address hint can identify
// a result but cannot measure progress, so that change has a single timestamp.
type Version = { begin: number; value: Value; sweep?: { end: number; base: number; bytes: number } };
type Cell = { lo: number; hi: number; value?: Value; history: Version[] };
type Operand = { id: string; mem: string; cells: Cell[]; stream: StreamType; exact?: boolean; regionIds?: string[] };

function producesValue(ev: PipelineEvent) {
  return ev.pipe === 'Cube' || ev.pipe === 'Vector' && !/^(?:V?MOV(?:E)?(?:_|$)|DATA_COPY|VCOPY|VBRCB)/i.test(ev.mnemonic ?? '');
}

/** A rotating address may be unknown while the compiler still identifies the
 * tensor. Follow unambiguous copies for that fallback; arithmetic starts a new role. */
function namedCopyOrigins(events: PipelineEvent[]) {
  const inputs = new Map<string, Set<string>>();
  const results = new Set<string>();
  const gmDestinations = new Map<string, Set<string>>();
  for (const ev of events) {
    const hints = ev.localAccessHints ?? [];
    const reads = new Set(hints.filter(h => h.direction === 'read' && h.buffer).map(h => h.buffer!));
    for (const h of hints) {
      if (!h.buffer || h.direction !== 'write') continue;
      if (producesValue(ev)) {
        results.add(h.buffer);
      } else if (reads.size) {
        const parents = inputs.get(h.buffer) ?? new Set<string>();
        for (const name of reads) if (name !== h.buffer) parents.add(name);
        inputs.set(h.buffer, parents);
      } else if (ev.gmOperandName) {
        const buffers = gmDestinations.get(ev.gmOperandName) ?? new Set<string>();
        buffers.add(h.buffer);
        gmDestinations.set(ev.gmOperandName, buffers);
      }
    }
  }
  const roots = new Map<string, Set<string>>();
  for (const [gm, dests] of gmDestinations) {
    for (const dest of dests) {
      const names = roots.get(dest) ?? new Set<string>();
      names.add(gm);
      roots.set(dest, names);
    }
  }
  function inputName(gm: string, dst: string) {
    return gmDestinations.get(gm)?.size === 1 && roots.get(dst)?.size === 1 ? dst : gm;
  }
  function origin(name: string) {
    const seen = new Set<string>();
    let current = name;
    while (!results.has(current)) {
      if (seen.has(current)) return undefined;
      const gm = roots.get(current);
      const parents = inputs.get(current);
      if (gm?.size) return gm.size === 1 && !parents?.size ? inputName(gm.values().next().value!, current) : undefined;
      seen.add(current);
      if (!parents?.size) break;
      if (parents.size !== 1) return undefined;
      current = parents.values().next().value!;
    }
    return current;
  }
  return {origin, inputName};
}

export function destinationBytes(ev: PipelineEvent): number | undefined {
  const bytes = ev.gmAccess?.direction === 'read' ? ev.gmAccess.bytes
    : ev.transferKiB !== undefined ? Math.round(ev.transferKiB * 1024) : undefined;
  return bytes !== undefined && Number.isFinite(bytes) && bytes >= 0 ? bytes : undefined;
}

function appendColor(spans: ByteColor[], lo: number, hi: number, stream: StreamType) {
  if (lo >= hi) return;
  const last = spans.at(-1);
  if (last && last.hi === lo && last.stream === stream) last.hi = hi;
  else spans.push({lo, hi, stream});
}

function sampleBank(cells: Cell[], time: number, includePending: boolean) {
  const result: ByteColor[] = [];
  for (const cell of cells) {
    let lo = cell.lo;
    let pending: StreamType | undefined;
    for (let i = cell.history.length - 1; i >= 0 && lo < cell.hi; i--) {
      const {begin, value, sweep} = cell.history[i];
      if (time < begin) continue;
      let hi = cell.hi;
      if (sweep && time < sweep.end) {
        pending ??= value.stream;
        hi = Math.min(hi, sweep.base + Math.floor(sweep.bytes * executionProgress(time, begin, sweep.end)));
      }
      if (hi <= lo) continue;
      appendColor(result, lo, hi, value.stream);
      lo = hi;
    }
    // A first write identifies its unwritten destination even before a byte arrives.
    // Previously written bytes keep their existing identity until overwritten.
    if (includePending && pending) appendColor(result, lo, cell.hi, pending);
  }
  return result;
}

/** Intersect an in-flight read with previously issued writes. For a contiguous
 * run, read and write arrival times are linear in the byte offset, so each
 * writer can cross the reader at most once. Never expand a tile byte by byte. */
function readOperand(op: Operand, begin: number, end: number) {
  const bytes = op.cells.reduce((sum, c) => sum + c.hi - c.lo, 0);
  const snapshot: Cell[] = [];
  let offset = 0;
  for (const cell of op.cells) {
    const latest = cell.history.at(-1);
    if (!latest || (latest.sweep?.end ?? latest.begin) <= begin) {
      if (!latest) {
        cell.value = {stream: op.stream, named: op.mem.startsWith('GM')};
        cell.history.push({begin, value: cell.value});
      }
      snapshot.push({...cell});
    } else {
      const ready = (v: Version, byte: number) => {
        const readTime = begin + (end - begin) * ((offset + byte - cell.lo + 1) / bytes);
        const writtenAt = v.sweep ? v.begin + (v.sweep.end - v.begin) * ((byte - v.sweep.base + 1) / v.sweep.bytes) : v.begin;
        return writtenAt <= readTime;
      };
      const edges = new Set([cell.lo, cell.hi]);
      for (const v of cell.history) {
        const first = ready(v, cell.lo);
        if (first === ready(v, cell.hi - 1)) continue;
        let lo = cell.lo + 1, hi = cell.hi - 1;
        while (lo < hi) {
          const mid = Math.floor((lo + hi) / 2);
          if (ready(v, mid) === first) lo = mid + 1;
          else hi = mid;
        }
        edges.add(lo);
      }
      const cuts = [...edges].sort((a, b) => a - b);
      const newestFirst = [...cell.history].reverse();
      for (let i = 1; i < cuts.length; i++) {
        const lo = cuts[i - 1], hi = cuts[i];
        let version = newestFirst.find(v => ready(v, lo));
        if (!version) {
          // The read itself observes a pre-existing value before the first recorded writer.
          version = {begin, value: {stream: op.stream, named: op.mem.startsWith('GM')}};
          cell.history.unshift(version);
          newestFirst.push(version);
        }
        snapshot.push({...cell, lo, hi, value: version.value});
      }
    }
    offset += cell.hi - cell.lo;
  }
  op.cells = snapshot;
  return snapshot.map(c => c.value!);
}

/** Clip a sorted bank snapshot to a physical range, including unknown bytes. */
export function rangeColors(colors: ByteColor[], lo: number, hi: number, fallback: StreamType) {
  const result: ByteColor[] = [];
  if (hi <= lo) return result;
  let cursor = lo;
  for (const c of colors) {
    if (c.lo >= hi) break;
    if (c.hi <= cursor) continue;
    appendColor(result, cursor, c.lo, fallback);
    const end = Math.min(hi, c.hi);
    appendColor(result, Math.max(cursor, c.lo), end, c.stream);
    cursor = end;
  }
  appendColor(result, cursor, hi, fallback);
  return result;
}

/** Resolve colors once in execution order. Copies share the value, including any name
 * learned later from a writeback. Only an arithmetic result gets a fresh identity. */
export function resolveTensorColors(events: PipelineEvent[], buffers: Map<string, BufferRegionDef>,
    plans: Record<string, UbTensorRange[]>, stall: (ev: PipelineEvent) => number,
    logicalCapacity?: (region: BufferRegionDef) => number, irLines: readonly string[] = [], boardPto = false,
    gmAllocations: readonly GmAllocation[] = []) {
  const cuts = new Map<string, Set<number>>();
  const span = (mem: string, lo: number, hi: number) => {
    if (!cuts.has(mem)) cuts.set(mem, new Set());
    cuts.get(mem)!.add(lo).add(hi);
  };
  // Without a physical map the simulator still addresses bytes within a named buffer.
  const localRange = (b: BufferRegionDef): [number, number] | undefined => b.addressKiB
    ? [b.addressKiB[0] * 1024, b.addressKiB[1] * 1024]
    : logicalCapacity ? [0, Math.floor(logicalCapacity(b))] : undefined;
  const bankKey = (b: BufferRegionDef) => b.addressKiB ? b.mem : b.id;
  for (const b of buffers.values()) {
    const range = localRange(b);
    if (range) span(bankKey(b), ...range);
  }
  for (const [mem, ranges] of Object.entries(plans)) for (const a of ranges) span(mem, a.offsetBytes, a.offsetBytes + a.sizeBytes);
  function operandRange(ev: PipelineEvent, b: BufferRegionDef, write: boolean) {
    const range = localRange(b);
    if (!range) return;
    const [lo, hi] = range;
    const bytes = write && b.id === ev.dstBuf ? destinationBytes(ev)
      : !write && ev.gmAccess?.direction === 'write' && b.id === ev.srcBuf ? ev.gmAccess.bytes : undefined;
    return [lo, Math.min(hi, lo + (bytes ?? Infinity))] as const;
  }
  for (const ev of events) {
    if (ev.gmAccess) for (const [lo, hi] of gmAddressRuns(ev.gmAccess)) span('GM', lo, hi);
    for (const run of ev.vfWrites ?? []) {
      const mem = buffers.get(run.bufId)?.mem;
      if (mem) for (const w of run.windows) span(mem, w.lo, w.hi);
    }
    for (const range of ev.localRanges ?? []) {
      const buffer = buffers.get(range.bufId);
      if (buffer) span(buffer.mem, range.start, range.end);
    }
    for (const [id, write] of [[ev.dstBuf, true], [ev.srcBuf, false]] as const) {
      const b = id && buffers.get(id);
      const r = b && operandRange(ev, b, write);
      if (b && r) span(bankKey(b), ...r);
    }
  }
  const banks = new Map<string, Cell[]>();
  const hintEnds = new Map<string, Map<number, number>>();
  // Only an allocation or an exact operand establishes an extent. A register
  // somewhere inside the same tile does not shorten a later write at its base.
  for (const [mem, ranges] of Object.entries(plans)) {
    const boundaries = cuts.get(mem);
    if (!boundaries) continue;
    const edges = [...boundaries].sort((a,b) => a-b);
    const ends = new Map<number, number>();
    for (const ev of events) for (const h of ev.localAccessHints ?? []) {
      const at = h.offsetBytes;
      if (mem !== h.mem || at === undefined || ends.has(at) ||
          !ranges.some(a => a.offsetBytes <= at && at < a.offsetBytes + a.sizeBytes)) continue;
      const hi = edges.find(edge => edge > at)!;
      ends.set(at, hi);
      boundaries.add(at);
    }
    hintEnds.set(mem, ends);
  }
  for (const ev of events) for (const h of ev.localAccessHints ?? []) {
    const bytes = ubOperandBytes(ev, h);
    if (h.offsetBytes !== undefined && bytes !== undefined) span(h.mem, h.offsetBytes, h.offsetBytes + bytes);
  }
  for (const [mem, boundaries] of cuts) {
    const edges = [...boundaries].sort((a, b) => a - b);
    banks.set(mem, edges.slice(1).map((hi, i) => ({lo: edges[i], hi, history: []})));
  }
  const cellsAt = (mem: string, lo: number, hi: number) => {
    const cells = banks.get(mem) ?? [];
    let left = 0, right = cells.length;
    while (left < right) {
      const mid = Math.floor((left + right) / 2);
      if (cells[mid].lo < lo) left = mid + 1;
      else right = mid;
    }
    let end = left;
    while (end < cells.length && cells[end].hi <= hi) end++;
    return cells.slice(left, end);
  };
  const local = new Map<string, Operand>();
  for (const b of buffers.values()) {
    local.set(b.id, {id: b.id, mem: b.mem, stream: b.addressKiB ? 'Unknown' : b.stream, cells: [{lo: 0, hi: 1, history: []}]});
  }

  const roles = tensorRoles(events, irLines);
  const names = namedCopyOrigins(events);
  const gmOperand = (ev: PipelineEvent, write: boolean): Operand[] => {
    const a = ev.gmAccess;
    if (!a?.bytes || write !== (a.direction === 'write')) return [];
    return [{id: 'GM', mem: 'GM', cells: gmAddressRuns(a).flatMap(([lo, hi]) => cellsAt('GM', lo, hi)),
      stream: roles.gmRoles.get(ev) ?? ev.gmTensor?.stream ?? 'Unknown'}];
  };
  const operands = (ev: PipelineEvent, write: boolean) => {
    if (ev.localRanges && ev.localAccessHints?.some(h => h.buffer)) {
      const result: Operand[] = [];
      for (const h of ev.localAccessHints) {
        if (!h.buffer || write !== (h.direction === 'write')) continue;
        const id = h.mem + '/' + h.buffer;
        const name = write && ev.gmOperandName ? names.inputName(ev.gmOperandName, h.buffer)
          : write && producesValue(ev) ? h.buffer : names.origin(h.buffer);
        const stream = name ? roles.identify('pto/' + name, name) : 'Unknown';
        const ranges = ev.localRanges.filter(r => r.direction === h.direction &&
          (r.bufId === id || r.bufId.startsWith(id + '[')));
        const cells = [...new Set(ranges.flatMap(r => cellsAt(h.mem, r.start, r.end)))];
        if (cells.length) result.push({id, mem: h.mem, cells, stream, exact: true, regionIds: [...new Set(ranges.map(r => r.bufId))]});
        else {
          // Symbolic storage carries the operand's hue without writing any candidate physical slot.
          result.push({id, mem: h.mem, stream, cells: [{lo: 0, hi: (h.accessBytes ?? 1) * (h.burstCount ?? 1), history: []}]});
        }
      }
      return result.concat(gmOperand(ev, write));
    }
    const ids = write ? ev.memoryOperands?.writes ?? [ev.dstBuf, ev.pipe === 'RF' ? ev.auxBuf : undefined]
      : ev.memoryOperands?.reads ?? [ev.srcBuf, ev.pipe === 'RF' ? undefined : ev.auxBuf];
    const found = [...new Set(ids)].flatMap(id => {
      const op = id && local.get(id);
      if (!op) return [];
      const buffer = buffers.get(op.id)!;
      const range = operandRange(ev, buffer, write);
      return [range ? {...op, exact: true, cells: cellsAt(bankKey(buffer), ...range)} : op];
    });
    for (const h of ev.localAccessHints ?? []) {
      if (h.direction !== (write ? 'write' : 'read') || h.offsetBytes === undefined) continue;
      const at = h.offsetBytes;
      const width = ubOperandBytes(ev, h);
      const end = width !== undefined ? at + width : hintEnds.get(h.mem)?.get(at);
      if (end === undefined) continue;
      const cells = cellsAt(h.mem, at, end).filter(c => !found.some(op => op.cells.includes(c)));
      if (cells.length) found.push({id: h.mem, mem: h.mem, cells, stream: 'Unknown', exact: width !== undefined});
    }
    return found.concat(gmOperand(ev, write));
  };

  const finish: (() => void)[] = [];
  const gmStreams = new Map<GmAllocation, Set<StreamType>>();
  function resultStream(ev: PipelineEvent, dst: Operand) {
    const role = roles.result(ev);
    if (role) return role;
    const plan = plans[dst.mem]?.find(a => dst.cells.length && dst.cells.every(c =>
      a.offsetBytes <= c.lo && c.hi <= a.offsetBytes + a.sizeBytes));
    const names = plan?.names.map(n => n.split(/\s+/)[0]).join(' / ');
    if (names) return roles.identify('alloc/' + names + '/' + ev.mnemonic, names + ' · ' + (ev.mnemonic ?? ev.pipe));
    return dst.stream;
  }
  for (const ev of [...events].sort((a,b) => a.cycleStart - b.cycleStart || a.id - b.id)) {
    if (ev.syncInstruction || ev.timestampOnly || ev.end <= ev.start) continue;
    const begin = ev.start + stall(ev);
    if (begin >= ev.end) continue;
    const reads = operands(ev, false), writes = operands(ev, true);
    const compute = producesValue(ev);
    const readValues = reads.map(op => readOperand(op, begin, compute ? begin : ev.end));
    const gmRead = reads.findIndex(op => op.mem === 'GM');
    const sourceIndex = gmRead < 0 ? 0 : gmRead;
    const source = reads[sourceIndex];
    let payload = readValues[sourceIndex] ?? [];
    const origin = payload[0];
    const dst = writes[0];
    const namedDst = ev.localAccessHints?.find(h => h.buffer && h.direction === 'write');
    const stream = compute ? (dst ? resultStream(ev, dst) : roles.result(ev) ?? ev.stream)
      : roles.gmRoles.get(ev) ?? dst?.stream ?? (namedDst ? roles.identify('pto/' + namedDst.buffer, namedDst.buffer!) : ev.stream);
    const newValue: Value = {stream, named: false};
    // Position in the payload excludes physical gaps between DMA rows.
    const sourceEnds: number[] = [];
    let sourceBytes = 0;
    for (const c of source?.cells ?? []) sourceEnds.push(sourceBytes += c.hi - c.lo);
    const broadcastBytes = ev.localAccessHints?.find(h => h.direction === 'write')?.bytes;
    if (sourceBytes && broadcastBytes && broadcastBytes > sourceBytes && broadcastBytes % sourceBytes === 0) {
      const copies = broadcastBytes / sourceBytes;
      if (ev.mnemonic === 'VBRCB') {
        for (let i = 0; i < sourceEnds.length; i++) sourceEnds[i] *= copies;
        sourceBytes = broadcastBytes;
      } else if (ev.mnemonic === 'VCOPY') {
        const block = ev.localAccessHints?.find(h => h.direction === 'read')?.copyBlockBytes ?? sourceBytes;
        const inputEnds = [...sourceEnds], values = payload;
        sourceEnds.length = 0;
        payload = [];
        let i = 0;
        for (let lo = 0; lo < sourceBytes; lo += block) {
          const hi = Math.min(lo + block, sourceBytes);
          for (let repeat = 0; repeat < copies; repeat++) {
            for (let j = i; j < values.length; j++) {
              const edge = Math.min(inputEnds[j], hi);
              sourceEnds.push(lo * copies + repeat * (hi - lo) + edge - lo);
              payload.push(values[j]);
              if (edge === hi) break;
            }
          }
          while (i < inputEnds.length && inputEnds[i] <= hi) i++;
        }
        sourceBytes = broadcastBytes;
      }
    }
    if (!compute && source && source.cells.length > 1) for (const op of writes) {
      const buffer = buffers.get(op.id);
      const bank = banks.get(buffer ? bankKey(buffer) : op.mem);
      if (!bank || !op.cells.length) continue;
      const cuts = sourceEnds.filter((_, i) => i + 1 < sourceEnds.length && payload[i] !== payload[i + 1]);
      if (!cuts.length) continue;
      let offset = 0;
      op.cells = op.cells.flatMap(c => {
        const begin = offset;
        offset += c.hi - c.lo;
        const inside = cuts.filter(n => begin < n && n < offset);
        if (!inside.length) return [c];
        const edges = [c.lo, ...inside.map(n => c.lo + n - begin), c.hi];
        const pieces = edges.slice(1).map((hi, i) => ({...c, lo: edges[i], hi, history: [...c.history]}));
        bank.splice(bank.indexOf(c), 1, ...pieces);
        return pieces;
      });
    }
    const writeValues = writes.map(op => {
      let offset = 0, sourceIndex = 0;
      const bytes = op.cells.reduce((sum, c) => sum + c.hi - c.lo, 0);
      return op.cells.map(c => {
        while (sourceIndex < sourceEnds.length && sourceEnds[sourceIndex] <= offset) sourceIndex++;
        const namedResult = compute && op.id !== op.mem && ev.localAccessHints?.some(h => h.buffer && op.id === h.mem + '/' + h.buffer);
        const value = namedResult ? {stream: op.stream, named: false} : compute ? newValue : payload[sourceIndex] ?? origin ?? newValue;
        const run = ev.vfWrites?.find(r => op.regionIds?.includes(r.bufId) && r.lo <= c.lo && c.hi <= r.hi);
        const window = run?.windows.find(w => w.lo <= c.lo && c.hi <= w.hi);
        const duration = ev.end - begin;
        const sweep = window ? {base: window.lo, bytes: window.hi-window.lo, end: begin+duration*window.to}
          : op.exact || op.mem === 'GM' ? {base: c.lo - offset, bytes, end: ev.end} : undefined;
        offset += c.hi - c.lo;
        if (op.mem.startsWith('GM') && !value.named && op.stream !== 'Unknown' &&
            (roles.gmRoles.has(ev) || !value.stream.startsWith('tensor/') || op.mem !== 'GM')) {
          value.stream = op.stream;
          value.named = true;
        }
        if (value !== c.value) {
          // A register-only in-place write has no per-byte progress. Publish it at completion.
          const publish = window ? begin+duration*window.from : compute && c.value && op.id === op.mem && !sweep ? ev.end : begin;
          c.history.push({begin: publish, value, sweep});
          c.value = value;
        }
        return value;
      });
    });
    finish.push(() => {
      if (ev.mnemonic === 'VF' && ev.localAccessHints?.some(h => h.scopeFootprint)) {
        ev.vfOperands = [];
        for (const direction of ['read', 'write'] as const) {
          const ops = direction === 'read' ? reads : writes;
          const vals = direction === 'read' ? readValues : writeValues;
          ops.forEach((op, i) => {
            for (const hue of new Set(vals[i].map(v => v.stream))) {
              ev.vfOperands!.push({mem: op.mem, direction, buffer: op.id.slice(op.mem.length + 1), stream: hue});
            }
          });
        }
      }
      for (const [i, op] of reads.entries()) if (readValues[i][0]) {
        for (const id of [op.id, ...op.regionIds ?? []]) (ev.readStreams ??= {})[id] = readValues[i][0].stream;
      }
      for (const [i, op] of writes.entries()) if (writeValues[i][0]) {
        for (const id of [op.id, ...op.regionIds ?? []]) (ev.writeStreams ??= {})[id] = writeValues[i][0].stream;
      }
      const vectorInput = ev.pipe === 'Vector' && compute && reads.length === 1 && source?.exact;
      if (!compute && !payload.length && namedDst && writeValues[0]?.length) {
        // A board trace can name the local destination without recording a GM address.
        const bytes = (namedDst.accessBytes ?? 1) * (namedDst.burstCount ?? 1);
        ev.copyColors = [{lo: 0, hi: bytes, stream: writeValues[0][0].stream}];
      } else if (payload.length && (!compute || (vectorInput && payload.some(v => v.stream !== origin.stream)))) {
        const colors: ByteColor[] = [];
        const bytes = compute ? sourceBytes : ev.gmAccess?.bytes ?? destinationBytes(ev) ?? sourceBytes;
        payload.forEach((v, i) => appendColor(colors, i ? sourceEnds[i - 1] : 0, Math.min(bytes, sourceEnds[i]), v.stream));
        if (compute) ev.vectorInputColors = {mem: source.mem, spans: colors};
        else ev.copyColors = colors;
      }
      const values = writeValues[0]?.length ? writeValues[0] : readValues[0];
      if (values?.length) ev.stream = values[0].stream;
      else if (namedDst) ev.stream = stream;
      else if (boardPto && !reads.length && !writes.length) ev.stream = 'Unknown';
      if (ev.gmTensor && !ev.gmAccess && ev.copyColors?.length) {
        if (!gmStreams.has(ev.gmTensor)) gmStreams.set(ev.gmTensor, new Set());
        for (const part of ev.copyColors) gmStreams.get(ev.gmTensor)!.add(part.stream);
      }
      if (ev.gmTensor && ev.gmAccess) {
        const write = ev.gmAccess.direction === 'write';
        const i = (write ? writes : reads).findIndex(op => op.mem === 'GM');
        const gm = (write ? writes : reads)[i];
        if (!gm) return;
        const values = (write ? writeValues : readValues)[i];
        ev.gmColors = gm.cells.map((c, j) => ({lo: c.lo, hi: c.hi, stream: values[j].stream}));
        if (!gmStreams.has(ev.gmTensor)) gmStreams.set(ev.gmTensor, new Set());
        for (const v of values) gmStreams.get(ev.gmTensor)!.add(v.stream);
      }
    });
  }
  for (const resolve of finish) resolve();
  // The reservation and legend can use the payload hue when the whole allocation agrees.
  for (const [gm, colors] of gmStreams) if (colors.size === 1) gm.stream = [...colors][0];
  for (const gm of gmAllocations) {
    if (gm.launchArgument === undefined || gmStreams.has(gm)) continue;
    const label = gm.localBuffer && names.origin(gm.localBuffer);
    gm.stream = label ? roles.identify('pto/' + label, label) : roles.identify('gm/' + gm.name, gm.name);
  }

  return (mem: string, time: number, includePending = false) => sampleBank(banks.get(mem) ?? [], time, includePending);
}

export function tensorColorAt(tensor: UbTensorRange, byte: number) {
  return tensor.colors?.find(c => c.lo <= byte && byte < c.hi)?.stream ?? tensor.stream;
}
