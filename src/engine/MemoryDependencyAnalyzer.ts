import type { CannStaticBufferPlan } from '../types/cann';
import type { MemoryDependency, MemoryHazard, RawPipelineEvent } from '../types/pipeline';
import { gmAddressRuns } from './GmTransfers';

interface Access {
  event: RawPipelineEvent;
  read: boolean;
  write: boolean;
}

/** Infer ordering at operand granularity. Overlapping executions have no known order. */
export function deriveMemoryDependencies(events: RawPipelineEvent[], plan: Map<string, CannStaticBufferPlan>): MemoryDependency[] {
  const spaces = new Map<string, { lo: number; hi: number; read: boolean; event: RawPipelineEvent }[]>();
  function add(space: string, lo: number, hi: number, read: boolean, event: RawPipelineEvent) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo < 0 || hi <= lo) return;
    const accesses = spaces.get(space) ?? [];
    accesses.push({ lo, hi, read, event });
    spaces.set(space, accesses);
  }

  for (const event of events) {
    if (event.syncInstruction || event.cycleEnd <= event.cycleStart) continue;
    const reads = event.memoryOperands?.reads ?? [event.srcBuf, event.pipe === 'RF' ? undefined : event.auxBuf];
    const writes = event.memoryOperands?.writes ?? [event.dstBuf, event.pipe === 'RF' ? event.auxBuf : undefined];
    for (const [ids, read] of [[reads, true], [writes, false]] as const) {
      for (const id of ids) {
        if (!id) continue;
        const region = plan.get(id);
        if (region) add(region.mem, region.offsetKiB * 1024, (region.offsetKiB + region.sizeKiB) * 1024, read, event);
        else add(`buffer:${id}`, 0, 1, read, event);
      }
    }
    const gm = event.gmAccess;
    for (const span of event.localRanges ?? []) {
      const mem = plan.get(span.bufId)?.mem;
      if (mem) add(mem, span.start, span.end, span.direction === 'read', event);
    }
    if (gm && (gm.direction === 'read' || gm.direction === 'write')) {
      for (const [lo, hi] of gmAddressRuns(gm)) add('GM', lo, hi, gm.direction === 'read', event);
    }
  }

  const edges = new Map<string, MemoryDependency>();
  function link(from: Access, to: Access, kind: MemoryHazard, memory: string) {
    const key = `${from.event.id}:${to.event.id}`;
    const edge = edges.get(key) ?? { fromEventId: from.event.id, toEventId: to.event.id, reasons: [] };
    if (!edge.reasons.some(r => r.kind === kind && r.memory === memory)) edge.reasons.push({ kind, memory });
    edges.set(key, edge);
  }

  for (const [space, accesses] of spaces) {
    // Split only at operand boundaries, so an overwrite invalidates just the bytes it covers.
    const bounds = [...new Set(accesses.flatMap(a => [a.lo, a.hi]))].sort((a, b) => a - b);
    const index = new Map(bounds.map((value, i) => [value, i]));
    const segments = bounds.slice(1).map(() => new Map<number, Access>());
    for (const a of accesses) {
      for (let i = index.get(a.lo)!; i < index.get(a.hi)!; i++) {
        const segment = segments[i];
        const usage = segment.get(a.event.id) ?? { event: a.event, read: false, write: false };
        if (a.read) usage.read = true;
        else usage.write = true;
        segment.set(a.event.id, usage);
      }
    }
    const memory = space.replace(/^buffer:/, '');
    for (const segment of segments) {
      const starts = [...segment.values()].sort((a, b) => a.event.cycleStart - b.event.cycleStart);
      const ends = [...starts].sort((a, b) => a.event.cycleEnd - b.event.cycleEnd);
      let writers: Access[] = [];
      let readers: Access[] = [];
      let done = 0;
      for (const access of starts) {
        while (done < ends.length && ends[done].event.cycleEnd <= access.event.cycleStart) {
          const finished = ends[done++];
          if (finished.write) {
            writers = writers.filter(a => a.event.cycleEnd > finished.event.cycleStart);
            readers = readers.filter(a => a.event.cycleEnd > finished.event.cycleStart);
            writers.push(finished);
          }
          if (finished.read) readers.push(finished);
        }
        if (access.read) for (const writer of writers) link(writer, access, 'RAW', memory);
        if (access.write) {
          for (const reader of readers) link(reader, access, 'WAR', memory);
          for (const writer of writers) link(writer, access, 'WAW', memory);
        }
      }
    }
  }
  return [...edges.values()];
}
