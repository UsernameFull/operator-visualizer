import type { CannArtifactBundle, CannPcIrBinding, LocalOperandAddress, VfAccessSite } from '../types/cann';
import type { RawPipelineEvent } from '../types/pipeline';

/** Byte extents in increasing address AND first-write order. Fractions refer to the parent VF. */
export interface VfWriteWindow { lo: number; hi: number; from: number; to: number }
export interface VfWriteRun { bufId: string; lo: number; hi: number; input: boolean; windows: VfWriteWindow[] }

export function vfWrittenEnd(run: VfWriteRun, progress: number) {
  let left = 0, right = run.windows.length;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (run.windows[mid].to <= progress) left = mid + 1;
    else right = mid;
  }
  const w = run.windows[left];
  if (!w) return run.hi;
  return w.lo + Math.floor((w.hi - w.lo) * Math.max(0, (progress - w.from) / (w.to - w.from)));
}

interface Visit { key: number[]; address: number; site: VfAccessSite }
function scopeVisits(lines: string[], scope: number, sites: VfAccessSite[], lane: number, blocks: number) {
  const loops: {line: number; indent: number}[] = [];
  const visits: Visit[] = [];
  const byLine = new Map(sites.map(s => [s.line,s]));
  const last = Math.max(...byLine.keys());
  const groups = sites.map(s => s.groups.filter(g => g.lane === lane));
  // Every block must have the same executed outer-iteration mask for every site.
  // Inactive outer iterations skip this entire VF. Untaken inner branches need
  // their own ordering evidence and therefore keep the static fallback.
  const mask = groups[0]?.[0]?.iterations.map(i => i >= 0);
  if (!mask?.length || groups.some(gs => gs.reduce((n,g) => n+g.blocks.length,0) !== blocks ||
    gs.some(g => g.iterations.length !== mask.length || g.iterations.some((id,i) => (id >= 0) !== mask[i])))) return;
  for (let n = scope+1; n <= last; n++) {
    const line = lines[n-1], indent = line.search(/\S/);
    if (indent < 0) continue;
    while (loops.length && loops.at(-1)!.indent >= indent) loops.pop();
    if (/\bscf\.for\s+%/.test(line)) loops.push({line:n, indent});
    const site = byLine.get(n);
    if (!site) continue;
    const ids = new Set(site.groups.filter(g => g.lane === lane).flatMap(g => g.iterations).filter(id => id >= 0));
    const samples = [...ids].map(id => site.samples[id]);
    if (!samples.length || loops.length !== site.inner.length || samples.some(s => s.some(a => a < 0))) return;
    for (let i=0; i<samples[0].length; i++) {
      let ordinal = i;
      const key = [n];
      for (let j=loops.length-1; j>=0; j--) {
        const size = site.inner[j][2];
        key.unshift(loops[j].line, ordinal % size);
        ordinal = Math.floor(ordinal / size);
      }
      // Variable addresses still consume a position in the estimated sequence.
      const a = samples[0][i];
      visits.push({site, key, address: samples.every(s => s[i] === a) ? a : -1});
    }
  }
  return visits.sort((a,b) => {
    for (let j=0; j<Math.min(a.key.length,b.key.length); j++) if (a.key[j] !== b.key[j]) return a.key[j]-b.key[j];
    return a.key.length-b.key.length;
  });
}

type Ranges = NonNullable<RawPipelineEvent['localRanges']>;
interface Schedule { runs: VfWriteRun[]; ranges: Ranges; buffers: Set<string> }

function makeSchedule(visits: Visit[], mem: string, ops: LocalOperandAddress[], bundle: CannArtifactBundle): Schedule | undefined {
  const regions = bundle.compilerDump!.memoryPlan.filter(r => r.mem === mem);
  const touched = new Map<string, {lo: number; first: Int32Array; input: Uint8Array}>();
  const eligible = new Set<string>();
  // Each site must belong to a unique named operand for every observed address.
  // A tensor with ambiguous writes keeps its original footprint and provenance.
  const sites = [...new Set(visits.map(v => v.site))];
  const owner = new Map<VfAccessSite, string>();
  const ambiguous = new Set<string>();
  for (const site of sites) {
    const write = site.op === 'vsstb' || site.op === 'vsts';
    const high = site.width + ((site.bursts ?? 1)-1)*(site.stride ?? 0);
    const candidates = ops.filter(op => op.mem === mem && op.direction === (write ? 'write' : 'read') &&
      site.samples.every(row => row.every(a => a < 0 || (op.baseBytes <= a && a+high <= op.baseBytes+op.sizeBytes))));
    const names = new Set(candidates.map(op => op.buffer));
    if (names.size === 1) owner.set(site, candidates[0].buffer);
    else {
      for (const op of ops.filter(op => op.mem === mem && site.samples.some(row => row.some(a =>
        a >= 0 && a < op.baseBytes+op.sizeBytes && op.baseBytes < a+high)))) ambiguous.add(op.buffer);
    }
  }
  for (const v of visits) {
    const name = owner.get(v.site);
    if (name && v.address < 0) ambiguous.add(name);
  }
  for (let i=0; i<visits.length; i++) {
    const {site,address} = visits[i], name = owner.get(site);
    if (!name || ambiguous.has(name) || address < 0) continue;
    const write = site.op === 'vsstb' || site.op === 'vsts';
    for (let j=0; j<(site.bursts ?? 1); j++) {
      const lo = address + j*(site.stride ?? 0), hi = lo+site.width;
      const matches = regions.filter(r => (r.bufId === mem+'/'+name || r.bufId.startsWith(mem+'/'+name+'[')) &&
        r.offsetKiB*1024 <= lo && hi <= (r.offsetKiB+r.sizeKiB)*1024);
      if (matches.length !== 1) { ambiguous.add(name); continue; }
      const r = matches[0];
      if (!Number.isSafeInteger(r.offsetKiB*1024) || !Number.isSafeInteger(r.sizeKiB*1024) ||
          r.offsetKiB < 0 || r.sizeKiB <= 0 || r.offsetKiB+r.sizeKiB > 256) {
        ambiguous.add(name);
        continue;
      }
      let t = touched.get(r.bufId);
      if (!t) {
        t = {lo:r.offsetKiB*1024,first:new Int32Array(r.sizeKiB*1024),input:new Uint8Array(r.sizeKiB*1024)};
        touched.set(r.bufId,t);
      }
      for (let p=lo-t.lo; p<hi-t.lo; p++) {
        if (t.first[p]) continue;
        if (write) t.first[p] = i+1;
        else t.input[p] = 1;
      }
      if (write) eligible.add(r.bufId);
    }
  }
  const runs: VfWriteRun[] = [], ranges: Ranges = [], buffers = new Set<string>();
  for (const [bufId,t] of touched) {
    const name = bufId.slice(mem.length+1).replace(/\[\d+\]$/,'');
    if (!eligible.has(bufId) || ambiguous.has(name)) continue;
    buffers.add(bufId);
    let run: VfWriteRun | undefined;
    for (let p=0; p<t.first.length;) {
      const slot = t.first[p], input = !!t.input[p], start = p++;
      while (p<t.first.length && t.first[p] === slot && !!t.input[p] === input) p++;
      if (!slot) continue;
      const visit = visits[slot-1], {site,address} = visit;
      const lo = t.lo+start, hi = t.lo+p;
      const burst = site.stride ? Math.floor((lo-address)/site.stride) : 0;
      const offset = burst*site.width + lo-address-burst*(site.stride ?? 0);
      const total = (site.bursts ?? 1)*site.width;
      const from = (slot-1+offset/total)/visits.length, to = (slot-1+(offset+hi-lo)/total)/visits.length;
      if (!run || run.hi !== lo || run.input !== input || run.windows.at(-1)!.to > from) {
        run = {bufId,lo,hi,input,windows:[]};
        runs.push(run);
      }
      run.hi = hi;
      run.windows.push({lo,hi,from,to});
    }
  }
  for (const run of runs) ranges.push({bufId:run.bufId,direction:'write',start:run.lo,end:run.hi});
  return runs.length ? {runs,ranges,buffers} : undefined;
}

export function vfSchedules(bundle: CannArtifactBundle) {
  const capture = bundle.vfAccessCapture;
  const dump = bundle.compilerDump;
  if (!capture || !dump) return;
  const cache = new Map<string, Map<LocalOperandAddress[], Schedule | undefined>>();
  return (binding: CannPcIrBinding, ops: LocalOperandAddress[]) => {
    if (binding.opSymbol !== 'VF' || !['AIV-0','AIV-1'].includes(binding.coreId ?? '')) return;
    const key = binding.coreId+'/'+binding.pc;
    let byOps = cache.get(key);
    if (!byOps) cache.set(key,byOps=new Map());
    if (byOps.has(ops)) return byOps.get(ops);
    const lane = binding.coreId === 'AIV-0' ? 0 : 1;
    const fused = binding.opText?.match(/^pto\.vecscope × (\d+) \(MLIR ([\d, ]+)\)$/);
    if (!fused && binding.opText?.trim() !== 'pto.vecscope {') return;
    const members = fused ? fused[2].split(',').map(Number) : [binding.irLine];
    if (fused && (Number(fused[1]) !== members.length || members[0] !== binding.irLine ||
      new Set(members).size !== members.length)) return;
    const visits: Visit[] = [];
    for (const line of members) {
      if (capture.skipped.some(s => s.scope === line)) return;
      const sites = capture.sites.filter(s => s.scope === line);
      if (!sites.length) return;
      const group = scopeVisits(dump.irTextLines,line,sites,lane,capture.blocks);
      if (!group) return;
      visits.push(...group);
    }
    const result = makeSchedule(visits,'UB'+lane,ops,bundle);
    byOps.set(ops,result);
    return result;
  };
}
