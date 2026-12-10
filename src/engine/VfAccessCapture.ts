import type { CannArtifactBundle, VfAccessCapture, VfAccessSite } from '../types/cann';

const integer = (x: unknown, min: number, max = Number.MAX_SAFE_INTEGER): x is number =>
  typeof x === 'number' && Number.isSafeInteger(x) && x >= min && x <= max;
const hash = (x: unknown) => typeof x === 'string' && /^[0-9a-f]{64}$/i.test(x);
function shape(loops: VfAccessSite['inner']) {
  if (!Array.isArray(loops) || !loops.every(t => Array.isArray(t) && t.length === 3 &&
    Number.isSafeInteger(t[0]) && integer(t[1], 1) && integer(t[2], 1))) return NaN;
  return loops.reduce((n, t) => n * t[2], 1);
}

export function validVfCapture(c: VfAccessCapture, dump: CannArtifactBundle['compilerDump'], cap: number) {
  const meta = dump?.lineTableSource, lines = dump?.irTextLines;
  if (!c || !lines || !meta || c.baselineBinarySha256 !== meta.profiledBinarySha256 || c.mlirSha256 !== meta.mlirSha256 ||
    ![c.baselineBinarySha256, c.mlirSha256, c.probeBinarySha256, c.readbackSha256].every(hash) ||
    !c.outputHashes || typeof c.outputHashes !== 'object' || Array.isArray(c.outputHashes) ||
    !Object.keys(c.outputHashes).length || !Object.values(c.outputHashes).every(hash) || !integer(c.blocks, 1) ||
    !Array.isArray(c.skipped) || !Array.isArray(c.sites) || !c.sites.some(s => s?.hits > 0)) return false;
  const scopes = new Map<number, number>();
  let scope = 0, indent = 0;
  for (const [i, line] of lines.entries()) {
    if (typeof line !== 'string') return false;
    if (line.trim() === 'pto.vecscope {') { scope = i+1; indent = line.indexOf('pto.'); }
    else if (scope && line.trim() === '}' && line.indexOf('}') === indent) { scopes.set(scope,i+1); scope = 0; }
  }
  const location = (s: {scope: number; line: number; op: string}) => s && scopes.has(s.scope) &&
    integer(s.line, s.scope + 1, scopes.get(s.scope)! - 1) && typeof s.op === 'string' && lines[s.line - 1].includes('pto.' + s.op + ' ');
  if (!c.skipped.every(s => location(s) && typeof s.reason === 'string')) return false;
  const seen = new Set<number>();
  return c.sites.every(s => {
    if (!location(s) || seen.has(s.line) || !['vlds', 'vldsx2', 'vsts', 'vsstb'].includes(s.op) ||
      !integer(s.width, 1, cap) || !integer(s.hits, 0) || !Array.isArray(s.groups) || !Array.isArray(s.samples)) return false;
    seen.add(s.line);
    const bursts = s.bursts ?? 1, stride = s.stride ?? 0;
    if (!integer(bursts, 1, 4095) || !integer(stride, bursts > 1 ? s.width : 0, cap)) return false;
    const inner = shape(s.inner), outer = shape(s.outer), end = cap - s.width - (bursts - 1) * stride;
    if (!Number.isSafeInteger(inner) || !Number.isSafeInteger(outer) || end < 0 ||
      !s.samples.every(row => Array.isArray(row) && row.length === inner && row.every(v => v === -1 || integer(v, 0, end)))) return false;
    const rows = s.samples.map(row => row.reduce((n, addr) => n + Number(addr >= 0), 0));
    if (rows.some(n => !n)) return false;
    const assigned = new Set<number>();
    let hits = 0;
    for (const g of s.groups) {
      if (!g || !integer(g.lane, 0, 1) || !Array.isArray(g.blocks) || !g.blocks.length ||
        !Array.isArray(g.iterations) || g.iterations.length !== outer ||
        !g.iterations.every(id => integer(id, -1, rows.length - 1))) return false;
      for (const b of g.blocks) {
        const key = b * 2 + g.lane;
        if (!integer(b, 0, c.blocks - 1) || assigned.has(key)) return false;
        assigned.add(key);
      }
      hits += g.blocks.length * g.iterations.reduce((n, id) => n + (rows[id] ?? 0), 0);
    }
    return hits === s.hits;
  });
}

export interface ByteSpan { lo: number; hi: number }
export function vfSpans(site: VfAccessSite, addresses: number[]): ByteSpan[] {
  const spans = addresses.filter(a => a >= 0).flatMap(a => Array.from({length: site.bursts ?? 1}, (_, i) => {
    const lo = a + i * (site.stride ?? 0);
    return {lo, hi: lo + site.width};
  })).sort((a, b) => a.lo - b.lo);
  const merged: ByteSpan[] = [];
  for (const span of spans) {
    const last = merged.at(-1);
    if (last && span.lo <= last.hi) last.hi = Math.max(last.hi, span.hi);
    else merged.push(span);
  }
  return merged;
}

export function loopLabel(loops: VfAccessSite['inner'], ordinal: number) {
  const coords = [];
  for (const [lo, step, count] of [...loops].reverse()) {
    coords.unshift(lo + (ordinal % count) * step);
    ordinal = Math.floor(ordinal / count);
  }
  return coords.length ? coords.join(', ') : '单次';
}
