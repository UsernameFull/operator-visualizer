import { memo, useMemo, useState } from 'react';
import { MEM_MODULES, UB_ACCESS_COLORS, streamColor } from '../data/chipGeometry';
import { loopLabel, vfSpans } from '../engine/VfAccessCapture';
import type { CannStaticBufferPlan, VfAccessCapture, VfAccessSite } from '../types/cann';
import type { PipelineEvent, StreamType } from '../types/pipeline';

type Props = {
  capture: VfAccessCapture;
  plan: CannStaticBufferPlan[];
  capacity: number;
  initialScope?: number;
  initialLane?: number;
  events: PipelineEvent[];
};

const selectStyle = 'rounded border border-slate-300 bg-white px-1 py-0.5 dark:border-slate-700 dark:bg-slate-900';
const fmt = (n: number) => n.toLocaleString();
const direction = (s: VfAccessSite): 'read' | 'write' => s.op.startsWith('vld') ? 'read' : 'write';

export const VfAccessMap = memo(function VfAccessMap({capture, plan, capacity, initialScope, initialLane, events}: Props) {
  const blocks = useMemo(() => [...new Set(capture.sites.flatMap(s => s.groups.flatMap(g => g.blocks)))].sort((a,b) => a-b), [capture]);
  const [block, setBlock] = useState(blocks[0]);
  const [bank, setBank] = useState(initialLane ?? 0);
  const [scopeId, setScope] = useState(initialScope);
  const [siteId, setSite] = useState(0);
  const [outer, setOuter] = useState(0);
  const [inner, setInner] = useState(-1);
  const lanes = [...new Set(capture.sites.flatMap(s => s.groups.filter(g => g.blocks.includes(block)).map(g => g.lane)))].sort();
  const lane = lanes.includes(bank) ? bank : lanes[0];
  const observed = capture.sites.flatMap(site => {
    const group = site.groups.find(g => g.lane === lane && g.blocks.includes(block));
    return group ? [{site, group}] : [];
  });
  const scopes = [...new Set(observed.map(r => r.site.scope))];
  const scope = scopeId !== undefined && scopes.includes(scopeId) ? scopeId : scopes[0];
  const members = observed.filter(r => r.site.scope === scope);
  const iters = [...new Set(members.flatMap(r => r.group.iterations.flatMap((id, i) => id < 0 ? [] : [i])))].sort((a,b) => a-b);
  const iter = iters.includes(outer) ? outer : iters[0];
  const sites = members.filter(r => r.group.iterations[iter] >= 0);
  const selected = sites.find(r => r.site.line === siteId);
  const active = selected ? [selected] : sites;
  const samples = selected?.site.samples[selected.group.iterations[iter]] ?? [];
  const mem = 'UB' + lane;
  const names = useMemo(() => {
    const map = new Map<string, Set<StreamType>>();
    for (const ev of events) for (const a of ev.vfOperands ?? []) {
      if (a.mem !== mem) continue;
      const key = a.direction + '/' + a.buffer.replace(/\[\d+\]$/, '');
      if (!map.has(key)) map.set(key, new Set());
      map.get(key)!.add(a.stream);
    }
    return map;
  }, [events, mem]);
  const rows = plan.filter(r => r.mem === mem);
  const data = active.map(({site,group}) => {
    const sample = site.samples[group.iterations[iter]];
    const accesses = selected && sample[inner] >= 0 ? [sample[inner]] : sample.filter(a => a >= 0);
    const spans = vfSpans(site, accesses);
    const allocations = rows.filter(r => spans.some(s => s.lo < (r.offsetKiB+r.sizeKiB)*1024 && s.hi > r.offsetKiB*1024));
    const labels = allocations.map(r => r.bufId.slice(mem.length+1));
    const dir = direction(site);
    const colors = new Set(labels.flatMap(n => [...(names.get(dir + '/' + n.replace(/\[\d+\]$/, '')) ?? [])]));
    const color = streamColor(colors.size === 1 ? [...colors][0] : 'Unknown').hex;
    return {site, accesses, spans, allocations, labels, dir, color};
  });
  const {cols, rows: gridRows} = MEM_MODULES[mem];
  const cellBytes = capacity / (cols * gridRows);
  return <div className="flex-1 min-h-0 overflow-auto px-4 py-3 text-xs bg-white dark:bg-slate-900" aria-label="VF 访存实采图">
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
      <strong>VF 内部 UB 读写</strong>
      <span className="text-slate-500">独立诊断运行 · 起点由真机读回，宽度与步长取自指令。内部访问无逐条时间戳。</span>
    </div>
    <div className="my-2 flex flex-wrap gap-2 items-center">
      <label>Block <select aria-label="实采 block" className={selectStyle} value={block} onChange={e => setBlock(+e.target.value)}>
        {blocks.map(b => <option key={b}>{b}</option>)}
      </select></label>
      <label>子核 <select aria-label="实采 UB" className={selectStyle} value={lane} onChange={e => setBank(+e.target.value)}>
        {lanes.map(l => <option key={l} value={l}>AIV-{l} · UB{l}</option>)}
      </select></label>
      <label>VF <select aria-label="VF 源码范围" className={selectStyle} value={scope} onChange={e => { setScope(+e.target.value); setSite(0); setInner(-1); }}>
        {scopes.map(n => <option key={n} value={n}>IR L{n}</option>)}
      </select></label>
      <label>外层迭代 <select aria-label="VF 外层迭代" className={selectStyle} value={iter} onChange={e => setOuter(+e.target.value)}>
        {iters.map(i => <option key={i} value={i}>{loopLabel(members[0].site.outer, i)}</option>)}
      </select></label>
      <label>指令 <select aria-label="VF 内部指令" className={selectStyle} value={selected?.site.line ?? 0} onChange={e => { setSite(+e.target.value); setInner(-1); }}>
        <option value={0}>全部</option>{sites.map(({site}) => <option key={site.line} value={site.line}>{site.op.toUpperCase()} · L{site.line}</option>)}
      </select></label>
      {selected && <label>内层迭代 <select aria-label="VF 内层迭代" className={selectStyle} value={samples[inner] >= 0 ? inner : -1} onChange={e => setInner(+e.target.value)}>
        <option value={-1}>全部</option>{samples.map((a,i) => a >= 0 && <option key={i} value={i}>{loopLabel(selected.site.inner, i)}</option>)}
      </select></label>}
    </div>
    <div className="mb-2 flex flex-wrap gap-x-6 gap-y-2">
      {(['read', 'write'] as const).map(dir => {
        const entries = data.filter(r => r.dir === dir);
        if (!entries.length) return null;
        const label = mem + (dir === 'read' ? ' 读取范围' : ' 写入范围');
        return <figure className="min-w-40 max-w-96 flex-1" key={dir}>
          <figcaption className="mb-1 flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{background:UB_ACCESS_COLORS[dir]}}/>
            {label}<span className="text-slate-500">· 每格 {fmt(cellBytes)} B</span></figcaption>
          <svg role="img" aria-label={label} viewBox={`0 0 ${cols*10} ${gridRows*7}`} className="w-full">
            {Array.from({length:cols*gridRows}, (_, i) => <rect key={i} x={(i%cols)*10} y={Math.floor(i/cols)*7} width={9} height={6}
              rx={0.8} className="fill-slate-100 dark:fill-slate-800"/>)}
            {entries.flatMap(({site,spans,color,labels}) => spans.flatMap(({lo,hi}) => {
              const cells = [];
              for (let i=Math.floor(lo/cellBytes); i<Math.ceil(hi/cellBytes); i++) {
                const start = Math.max(lo, i*cellBytes), end = Math.min(hi,(i+1)*cellBytes);
                cells.push(<rect key={site.line+'-'+start} x={(i%cols)*10+(start/cellBytes-i)*9} y={Math.floor(i/cols)*7}
                  width={(end-start)/cellBytes*9} height={6} fill={color}>
                  <title>{labels.join(' / ') || mem} · L{site.line} · [{start}, {end}) B</title>
                </rect>);
              }
              return cells;
            }))}
          </svg>
        </figure>;
      })}
    </div>
    {data.map(({site, accesses, spans, allocations, labels, dir, color}) => {
      const first = spans[0].lo, last = spans[spans.length-1].hi;
      const label = dir === 'read' ? '读' : '写';
      const zoom = selected && allocations.length > 0;
      const lo = zoom ? Math.min(first, ...allocations.map(r => r.offsetKiB*1024)) : 0;
      const hi = zoom ? Math.max(last, ...allocations.map(r => (r.offsetKiB+r.sizeKiB)*1024)) : capacity;
      return <div key={site.line} className="border-t border-slate-200 py-1.5 dark:border-slate-700">
        <div className="flex flex-wrap items-center gap-x-2 text-[11px]">
          <span aria-hidden="true" className="w-2 h-2 rounded-full" style={{background:UB_ACCESS_COLORS[dir]}} />
          <strong>{label} {labels.join(' / ') || mem}</strong>
          <button type="button" className="font-mono underline decoration-dotted" onClick={() => { setSite(site.line); setInner(-1); }}>{site.op.toUpperCase()} · L{site.line}</button>
          <span>{fmt(accesses.length)} 次 · 每次 {site.bursts ? site.bursts + ' × ' : ''}{site.width} B{site.stride ? ' · 步长 ' + fmt(site.stride) + ' B' : ''}</span>
          {accesses.length === 1 && <span>起点 {fmt(first)} B</span>}
        </div>
        <svg role="img" aria-label={mem + ' ' + label + ' · ' + spans.length + ' 个地址范围'} viewBox={'0 0 ' + (hi-lo) + ' 12'} preserveAspectRatio="none"
          className="my-1 block w-full h-3 rounded-sm bg-slate-100 dark:bg-slate-800">
          {spans.map(s => <rect key={s.lo} x={s.lo-lo} y={0} height={12} width={s.hi-s.lo} fill={color}>
            <title>{mem} · {label} [{s.lo}, {s.hi}) B</title>
          </rect>)}
        </svg>
        {selected && <div className="flex justify-between text-[10px] text-slate-500"><span>{mem} + {fmt(lo)} B</span><span>{fmt(hi)} B</span></div>}
      </div>;
    })}
    {!selected && <span className="text-[10px] text-slate-500">{mem} · 0 至 {fmt(capacity)} B</span>}
    {capture.skipped.length > 0 && <div className="text-slate-500">未采到的站点：{capture.skipped.map(s => s.op + ' L' + s.line).join('、')}</div>}
  </div>;
});
