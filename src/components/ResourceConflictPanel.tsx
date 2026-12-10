import { useState } from 'react';
import type { CannOnChipPmuSummary } from '../types/cann';

const WAIT = [
  ['Cube', 'aic_cube_wait_ratio'], ['Vector', 'aiv_vec_wait_ratio'], ['MTE1', 'aic_mte1_wait_ratio'],
  ['MTE2', 'aic_mte2_wait_ratio', 'aiv_mte2_wait_ratio'], ['MTE3', 'aic_mte3_wait_ratio', 'aiv_mte3_wait_ratio'],
];
const CONFLICT = [
  ['Vector 总冲突', 'aiv_vec_total_cflt_ratio'], ['Bank Group', 'aiv_vec_bankgroup_cflt_ratio'],
  ['Bank', 'aiv_vec_bank_cflt_ratio'], ['Vector 资源', 'aiv_vec_resc_cflt_ratio'],
  ['Vector / MTE', 'aiv_vec_mte_cflt_ratio'],
];

export function ResourceConflictPanel({pmu}: {pmu?: CannOnChipPmuSummary}) {
  const blocks = pmu?.resourceConflict;
  const ids = Object.keys(blocks ?? {}).sort((a, b) => Number(a) - Number(b));
  const [selected, setSelected] = useState(String(pmu?.blockId ?? 0));
  const block = ids.includes(selected) ? selected : ids[0];
  if (!blocks || !block) return <p className="p-3 text-xs text-slate-500">此数据包未采集 PMU 等待与冲突比例。</p>;
  const samples = blocks[block];
  const cores = Object.keys(samples);
  return <section aria-label="PMU 等待与冲突" className="flex-1 min-h-0 overflow-auto p-3 space-y-4 text-xs">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="font-semibold">等待与冲突 · 真机 PMU</h2>
      <select aria-label="PMU 统计 Block" value={block} onChange={e => setSelected(e.target.value)}
        className="rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-1 py-0.5 font-mono">
        {ids.map(id => <option key={id} value={id}>Block {id}</option>)}
      </select>
    </div>
    {[{title: '流水线等待占比', metrics: WAIT}, {title: 'Vector 资源冲突占比', metrics: CONFLICT}].map(({title, metrics}) =>
      <table key={title} className="w-full text-right text-[11px] tabular-nums">
        <caption className="pb-1 text-left font-semibold">{title}</caption>
        <thead className="text-slate-500"><tr><th scope="col" className="text-left">指标</th>
          {cores.map(core => <th scope="col" key={core}>{core}</th>)}</tr></thead>
        <tbody>{metrics.map(([label, ...keys]) => <tr key={label} className="border-t border-slate-200 dark:border-slate-800">
          <th scope="row" className="py-1 text-left font-normal">{label}</th>
          {cores.map(core => {
            const key = keys.find(k => Object.hasOwn(samples[core], k));
            const ratio = key ? samples[core][key] : undefined;
            return <td key={core} title={key} className="font-mono">{typeof ratio === 'number' && Number.isFinite(ratio) && ratio >= 0 && ratio <= 1
              ? `${(100 * ratio).toFixed(2)}%` : '—'}</td>;
          })}
        </tr>)}</tbody>
      </table>)}
    <p className="text-[10.5px] text-slate-500">ResourceConflictRatio.csv · 按子核统计。— 表示无数据。</p>
  </section>;
}
