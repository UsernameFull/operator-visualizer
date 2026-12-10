import { formatBandwidth, formatHeatPercent } from '../engine/WindowHeatmapAnalyzer';
import { formatKiB } from '../engine/MemoryLifetimeAnalyzer';
import type { ChannelHeatmapStat, UnitHeatmapStat } from '../types/pipeline';

export function HeatmapMetrics({ stat, pmu }: { stat: ChannelHeatmapStat | UnitHeatmapStat; pmu: boolean }) {
  const channel = 'dutyPct' in stat ? stat : null;
  const path = 'routeKey' in stat;
  if (pmu && path && channel && channel.dutyPct === null && channel.avgGBs === null &&
      channel.stallPct === null && channel.totalKiB === null) {
    return <div className="mt-1 pt-1 border-t text-[10px] text-slate-500">PMU · 路径指标未采集</div>;
  }
  const scope = path ? '路径' : '流水';
  const active = 'activePct' in stat ? stat.activePct : stat.dutyPct;
  const rows = [
    [pmu ? `实测 · ${scope}活跃率` : '窗口统计 · 活跃率', formatHeatPercent(active)],
    [pmu ? `实测 · ${scope}停顿` : '窗口统计 · 停顿', formatHeatPercent(stat.stallPct)],
  ];
  if (pmu && stat.waitPct != null) rows.push(['实测 · 流水等待占比', formatHeatPercent(stat.waitPct)]);
  if (channel && pmu) {
    rows.push([`实测 · ${scope}平均带宽`, formatBandwidth(channel.avgBandwidthMeasured ? channel.avgGBs : null)]);
  } else if (pmu && 'measuredGBs' in stat && stat.measuredGBs != null) {
    rows.push(['实测 · 流水平均带宽', formatBandwidth(stat.measuredGBs)]);
  }
  if (channel) rows.push([pmu ? `实测 · ${scope}搬运量` : '推算 · 搬运量',
    channel.totalKiB == null ? '未采集' : formatKiB(channel.totalKiB)]);
  rows.push(['推算 · 有效执行', formatHeatPercent(stat.execPct)]);
  if ('idlePct' in stat) rows.push(['推算 · 空闲', formatHeatPercent(stat.idlePct)]);
  if (channel) {
    if (!channel.avgBandwidthMeasured && channel.avgGBs !== null)
      rows.push(['推算 · 平均带宽', formatBandwidth(channel.avgGBs)]);
    rows.push(['推算 · 活跃期带宽', formatBandwidth(channel.activeGBs)],
      ['推算 · 带宽峰值占比', formatHeatPercent(channel.bwUtilPct)]);
  }
  if (!pmu) rows.push(['窗口指令数', String(stat.opCount)]);
  return <dl className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
    {rows.map(([label, value]) => <div key={label} className="flex justify-between gap-3">
      <dt className="text-slate-500 dark:text-slate-400 font-sans">{label}</dt>
      <dd className="font-semibold">{value}</dd>
    </div>)}
  </dl>;
}
