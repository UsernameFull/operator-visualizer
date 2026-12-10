import { transferBytes } from './DataLineageAnalyzer';
import { leadingStallSpan } from './ReplayProgress';
import { validFrequency } from './TimeDisplay';
import type { TimelineStore } from './TimelineStore';
import type { PmuCounters } from '../types/cann';
import type {
  BottleneckKind,
  BusHeatmapStat,
  BusRouteDef,
  ChannelHeatmapStat,
  PipelineEvent,
  PortHeatmapStat,
  UnitHeatmapStat,
  WindowHeatmapData,
} from '../types/pipeline';

type Interval = [number, number];
// For simulation windows, interval statistics are always computable, even for empty lanes.
type WindowStat<T> = { [K in keyof T]: NonNullable<T[K]> };

function mergeIntervalsLength(intervals: Interval[]): number {
  if (intervals.length === 0) return 0;
  intervals.sort((a, b) => a[0] - b[0]);
  let total = 0;
  let [curS, curE] = intervals[0];
  for (let i = 1; i < intervals.length; i++) {
    const [s, e] = intervals[i];
    if (s <= curE) {
      if (e > curE) curE = e;
    } else {
      total += Math.max(0, curE - curS);
      curS = s;
      curE = e;
    }
  }
  total += Math.max(0, curE - curS);
  return total;
}


export function laneActivityPercent(events: PipelineEvent[], start: number, end: number): number {
  if (end <= start) return 0;
  const intervals: Interval[] = [];
  for (const ev of events) {
    const lo = Math.max(start, ev.start), hi = Math.min(end, ev.end);
    if (hi > lo) intervals.push([lo, hi]);
  }
  return Math.round(1000 * mergeIntervalsLength(intervals) / (end - start)) / 10;
}

function computeUnitMetrics(
  id: string,
  label: string,
  trackIdx: number,
  events: PipelineEvent[],
  winStart: number,
  winEnd: number,
  isStepMode: boolean
): WindowStat<UnitHeatmapStat> {
  const span = Math.max(1e-6, winEnd - winStart);
  const stallIntervals: Interval[] = [];

  for (const ev of events) {
    const s = Math.max(winStart, ev.start);
    const e = Math.min(winEnd, ev.end);
    if (e <= s) continue;

    const stallSpan = leadingStallSpan(ev, isStepMode);
    if (stallSpan > 0) {
      const ss = Math.max(winStart, ev.start);
      const se = Math.min(winEnd, ev.start + stallSpan);
      if (se > ss) stallIntervals.push([ss, se]);
    }
  }

  const activePct = laneActivityPercent(events, winStart, winEnd);
  const stallPct = Math.min(activePct, Math.round(1000 * mergeIntervalsLength(stallIntervals) / span) / 10);
  const execPct = Number((activePct - stallPct).toFixed(1));
  const idlePct = Number((100 - activePct).toFixed(1));

  return {
    id,
    label,
    trackIdx,
    activePct,
    execPct,
    stallPct,
    idlePct,
    opCount: events.length,
    isBottleneck: false,
  };
}

function computeChannelMetrics(
  events: PipelineEvent[],
  peakGBs: number,
  getRoute: (ev: PipelineEvent) => BusRouteDef,
  freqGHz: number | undefined,
  winStart: number,
  winEnd: number,
  isStepMode: boolean
): {
  dutyPct: number;
  execPct: number;
  stallPct: number;
  avgGBs: number | null;
  activeGBs: number | null;
  bwUtilPct: number | null;
  heatPct: number;
  totalKiB: number | null;
  opCount: number;
} {
  const span = Math.max(1e-6, winEnd - winStart);
  const stallIntervals: Interval[] = [];

  const execIntervals: Interval[] = [];
  let bytes = 0;
  let knownBytes = true;

  for (const ev of events) {
    const s = Math.max(winStart, ev.start);
    const e = Math.min(winEnd, ev.end);
    if (e <= s) continue;

    const evDur = Math.max(1e-6, ev.end - ev.start);
    const stallSpan = leadingStallSpan(ev, isStepMode);
    const execStart = ev.start + stallSpan;

    if (stallSpan > 0) {
      const ss = Math.max(winStart, ev.start);
      const se = Math.min(winEnd, execStart);
      if (se > ss) stallIntervals.push([ss, se]);
    }

    const es = Math.max(winStart, execStart);
    const ee = Math.min(winEnd, ev.end);
    const clippedExec = Math.max(0, ee - es);
    const netEvDur = Math.max(1e-6, evDur - stallSpan);

    if (clippedExec > 0) {
      execIntervals.push([es, ee]);
      const payload = transferBytes(ev, getRoute(ev));
      if (payload === null) knownBytes = false;
      else bytes += payload * clippedExec / netEvDur;
    }
  }

  const dutyPct = laneActivityPercent(events, winStart, winEnd);
  const stallPct = Math.min(dutyPct, Math.round(1000 * mergeIntervalsLength(stallIntervals) / span) / 10);
  const execPct = Number((dutyPct - stallPct).toFixed(1));

  const timed = knownBytes && !isStepMode && validFrequency(freqGHz);
  const avgGBs = timed ? bytes * freqGHz / span : null;
  const execCycles = mergeIntervalsLength(execIntervals);
  const activeGBs = timed && execCycles > 0 ? bytes * freqGHz / execCycles : null;
  const bwUtilPct = avgGBs === null ? null : avgGBs / peakGBs * 100;
  const heatPct = Math.min(100, Math.max(dutyPct, bwUtilPct ?? 0));

  return {
    dutyPct,
    execPct,
    stallPct,
    avgGBs,
    activeGBs,
    bwUtilPct,
    heatPct,
    totalKiB: knownBytes ? bytes / 1024 : null,
    opCount: events.length,
  };
}

function validCounter(value: number | undefined, max = Infinity): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= max ? value : null;
}

export function formatHeatPercent(value: number | null | undefined): string {
  return value == null ? '未采集' : `${Number(value.toFixed(2))}%`;
}

export function formatBandwidth(gbs: number | null): string {
  if (gbs == null) return '未采集';
  if (gbs >= 1000) return `${(gbs / 1000).toFixed(2)} TB/s`;
  return `${Number(gbs.toFixed(2))} GB/s`;
}

export function formatBandwidthCompact(stat: ChannelHeatmapStat): string {
  if (stat.avgGBs == null) return '未采集';
  const value = stat.avgGBs >= 1000 ? `${(stat.avgGBs / 1000).toFixed(1)}T` : `${Number(stat.avgGBs.toFixed(1))}G`;
  return `${stat.avgBandwidthMeasured ? '' : '≈'}${value}`;
}

/**
 * Compute window-level utilization, stall breakdown, per-bus bandwidth & bottleneck diagnosis
 * over the active timeline window [winStart, winEnd] (either visible viewport or Shift-drag range).
 */
export function computeWindowHeatmap(
  store: TimelineStore,
  winStart: number,
  winEnd: number,
  windowSource: 'viewport' | 'range'
): WindowHeatmapData {
  // If running in On-Chip Board PMU mode (`msprof op`), drive chip heatmap directly from measured PMU counters!
  if (store.bundle.onChipPmu && (store.bundle.captureSource || !store.hasTimedWindow || store.addressLives)) {
    const pmu = store.bundle.onChipPmu;
    const metrics = new Map((pmu.pipeMetrics ?? []).map(m => [m.trackIdx, m]));
    const paths = new Map((pmu.pathMetrics ?? []).map(m => [m.routeKey, m]));
    const units = store.tracks.map((track, trackIdx): UnitHeatmapStat => {
      const row = metrics.get(trackIdx);
      const activePct = validCounter(row?.activePct, 100);
      const stallPct = validCounter(row?.stallPct, activePct ?? 100);
      return {
        id: track.id, label: `${track.group} ${track.pipe}`, trackIdx,
        activePct, stallPct, measuredGBs: validCounter(row?.realizedGBs),
        waitPct: validCounter(row?.waitPct, 100),
        execPct: activePct !== null && stallPct !== null ? activePct - stallPct : null,
        idlePct: activePct !== null ? 100 - activePct : null,
        opCount: store.trackEvents[trackIdx]?.length ?? 0, isBottleneck: false,
      };
    });
    type MeasuredUnit = UnitHeatmapStat & { activePct: number };
    const ranked = units.filter((u): u is MeasuredUnit => u.activePct !== null &&
      (store.tracks[u.trackIdx].pipe !== 'RF' || store.hardwareProfile.hasSimdRf))
      .sort((a, b) => b.activePct - a.activePct || a.trackIdx - b.trackIdx);
    const isMte = (u: UnitHeatmapStat) => store.tracks[u.trackIdx].pipe.startsWith('MTE');
    const leader = ranked[0]?.activePct > 0 ? ranked[0] : null;
    const tied = leader ? ranked.filter(u => u.activePct === leader.activePct) : [];
    for (const u of tied) u.isBottleneck = true;
    const peak = (u?: MeasuredUnit) => u ? {
      label: u.label, pct: u.activePct, trackIdx: u.trackIdx, stallPct: u.stallPct,
    } : null;

    function channel(trackIdx: number, peakGBs: number, row: PmuCounters | undefined, isPort: boolean): ChannelHeatmapStat {
      const dutyPct = validCounter(row?.activePct, 100);
      const stallPct = validCounter(row?.stallPct, dutyPct ?? 100);
      const measured = validCounter(row?.realizedGBs);
      const avgGBs = measured ?? (dutyPct === null ? null : peakGBs * dutyPct / 100);
      const bwUtilPct = avgGBs !== null && peakGBs > 0 ? Math.min(100, avgGBs / peakGBs * 100) : null;
      return {
        trackIdx, peakGBs, dutyPct, stallPct,
        waitPct: validCounter(row?.waitPct, 100),
        execPct: dutyPct !== null && stallPct !== null ? dutyPct - stallPct : null,
        avgGBs, avgBandwidthMeasured: measured !== null, bwUtilPct,
        activeGBs: avgGBs !== null && dutyPct !== null && dutyPct > 0 ? Math.min(peakGBs, avgGBs * 100 / dutyPct) : null,
        heatPct: Math.max(dutyPct ?? 0, bwUtilPct ?? 0),
        totalKiB: validCounter(row?.totalKiB), opCount: units[trackIdx].opCount, isBottleneck: isPort && units[trackIdx].isBottleneck,
      };
    }
    const busStats: Record<string, BusHeatmapStat> = {};
    for (const [key, route] of Object.entries(store.hardwareProfile.busRoutes)) {
      busStats[key] = {routeKey: key, name: route.name, ...channel(route.trackIdx, route.peakGBs, paths.get(key), false)};
    }
    const portStats: Record<string, PortHeatmapStat> = {};
    for (const port of store.hardwareProfile.portBadges) {
      portStats[port.id] = {portId: port.id, label: `${port.coreGroup} ${port.title}`,
        ...channel(port.trackIdx, port.peakGBs, metrics.get(port.trackIdx), true)};
    }

    const read = validCounter(pmu.gmReadGBs), write = validCounter(pmu.gmWriteGBs);
    const blockId = pmu.blockId ?? store.bundle.compilerDump?.memorySource?.blockId;
    const scope = blockId == null ? '全算子' : `Block ${blockId}`;
    const l2 = validCounter(pmu.l2CacheHitRatePct, 100);
    return {
      windowSource: 'pmu', totalCycles: validCounter(pmu.totalCycles),
      verdict: !leader || tied.length > 1 ? 'balanced' : isMte(leader) ? 'mte-bound' : 'compute-bound',
      verdictTitle: leader
        ? `PMU 实测 · ${leader.label}${tied.length > 1 ? ' 等流水并列最高' : ' 活跃度最高'}${l2 === null ? '' : ` · L2 命中 ${formatHeatPercent(l2)}`}`
        : ranked.length ? 'PMU 实测 · 流水活跃度均为 0%' : 'PMU · 未采集流水活跃度',
      verdictDetail: leader
        ? `按${scope}已采集的流水活跃度排名：${tied.map(u => u.label).join('、')} ${formatHeatPercent(leader.activePct)}${l2 === null ? '' : `；L2 命中率 ${formatHeatPercent(l2)}`}`
        : '缺少可定位的活跃流水',
      bottleneckTarget: leader ? {label: leader.label, trackIdx: leader.trackIdx,
        pct: leader.activePct, kind: isMte(leader) ? 'mte' : 'compute'} : null,
      aggregateGmGBs: read !== null && write !== null ? read + write : null,
      peakCompute: peak(ranked.find(u => !isMte(u))), peakMte: peak(ranked.find(isMte)),
      computeStats: {Cube: units[3], FixPipe: units[4], Vec0: units[7], Vec1: units[12]},
      scalarStat: units[0], portStats, busStats,
    };
  }

  const s0 = Math.max(0, Math.min(winStart, winEnd));
  const e0 = Math.min(store.maxTime, Math.max(winStart, winEnd));
  const safeEnd = Math.max(s0 + 1e-4, e0);
  const isStepMode = store.mode === 'step';

  // 1. Compute units (Cube, FixPipe, Vec0, Vec1)
  const computeStats = {} as Record<'Cube' | 'FixPipe' | 'Vec0' | 'Vec1', WindowStat<UnitHeatmapStat>>;
  for (const card of Object.values(store.hardwareProfile.computeCards)) {
    const vis = store.queryTrackVisible(card.trackIdx, s0, safeEnd);
    computeStats[card.id] = computeUnitMetrics(
      card.id,
      card.id === 'Vec0' ? 'AIV-0 Vector' : card.id === 'Vec1' ? 'AIV-1 Vector' : card.title,
      card.trackIdx,
      vis,
      s0,
      safeEnd,
      isStepMode
    );
  }

  // Scalar subunit (track 0)
  const scalarVis = store.queryTrackVisible(0, s0, safeEnd);
  const scalarStat = computeUnitMetrics('Scalar', 'AIC Scalar', 0, scalarVis, s0, safeEnd, isStepMode);

  // 2. Bus routes
  const busStats: Record<string, BusHeatmapStat> = {};
  for (const [rk, route] of Object.entries(store.hardwareProfile.busRoutes)) {
    const trackVis = store.queryTrackVisible(route.trackIdx, s0, safeEnd);
    const matching = trackVis.filter((ev) => (ev.routes ?? []).includes(rk));
    const m = computeChannelMetrics(
      matching,
      route.peakGBs,
      () => route,
      store.bundle.freqGHz,
      s0,
      safeEnd,
      isStepMode
    );
    busStats[rk] = {
      routeKey: rk,
      name: route.name,
      trackIdx: route.trackIdx,
      peakGBs: route.peakGBs,
      ...m,
      isBottleneck: false,
    };
  }

  // 3. MTE2 / MTE3 Port Badges
  const portStats: Record<string, PortHeatmapStat & { dutyPct: number; stallPct: number }> = {};
  for (const port of store.hardwareProfile.portBadges) {
    const trackVis = store.queryTrackVisible(port.trackIdx, s0, safeEnd);
    const matching = trackVis.filter(ev => ev.routes?.some(rk => port.routes.includes(rk)));
    const m = computeChannelMetrics(
      matching,
      port.peakGBs,
      ev => store.hardwareProfile.busRoutes[ev.routes!.find(key => port.routes.includes(key))!],
      store.bundle.freqGHz,
      s0,
      safeEnd,
      isStepMode
    );
    portStats[port.id] = {
      portId: port.id,
      label: `${port.coreGroup} ${port.title}`,
      trackIdx: port.trackIdx,
      peakGBs: port.peakGBs,
      ...m,
      isBottleneck: false,
    };
  }

  // Also include AIC MTE1 combined stats for MTE-bound comparison
  const mte1Vis = store.queryTrackVisible(2, s0, safeEnd);
  const mte1Metric = computeUnitMetrics('aic_mte1', 'AIC MTE1', 2, mte1Vis, s0, safeEnd, isStepMode);

  // 4. Identify peak Compute, peak MTE, peak Stall, and aggregate GM/HBM bandwidth
  const scalarUnits = [scalarStat, ...[5, 10].map(idx =>
    computeUnitMetrics(store.tracks[idx].id, `${store.tracks[idx].group} Scalar`, idx,
      store.queryTrackVisible(idx, s0, safeEnd), s0, safeEnd, isStepMode))];
  const computeList = [...Object.values(computeStats), ...scalarUnits];
  const topCompute = computeList.reduce((best, cur) =>
    cur.activePct > best.activePct ? cur : best
  );

  const mteCandidates = [
    ...Object.values(portStats).map(p => {
      const lane = computeUnitMetrics(p.portId, p.label, p.trackIdx,
        store.queryTrackVisible(p.trackIdx, s0, safeEnd), s0, safeEnd, isStepMode);
      return { id: p.portId, label: p.label, pct: lane.activePct, stallPct: lane.stallPct, trackIdx: p.trackIdx, isPort: true };
    }),
    {
      id: 'aic_mte1',
      label: 'AIC MTE1',
      pct: mte1Metric.activePct,
      stallPct: mte1Metric.stallPct,
      trackIdx: 2,
      isPort: false,
    },
  ];
  const topMte = mteCandidates.reduce((best, cur) => (cur.pct > best.pct ? cur : best));

  const stallCandidates = [
    ...computeList.map((u) => ({ label: u.label, pct: u.stallPct, trackIdx: u.trackIdx })),
    ...mteCandidates.map((m) => ({ label: m.label, pct: m.stallPct, trackIdx: m.trackIdx })),
  ];
  const topStall = stallCandidates.reduce((best, cur) => (cur.pct > best.pct ? cur : best));

  // Aggregate GM/HBM realized bandwidth (all external GM crossings)
  const gmRouteKeys = ['gm_to_l1_a', 'gm_to_l1_b', 'fixp_to_gm', 'gm_to_ub0', 'ub0_to_gm', 'gm_to_ub1', 'ub1_to_gm'];
  const gmRoutes = gmRouteKeys.map(key => busStats[key]).filter(Boolean);
  const aggregateGmGBs = gmRoutes.some(route => route.avgGBs === null)
    ? null : gmRoutes.reduce((sum, route) => sum + route.avgGBs!, 0);

  // Mark top bottleneck flags on cards/ports/buses
  const maxHeatBus = Object.values(busStats).reduce((best, cur) =>
    cur.heatPct > best.heatPct ? cur : best
  );
  if (maxHeatBus.heatPct >= 45) {
    busStats[maxHeatBus.routeKey].isBottleneck = true;
  }

  // Classify window bottleneck
  let verdict: BottleneckKind = 'balanced';
  let verdictTitle = '计算 / 访存均衡';
  let verdictDetail = `Cube 与 MTE 流水重叠充分，当前窗口无明显单点拥塞`;
  let bottleneckTarget: WindowHeatmapData['bottleneckTarget'] = {
    label: topCompute.label,
    trackIdx: topCompute.trackIdx,
    pct: topCompute.activePct,
    kind: 'compute',
  };

  if (topStall.pct >= 14) {
    verdict = 'stall-bound';
    verdictTitle = '同步 / 拥塞受限 (Stall-bound)';
    verdictDetail = `${topStall.label} 停顿占比达 ${topStall.pct}%，上游依赖或 HBM 抖动引发流水气泡`;
    bottleneckTarget = {
      label: topStall.label,
      trackIdx: topStall.trackIdx,
      pct: topStall.pct,
      kind: 'stall',
    };
  } else if (topMte.pct >= topCompute.activePct + 8 && topMte.pct >= 42) {
    verdict = 'mte-bound';
    verdictTitle = 'MTE 带宽受限 (Memory-bound)';
    verdictDetail = `${topMte.label} 占空比 ${topMte.pct}% 高于计算单元 (${topCompute.label} ${topCompute.activePct}%)`;
    bottleneckTarget = {
      label: topMte.label,
      trackIdx: topMte.trackIdx,
      pct: topMte.pct,
      kind: 'mte',
    };
    if (topMte.isPort && portStats[topMte.id]) {
      portStats[topMte.id].isBottleneck = true;
    }
  } else if (topCompute.activePct >= topMte.pct + 6 && topCompute.activePct >= 48) {
    verdict = 'compute-bound';
    verdictTitle = 'Compute-bound · 计算受限';
    verdictDetail = `${topCompute.label} 利用率 ${topCompute.activePct}% 主导窗口吞吐，访存隐藏良好`;
    bottleneckTarget = {
      label: topCompute.label,
      trackIdx: topCompute.trackIdx,
      pct: topCompute.activePct,
      kind: 'compute',
    };
    topCompute.isBottleneck = true;
  } else if (topCompute.activePct >= 45 || topMte.pct >= 45) {
    verdict = 'balanced';
    verdictTitle = '计算 / 访存均衡';
    verdictDetail = `${topCompute.label} ${topCompute.activePct}% 与 ${topMte.label} ${topMte.pct}% 双缓冲重叠紧凑`;
    if (topCompute.activePct >= topMte.pct) {
      topCompute.isBottleneck = true;
    } else if (topMte.isPort && portStats[topMte.id]) {
      portStats[topMte.id].isBottleneck = true;
    }
  } else {
    verdict = 'balanced';
    verdictTitle = '低负载 / 过渡区';
    verdictDetail = '当前窗口的计算与搬运占空比均偏低';
    bottleneckTarget = null;
  }

  return {
    winStart: s0,
    winEnd: safeEnd,
    windowSource,
    verdict,
    verdictTitle,
    verdictDetail,
    bottleneckTarget,
    aggregateGmGBs,
    peakCompute: {
      label: topCompute.label,
      pct: topCompute.activePct,
      stallPct: topCompute.stallPct,
      trackIdx: topCompute.trackIdx,
    },
    peakMte: {
      label: topMte.label,
      pct: topMte.pct,
      stallPct: topMte.stallPct,
      trackIdx: topMte.trackIdx,
    },
    computeStats,
    scalarStat,
    portStats,
    busStats,
  };
}
