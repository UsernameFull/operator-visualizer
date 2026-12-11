import type { CannArtifactBundle } from '../types/cann';
import { AlertTriangle, ArrowUpDown, ChevronDown, ChevronUp } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { combinedMemoryPeaks, formatKiB } from '../engine/MemoryLifetimeAnalyzer';
import {
  MemoryLifetimeRenderer,
  type MemoryRenderOptions,
} from '../engine/MemoryLifetimeRenderer';
import type { TimelineStore } from '../engine/TimelineStore';
import type { TimeDisplay } from '../engine/TimeDisplay';
import type { ViewportController } from '../engine/ViewportController';
import type {
  MemoryBufferDataset,
  MemoryColorMode,
  MemoryHit,
  MemoryPanelMode,
  MemoryPlanMode,
  MemoryViewerBufferId,
  PipelineEvent,
  WatermarkBufferId,
} from '../types/pipeline';

export type MemoryBufferSelection = MemoryViewerBufferId | 'ALL';

function MemoryPortActivity({ wave }: {wave: NonNullable<CannArtifactBundle['memoryWave']>}) {
  const [windowIndex, setWindowIndex] = useState(0);
  const last = Math.ceil(wave.endCycle / wave.binCycles) - 1;
  const index = Math.min(windowIndex, last);
  const begin = index * wave.binCycles;
  const end = Math.min(begin + wave.binCycles, wave.endCycle);
  return <section className="mb-5 max-w-4xl" aria-label="仿真内存端口活动">
    <h3 className="mb-2 font-semibold">CAModel 内存端口活动 · {wave.file}</h3>
    <div className="grid grid-cols-[5rem_1fr_7rem] gap-x-3 gap-y-1 items-center">
      {wave.ports.map(port => <div key={port.name} className="contents">
        <span>{port.name}</span>
        <svg className="w-full h-5 bg-slate-100 dark:bg-slate-800" viewBox={`0 0 ${last + 1} 100`} preserveAspectRatio="none" aria-hidden="true">
          <path fill="currentColor" className="text-teal-600" d={port.active.map((n,i) =>
            `M${i},100v-${100 * n / Math.min(wave.binCycles, wave.endCycle - i * wave.binCycles)}h1V100Z`).join(' ')} />
          <rect x={index} y="0" width="1" height="100" fill="currentColor" />
        </svg>
        <span className="tabular-nums">{port.active[index]} / {end - begin} 周期活跃</span>
      </div>)}
    </div>
    <label className="flex items-center gap-3 mt-2 tabular-nums">仿真周期 {begin} 至 {end - 1}
      <input className="flex-1" aria-label="仿真内存窗口" type="range" min="0" max={last}
        value={index} onChange={e => setWindowIndex(Number(e.target.value))} />
    </label>
  </section>;
}

interface MemoryLifetimePanelProps {
  store: TimelineStore;
  timeDisplay: TimeDisplay;
  vp: ViewportController;
  dataRevision: number;
  fullMode: boolean;
  panelMode: MemoryPanelMode;
  lifetimeVisible: boolean;
  onPanelModeChange: (next: MemoryPanelMode) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  selectedBuffer: MemoryBufferSelection;
  onSelectBuffer: (buf: MemoryBufferSelection) => void;
  planMode: MemoryPlanMode;
  onPlanModeChange: (plan: MemoryPlanMode) => void;
  selectedEvent: PipelineEvent | null;
  selectedBufId: string | null;
  onSelectEvent: (ev: PipelineEvent | null, jumpPlayhead?: boolean) => void;
  onSelectBufFilter: (bufId: string | null) => void;
  onFocusRange: (tStart: number, tEnd: number) => void;
  onPanByPx: (dxPx: number) => void;
  onZoomWheel: (deltaY: number, anchorX: number) => void;
  onHoverHit: (hit: MemoryHit | null, clientX: number, clientY: number) => void;
  onJumpPlayhead: (t: number) => void;
  rendererTriggerRef: React.MutableRefObject<(() => void) | null>;
  // Shared Total Occupancy Curve refs & state
  counterContainerRef: React.MutableRefObject<HTMLDivElement | null>;
  canvasCounterRef: React.MutableRefObject<HTMLCanvasElement | null>;
  canvasCounterAxisRef: React.MutableRefObject<HTMLCanvasElement | null>;
  watermarkVis: Record<WatermarkBufferId, boolean>;
  watermarkValRefs: React.MutableRefObject<Record<WatermarkBufferId, HTMLSpanElement | null>>;
  onToggleWatermark: (id: WatermarkBufferId) => void;
}

const BUFFER_TABS: { id: MemoryViewerBufferId; label: string; cap: string }[] = [
  { id: 'L1', label: 'L1', cap: '512K' },
  { id: 'UB0', label: 'UB0', cap: '256K' },
  { id: 'UB1', label: 'UB1', cap: '256K' },
];

export function MemoryLifetimePanel({
  store,
  timeDisplay,
  vp,
  dataRevision,
  fullMode,
  panelMode,
  lifetimeVisible: layoutShowsLifetime,
  onPanelModeChange,
  collapsed,
  onToggleCollapse,
  selectedBuffer,
  onSelectBuffer,
  planMode,
  onPlanModeChange,
  selectedEvent,
  selectedBufId,
  onSelectEvent,
  onSelectBufFilter,
  onFocusRange,
  onPanByPx,
  onZoomWheel,
  onHoverHit,
  onJumpPlayhead,
  rendererTriggerRef,
  counterContainerRef,
  canvasCounterRef,
  canvasCounterAxisRef,
  watermarkVis,
  watermarkValRefs,
  onToggleWatermark,
}: MemoryLifetimePanelProps) {
  const plotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const axisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const plotContainerRef = useRef<HTMLDivElement | null>(null);
  const memRendererRef = useRef<MemoryLifetimeRenderer | null>(null);

  const [showHardware, setShowHardware] = useState(false);
  const hasAddressPlan = Boolean(store.bundle.compilerDump?.memoryPlan?.length);
  const hardwareVisible = Boolean(fullMode && store.bundle.onChipPmu?.memoryBandwidth?.length && (showHardware || !hasAddressPlan));
  const lifetimeVisible = layoutShowsLifetime && !hardwareVisible;
  const [colorMode, setColorMode] = useState<MemoryColorMode>('stream');
  const [showHoles, setShowHoles] = useState<boolean>(true);
  const [showSpills, setShowSpills] = useState<boolean>(true);
  const [showPhases, setShowPhases] = useState<boolean>(true);
  const [showWatermarkLine, setShowWatermarkLine] = useState<boolean>(true);
  const [selectedAllocId, setSelectedAllocId] = useState<string | null>(null);
  const hoveredHitRef = useRef<MemoryHit | null>(null);
  useEffect(() => {
    hoveredHitRef.current = null;
    setSelectedAllocId(null);
    setShowHardware(false);
  }, [dataRevision]);

  const allDatasets = useMemo(
    () => store.getMemoryDatasets(planMode),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [store, planMode, store.mode, store.events, dataRevision]
  );

  const bufferTabs = store.bundle.compilerDump?.operandAddresses ? [...BUFFER_TABS, ...(['L0A', 'L0B', 'L0C'] as const).map(id => ({id, label: id}))] : BUFFER_TABS;
  const activeDatasets: MemoryBufferDataset[] = useMemo(() => {
    if (selectedBuffer === 'ALL') {
      return store.bundle.compilerDump?.operandAddresses ? Object.values(allDatasets) : [allDatasets.L1, allDatasets.UB0, allDatasets.UB1];
    }
    return [allDatasets[selectedBuffer]];
  }, [allDatasets, selectedBuffer]);

  const measuredPeak = selectedBuffer === 'ALL' ? undefined : store.bundle.onChipPmu?.peakBufferKiB?.[selectedBuffer];

  // Aggregate summary stats for left diagnostic readout
  const summaryStats = useMemo(() => {
    if (activeDatasets.length === 1) {
      return activeDatasets[0].stats;
    }
    const totalCap = activeDatasets.reduce((s, d) => s + d.stats.capKiB, 0);
    const peaks = combinedMemoryPeaks(activeDatasets);
    const totalConflicts = activeDatasets.reduce((s, d) => s + d.stats.conflictCount, 0);
    const totalSpills = activeDatasets.reduce((s, d) => s + d.stats.spillCount, 0);
    const totalSpillKiB =
      Math.round(activeDatasets.reduce((s, d) => s + d.stats.totalSpillKiB, 0) * 10) / 10;
    const gaps = activeDatasets
      .map((d) => d.stats.minReuseGap)
      .filter((v): v is number => v !== null);
    const avgGaps = activeDatasets.flatMap(d => d.allocations.flatMap(a => a.reuseGap === null ? [] : [a.reuseGap]));
    return {
      capKiB: totalCap,
      ...peaks,
      peakWatermarkPct: Math.min(100, Math.round(100 * peaks.peakWatermarkKiB / totalCap)),
      conflictCount: totalConflicts,
      spillCount: totalSpills,
      totalSpillKiB,
      avgReuseGap:
        avgGaps.length > 0
          ? Math.round((avgGaps.reduce((a, b) => a + b, 0) / avgGaps.length) * 10) / 10
          : null,
      minReuseGap: gaps.length > 0 ? Math.min(...gaps) : null,
      tensorCount: activeDatasets.reduce((s, d) => s + d.stats.tensorCount, 0),
    };
  }, [activeDatasets]);

  // Keep render options in ref so rAF redraws stay zero-overhead
  const renderOptsRef = useRef<MemoryRenderOptions>({
    datasets: activeDatasets,
    colorMode,
    showHoles,
    showSpills,
    showPhases,
    showWatermarkLine,
    hoveredHit: null,
    selectedAllocId,
    unit: store.unit,
    formatTime: timeDisplay.format,
  });

  renderOptsRef.current = {
    datasets: activeDatasets,
    colorMode,
    showHoles,
    showSpills,
    showPhases,
    showWatermarkLine,
    hoveredHit: hoveredHitRef.current,
    selectedAllocId,
    unit: store.unit,
    formatTime: timeDisplay.format,
  };

  // Bootstrap Address × Time renderer & ResizeObserver
  useEffect(() => {
    const plotCanvas = plotCanvasRef.current;
    const axisCanvas = axisCanvasRef.current;
    const container = plotContainerRef.current;
    if (!lifetimeVisible || !plotCanvas || !container) return;

    const memRenderer = new MemoryLifetimeRenderer(plotCanvas, axisCanvas, vp);
    memRendererRef.current = memRenderer;

    const triggerRender = () => {
      memRenderer.render(renderOptsRef.current);
    };
    rendererTriggerRef.current = triggerRender;

    const ro = new ResizeObserver(() => {
      memRenderer.syncSize();
      triggerRender();
    });
    ro.observe(container);
    triggerRender();

    return () => {
      ro.disconnect();
      rendererTriggerRef.current = null;
      memRendererRef.current = null;
    };
  }, [vp, rendererTriggerRef, lifetimeVisible]);

  // Trigger redraw whenever React options, mode, or datasets change
  useEffect(() => {
    if (lifetimeVisible) {
      memRendererRef.current?.syncSize();
      memRendererRef.current?.render(renderOptsRef.current);
    }
  }, [
    lifetimeVisible,
    timeDisplay,
    activeDatasets,
    colorMode,
    showHoles,
    showSpills,
    showPhases,
    showWatermarkLine,
    selectedAllocId,
    selectedEvent,
    selectedBufId,
  ]);

  // Pointer interactions for Address × Time canvas
  useEffect(() => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;

    let isPanning = false;
    let didDrag = false;
    let lastX = 0;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      if (e.ctrlKey || e.metaKey) {
        onZoomWheel(e.deltaY, mx);
      } else {
        const dx = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        onPanByPx(-dx * 0.8);
      }
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      isPanning = true;
      didDrag = false;
      lastX = e.clientX;
    };

    const onMouseMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      vp.cursorX = mx;
      vp.markDirty('overlay', 'ruler', 'counter', 'memory');

      if (isPanning) {
        const dx = e.clientX - lastX;
        if (Math.abs(dx) > 2) didDrag = true;
        lastX = e.clientX;
        if (dx !== 0) {
          onPanByPx(dx);
        }
        return;
      }

      const renderer = memRendererRef.current;
      if (!renderer) return;
      const hit = renderer.hitTest(mx, my, renderOptsRef.current);
      const prev = hoveredHitRef.current;
      const changed =
        prev?.kind !== hit?.kind ||
        (prev?.kind === 'alloc' && hit?.kind === 'alloc' && prev.alloc.id !== hit.alloc.id) ||
        (prev?.kind === 'hole' && hit?.kind === 'hole' && prev.hole.id !== hit.hole.id) ||
        (prev?.kind === 'conflict' &&
          hit?.kind === 'conflict' &&
          prev.conflict.id !== hit.conflict.id) ||
        (prev?.kind === 'spill' && hit?.kind === 'spill' && prev.spill.id !== hit.spill.id);

      hoveredHitRef.current = hit;
      if (changed) {
        renderOptsRef.current.hoveredHit = hit;
        renderer.render(renderOptsRef.current);
      }
      onHoverHit(hit, e.clientX, e.clientY);
    };

    const onMouseLeave = () => {
      if (!isPanning) {
        vp.cursorX = null;
        vp.markDirty('overlay', 'ruler', 'counter', 'memory');
      }
      if (hoveredHitRef.current !== null) {
        hoveredHitRef.current = null;
        renderOptsRef.current.hoveredHit = null;
        memRendererRef.current?.render(renderOptsRef.current);
      }
      onHoverHit(null, 0, 0);
    };

    const onWinMouseUp = () => {
      isPanning = false;
    };

    const onClick = (e: MouseEvent) => {
      if (didDrag) {
        didDrag = false;
        return;
      }
      const renderer = memRendererRef.current;
      if (!renderer) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = renderer.hitTest(mx, my, renderOptsRef.current);

      if (!hit) {
        setSelectedAllocId(null);
        const t = vp.currentXScale.invert(mx);
        onJumpPlayhead(t);
        return;
      }

      if (hit.kind === 'access') {
        const event = store.eventMap.get(hit.range.eventId);
        if (event) onSelectEvent(event, true);
      } else if (hit.kind === 'alloc') {

        setSelectedAllocId(hit.alloc.id);
        const eventId = hit.alloc.producerEventId ?? hit.alloc.consumerEventIds[0];
        const event = eventId === undefined ? undefined : store.eventMap.get(eventId);
        if (event) {
          onSelectEvent(event, true);
        } else {
          onJumpPlayhead((hit.alloc.birth + hit.alloc.death) * 0.5);
        }
        if (hit.alloc.kind !== 'reserved' && hit.alloc.kind !== 'inferred') {
          onSelectBufFilter(hit.alloc.bufId);
        } else {
          onSelectBufFilter(null);
        }
      } else if (hit.kind === 'conflict') {
        const c = hit.conflict;
        onJumpPlayhead((c.tStart + c.tEnd) * 0.5);
        const span = Math.max(store.mode === 'step' ? 20 : 220, (c.tEnd - c.tStart) * 5);
        const mid = (c.tStart + c.tEnd) * 0.5;
        onFocusRange(Math.max(0, mid - span * 0.5), Math.min(store.maxTime, mid + span * 0.5));
      } else if (hit.kind === 'spill') {
        const sp = hit.spill;
        onJumpPlayhead(sp.spillOutTime);
        const span = Math.max(240, (sp.reloadTime - sp.spillOutTime) * 4);
        const mid = (sp.spillOutTime + sp.reloadTime) * 0.5;
        onFocusRange(Math.max(0, mid - span * 0.5), Math.min(store.maxTime, mid + span * 0.5));
      } else if (hit.kind === 'hole') {
        onJumpPlayhead((hit.hole.tStart + hit.hole.tEnd) * 0.5);
      }
    };

    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('mousedown', onMouseDown);
    canvas.addEventListener('mousemove', onMouseMove);
    canvas.addEventListener('mouseleave', onMouseLeave);
    canvas.addEventListener('click', onClick);
    window.addEventListener('mouseup', onWinMouseUp);

    return () => {
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('mousedown', onMouseDown);
      canvas.removeEventListener('mousemove', onMouseMove);
      canvas.removeEventListener('mouseleave', onMouseLeave);
      canvas.removeEventListener('click', onClick);
      window.removeEventListener('mouseup', onWinMouseUp);
    };
  }, [
    vp,
    store,
    onHoverHit,
    onJumpPlayhead,
    onPanByPx,
    onSelectBufFilter,
    onSelectEvent,
    onFocusRange,
    onZoomWheel,
  ]);

  // Pointer interactions for Total Occupancy Curve canvas (crosshair sync, drag pan, wheel zoom, click jump playhead)
  useEffect(() => {
    const canvas = canvasCounterRef.current;
    if (!canvas) return;

    let isPanning = false;
    let didDrag = false;
    let lastX = 0;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      if (e.ctrlKey || e.metaKey) {
        onZoomWheel(e.deltaY, mx);
      } else {
        const dx = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        onPanByPx(-dx * 0.8);
      }
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      isPanning = true;
      didDrag = false;
      lastX = e.clientX;
    };

    const onMouseMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      vp.cursorX = mx;
      vp.markDirty('overlay', 'ruler', 'counter', 'memory');

      if (isPanning) {
        const dx = e.clientX - lastX;
        if (Math.abs(dx) > 2) didDrag = true;
        lastX = e.clientX;
        if (dx !== 0) {
          onPanByPx(dx);
        }
      }
    };

    const onMouseLeave = () => {
      if (!isPanning) {
        vp.cursorX = null;
        vp.markDirty('overlay', 'ruler', 'counter', 'memory');
      }
    };

    const onWinMouseUp = () => {
      isPanning = false;
    };

    const onClick = (e: MouseEvent) => {
      if (didDrag) {
        didDrag = false;
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const t = vp.currentXScale.invert(mx);
      onJumpPlayhead(t);
    };

    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('mousedown', onMouseDown);
    canvas.addEventListener('mousemove', onMouseMove);
    canvas.addEventListener('mouseleave', onMouseLeave);
    canvas.addEventListener('click', onClick);
    window.addEventListener('mouseup', onWinMouseUp);

    return () => {
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('mousedown', onMouseDown);
      canvas.removeEventListener('mousemove', onMouseMove);
      canvas.removeEventListener('mouseleave', onMouseLeave);
      canvas.removeEventListener('click', onClick);
      window.removeEventListener('mouseup', onWinMouseUp);
    };
  }, [vp, canvasCounterRef, onJumpPlayhead, onPanByPx, onZoomWheel]);

  const handleJumpFirstConflict = () => {
    const first = activeDatasets.flatMap(d => d.conflicts).sort((a, b) => a.tStart - b.tStart)[0];
    if (!first) return;
    const mid = (first.tStart + first.tEnd) * 0.5;
    const span = Math.max(store.mode === 'step' ? 24 : 260, (first.tEnd - first.tStart) * 6);
    onFocusRange(Math.max(0, mid - span * 0.5), Math.min(store.maxTime, mid + span * 0.5));
    onJumpPlayhead(mid);
  };

  const handleJumpFirstSpill = () => {
    const first = activeDatasets.flatMap((d) => d.spills)[0];
    if (!first) return;
    const mid = (first.spillOutTime + first.reloadTime) * 0.5;
    const span = Math.max(280, (first.reloadTime - first.spillOutTime) * 4.5);
    onFocusRange(Math.max(0, mid - span * 0.5), Math.min(store.maxTime, mid + span * 0.5));
    onJumpPlayhead(first.spillOutTime);
  };

  const formatGap = (gap: number) => `${timeDisplay.unit === 'µs' ? timeDisplay.format(gap) : gap} ${timeDisplay.unit}`;
  const isCurve = panelMode === 'curve';
  const pmu = store.bundle.onChipPmu;
  const bandwidth = pmu?.memoryBandwidth;
  let hardwarePanel = null;
  if (fullMode && bandwidth?.length) {
    const max = Math.max(1, ...bandwidth.map(row => row.gbps));
    hardwarePanel = <section className="flex-1 overflow-auto px-5 py-3 text-xs" aria-label="真机内存带宽">
      {store.bundle.memoryWave && <MemoryPortActivity wave={store.bundle.memoryWave} />}
      <h3 className="mb-2 font-semibold">真机内存带宽 · Block {pmu?.blockId} · 整次调用平均</h3>
      <table className="w-full max-w-4xl text-left tabular-nums">
        <thead><tr className="border-b text-slate-500"><th>子核</th><th>硬件计数器</th><th>GB/s</th><th /></tr></thead>
        <tbody>{bandwidth.map(row => <tr key={row.core + row.counter} className="border-b border-slate-200 dark:border-slate-800">
          <td className="py-1">{row.core}</td><td>{row.counter}</td><td>{row.gbps.toFixed(2)}</td>
          <td className="w-1/3"><div className="h-1.5 bg-teal-500" style={{width: `${100 * row.gbps / max}%`}} /></td>
        </tr>)}</tbody>
      </table>
    </section>;
  }

  return (
    <div className="flex-1 flex flex-col min-h-0 overflow-hidden bg-white dark:bg-slate-950">
      {hardwarePanel && hasAddressPlan && <div role="group" aria-label="内存数据视图" className="flex shrink-0 gap-1 border-b px-3 py-1 text-xs dark:border-slate-700">
        <button aria-pressed={!showHardware} onClick={() => setShowHardware(false)} className="rounded px-2 py-1 aria-pressed:bg-blue-100 dark:aria-pressed:bg-blue-950">片上地址回放</button>
        <button aria-pressed={showHardware} onClick={() => setShowHardware(true)} className="rounded px-2 py-1 aria-pressed:bg-blue-100 dark:aria-pressed:bg-blue-950">带宽与端口</button>
      </div>}
      {hardwareVisible && hardwarePanel}
      <div className={hardwareVisible ? 'hidden' : 'flex flex-1 min-h-0 overflow-hidden'}>
      {/* UNIFIED LEFT 236px COLUMN: Shared Mode Header + Controls (182px) + Pixel-Aligned Y-Axis (54px) */}
      <div className="w-[236px] shrink-0 border-r border-slate-200 dark:border-slate-800 flex flex-col min-h-0 bg-white dark:bg-slate-900">
        {/* Shared 28px Panel Header */}
        <div className="h-[28px] shrink-0 px-2 flex items-center justify-between gap-1 border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/90">
          <div className="flex items-center rounded border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 text-[10px] font-medium">
            <button
              type="button"
              onClick={() => onPanelModeChange('curve')}
              className={`px-1.5 py-[1px] rounded transition cursor-pointer whitespace-nowrap ${
                isCurve
                  ? 'bg-white dark:bg-slate-700 text-blue-600 dark:text-blue-400 font-semibold shadow-2xs'
                  : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
              }`}
            >
              总量曲线
            </button>
            <button
              type="button"
              onClick={() => onPanelModeChange('lifetime')}
              className={`px-1.5 py-[1px] rounded transition cursor-pointer whitespace-nowrap ${
                !isCurve
                  ? 'bg-white dark:bg-slate-700 text-blue-600 dark:text-blue-400 font-semibold shadow-2xs'
                  : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
              }`}
            >
              地址×时间
            </button>
          </div>

          {!fullMode && (
            <button
              type="button"
              onClick={onToggleCollapse}
              title={collapsed ? '展开片上内存视图' : '收起片上内存视图'}
              aria-label={collapsed ? '展开片上内存视图' : '收起片上内存视图'}
              className="w-5 h-5 rounded flex items-center justify-center text-slate-400 hover:text-blue-600 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer"
            >
              {collapsed ? (
                <ChevronUp className="w-3.5 h-3.5" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" />
              )}
            </button>
          )}
        </div>

        {/* Shared Left Body: 182px Control Rail + 54px Synchronized Y-Axis */}
        <div className={`${collapsed ? 'hidden' : 'flex'} flex-1 min-h-0 overflow-hidden`}>
          {/* Left 182px Controls */}
          <div className="w-[182px] shrink-0 px-2 py-1.5 flex flex-col gap-1.5 overflow-y-auto border-r border-slate-100 dark:border-slate-800/80">
            {/* Curve Mode Controls: 6-Buffer Legend & Live KiB Readouts */}
            <div className={`${isCurve ? 'flex' : 'hidden'} flex-col gap-1`}>
              <div className="space-y-0.5 text-[10px] font-mono tabular-nums">
                {store.hardwareProfile.watermarkBuffers.map((buf) => {
                  const active = watermarkVis[buf.id];
                  return (
                    <button
                      key={buf.id}
                      type="button"
                      onClick={() => onToggleWatermark(buf.id)}
                      className={`w-full flex items-center justify-between px-1.5 py-0.5 rounded hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer ${
                        active ? 'opacity-100' : 'opacity-40'
                      }`}
                    >
                      <span className="flex items-center gap-1.5 text-slate-700 dark:text-slate-200">
                        <span
                          className="w-2 h-2 rounded-[2px] shrink-0"
                          style={{ backgroundColor: buf.color }}
                        />
                        <span className="font-semibold">{buf.label}</span>
                        <span className="text-[9px] text-slate-400">/{buf.capKiB}K</span>
                      </span>
                      <span
                        ref={(el) => {
                          watermarkValRefs.current[buf.id] = el;
                        }}
                        style={{ color: buf.color }}
                        className="font-semibold"
                      >
                        --
                      </span>
                    </button>
                  );
                })}
              </div>
              <div className="pt-1 border-t border-slate-100 dark:border-slate-800 text-[9.5px] text-slate-400 dark:text-slate-500 leading-snug">
                数值跟随播放头，圆点跟随鼠标。点击切换曲线显隐。单容量显示 KiB，多容量显示占比。
              </div>
            </div>

            {/* Address × Time Mode Controls */}
            {!isCurve && (
              <>
                <div className="flex items-center gap-0.5 rounded bg-slate-100 dark:bg-slate-800/90 p-0.5 text-[10px] font-mono">
                  {bufferTabs.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => onSelectBuffer(tab.id)}
                      className={`flex-1 py-0.5 rounded text-center transition cursor-pointer whitespace-nowrap ${
                        selectedBuffer === tab.id
                          ? 'bg-white dark:bg-slate-700 text-blue-600 dark:text-blue-400 font-semibold shadow-2xs'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                  {fullMode && (
                    <button
                      type="button"
                      onClick={() => onSelectBuffer('ALL')}
                      className={`flex-1 py-0.5 rounded text-center transition cursor-pointer whitespace-nowrap ${
                        selectedBuffer === 'ALL'
                          ? 'bg-white dark:bg-slate-700 text-blue-600 dark:text-blue-400 font-semibold shadow-2xs'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      全览
                    </button>
                  )}
                </div>

                <select
                  aria-label="内存分配方案"
                  disabled={Boolean(store.addressLives)}
                  value={store.addressLives ? 'compact' : planMode}
                  onChange={(e) => onPlanModeChange(e.target.value as MemoryPlanMode)}
                  className="h-6 w-full rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-[10px] font-medium text-slate-700 dark:text-slate-200 px-1.5 focus:outline-none focus:ring-1 focus:ring-blue-500/40 cursor-pointer"
                >
                  <option value="compact">{store.addressLives ? '导入的地址分布' : '方案: 紧凑双缓冲 (当前)'}</option>
                  <option value="fragmented">方案: 高碎片布局 (对照)</option>
                  <option value="conflict">方案: 激进复用 (冲突检测)</option>
                </select>

                <div className="space-y-1 text-[10px] font-mono tabular-nums pt-0.5 border-t border-slate-100 dark:border-slate-800">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-slate-500 dark:text-slate-400 font-sans">推算峰值地址水位</span>
                    <span className="font-semibold text-slate-800 dark:text-slate-100">
                      {formatKiB(summaryStats.peakWatermarkKiB)}/{formatKiB(summaryStats.capKiB)} (
                      {summaryStats.peakWatermarkPct}%)
                    </span>
                  </div>
                  {measuredPeak !== undefined && (
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-slate-500 dark:text-slate-400 font-sans">PMU 实测峰值</span>
                      <span className="font-semibold text-slate-800 dark:text-slate-100">{formatKiB(measuredPeak)}</span>
                    </div>
                  )}
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-slate-500 dark:text-slate-400 font-sans">外部碎片率</span>
                    <span
                      className={`font-semibold ${
                        summaryStats.avgFragPct >= 22
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-slate-700 dark:text-slate-200'
                      }`}
                    >
                      {summaryStats.avgFragPct}% · 峰 {formatKiB(summaryStats.peakFragKiB)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-slate-500 dark:text-slate-400 font-sans">Spill/Reload</span>
                    <span
                      className={`font-semibold ${
                        summaryStats.spillCount > 0
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-slate-500 dark:text-slate-400'
                      }`}
                    >
                      {summaryStats.spillCount > 0
                        ? `${summaryStats.spillCount}次 · ${formatKiB(summaryStats.totalSpillKiB)}`
                        : '0 次'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-slate-500 dark:text-slate-400 font-sans">{store.addressLives ? '同槽复用间隔' : 'Ping/Pong间隔'}</span>
                    <span
                      className={`font-semibold ${
                        summaryStats.minReuseGap !== null && summaryStats.minReuseGap < 0
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-emerald-600 dark:text-emerald-400'
                      }`}
                    >
                      {summaryStats.minReuseGap === null
                        ? '--'
                        : summaryStats.minReuseGap < 0
                          ? `冲突 ${formatGap(summaryStats.minReuseGap)}`
                          : summaryStats.avgReuseGap === null ? '--' : `均 +${formatGap(summaryStats.avgReuseGap)}`}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-1 pt-0.5 border-t border-slate-100 dark:border-slate-800/80">
                    <span className="text-slate-500 dark:text-slate-400 font-sans" title={store.addressLives
                      ? '按已定位的片上地址统计不同缓冲区在同一时段占用相同字节的情况。同一缓冲区的连续读写合并计算。'
                      : '按布局方案检查不同张量版本的存活区间和地址范围。'}>生命周期冲突</span>
                    {summaryStats.conflictCount > 0 ? (
                      <button
                        type="button"
                        onClick={handleJumpFirstConflict}
                        className="font-semibold text-rose-600 dark:text-rose-400 hover:underline cursor-pointer flex items-center gap-0.5"
                      >
                        <AlertTriangle className="w-3 h-3" />
                        {summaryStats.conflictCount} 处 · 定位
                      </button>
                    ) : (
                      <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                        未检出
                      </span>
                    )}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Right 54px Shared Y-Axis Slot (Hosts Curve Y-Axis OR Address Y-Axis) */}
          <div className="w-[54px] shrink-0 relative bg-slate-50 dark:bg-slate-900">
            <canvas
              ref={canvasCounterAxisRef}
              className={`${isCurve ? 'block' : 'hidden'} w-full h-full`}
            />
            <canvas
              ref={axisCanvasRef}
              className={`${!isCurve ? 'block' : 'hidden'} w-full h-full`}
            />
          </div>
        </div>
      </div>

      {/* UNIFIED RIGHT MAIN COLUMN: Shared 28px Toolbar + Shared-X Plot Canvas */}
      <div
        className={`${
          collapsed ? 'hidden' : 'flex'
        } flex-1 flex-col min-w-0 min-h-0 overflow-hidden`}
      >
        {/* Top 28px Context Sub-Toolbar */}
        <div className="h-[28px] shrink-0 px-2.5 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/80 flex items-center justify-between gap-2 text-[10px] overflow-x-auto">
          {isCurve ? (
            <span className="ml-auto hidden lg:inline text-slate-400 dark:text-slate-500 whitespace-nowrap">
              拖拽平移 · Ctrl+滚轮缩放 · 点击定位播放头 T
            </span>
          ) : (
            <>
              <div className="flex items-center gap-2 shrink-0">
                <div className="flex items-center rounded border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 font-medium">
                  {(
                    [
                      ['stream', '按语义'],
                      ['slot', 'Ping/Pong'],
                      ['iter', '按迭代'],
                    ] as const
                  ).map(([cm, label]) => (
                    <button
                      key={cm}
                      type="button"
                      onClick={() => setColorMode(cm)}
                      className={`px-1.5 py-[1px] rounded transition cursor-pointer whitespace-nowrap ${
                        colorMode === cm
                          ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white font-semibold shadow-2xs'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <span className="h-3.5 w-px bg-slate-200 dark:bg-slate-700" />

                <label className="flex items-center gap-1 text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={showHoles}
                    onChange={(e) => setShowHoles(e.target.checked)}
                    className="w-3 h-3 rounded accent-amber-600 cursor-pointer"
                  />
                  <span>碎片空洞</span>
                </label>

                <label className="flex items-center gap-1 text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={showSpills}
                    onChange={(e) => setShowSpills(e.target.checked)}
                    className="w-3 h-3 rounded accent-amber-600 cursor-pointer"
                  />
                  <span>Spill/Reload</span>
                </label>

                <label className="flex items-center gap-1 text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={showPhases}
                    onChange={(e) => setShowPhases(e.target.checked)}
                    className="w-3 h-3 rounded accent-blue-600 cursor-pointer"
                  />
                  <span>写/存活相位</span>
                </label>

                <label className="hidden xl:flex items-center gap-1 text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={showWatermarkLine}
                    onChange={(e) => setShowWatermarkLine(e.target.checked)}
                    className="w-3 h-3 rounded accent-blue-600 cursor-pointer"
                  />
                  <span>峰值水位线</span>
                </label>
              </div>

              <div className="flex items-center gap-2.5 shrink-0 text-slate-500 dark:text-slate-400 whitespace-nowrap">
                {summaryStats.conflictCount > 0 && (
                  <button
                    type="button"
                    onClick={handleJumpFirstConflict}
                    className="px-1.5 py-0.5 rounded bg-rose-50 dark:bg-rose-950/60 border border-rose-300 dark:border-rose-800 text-rose-700 dark:text-rose-300 font-semibold hover:bg-rose-100 dark:hover:bg-rose-900/60 transition cursor-pointer flex items-center gap-1"
                  >
                    <AlertTriangle className="w-3 h-3" />
                    定位冲突 ({summaryStats.conflictCount})
                  </button>
                )}
                {summaryStats.spillCount > 0 && (
                  <button
                    type="button"
                    onClick={handleJumpFirstSpill}
                    className="px-1.5 py-0.5 rounded bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-800 text-amber-700 dark:text-amber-300 font-medium hover:bg-amber-100 dark:hover:bg-amber-900/50 transition cursor-pointer flex items-center gap-1"
                  >
                    <ArrowUpDown className="w-3 h-3" />
                    定位 Spill ({summaryStats.spillCount})
                  </button>
                )}

                <span className="hidden 2xl:inline text-slate-400 dark:text-slate-500">
                  深色=写入 · 浅色=存活等待 · 橙斜纹=空洞 · 红斜纹=地址冲突
                </span>
              </div>
            </>
          )}
        </div>

        {/* Shared Plot Canvas Viewport */}
        <div
          ref={plotContainerRef}
          className="flex-1 relative overflow-hidden cursor-crosshair bg-white dark:bg-slate-950"
        >
          <div
            ref={counterContainerRef}
            className={`${isCurve ? 'block' : 'hidden'} absolute inset-0`}
          >
            <canvas ref={canvasCounterRef} className="w-full h-full block" />
          </div>
          <canvas
            ref={plotCanvasRef}
            className={`${!isCurve ? 'block' : 'hidden'} absolute inset-0 w-full h-full`}
          />
          {!isCurve && !store.audit.capabilities.hasStaticMemoryPlan && (
            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-white/92 dark:bg-slate-950/92 px-6 text-center gap-2">
              <div className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                当前数据集缺少编译期 PlanMemory 静态偏移表，无法重建 2D 地址 × 时间视图
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 max-w-[460px] leading-relaxed">
                真实硬件 Trace 仅提供微指令周期而不自带逻辑张量地址表；切换到「总量曲线」可查看基于 Pipe 活跃度的粗略水位估算，或切换至含 PlanMemory 的数据集。
              </p>
              <button
                type="button"
                onClick={() => onPanelModeChange('curve')}
                className="mt-1 px-3 py-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-blue-500 hover:text-blue-600 dark:hover:text-blue-400 transition cursor-pointer"
              >
                切换至总量曲线估算
              </button>
            </div>
          )}
        </div>
      </div>
      </div>
    </div>
  );
}
