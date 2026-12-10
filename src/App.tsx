import { accessLabel, accessSegments } from './engine/AddressMemory';
import * as d3 from 'd3';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Database,
  Grid2X2,
  Flame,
  GitBranch,
  Layers,
  Monitor,
  Moon,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  Sun,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import attentionCapture from '../attn_fwd_a3_bundle.json';
import gdn2Url from '../examples/gdn2/profile.json?url';
import tileLangUrl from '../examples/tilelang_flash_attention/profiles/profile.json?url';
import { CannDataModal } from './components/CannDataModal';
import { ChipFillLegend } from './components/ChipFillLegend';
import { VfAccessMap } from './components/VfAccessMap';
import {
  MemoryLifetimePanel,
  type MemoryBufferSelection,
} from './components/MemoryLifetimePanel';
import { RightInspectorDrawer } from './components/RightInspectorDrawer';
import type { LiveIrLineInfo } from './components/IrListing';
import { getCannDatasetPresets } from './data/cannDatasets';
import { importCapture, type CapturePackage } from './data/importBundle';
import { PIPE_COLORS, streamColor } from './data/chipGeometry';
import {
  HARDWARE_PROFILES,
  type HardwareProfileId,
} from './data/hardwareProfiles';
import { CanvasRenderer } from './engine/CanvasRenderer';
import { createTimeDisplay, validFrequency } from './engine/TimeDisplay';
import { ChipDatapathRenderer, activeGmPage, chipHitKey, formatGmSize, gmDmaPath, gmPageLayout, transferStream, vfRouteOperands } from './engine/ChipDatapathRenderer';
import { computeDataLineage } from './engine/DataLineageAnalyzer';
import { transferAddresses } from './engine/TransferAddresses';
import { formatHexAddr, formatKiB, getBufferMemory } from './engine/MemoryLifetimeAnalyzer';
import { LANE_HEIGHT, TIMELINE_MARKER_PX, TimelineStore } from './engine/TimelineStore';
import { gmFootprintKiB, gmInstructionLabel, gmTransferTotals } from './engine/GmTransfers';
import { ViewportController } from './engine/ViewportController';
import { computeWindowHeatmap, formatBandwidth, formatHeatPercent, laneActivityPercent } from './engine/WindowHeatmapAnalyzer';
import { HeatmapMetrics } from './components/HeatmapMetrics';
import type { CannArtifactBundle, CannDatasetProfileId } from './types/cann';
import type {
  BufferFilterGroup,
  BufferLiveState,
  CameraFocus,
  ColorMode,
  FlowStyle,
  FocusPreset,
  LayoutMode,
  LineageHop,
  MemoryHit,
  MemoryPanelMode,
  MemoryPlanMode,
  PipelineEvent,
  RangeSelection,
  RightDrawerTab,
  TimelineDependency,
  SyncMode,
  TimelineMode,
  TooltipState,
  WatermarkBufferId,
  WindowHeatmapData,
} from './types/pipeline';

interface RangeStats {
  spanLabel: string;
  totalOps: number;
  cubePct: number | null;
  vectorPct: number | null;
  mte2Pct: number | null;
}

interface LiveStallItem {
  id: string;
  unit: string;
  reason: string;
  trackIdx: number;
  ev: PipelineEvent | null;
}

function PinIcon({ pinned }: { pinned: boolean }) {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 14 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      style={pinned ? undefined : { transform: 'rotate(40deg)' }}
    >
      <path
        d="M5 2.5h4l-.6 3.3 1.8 1.7v1.2H3.8V7.5l1.8-1.7L5 2.5z"
        fill={pinned ? 'currentColor' : 'none'}
        fillOpacity={pinned ? 0.28 : 0}
      />
      <path d="M7 8.7v3.3" />
    </svg>
  );
}

const bundledCaptures = {
  gdn2: { label: 'GDN2 重采 · A3 Triton', url: gdn2Url },
  tilelang: { label: 'TileLang · 950 Flash Attention', url: tileLangUrl },
};
type BundledSource = keyof typeof bundledCaptures;
type SourceId = CannDatasetProfileId | BundledSource;
type OpenCapture = { capture: CapturePackage; stageIndex: number; useAddressReplay?: boolean };

export default function App({ initialCapture, initialCycle, initialChipView }: {
  initialCapture?: CapturePackage; initialCycle?: number; initialChipView?: boolean;
}) {
  const [packages, setPackages] = useState<{ custom: OpenCapture } & Partial<Record<BundledSource, OpenCapture>>>(() => ({
    custom: { stageIndex: 0, capture: initialCapture ?? {
      label: attentionCapture.label,
      stages: [{ id: attentionCapture.kernelName, profile: attentionCapture as CannArtifactBundle }],
    } },
  }));
  const [sourceId, setSourceId] = useState<SourceId>('custom');
  const [loadingSource, setLoadingSource] = useState<BundledSource | null>(null);
  const [sourceError, setSourceError] = useState('');
  const sourceRequest = useRef<AbortController | null>(null);
  useEffect(() => () => sourceRequest.current?.abort(), []);
  const packageId = sourceId === 'custom' || sourceId === 'gdn2' || sourceId === 'tilelang' ? sourceId : null;
  const openPackage = packageId ? packages[packageId] : undefined;
  // Stable engine instances
  const storeRef = useRef<TimelineStore | null>(null);
  const vpRef = useRef<ViewportController | null>(null);
  const rendererRef = useRef<CanvasRenderer | null>(null);
  const chipRendererRef = useRef<ChipDatapathRenderer | null>(null);
  const zoomBehaviorRef = useRef<d3.ZoomBehavior<HTMLCanvasElement, unknown> | null>(null);
  const d3SelectionRef = useRef<d3.Selection<HTMLCanvasElement, unknown, null, undefined> | null>(null);

  if (!storeRef.current) {
    storeRef.current = new TimelineStore(packages.custom.capture.stages[0].profile);
  }
  if (!vpRef.current) {
    vpRef.current = new ViewportController(storeRef.current);
    if (initialCycle !== undefined && storeRef.current.mode === 'cycle') vpRef.current.setPlayhead(initialCycle);
  }

  // Container & Canvas refs
  const centerWorkspaceRef = useRef<HTMLDivElement | null>(null);
  const chipViewportRef = useRef<HTMLDivElement | null>(null);
  const gmPagerLayerRef = useRef<HTMLDivElement | null>(null);
  const canvasChipRef = useRef<HTMLCanvasElement | null>(null);
  const chipZoomBadgeRef = useRef<HTMLSpanElement | null>(null);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const timelinePanelRef = useRef<HTMLElement | null>(null);
  const statusBarRef = useRef<HTMLElement | null>(null);
  const laneTreeScrollRef = useRef<HTMLDivElement | null>(null);
  const laneTreeInnerRef = useRef<HTMLDivElement | null>(null);
  const minimapContainerRef = useRef<HTMLDivElement | null>(null);
  const counterContainerRef = useRef<HTMLDivElement | null>(null);

  const canvasLayer0Ref = useRef<HTMLCanvasElement | null>(null);
  const canvasLayer1Ref = useRef<HTMLCanvasElement | null>(null);
  const canvasLayer2Ref = useRef<HTMLCanvasElement | null>(null);
  const canvasRulerRef = useRef<HTMLCanvasElement | null>(null);
  const canvasMinimapRef = useRef<HTMLCanvasElement | null>(null);
  const canvasCounterRef = useRef<HTMLCanvasElement | null>(null);
  const canvasCounterAxisRef = useRef<HTMLCanvasElement | null>(null);

  const minimapBrushRef = useRef<HTMLDivElement | null>(null);
  const minimapShadeLeftRef = useRef<HTMLDivElement | null>(null);
  const minimapShadeRightRef = useRef<HTMLDivElement | null>(null);
  const minimapZoomBadgeRef = useRef<HTMLSpanElement | null>(null);
  const vScrollTrackRef = useRef<HTMLDivElement | null>(null);
  const vScrollThumbRef = useRef<HTMLDivElement | null>(null);
  const hScrollTrackRef = useRef<HTMLDivElement | null>(null);
  const hScrollThumbRef = useRef<HTMLDivElement | null>(null);
  const liveTimePillRef = useRef<HTMLButtonElement | null>(null);
  const liveTimeValueRef = useRef<HTMLSpanElement | null>(null);
  const gmTooltipBytesRef = useRef<HTMLSpanElement | null>(null);
  const statusRangeRef = useRef<HTMLSpanElement | null>(null);
  const statusCulledRef = useRef<HTMLSpanElement | null>(null);
  const statusFpsRef = useRef<HTMLSpanElement | null>(null);

  const watermarkValRefs = useRef<Record<WatermarkBufferId, HTMLSpanElement | null>>({
    L1: null,
    L0A: null,
    L0B: null,
    L0C: null,
    UB0: null,
    UB1: null,
  });

  const utilBarRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const utilTxtRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const irScrollRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);

  // React UI state
  const [layoutMode, setLayoutMode] = useState<LayoutMode>(initialChipView ? 'chip' : 'dual');
  const [chipPanePct, setChipPanePct] = useState<number>(53);
  const [isSplitting, setIsSplitting] = useState<boolean>(false);
  const [cameraFocus, setCameraFocus] = useState<CameraFocus>('all');
  const [flowStyle, setFlowStyle] = useState<FlowStyle>('blocks');

  const [memoryPanelMode, setMemoryPanelMode] = useState<MemoryPanelMode>('curve');
  const [memoryHeight, setMemoryHeight] = useState<number | null>(null);
  const memoryPanelRef = useRef<HTMLDivElement>(null);
  const [isResizingMemory, setIsResizingMemory] = useState<boolean>(false);
  const [memoryBuffer, setMemoryBuffer] = useState<MemoryBufferSelection>('L1');
  const [memoryPlanMode, setMemoryPlanMode] = useState<MemoryPlanMode>('compact');
  const memoryRenderTriggerRef = useRef<(() => void) | null>(null);

  const [hardwareProfileId, setHardwareProfileId] = useState<HardwareProfileId>(storeRef.current.hardwareProfile.id);
  const activeHardwareProfile = HARDWARE_PROFILES[hardwareProfileId];
  const [foldMicroOps, setFoldMicroOps] = useState<boolean>(true);
  const [dataModalOpen, setDataModalOpen] = useState<boolean>(false);
  const [dataRevision, setDataRevision] = useState<number>(0);
  const [gmPages, setGmPages] = useState<Record<string, number>>({});

  const [mode, setMode] = useState<TimelineMode>(storeRef.current.mode);
  const [showElapsed, setShowElapsed] = useState(false);
  const freqGHz = storeRef.current.bundle.freqGHz;
  const timeDisplay = useMemo(() => createTimeDisplay(mode, freqGHz, showElapsed), [mode, freqGHz, showElapsed]);
  const timeDisplayRef = useRef(timeDisplay);
  useEffect(() => {
    timeDisplayRef.current = timeDisplay;
    vpRef.current?.markDirty('ruler');
  }, [timeDisplay]);
  const [focusPreset, setFocusPreset] = useState<FocusPreset>('all');
  const [colorMode, setColorMode] = useState<ColorMode>('pipe');
  const [spotlight, setSpotlight] = useState<boolean>(true);
  const [syncMode, setSyncMode] = useState<SyncMode>('selected');
  const [memoryDependencyMode, setMemoryDependencyMode] = useState<SyncMode>('selected');
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(0.5);
  const [themeMode, setThemeMode] = useState<'auto' | 'light' | 'dark'>('auto');
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);
  const [drawerWidth, setDrawerWidth] = useState<number | undefined>(undefined);
  const [isResizingDrawer, setIsResizingDrawer] = useState<boolean>(false);
  const [activeRightTab, setActiveRightTab] = useState<RightDrawerTab>('ir');
  const [bufFilter, setBufFilter] = useState<BufferFilterGroup>('all');
  const [counterCollapsed, setCounterCollapsed] = useState<boolean>(false);
  const [treeRevision, setTreeRevision] = useState<number>(0);

  const [selectedEvent, setSelectedEvent] = useState<PipelineEvent | null>(null);
  const [showVfAccess, setShowVfAccess] = useState(false);
  const [selectedDependency, setSelectedDependency] = useState<TimelineDependency | null>(null);
  const [selectedBufId, setSelectedBufId] = useState<string | null>(null);
  const [highlightedTrackIdx, setHighlightedTrackIdx] = useState<number | null>(null);
  const [lineageMode, setLineageMode] = useState<boolean>(false);
  const [showSyncStall, setShowSyncStall] = useState<boolean>(false);
  const [heatmapMode, setHeatmapMode] = useState<boolean>(false);
  const [windowHeatmap, setWindowHeatmap] = useState<WindowHeatmapData | null>(null);
  const [liveStalls, setLiveStalls] = useState<LiveStallItem[]>([]);
  const [activeIrLine, setActiveIrLine] = useState<number | null>(null);
  const [liveIrLines, setLiveIrLines] = useState<Record<number, LiveIrLineInfo>>({});
  const [rangeSelection, setRangeSelection] = useState<RangeSelection | null>(null);
  const [isRangeDragging, setIsRangeDragging] = useState<boolean>(false);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);
  const [bufStatesSnapshot, setBufStatesSnapshot] = useState<Map<string, BufferLiveState>>(
    () => new Map()
  );
  const lastLiveIrSigRef = useRef<string>('');
  const lastLiveStallSigRef = useRef<string>('');
  const lastHeatmapSigRef = useRef<string>('');
  const lastHeatmapDataRef = useRef<WindowHeatmapData | null>(null);
  const lastAutoScrollIrRef = useRef<number | null>(null);

  const [watermarkVis, setWatermarkVis] = useState<Record<WatermarkBufferId, boolean>>(() =>
    activeHardwareProfile.watermarkBuffers.reduce(
      (acc, b) => {
        acc[b.id] = b.defaultVisible;
        return acc;
      },
      {} as Record<WatermarkBufferId, boolean>
    )
  );

  // Refs mirrored for rAF loop (avoids restarting effect on UI toggles)
  const playingRef = useRef(false);
  const speedRef = useRef(0.5);
  const flowStyleRef = useRef<FlowStyle>('blocks');
  const lineageModeRef = useRef(lineageMode);
  const showSyncStallRef = useRef(showSyncStall);
  const heatmapModeRef = useRef(heatmapMode);
  const activeRightTabRef = useRef<RightDrawerTab | null>('ir');
  const layoutModeRef = useRef(layoutMode);
  const visibleMemoryMode = layoutMode === 'chip' || (counterCollapsed && layoutMode !== 'memory') ? null : memoryPanelMode;
  const visibleMemoryModeRef = useRef(visibleMemoryMode);
  const isRangeDraggingRef = useRef(false);
  const rangeAnchorTRef = useRef(0);
  const isScrubbingRulerRef = useRef(false);
  const chipDirtyRef = useRef(true);
  const gmPagesRef = useRef(gmPages);
  const bufDomDirtyRef = useRef(true);

  const updateGmPages = useCallback((pages: Record<string, number>) => {
    gmPagesRef.current = pages;
    setGmPages(pages);
    chipDirtyRef.current = true;
  }, []);

  const togglePlayback = useCallback(() => {
    playingRef.current = !playingRef.current;
    setIsPlaying(playingRef.current);
  }, []);

  useEffect(() => {
    const onSpace = (event: KeyboardEvent) => {
      if (event.code !== 'Space' && event.key !== ' ') return;
      event.preventDefault();
      event.stopPropagation();
      if (event.type === 'keydown' && !event.repeat) togglePlayback();
    };
    window.addEventListener('keydown', onSpace, true);
    window.addEventListener('keyup', onSpace, true);
    return () => {
      window.removeEventListener('keydown', onSpace, true);
      window.removeEventListener('keyup', onSpace, true);
    };
  }, [togglePlayback]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useEffect(() => {
    flowStyleRef.current = flowStyle;
    chipDirtyRef.current = true;
  }, [flowStyle]);
  useEffect(() => {
    lineageModeRef.current = lineageMode;
    chipDirtyRef.current = true;
  }, [lineageMode]);
  useEffect(() => {
    showSyncStallRef.current = showSyncStall;
    chipDirtyRef.current = true;
  }, [showSyncStall]);
  useEffect(() => {
    heatmapModeRef.current = heatmapMode;
    lastHeatmapSigRef.current = '';
    if (!heatmapMode) {
      lastHeatmapDataRef.current = null;
      setWindowHeatmap(null);
    }
    chipDirtyRef.current = true;
  }, [heatmapMode]);
  useEffect(() => {
    activeRightTabRef.current = drawerOpen ? activeRightTab : null;
    chipDirtyRef.current = true;
    bufDomDirtyRef.current = true;
  }, [activeRightTab, drawerOpen]);
  useEffect(() => {
    layoutModeRef.current = layoutMode;
    visibleMemoryModeRef.current = visibleMemoryMode;
    chipDirtyRef.current = true;
    vpRef.current?.markAllDirty();
  }, [layoutMode, visibleMemoryMode]);

  const updateLaneTreeUtilization = useCallback(() => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    const [vs, ve] = vp.getVisibleDomain();

    store.tracks.forEach((_, idx) => {
      const bar = utilBarRefs.current[idx];
      const txt = utilTxtRefs.current[idx];
      if (!bar || !txt) return;
      if (!store.hasTimedWindow) {
        bar.style.width = '0%';
        txt.textContent = '—';
        return;
      }
      const visible = store.queryTrackVisible(idx, vs, ve);
      const pct = laneActivityPercent(visible, vs, ve);
      bar.style.width = `${pct}%`;
      txt.textContent = `${pct}%`;
    });
  }, []);

  const focusDomain = useCallback((tStart: number, tEnd: number, animate = true) => {
    const store = storeRef.current;
    const vp = vpRef.current;
    const zoomBehavior = zoomBehaviorRef.current;
    const d3Sel = d3SelectionRef.current;
    if (!store || !vp || !zoomBehavior || !d3Sel) return;

    const domainSpan = store.maxTime - store.minTime;
    const targetSpan = Math.max(domainSpan / 80, tEnd - tStart);
    const k = Math.min(80, Math.max(1, domainSpan / targetSpan));
    const tx = -vp.baseXScale(tStart) * k;
    const t = d3.zoomIdentity.translate(tx, 0).scale(k);
    if (animate) {
      d3Sel.transition().duration(300).ease(d3.easeCubicOut).call(zoomBehavior.transform, t);
    } else {
      d3Sel.call(zoomBehavior.transform, t);
    }
  }, []);

  const ensureEventVisible = useCallback(
    (ev: PipelineEvent) => {
      const store = storeRef.current;
      const vp = vpRef.current;
      if (!store || !vp) return;
      const [vs, ve] = vp.getVisibleDomain();
      if (ev.start >= vs && ev.end <= ve) return;
      const span = ve - vs;
      const mid = (ev.start + ev.end) * 0.5;
      const ns = Math.max(0, Math.min(store.maxTime - span, mid - span * 0.5));
      focusDomain(ns, ns + span, true);
    },
    [focusDomain]
  );


  const setPlayhead = useCallback((t: number) => {
    const vp = vpRef.current;
    if (!vp) return;
    vp.setPlayhead(t);
    chipDirtyRef.current = true;
    bufDomDirtyRef.current = true;
  }, []);

  const selectEvent = useCallback(
    (ev: PipelineEvent | null, jumpPlayhead = true, dependency: TimelineDependency | null = null) => {
      const vp = vpRef.current;
      if (!vp) return;
      vp.selectedEvent = ev;
      vp.selectedDependency = dependency;
      setSelectedDependency(dependency);
      vp.highlightedIrLine = null;
      vp.markDirty('data', 'overlay', 'memory');
      chipDirtyRef.current = true;
      setSelectedEvent(ev);
      setActiveIrLine(ev?.irLine || null);
      if (ev && jumpPlayhead) {
        setIsPlaying(false);
        playingRef.current = false;
        setPlayhead(ev.start + (ev.end - ev.start) * 0.52);
        ensureEventVisible(ev);
      }
    },
    [ensureEventVisible, setPlayhead]
  );

  const setBufferFilter = useCallback((bufId: string | null) => {
    const vp = vpRef.current;
    if (!vp) return;
    vp.selectedBufId = bufId;
    vp.markDirty('data', 'memory');
    chipDirtyRef.current = true;
    setSelectedBufId(bufId);
    const memId = getBufferMemory(bufId, vp.store.bufferPlanMap);
    if (memId) {
      setMemoryBuffer((prev) => (prev === 'ALL' ? prev : memId));
    }
  }, []);

  const toggleBufferFilter = useCallback(
    (bufId: string) => {
      const cur = vpRef.current?.selectedBufId ?? null;
      setBufferFilter(cur === bufId ? null : bufId);
    },
    [setBufferFilter]
  );

  const findNearestEventOnTrack = useCallback(
    (trackIdx: number, routeFilter?: string[]): PipelineEvent | null => {
      const store = storeRef.current;
      const vp = vpRef.current;
      if (!store || !vp) return null;
      let candidates = store.trackEvents[trackIdx] ?? [];
      if (routeFilter && routeFilter.length > 0) {
        const filtered = candidates.filter((ev) =>
          (ev.routes ?? []).some((rk) => routeFilter.includes(rk))
        );
        if (filtered.length > 0) candidates = filtered;
      }
      if (candidates.length === 0) return null;
      const t = vp.playhead;
      const live = candidates.find((ev) => ev.start <= t && t <= ev.end);
      if (live) return live;
      // Prefer an event matching the currently selected iteration if available
      const selIter = vp.selectedEvent?.iterId;
      if (selIter !== undefined) {
        const sameIter = candidates.find((ev) => ev.iterId === selIter);
        if (sameIter) return sameIter;
      }
      let best = candidates[0];
      let bestDist = Infinity;
      for (const ev of candidates) {
        const mid = (ev.start + ev.end) * 0.5;
        const d = Math.abs(mid - t);
        if (d < bestDist) {
          bestDist = d;
          best = ev;
        }
      }
      return best;
    },
    []
  );

  const clearRangeSelection = useCallback(() => {
    const vp = vpRef.current;
    if (!vp) return;
    vp.rangeSelection = null;
    vp.markDirty('overlay', 'memory');
    setRangeSelection(null);
    chipDirtyRef.current = true;
  }, []);

  const stepPlayhead = useCallback(
    (dir: -1 | 1) => {
      const store = storeRef.current;
      const vp = vpRef.current;
      if (!store || !vp) return;
      setIsPlaying(false);
      playingRef.current = false;
      const delta = store.mode === 'cycle' ? 12 : 0.8;
      setPlayhead(vp.playhead + dir * delta);
    },
    [setPlayhead]
  );

  // Sync vertical & horizontal custom scrollbars directly via DOM refs
  const updateTimelineScrollbars = useCallback(() => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;

    // Vertical scrollbar
    const vTrack = vScrollTrackRef.current;
    const vThumb = vScrollThumbRef.current;
    if (vTrack && vThumb) {
      const { totalHeight } = store.getLayoutRows();
      const maxScroll = Math.max(0, totalHeight - vp.height);
      if (maxScroll <= 1 || totalHeight <= 1) {
        vTrack.style.opacity = '0';
        vTrack.style.pointerEvents = 'none';
      } else {
        const trackH = Math.max(20, vTrack.clientHeight);
        const thumbH = Math.max(28, (vp.height / totalHeight) * trackH);
        const top = (vp.scrollY / maxScroll) * (trackH - thumbH);
        vTrack.style.opacity = '1';
        vTrack.style.pointerEvents = 'auto';
        vThumb.style.height = `${thumbH}px`;
        vThumb.style.transform = `translateY(${Math.round(top)}px)`;
      }
    }

    // Horizontal scrollbar
    const hTrack = hScrollTrackRef.current;
    const hThumb = hScrollThumbRef.current;
    if (hTrack && hThumb) {
      const [vs, ve] = vp.getVisibleDomain();
      const span = ve - vs;
      const maxT = Math.max(1e-6, store.maxTime);
      const ratio = Math.min(1, span / maxT);
      if (ratio >= 0.995) {
        hTrack.style.opacity = '0';
        hTrack.style.pointerEvents = 'none';
      } else {
        const trackW = Math.max(20, hTrack.clientWidth);
        const thumbW = Math.max(32, ratio * trackW);
        const maxStart = Math.max(1e-6, maxT - span);
        const left = Math.max(0, Math.min(1, vs / maxStart)) * (trackW - thumbW);
        hTrack.style.opacity = '1';
        hTrack.style.pointerEvents = 'auto';
        hThumb.style.width = `${thumbW}px`;
        hThumb.style.transform = `translateX(${Math.round(left)}px)`;
      }
    }
  }, []);

  // Sync vertical scroll clamping on lane tree & canvas
  const setTimelineScrollY = useCallback(
    (nextY: number) => {
      const store = storeRef.current;
      const vp = vpRef.current;
      if (!store || !vp) return;
      const { totalHeight } = store.getLayoutRows();
      const maxScroll = Math.max(0, totalHeight - vp.height);
      const clamped = Math.round(Math.max(0, Math.min(maxScroll, nextY)));
      if (clamped !== vp.scrollY) {
        vp.scrollY = clamped;
        if (laneTreeInnerRef.current) {
          laneTreeInnerRef.current.style.transform = clamped > 0 ? `translateY(${-clamped}px)` : 'none';
        }
        vp.markDirty('base', 'data', 'overlay');
      }
      updateTimelineScrollbars();
    },
    [updateTimelineScrollbars]
  );

  // Compute range measurement statistics reactively
  const rangeStats: RangeStats | null = useMemo(() => {
    const store = storeRef.current;
    if (!store || !rangeSelection) return null;
    const s = Math.min(rangeSelection.startT, rangeSelection.endT);
    const e = Math.max(rangeSelection.startT, rangeSelection.endT);
    const span = Math.max(0.001, e - s);

    let totalOps = 0;
    const byPipe: Record<'Cube' | 'Vector' | 'MTE2', PipelineEvent[]> = { Cube: [], Vector: [], MTE2: [] };

    store.tracks.forEach((tr, idx) => {
      const vis = store.queryTrackVisible(idx, s, e);
      totalOps += vis.length;
      if (tr.pipe === 'Cube' || tr.pipe === 'Vector' || tr.pipe === 'MTE2') {
        for (const ev of vis) byPipe[tr.pipe].push(ev);
      }
    });

    return {
      spanLabel: `Δ = ${timeDisplay.format(span)} ${timeDisplay.unit}`,
      totalOps,
      cubePct: store.hasTimedWindow ? laneActivityPercent(byPipe.Cube, s, e) : null,
      vectorPct: store.hasTimedWindow ? laneActivityPercent(byPipe.Vector, s, e) : null,
      mte2Pct: store.hasTimedWindow ? laneActivityPercent(byPipe.MTE2, s, e) : null,
    };
  }, [rangeSelection, timeDisplay]);

  // Clamp tooltip position inside window
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });
  useEffect(() => {
    if (!tooltip) return;
    const el = tooltipRef.current;
    const tw = el ? el.offsetWidth : 260;
    const th = el ? el.offsetHeight : 104;
    const left = Math.min(window.innerWidth - tw - 12, tooltip.x + 14);
    const top = Math.min(window.innerHeight - th - 12, tooltip.y + 14);
    setTooltipPos({ left, top });
  }, [tooltip]);

  // Main Engine Bootstrap: ChipDatapathRenderer + CanvasRenderer + D3 Zoom + Ruler Scrub + Keyboard + rAF
  useEffect(() => {
    const store = storeRef.current;
    const vp = vpRef.current;
    const chipCanvas = canvasChipRef.current;
    const chipViewportEl = chipViewportRef.current;
    const layer0 = canvasLayer0Ref.current;
    const layer1 = canvasLayer1Ref.current;
    const layer2 = canvasLayer2Ref.current;
    const ruler = canvasRulerRef.current;
    const minimap = canvasMinimapRef.current;
    const counter = canvasCounterRef.current;
    const viewportEl = viewportRef.current;
    const minimapCont = minimapContainerRef.current;
    const counterCont = counterContainerRef.current;

    if (
      !store ||
      !vp ||
      !chipCanvas ||
      !chipViewportEl ||
      !layer0 ||
      !layer1 ||
      !layer2 ||
      !ruler ||
      !minimap ||
      !counter ||
      !viewportEl
    ) {
      return;
    }

    const chipRenderer = new ChipDatapathRenderer(
      store,
      chipCanvas,
      chipZoomBadgeRef.current,
      () => {
        if (gmPagerLayerRef.current) {
          const { x, y, k } = chipRenderer.transform;
          gmPagerLayerRef.current.style.transform = `translate(${x}px, ${y}px) scale(${k})`;
        }
        chipDirtyRef.current = true;
      }
    );
    chipRendererRef.current = chipRenderer;

    const renderer = new CanvasRenderer(store, vp, {
      layer0,
      layer1,
      layer2,
      ruler,
      minimap,
      counter,
      counterAxis: canvasCounterAxisRef.current,
      minimapBrush: minimapBrushRef.current,
      minimapShadeLeft: minimapShadeLeftRef.current,
      minimapShadeRight: minimapShadeRightRef.current,
      minimapZoomBadge: minimapZoomBadgeRef.current,
      watermarkValEls: watermarkValRefs.current,
      statusRange: statusRangeRef.current,
      statusCulled: statusCulledRef.current,
      statusFps: statusFpsRef.current,
    });
    rendererRef.current = renderer;

    // 1. Timeline D3 Zoom setup (Ctrl/Cmd+Wheel zooms, left-drag pans horizontally; plain wheel scrolls vertically)
    const zoomBehavior = d3
      .zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([1, 80])
      .filter((event: MouseEvent | WheelEvent) => {
        if (event.type === 'wheel') return event.ctrlKey || event.metaKey;
        if (event.type === 'mousedown' && event.shiftKey) return false;
        return event.button === 0;
      })
      .on('zoom', (event: d3.D3ZoomEvent<HTMLCanvasElement, unknown>) => {
        vp.setTransform(event.transform);
        updateLaneTreeUtilization();
        updateTimelineScrollbars();
        chipDirtyRef.current = true;
      });

    const d3Selection = d3.select(layer2).call(zoomBehavior);
    zoomBehaviorRef.current = zoomBehavior;
    d3SelectionRef.current = d3Selection;

    const updateZoomExtents = () => {
      zoomBehavior
        .translateExtent([
          [0, 0],
          [vp.width, vp.height],
        ])
        .extent([
          [0, 0],
          [vp.width, vp.height],
        ]);
    };

    let hasInitialChipFit = false;
    const handleResize = () => {
      if (chipRenderer.resize()) {
        if (!hasInitialChipFit) {
          chipRenderer.showInitialOverview();
          hasInitialChipFit = true;
        }
        chipDirtyRef.current = true;
      }
      const rect = viewportEl.getBoundingClientRect();
      const rulerRect = ruler.getBoundingClientRect();
      const effW = rect.width > 10 ? rect.width : rulerRect.width;
      const effH = rect.height > 10 ? rect.height : vp.height;
      if (effW > 10) {
        vp.resize(effW, effH);
        renderer.syncCanvasSizes();
        updateZoomExtents();
        setTimelineScrollY(vp.scrollY);
        vp.markAllDirty();
        updateLaneTreeUtilization();
        updateTimelineScrollbars();
      }
    };

    const ro = new ResizeObserver(handleResize);
    ro.observe(chipViewportEl);
    ro.observe(viewportEl);
    ro.observe(ruler);
    if (minimapCont) ro.observe(minimapCont);
    if (counterCont) ro.observe(counterCont);
    window.addEventListener('resize', handleResize);
    handleResize();
    const firstLane = store.getLayoutRows().rows.find(row => row.type === 'lane');
    if (firstLane) setTimelineScrollY(firstLane.y);

    let disposed = false;
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => {
        if (disposed) return;
        handleResize();
        chipDirtyRef.current = true;
        vp.markAllDirty();
      });
    }

    // 2. Chip Canvas Pointer Events (All-Component Hover Tooltip + Click Track/Lineage/Buffer Sync)
    let chipDownPos: { x: number; y: number } | null = null;
    let didChipDrag = false;

    const focusTrackLane = (trackIdx: number, preferredEv: PipelineEvent | null) => {
      const tr = store.tracks[trackIdx];
      if (!tr) return;
      const grp = store.groups.find((g) => g.id === tr.group);
      if (grp && grp.collapsed) {
        grp.collapsed = false;
        setTreeRevision((r) => r + 1);
      }
      vp.highlightedTrackIdx = trackIdx;
      setHighlightedTrackIdx(trackIdx);
      vp.markDirty('base', 'data');
      chipDirtyRef.current = true;

      // Scroll timeline vertically so the target lane is clearly in view
      const { rows } = store.getLayoutRows();
      const targetRow = rows.find((r) => r.type === 'lane' && r.trackIdx === trackIdx);
      if (targetRow) {
        const targetScroll = Math.max(0, targetRow.y - Math.max(24, (vp.height - targetRow.h) * 0.42));
        setTimelineScrollY(targetScroll);
      }

      if (preferredEv) {
        setBufferFilter(null);
        selectEvent(preferredEv, false);
        ensureEventVisible(preferredEv);
      }
    };

    const onChipDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      chipDownPos = { x: e.clientX, y: e.clientY };
      didChipDrag = false;
    };

    let chipPointer: { x: number; y: number } | null = null;
    const updateChipHover = (x: number, y: number, onlyIfChanged = false) => {
      const hit = chipRenderer.hitTestClient(x, y, showSyncStallRef.current);
      const prevKey = chipHitKey(chipRenderer.hoveredHit);
      const nextKey = chipHitKey(hit);
      if (onlyIfChanged && prevKey === nextKey) return;
      if (prevKey !== nextKey) {
        chipRenderer.hoveredHit = hit;
        chipDirtyRef.current = true;
      }
      chipCanvas.style.cursor = hit && hit.kind !== 'surface' ? 'pointer' : '';
      if (hit && hit.kind !== 'surface') {
        setTooltip({ kind: 'chip', hit, x, y });
      } else {
        setTooltip(null);
      }
    };

    const onChipMove = (e: MouseEvent) => {
      if (chipDownPos && Math.hypot(e.clientX - chipDownPos.x, e.clientY - chipDownPos.y) > 4) {
        didChipDrag = true;
      }
      chipPointer = { x: e.clientX, y: e.clientY };
      updateChipHover(e.clientX, e.clientY);
    };

    const onChipLeave = () => {
      chipPointer = null;
      chipDownPos = null;
      chipCanvas.style.cursor = '';
      if (chipRenderer.hoveredHit !== null) {
        chipRenderer.hoveredHit = null;
        chipDirtyRef.current = true;
      }
      setTooltip(null);
    };

    const onChipClick = (e: MouseEvent) => {
      chipDownPos = null;
      if (didChipDrag) {
        didChipDrag = false;
        return;
      }
      const hit = chipRenderer.hitTestClient(e.clientX, e.clientY, showSyncStallRef.current);
      if (!hit || hit.kind === 'surface') {
        setBufferFilter(null);
        selectEvent(null, false);
        vp.highlightedTrackIdx = null;
        setHighlightedTrackIdx(null);
        vp.markDirty('base', 'data', 'overlay');
        chipDirtyRef.current = true;
        return;
      }

      if (hit.kind === 'unlocatedTransfers') {
        const events = [...new Set(hit.transfers.map(t => t.ev))];
        const index = events.findIndex(ev => ev.id === vp.selectedEvent?.id);
        const next = events[(index + 1) % events.length];
        focusTrackLane(next.trackIdx, next);
        setActiveRightTab('ir');
        setDrawerOpen(true);
      } else if (hit.kind === 'slot') {
        if (hit.accessEvent) {
          focusTrackLane(hit.accessEvent.trackIdx, hit.accessEvent);
          setActiveRightTab('ir');
          setDrawerOpen(true);
        } else if (hit.buf) {
          toggleBufferFilter(hit.buf.id);
          setActiveRightTab('buf');
        } else {
          setBufferFilter(null);
        }
      } else if (hit.kind === 'compute') {
        const ev = hit.active?.ev ?? findNearestEventOnTrack(hit.trackIdx);
        focusTrackLane(hit.trackIdx, ev);
      } else if (hit.kind === 'port' || hit.kind === 'bus') {
        const track = hit.kind === 'port' ? hit.port.trackIdx : hit.route.trackIdx;
        const keys = hit.kind === 'port' ? hit.port.routes : [hit.routeKey];
        const index = hit.samples.findIndex(s => s.ev.id === vp.selectedEvent?.id);
        const ev = hit.samples.length ? hit.samples[(index + 1) % hit.samples.length].ev : findNearestEventOnTrack(track, keys);
        focusTrackLane(ev?.trackIdx ?? track, ev);
        if (ev?.gmOperandName || ev?.gmAccess) {
          setActiveRightTab('ir');
          setDrawerOpen(true);
        }
      } else if (hit.kind === 'sync') {
        const ev =
          hit.sync.waitEvent ??
          hit.sync.producerEvent ??
          findNearestEventOnTrack(hit.sync.trackIdx);
        focusTrackLane(hit.sync.trackIdx, ev);
      } else if (hit.kind === 'subunit') {
        if (hit.trackIdx !== null) {
          const ev = hit.active?.ev ?? findNearestEventOnTrack(hit.trackIdx);
          focusTrackLane(hit.trackIdx, ev);
        } else {
          chipRenderer.focusCamera('aic', true);
          setCameraFocus('aic');
        }
      }
    };

    chipCanvas.addEventListener('mousedown', onChipDown);
    chipCanvas.addEventListener('mousemove', onChipMove);
    chipCanvas.addEventListener('mouseleave', onChipLeave);
    chipCanvas.addEventListener('click', onChipClick);

    // 3. Top Ruler Direct Playhead Scrubbing
    const scrubAtClientX = (clientX: number) => {
      const rect = ruler.getBoundingClientRect();
      const mx = Math.max(0, Math.min(rect.width, clientX - rect.left));
      const t = vp.currentXScale.invert(mx);
      setIsPlaying(false);
      playingRef.current = false;
      setPlayhead(t);
    };

    const onRulerDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      isScrubbingRulerRef.current = true;
      scrubAtClientX(e.clientX);
    };

    const onRulerMove = (e: MouseEvent) => {
      const rect = ruler.getBoundingClientRect();
      vp.cursorX = e.clientX - rect.left;
      vp.markDirty('overlay', 'ruler', 'counter', 'memory');
    };

    const onRulerLeave = () => {
      if (!isScrubbingRulerRef.current) {
        vp.cursorX = null;
        vp.markDirty('overlay', 'ruler', 'counter', 'memory');
      }
    };

    ruler.addEventListener('mousedown', onRulerDown);
    ruler.addEventListener('mousemove', onRulerMove);
    ruler.addEventListener('mouseleave', onRulerLeave);

    // 4. Timeline Canvas Pointer Events
    const hitTestAt = (mx: number, my: number): PipelineEvent | null => {
      const layout = store.getLayoutRows();
      const absY = my + vp.scrollY;
      const row = layout.rows.find(
        (r): r is Extract<typeof r, { type: 'lane' }> =>
          r.type === 'lane' && absY >= r.y && absY < r.y + r.h
      );
      if (!row) return null;
      const t = vp.currentXScale.invert(mx);
      return store.hitTest(row.trackIdx, t, Math.floor((absY - row.y) / LANE_HEIGHT), t - vp.currentXScale.invert(mx - TIMELINE_MARKER_PX));
    };

    const onMouseMove = (e: MouseEvent) => {
      const rect = layer2.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      vp.cursorX = mx;
      vp.markDirty('overlay', 'ruler', 'counter', 'memory');

      if (isRangeDraggingRef.current) {
        return;
      }

      const edge = renderer.hitTestDependency(mx, my);
      layer2.style.cursor = edge ? 'pointer' : '';
      if (edge) {
        // Keep the hover source alive while following its selected-mode arrows.
        setTooltip(null);
        return;
      }
      const hit = hitTestAt(mx, my);
      if (hit !== vp.hoveredEvent) {
        vp.hoveredEvent = hit;
        vp.markDirty('data', 'overlay', 'memory');
      }
      if (hit) {
        setTooltip({ kind: 'event', event: hit, x: e.clientX, y: e.clientY });
      } else {
        setTooltip(null);
      }
    };

    const onMouseLeave = () => {
      if (isRangeDraggingRef.current) return;
      layer2.style.cursor = '';
      vp.cursorX = null;
      if (vp.hoveredEvent) {
        vp.hoveredEvent = null;
        vp.markDirty('data', 'memory');
      }
      vp.markDirty('overlay', 'ruler', 'counter', 'memory');
      setTooltip(null);
    };

    let isCanvasPanning = false;
    let didDragCanvas = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragStartScrollY = 0;

    const onTimelineWheel = (e: WheelEvent) => {
      // Ctrl/Cmd + Wheel (including trackpad pinch) is handled by d3.zoom for horizontal zoom
      if (e.ctrlKey || e.metaKey) return;
      e.preventDefault();
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        const rawDx = e.shiftKey && Math.abs(e.deltaX) < 1 ? e.deltaY : e.deltaX;
        d3Selection.call(zoomBehavior.translateBy, -rawDx / vp.transform.k, 0);
      } else {
        setTimelineScrollY(vp.scrollY + e.deltaY * 0.75);
      }
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      if (e.shiftKey) {
        const rect = layer2.getBoundingClientRect();
        const mx = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        isRangeDraggingRef.current = true;
        setIsRangeDragging(true);
        setTooltip(null);
        const anchorT = Math.min(store.maxTime, Math.max(0, vp.currentXScale.invert(mx)));
        rangeAnchorTRef.current = anchorT;
        const sel: RangeSelection = { startT: anchorT, endT: anchorT };
        vp.rangeSelection = sel;
        vp.markDirty('overlay');
        return;
      }
      isCanvasPanning = true;
      didDragCanvas = false;
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      dragStartScrollY = vp.scrollY;
    };

    const onWindowMouseMove = (e: MouseEvent) => {
      if (isScrubbingRulerRef.current) {
        scrubAtClientX(e.clientX);
        return;
      }
      if (isRangeDraggingRef.current) {
        const rect = layer2.getBoundingClientRect();
        const mx = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        vp.cursorX = mx;
        const curT = Math.min(store.maxTime, Math.max(0, vp.currentXScale.invert(mx)));
        const sel: RangeSelection = { startT: rangeAnchorTRef.current, endT: curT };
        vp.rangeSelection = sel;
        vp.markDirty('overlay', 'ruler', 'counter', 'memory');
        chipDirtyRef.current = true;
        setRangeSelection(sel);
        setTooltip(null);
        return;
      }
      if (isCanvasPanning) {
        const dx = e.clientX - dragStartX;
        const dy = e.clientY - dragStartY;
        if (Math.hypot(dx, dy) > 4) {
          didDragCanvas = true;
        }
        setTimelineScrollY(dragStartScrollY - dy);
      }
    };

    const onWindowMouseUp = () => {
      if (isScrubbingRulerRef.current) {
        isScrubbingRulerRef.current = false;
      }
      if (isCanvasPanning) {
        isCanvasPanning = false;
      }
      if (isRangeDraggingRef.current) {
        isRangeDraggingRef.current = false;
        setIsRangeDragging(false);
        if (
          vp.rangeSelection &&
          Math.abs(vp.rangeSelection.endT - vp.rangeSelection.startT) < store.maxTime * 0.002
        ) {
          clearRangeSelection();
        } else if (vp.rangeSelection) {
          setRangeSelection({ ...vp.rangeSelection });
          chipDirtyRef.current = true;
        }
      }
    };

    const onClick = (e: MouseEvent) => {
      if (e.shiftKey) return;
      if (didDragCanvas) {
        didDragCanvas = false;
        return;
      }
      const rect = layer2.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const edge = renderer.hitTestDependency(mx, my);
      if (edge) {
        const receiver = store.eventMap.get(edge.toEventId);
        if (receiver) {
          setBufferFilter(null);
          selectEvent(receiver, false, edge);
          setActiveRightTab('ir');
          setDrawerOpen(true);
          setTooltip(null);
          return;
        }
      }
      const hit = hitTestAt(mx, my);
      if (hit) {
        setBufferFilter(null);
        setActiveRightTab('ir');
        setDrawerOpen(true);
      }
      selectEvent(hit, true);
    };

    layer2.addEventListener('wheel', onTimelineWheel, { passive: false });
    layer2.addEventListener('mousemove', onMouseMove);
    layer2.addEventListener('mouseleave', onMouseLeave);
    layer2.addEventListener('mousedown', onMouseDown);
    layer2.addEventListener('click', onClick);
    window.addEventListener('mousemove', onWindowMouseMove);
    window.addEventListener('mouseup', onWindowMouseUp);

    // 5. Keyboard Navigation (←/→, W/S/A/D, Esc)
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const activeTag = document.activeElement?.tagName;
      if (activeTag && ['INPUT', 'SELECT', 'TEXTAREA'].includes(activeTag)) return;

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepPlayhead(-1);
        return;
      }
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepPlayhead(1);
        return;
      }

      const key = e.key.toLowerCase();
      const anchor: [number, number] = [vp.cursorX ?? vp.width / 2, 0];
      if (key === 'w') {
        d3Selection.call(zoomBehavior.scaleBy, 1.35, anchor);
      } else if (key === 's') {
        d3Selection.call(zoomBehavior.scaleBy, 1 / 1.35, anchor);
      } else if (key === 'a') {
        d3Selection.call(zoomBehavior.translateBy, 90 / vp.transform.k, 0);
      } else if (key === 'd') {
        d3Selection.call(zoomBehavior.translateBy, -90 / vp.transform.k, 0);
      } else if (key === 'escape') {
        selectEvent(null, false);
        setBufferFilter(null);
        clearRangeSelection();
        vp.highlightedIrLine = null;
        vp.highlightedTrackIdx = null;
        setActiveIrLine(null);
        setHighlightedTrackIdx(null);
        vp.markDirty('base', 'data', 'overlay');
        chipDirtyRef.current = true;
      }
    };
    window.addEventListener('keydown', onKeyDown);

    // Helper: derive live executing HIVM IR lines from active events at current playhead T
    const syncLiveIrFromEval = (evalRes: ReturnType<TimelineStore['evaluateAtTime']>) => {
      const map: Record<number, LiveIrLineInfo> = {};
      let primaryLine: number | null = null;
      let primaryPriority = -1;

      for (const { ev } of evalRes.activeEvents) {
        if (!ev.irLine) continue;
        const tr = store.tracks[ev.trackIdx];
        const shortPipe =
          ev.pipe === 'Vector'
            ? tr?.group === 'AIV-1'
              ? 'Vec1'
              : 'Vec0'
            : ev.pipe === 'Scalar'
              ? 'Sca'
              : ev.pipe;
        const col = streamColor(ev.stream).hex;
        if (!map[ev.irLine]) {
          map[ev.irLine] = { color: col, badges: [shortPipe] };
        } else if (!map[ev.irLine].badges.includes(shortPipe)) {
          map[ev.irLine].badges.push(shortPipe);
        }
        const prio =
          ev.pipe === 'Cube'
            ? 5
            : ev.pipe === 'Vector'
              ? 4
              : ev.pipe === 'FixP'
                ? 3
                : ev.pipe === 'MTE2' || ev.pipe === 'MTE3'
                  ? 2
                  : 1;
        if (prio > primaryPriority) {
          primaryPriority = prio;
          primaryLine = ev.irLine;
        }
      }

      const sig = Object.entries(map)
        .sort(([a], [b]) => Number(a) - Number(b))
        .map(([line, info]) => `${line}:${info.badges.join(',')}`)
        .join('|');

      if (sig !== lastLiveIrSigRef.current) {
        lastLiveIrSigRef.current = sig;
        setLiveIrLines(map);
        if (
          (playingRef.current || isScrubbingRulerRef.current) &&
          activeRightTabRef.current === 'ir' &&
          primaryLine !== null &&
          primaryLine !== lastAutoScrollIrRef.current &&
          !irScrollRef.current?.closest('[data-source-searching]')
        ) {
          lastAutoScrollIrRef.current = primaryLine;
          const el = irScrollRef.current?.querySelector(`[data-ir-line="${primaryLine}"]`);
          if (el) {
            el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
          }
        }
      }

    };

    const syncLiveStalls = (evalRes: ReturnType<TimelineStore['evaluateAtTime']>) => {
      const stallItems: LiveStallItem[] = [];
      const seenEventIds = new Set<number>();
      for (const s of evalRes.crossCoreSyncs) {
        if (s.status === 'waiting') {
          if (s.waitEvent) seenEventIds.add(s.waitEvent.id);
          stallItems.push({
            id: `sync_${s.id}`,
            unit: `${s.targetCore} ${s.flagName}`,
            reason: `等待 ${s.flagName}`,
            trackIdx: s.trackIdx,
            ev: s.waitEvent,
          });
        }
      }
      for (const a of evalRes.activeEvents) {
        if (!a.isStalled || seenEventIds.has(a.ev.id)) continue;
        seenEventIds.add(a.ev.id);
        const tr = store.tracks[a.ev.trackIdx];
        const unitLabel = a.ev.computeUnit
          ? store.hardwareProfile.computeCards[a.ev.computeUnit].title
          : `${tr?.group ?? ''} ${a.ev.pipe}`.trim();
        stallItems.push({
          id: `ev_${a.ev.id}`,
          unit: unitLabel,
          reason: a.stallLabel ?? '等待依赖',
          trackIdx: a.ev.trackIdx,
          ev: a.ev,
        });
      }
      const stallSig = stallItems.map((it) => `${it.id}:${it.reason}`).join('|');
      if (stallSig !== lastLiveStallSigRef.current) {
        lastLiveStallSigRef.current = stallSig;
        setLiveStalls(stallItems);
      }
    };

    // 6. Main synchronized rAF render loop
    let rafId = 0;
    let lastTick = performance.now();
    let lastDomSync = 0;

    let replayEval: ReturnType<TimelineStore['evaluateAtTime']> | undefined;
    let lastGmTime = NaN;
    let lastGmEvents: PipelineEvent[] | undefined;
    const loop = (now: number) => {
      const dt = Math.min(0.05, (now - lastTick) / 1000);
      lastTick = now;

      if (playingRef.current) {
        const rate = store.mode === 'cycle' ? 90 : 5.5;
        let nextT = vp.playhead + dt * rate * speedRef.current;
        if (nextT > store.maxTime) nextT = 0;
        vp.setPlayhead(nextT);
        chipDirtyRef.current = true;
        bufDomDirtyRef.current = true;
      }

      // Render chip datapath whenever playhead/zoom/state changes or while playing
      let evalRes = replayEval;
      if (chipDirtyRef.current || playingRef.current || !evalRes) {
        evalRes = replayEval = store.evaluateAtTime(vp.playhead);
        if (layoutModeRef.current !== 'timeline' && layoutModeRef.current !== 'memory') {
          const lineage = lineageModeRef.current
            ? computeDataLineage(store, vp.selectedEvent, vp.selectedBufId, vp.playhead)
            : null;
          let heatmap: WindowHeatmapData | null = null;
          if (heatmapModeRef.current && (store.hasTimedWindow || store.bundle.onChipPmu)) {
            const rs = vp.rangeSelection;
            const hasRange = rs !== null && Math.abs(rs.endT - rs.startT) > 1e-4;
            const [winStart, winEnd] = hasRange
              ? [Math.min(rs.startT, rs.endT), Math.max(rs.startT, rs.endT)]
              : vp.getVisibleDomain();
            const winSource: 'viewport' | 'range' = hasRange ? 'range' : 'viewport';
            const hmSig = `${store.bundle.id}|${store.foldMicroOps ? 1 : 0}|${store.events.length}|${store.mode}|${winSource}|${winStart.toFixed(2)}|${winEnd.toFixed(2)}`;
            if (hmSig !== lastHeatmapSigRef.current || !lastHeatmapDataRef.current) {
              const computed = computeWindowHeatmap(store, winStart, winEnd, winSource);
              lastHeatmapSigRef.current = hmSig;
              lastHeatmapDataRef.current = computed;
              setWindowHeatmap(computed);
            }
            heatmap = lastHeatmapDataRef.current;
          }
          if (vp.playhead !== lastGmTime || store.events !== lastGmEvents) {
            let pages = gmPagesRef.current;
            for (const [id, stat] of Object.entries(store.gmStats)) {
              if (!stat.gmGroup) continue;
              const current = pages[id] ?? 0;
              const next = activeGmPage(store.hardwareProfile.memModules[id].vp.h, stat.gmGroup.allocations, evalRes.gmTransfers, current);
              if (next !== current) pages = { ...pages, [id]: next };
            }
            if (pages !== gmPagesRef.current) updateGmPages(pages);
            lastGmTime = vp.playhead;
            lastGmEvents = store.events;
          }
          const pagesChanged = chipRenderer.gmPages !== gmPagesRef.current;
          chipRenderer.gmPages = gmPagesRef.current;
          chipRenderer.render(evalRes, {
            selectedEvent: vp.selectedEvent,
            selectedBufId: vp.selectedBufId,
            highlightedTrackIdx: vp.highlightedTrackIdx,
            flowStyle: flowStyleRef.current,
            lineage,
            showSyncStall: showSyncStallRef.current,
            heatmap,
          });
          if (showSyncStallRef.current) syncLiveStalls(evalRes);
          if (pagesChanged && chipPointer) updateChipHover(chipPointer.x, chipPointer.y);
          else if (chipPointer && chipRenderer.hoveredHit?.kind === 'slot') {
            updateChipHover(chipPointer.x, chipPointer.y, true);
          }
        }
        if (activeRightTabRef.current === 'ir') syncLiveIrFromEval(evalRes);
        chipDirtyRef.current = false;
      }

      // Render timeline layers only when dirty
      if (layoutModeRef.current !== 'chip') {
        renderer.renderFrame(timeDisplayRef.current, layoutModeRef.current !== 'memory', visibleMemoryModeRef.current === 'curve');
      }

      // Render Address × Time Memory Viewer when dirty
      if (vp.dirty.memory && visibleMemoryModeRef.current === 'lifetime') {
        memoryRenderTriggerRef.current?.();
        vp.dirty.memory = false;
      }

      // Throttled live DOM updates (live time badge + Buffer Version table)
      if (liveTimePillRef.current && liveTimeValueRef.current) {
        const value = timeDisplayRef.current.format(vp.playhead);
        if (liveTimeValueRef.current.textContent !== value) liveTimeValueRef.current.textContent = value;
        const time = String(vp.playhead);
        if (liveTimePillRef.current.dataset.replayTime !== time) liveTimePillRef.current.dataset.replayTime = time;
      }
      if (gmTooltipBytesRef.current && chipRenderer.lastEval && chipRenderer.hoveredHit?.kind === 'gmAllocation') {
        const allocation = chipRenderer.hoveredHit.allocation;
        const totals = gmTransferTotals([allocation], chipRenderer.lastEval.gmTransfers);
        const coverage = (allocation.operandOnly || allocation.launchArgument !== undefined) && allocation.baseAddress === undefined
          ? 'GM 偏移未知' : `已覆盖 ${formatGmSize(totals.coveredBytes / 1024)}`;
        const text = `${coverage} · 累计读 ${formatGmSize(totals.readBytes / 1024)} · 累计写 ${formatGmSize(totals.writeBytes / 1024)}`;
        if (gmTooltipBytesRef.current.textContent !== text) gmTooltipBytesRef.current.textContent = text;
      }

      if (
        evalRes &&
        activeRightTabRef.current === 'buf' &&
        bufDomDirtyRef.current && (!playingRef.current || now - lastDomSync > 90)
      ) {
        setBufStatesSnapshot(new Map(evalRes.bufStates));
        bufDomDirtyRef.current = false;
        lastDomSync = now;
      }

      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener('resize', handleResize);
      chipRenderer.destroy();
      d3Selection.on('.zoom', null);
      chipCanvas.removeEventListener('mousedown', onChipDown);
      chipCanvas.removeEventListener('mousemove', onChipMove);
      chipCanvas.removeEventListener('mouseleave', onChipLeave);
      chipCanvas.removeEventListener('click', onChipClick);
      ruler.removeEventListener('mousedown', onRulerDown);
      ruler.removeEventListener('mousemove', onRulerMove);
      ruler.removeEventListener('mouseleave', onRulerLeave);
      layer2.removeEventListener('wheel', onTimelineWheel);
      layer2.removeEventListener('mousemove', onMouseMove);
      layer2.removeEventListener('mouseleave', onMouseLeave);
      layer2.removeEventListener('mousedown', onMouseDown);
      layer2.removeEventListener('click', onClick);
      window.removeEventListener('mousemove', onWindowMouseMove);
      window.removeEventListener('mouseup', onWindowMouseUp);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [
    clearRangeSelection,
    ensureEventVisible,
    findNearestEventOnTrack,
    focusDomain,
    selectEvent,
    setBufferFilter,
    setPlayhead,
    setTimelineScrollY,
    stepPlayhead,
    toggleBufferFilter,
    updateGmPages,
    updateLaneTreeUtilization,
    updateTimelineScrollbars,
  ]);

  // Minimap Drag / Resize Brush Interaction
  useEffect(() => {
    const store = storeRef.current;
    const vp = vpRef.current;
    const container = minimapContainerRef.current;
    const brush = minimapBrushRef.current;
    const canvas = canvasMinimapRef.current;
    if (!store || !vp || !container || !brush || !canvas) return;

    const handleL = brush.querySelector<HTMLDivElement>('[data-handle="left"]');
    const handleR = brush.querySelector<HTMLDivElement>('[data-handle="right"]');

    let dragMode: 'move' | 'left' | 'right' | null = null;
    let startX = 0;
    let initDomain: [number, number] = [0, 0];

    const onDown = (dragType: 'move' | 'left' | 'right', e: MouseEvent) => {
      e.stopPropagation();
      dragMode = dragType;
      startX = e.clientX;
      initDomain = vp.getVisibleDomain();
    };

    const onBrushDown = (e: MouseEvent) => onDown('move', e);
    const onLeftDown = (e: MouseEvent) => onDown('left', e);
    const onRightDown = (e: MouseEvent) => onDown('right', e);

    const onContainerDown = (e: MouseEvent) => {
      if (e.target !== canvas) return;
      const rect = container.getBoundingClientRect();
      const ratio = (e.clientX - rect.left) / rect.width;
      const centerT = ratio * store.maxTime;
      const [vs, ve] = vp.getVisibleDomain();
      const half = (ve - vs) / 2;
      const newStart = Math.max(0, Math.min(store.maxTime - (ve - vs), centerT - half));
      focusDomain(newStart, newStart + (ve - vs), false);
    };

    const onWinMove = (e: MouseEvent) => {
      if (!dragMode) return;
      const rect = container.getBoundingClientRect();
      const dt = ((e.clientX - startX) / rect.width) * store.maxTime;
      let [s, en] = initDomain;
      const span = en - s;
      const minSpan = store.maxTime / 80;
      if (dragMode === 'move') {
        s = Math.max(0, Math.min(store.maxTime - span, s + dt));
        en = s + span;
      } else if (dragMode === 'left') {
        s = Math.max(0, Math.min(en - minSpan, s + dt));
      } else if (dragMode === 'right') {
        en = Math.min(store.maxTime, Math.max(s + minSpan, en + dt));
      }
      focusDomain(s, en, false);
    };

    const onWinUp = () => {
      dragMode = null;
    };

    const onMinimapWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = container.getBoundingClientRect();
      if (rect.width < 10) return;
      const cursorT = Math.max(
        0,
        Math.min(store.maxTime, ((e.clientX - rect.left) / rect.width) * store.maxTime)
      );
      const [vs, ve] = vp.getVisibleDomain();
      const span = Math.max(1e-6, ve - vs);
      const minSpan = store.maxTime / 80;
      const clampedDelta = Math.max(-240, Math.min(240, e.deltaY));
      const factor = Math.pow(1.0022, clampedDelta);
      const nextSpan = Math.max(minSpan, Math.min(store.maxTime, span * factor));

      const insideBrush = cursorT >= vs && cursorT <= ve;
      const anchorT = insideBrush ? cursorT : (vs + ve) * 0.5;
      const anchorRatio = insideBrush ? (cursorT - vs) / span : 0.5;
      const nextStart = Math.max(
        0,
        Math.min(store.maxTime - nextSpan, anchorT - anchorRatio * nextSpan)
      );
      focusDomain(nextStart, nextStart + nextSpan, false);
    };

    brush.addEventListener('mousedown', onBrushDown);
    handleL?.addEventListener('mousedown', onLeftDown);
    handleR?.addEventListener('mousedown', onRightDown);
    container.addEventListener('mousedown', onContainerDown);
    container.addEventListener('wheel', onMinimapWheel, { passive: false });
    window.addEventListener('mousemove', onWinMove);
    window.addEventListener('mouseup', onWinUp);

    return () => {
      brush.removeEventListener('mousedown', onBrushDown);
      handleL?.removeEventListener('mousedown', onLeftDown);
      handleR?.removeEventListener('mousedown', onRightDown);
      container.removeEventListener('mousedown', onContainerDown);
      container.removeEventListener('wheel', onMinimapWheel);
      window.removeEventListener('mousemove', onWinMove);
      window.removeEventListener('mouseup', onWinUp);
    };
  }, [focusDomain]);

  // Draggable Horizontal Splitter Handler
  const handleSplitterMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    const ws = centerWorkspaceRef.current;
    if (!ws) return;
    setIsSplitting(true);

    const onMove = (ev: MouseEvent) => {
      const rect = ws.getBoundingClientRect();
      const pct = ((ev.clientY - rect.top) / rect.height) * 100;
      setChipPanePct(Math.max(22, Math.min(78, pct)));
    };
    const onUp = () => {
      setIsSplitting(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  // Draggable Right Drawer Width Handler
  const handleDrawerResizeMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsResizingDrawer(true);

    const onMove = (ev: MouseEvent) => {
      const maxW = Math.max(360, Math.floor(window.innerWidth * 0.55));
      const nextW = Math.round(Math.max(240, Math.min(maxW, window.innerWidth - ev.clientX)));
      setDrawerWidth(nextW);
    };
    const onUp = () => {
      setIsResizingDrawer(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  // Draggable Memory Panel Height Splitter Handler (Shared by Total Curve & Address × Time)
  const handleMemorySplitterMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = memoryPanelRef.current?.getBoundingClientRect().height;
    if (!startH) return;
    setIsResizingMemory(true);

    const onMove = (ev: MouseEvent) => {
      const dy = startY - ev.clientY;
      const nextH = Math.round(Math.max(108, Math.min(440, startH + dy)));
      setMemoryHeight(nextH);
      requestAnimationFrame(() => {
        rendererRef.current?.syncCanvasSizes();
        vpRef.current?.markDirty('counter', 'memory');
      });
    };
    const onUp = () => {
      setIsResizingMemory(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      requestAnimationFrame(() => {
        rendererRef.current?.syncCanvasSizes();
        vpRef.current?.markAllDirty();
      });
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  // Layout & Camera handlers
  const handleLayoutModeChange = (next: LayoutMode) => {
    setLayoutMode(next);
    if (next === 'memory') {
      setMemoryPanelMode('lifetime');
      setCounterCollapsed(false);
      setMemoryBuffer('ALL');
    } else if (memoryBuffer === 'ALL') {
      setMemoryBuffer('L1');
    }
    requestAnimationFrame(() => {
      if (chipRendererRef.current?.resize()) {
        chipRendererRef.current.focusCamera(cameraFocus, false);
        chipDirtyRef.current = true;
      }
      rendererRef.current?.syncCanvasSizes();
      vpRef.current?.markAllDirty();
    });
  };

  const handleMemoryPanByPx = useCallback((dxPx: number) => {
    const vp = vpRef.current;
    const zoomBehavior = zoomBehaviorRef.current;
    const d3Sel = d3SelectionRef.current;
    if (!vp || !zoomBehavior || !d3Sel) return;
    d3Sel.call(zoomBehavior.translateBy, dxPx / vp.transform.k, 0);
  }, []);

  const handleMemoryZoomWheel = useCallback((deltaY: number, anchorX: number) => {
    const zoomBehavior = zoomBehaviorRef.current;
    const d3Sel = d3SelectionRef.current;
    if (!zoomBehavior || !d3Sel) return;
    const clampedDelta = Math.max(-240, Math.min(240, deltaY));
    const factor = Math.pow(1.0022, -clampedDelta);
    d3Sel.call(zoomBehavior.scaleBy, factor, [anchorX, 0]);
  }, []);

  useEffect(() => {
    const panel = timelinePanelRef.current;
    const footer = statusBarRef.current;
    const ruler = canvasRulerRef.current;
    const tree = laneTreeScrollRef.current;
    if (!panel || !footer || !ruler || !tree) return;

    // Canvases and the minimap consume their own gestures. D3 lets the wheel
    // bubble at its scale limits, where the browser would otherwise zoom.
    const onPanelWheel = (event: WheelEvent) => {
      if (event.defaultPrevented) return;
      if (!event.ctrlKey && !event.metaKey) {
        if (event.target instanceof Node && tree.contains(event.target)) {
          event.preventDefault();
          setTimelineScrollY((vpRef.current?.scrollY ?? 0) + event.deltaY * 0.65);
        }
        return;
      }
      if (event.currentTarget === footer) {
        const bounds = panel.getBoundingClientRect();
        if (event.clientX < bounds.left || event.clientX >= bounds.right) return;
      }
      event.preventDefault();
      const rect = ruler.getBoundingClientRect();
      if (!rect.width) return;
      const x = event.clientX - rect.left;
      const anchor = x >= 0 && x <= rect.width ? x : rect.width / 2;
      const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16
        : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? panel.clientHeight : 1;
      handleMemoryZoomWheel(event.deltaY * unit, anchor);
    };
    panel.addEventListener('wheel', onPanelWheel, {passive: false});
    footer.addEventListener('wheel', onPanelWheel, {passive: false});
    return () => {
      panel.removeEventListener('wheel', onPanelWheel);
      footer.removeEventListener('wheel', onPanelWheel);
    };
  }, [handleMemoryZoomWheel, setTimelineScrollY]);

  const handleMemoryHoverHit = useCallback((hit: MemoryHit | null, x: number, y: number) => {
    if (hit) {
      setTooltip({ kind: 'memory', hit, x, y });
    } else {
      setTooltip(null);
    }
  }, []);

  const handleCameraPreset = (cam: CameraFocus | 'reset') => {
    const target: CameraFocus = cam === 'reset' ? 'all' : cam;
    setCameraFocus(target);
    chipRendererRef.current?.focusCamera(target, true);
    chipDirtyRef.current = true;
  };

  // Toolbar & CANN Data Source Handlers
  const applyCannBundle = useCallback(
    (bundle: CannArtifactBundle) => {
      const store = storeRef.current;
      const vp = vpRef.current;
      if (!store || !vp) return;

      setIsPlaying(false);
      playingRef.current = false;
      clearRangeSelection();
      setBufferFilter(null);
      setFocusPreset('all');

      const preferredMode: TimelineMode =
        bundle.collectionMode === 'onchip_pmu_static' ? 'step' : 'cycle';
      if (store.bundle !== bundle) {
        setShowVfAccess(false);
        updateGmPages({});
        setBufFilter('all');
        vp.highlightedTrackIdx = null;
        setHighlightedTrackIdx(null);
        setLiveStalls([]);
      }
      store.loadArtifactBundle(bundle, { preferredMode });
      setTimelineScrollY(0);
      if (chipRendererRef.current) chipRendererRef.current.hoveredHit = null;
      setTooltip(null);

      setHardwareProfileId(store.hardwareProfile.id);
      if (!store.hasTimedWindow && !bundle.onChipPmu) {
        setHeatmapMode(false);
        setWindowHeatmap(null);
      }
      setFoldMicroOps(store.foldMicroOps);
      setMode(store.mode);

      lastHeatmapSigRef.current = '';
      lastHeatmapDataRef.current = null;
      lastLiveIrSigRef.current = '';
      lastAutoScrollIrRef.current = null;
      setLiveIrLines({});
      lastLiveStallSigRef.current = '';
      bufDomDirtyRef.current = true;
      chipDirtyRef.current = true;

      vp.baseXScale.domain([store.minTime, store.maxTime]);
      focusDomain(store.minTime, store.maxTime, false);

      selectEvent(null, false);
      vp.hoveredEvent = null;
      vp.cursorX = null;
      setBufStatesSnapshot(new Map());
      setPlayhead(0);

      vp.markAllDirty();
      setDataRevision((r) => r + 1);
      requestAnimationFrame(() => updateLaneTreeUtilization());
    },
    [clearRangeSelection, focusDomain, selectEvent, setBufferFilter, setPlayhead, setTimelineScrollY, updateGmPages, updateLaneTreeUtilization]
  );

  const cancelSourceLoad = () => {
    sourceRequest.current?.abort();
    sourceRequest.current = null;
    setLoadingSource(null);
    setSourceError('');
  };

  const handleSelectPreset = (profileId: Exclude<CannDatasetProfileId, 'custom'>) => {
    cancelSourceLoad();
    const presets = getCannDatasetPresets(hardwareProfileId);
    applyCannBundle(presets[profileId]);
    setSourceId(profileId);
  };

  const handleImportCustomBundle = (next: CapturePackage) => {
    cancelSourceLoad();
    applyCannBundle(next.stages[0].profile);
    setPackages(previous => ({ ...previous, custom: { capture: next, stageIndex: 0 } }));
    setSourceId('custom');
  };

  const selectSource = async (id: SourceId) => {
    if (id !== 'custom' && id !== 'gdn2' && id !== 'tilelang') {
      handleSelectPreset(id);
      return;
    }
    cancelSourceLoad();
    const saved = packages[id];
    if (saved) {
      const original = saved.capture.stages[saved.stageIndex].profile;
      applyCannBundle(saved.useAddressReplay && original.addressReplay ? original.addressReplay : original);
      setSourceId(id);
      return;
    }
    if (id === 'custom') return;
    const request = new AbortController();
    sourceRequest.current = request;
    setLoadingSource(id);
    try {
      const response = await fetch(bundledCaptures[id].url, { signal: request.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const raw = await response.json();
      if (request.signal.aborted) return;
      const capture = importCapture(raw, '');
      applyCannBundle(capture.stages[0].profile);
      setPackages(previous => ({ ...previous, [id]: { capture, stageIndex: 0 } }));
      setSourceId(id);
    } catch (error) {
      if (!request.signal.aborted) setSourceError(`${bundledCaptures[id].label} 加载失败，重新选择可重试。${error instanceof Error ? error.message : ''}`);
    } finally {
      if (sourceRequest.current === request) {
        sourceRequest.current = null;
        setLoadingSource(null);
      }
    }
  };

  const updateTimelinePresentation = (nextMode: TimelineMode, nextFold: boolean) => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    if (nextMode === 'cycle' && !store.audit.capabilities.hasCycleTimeline) return;
    const oldMode = store.mode;
    const time = vp.playhead;
    const selected = vp.selectedEvent;
    const anchor = store.nearestEvent(time, selected);
    const fraction = anchor && anchor.end > anchor.start
      ? Math.max(0, Math.min(1, (time - anchor.start) / (anchor.end - anchor.start))) : 0;
    const cycle = oldMode === 'cycle' ? time
      : anchor ? anchor.cycleStart + fraction * (anchor.cycleEnd - anchor.cycleStart) : 0;
    const oldDomain = vp.getVisibleDomain();
    const changeFold = nextFold !== store.foldMicroOps;
    if (changeFold) store.setFoldMicroOps(nextFold);
    else store.loadMode(nextMode);
    const match = (event: PipelineEvent | null) => event && (changeFold
      ? store.correspondingEvent(event, cycle) : store.eventMap.get(event.id) ?? null);
    const nextAnchor = match(anchor);
    let nextTime = cycle;
    if (store.mode === 'step' && nextAnchor) {
      const duration = nextAnchor.cycleEnd - nextAnchor.cycleStart;
      const progress = duration > 0 ? Math.max(0, Math.min(1, (cycle - nextAnchor.cycleStart) / duration)) : fraction;
      nextTime = nextAnchor.start + progress * (nextAnchor.end - nextAnchor.start);
    }
    setIsPlaying(false);
    playingRef.current = false;
    setTimelineScrollY(vp.scrollY);
    setMode(store.mode);
    setFoldMicroOps(store.foldMicroOps);
    const keepDomain = oldMode === 'cycle' && store.mode === 'cycle';
    if (!keepDomain) {
      setFocusPreset('all');
      clearRangeSelection();
    }
    if (!store.hasTimedWindow && !store.bundle.onChipPmu) setHeatmapMode(false);
    setWindowHeatmap(null);
    lastHeatmapSigRef.current = '';
    lastHeatmapDataRef.current = null;
    bufDomDirtyRef.current = true;
    chipDirtyRef.current = true;
    vp.baseXScale.domain([store.minTime, store.maxTime]);
    if (keepDomain) focusDomain(oldDomain[0], oldDomain[1], false);
    else focusDomain(store.minTime, store.maxTime, false);
    selectEvent(match(selected), false);
    setPlayhead(time === 0 ? 0 : nextTime);
    vp.hoveredEvent = null;
    vp.cursorX = null;
    if (chipRendererRef.current) chipRendererRef.current.hoveredHit = null;
    setTooltip(null);
    vp.markAllDirty();
    setDataRevision(r => r + 1);
    updateLaneTreeUtilization();
  };

  const handleModeChange = (nextMode: TimelineMode) => updateTimelinePresentation(nextMode, foldMicroOps);
  const handleToggleFoldMicroOps = (nextFold: boolean) => updateTimelinePresentation(mode, nextFold);

  const handleFocusPresetChange = (val: FocusPreset) => {
    const store = storeRef.current;
    if (!store) return;
    setFocusPreset(val);
    const max = store.maxTime;
    if (val === 'all') focusDomain(0, max, true);
    else if (val === 'prologue') focusDomain(0, max * 0.24, true);
    else if (val === 'steady') focusDomain(max * 0.24, max * 0.56, true);
    else if (val === 'stall') focusDomain(max * 0.54, max * 0.88, true);
    else if (val === 'epilogue') focusDomain(max * 0.78, max, true);
  };

  const handleColorModeChange = (nextColorMode: ColorMode) => {
    const vp = vpRef.current;
    if (!vp) return;
    vp.colorMode = nextColorMode;
    setColorMode(nextColorMode);
    vp.markDirty('data', 'memory');
  };

  const handleToggleSpotlight = () => {
    const vp = vpRef.current;
    if (!vp) return;
    const next = !spotlight;
    vp.spotlight = next;
    setSpotlight(next);
    vp.markDirty('data', 'memory');
  };

  const handleDependencyModeChange = (kind: 'sync' | 'memory', mode: SyncMode) => {
    const vp = vpRef.current;
    if (!vp) return;
    if (kind === 'sync') {
      vp.syncMode = mode;
      setSyncMode(mode);
    } else {
      vp.memoryDependencyMode = mode;
      setMemoryDependencyMode(mode);
    }
    if (mode === 'none' && vp.selectedDependency &&
      (('syncType' in vp.selectedDependency) === (kind === 'sync'))) {
      vp.selectedDependency = null;
      setSelectedDependency(null);
    }
    vp.markDirty('overlay');
  };

  const handleZoomBy = (factor: number) => {
    const vp = vpRef.current;
    const zoomBehavior = zoomBehaviorRef.current;
    const d3Sel = d3SelectionRef.current;
    if (!vp || !zoomBehavior || !d3Sel) return;
    const anchor: [number, number] = [vp.width / 2, 0];
    d3Sel.transition().duration(180).ease(d3.easeCubicOut).call(zoomBehavior.scaleBy, factor, anchor);
  };

  const handleVScrollMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const store = storeRef.current;
    const vp = vpRef.current;
    const track = vScrollTrackRef.current;
    const thumb = vScrollThumbRef.current;
    if (!store || !vp || !track || !thumb) return;

    const { totalHeight } = store.getLayoutRows();
    const maxScroll = Math.max(0, totalHeight - vp.height);
    if (maxScroll <= 0) return;

    const trackRect = track.getBoundingClientRect();
    const thumbH = thumb.getBoundingClientRect().height;
    const usable = Math.max(1, trackRect.height - thumbH);

    const isThumb = e.target === thumb;
    const startY = e.clientY;
    const startScroll = vp.scrollY;

    if (!isThumb) {
      const clickOffset = e.clientY - trackRect.top - thumbH / 2;
      setTimelineScrollY((Math.max(0, Math.min(usable, clickOffset)) / usable) * maxScroll);
    }

    const baseScroll = isThumb ? startScroll : vp.scrollY;
    const onMove = (ev: MouseEvent) => {
      const dy = ev.clientY - startY;
      setTimelineScrollY(baseScroll + (dy / usable) * maxScroll);
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const handleHScrollMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const store = storeRef.current;
    const vp = vpRef.current;
    const track = hScrollTrackRef.current;
    const thumb = hScrollThumbRef.current;
    if (!store || !vp || !track || !thumb) return;

    const [vs0, ve0] = vp.getVisibleDomain();
    const span = ve0 - vs0;
    const maxStart = Math.max(0, store.maxTime - span);
    if (maxStart <= 1e-6) return;

    const trackRect = track.getBoundingClientRect();
    const thumbW = thumb.getBoundingClientRect().width;
    const usable = Math.max(1, trackRect.width - thumbW);

    const isThumb = e.target === thumb;
    const startX = e.clientX;
    let baseStart = vs0;

    if (!isThumb) {
      const clickOffset = e.clientX - trackRect.left - thumbW / 2;
      baseStart = (Math.max(0, Math.min(usable, clickOffset)) / usable) * maxStart;
      focusDomain(baseStart, baseStart + span, false);
    }

    const onMove = (ev: MouseEvent) => {
      const dx = ev.clientX - startX;
      const nextStart = Math.max(0, Math.min(maxStart, baseStart + (dx / usable) * maxStart));
      focusDomain(nextStart, nextStart + span, false);
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const handleResetView = () => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    vp.highlightedTrackIdx = null;
    vp.highlightedIrLine = null;
    setHighlightedTrackIdx(null);
    setActiveIrLine(vp.selectedEvent?.irLine || null);
    focusDomain(0, store.maxTime, true);
    clearRangeSelection();
    setBufferFilter(null);
    setFocusPreset('all');
  };

  useEffect(() => {
    const mql = window.matchMedia('(prefers-color-scheme: dark)');
    const applyTheme = () => {
      const shouldBeDark = themeMode === 'dark' || (themeMode === 'auto' && mql.matches);
      document.documentElement.classList.toggle('dark', shouldBeDark);
      chipDirtyRef.current = true;
      vpRef.current?.markAllDirty();
    };
    applyTheme();
    if (themeMode !== 'auto') return;
    mql.addEventListener('change', applyTheme);
    return () => mql.removeEventListener('change', applyTheme);
  }, [themeMode]);

  const handleToggleTheme = () => {
    setThemeMode((prev) => (prev === 'auto' ? 'light' : prev === 'light' ? 'dark' : 'auto'));
  };

  const handleToggleGroup = (groupId: string) => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    const grp = store.groups.find((g) => g.id === groupId);
    if (!grp) return;
    grp.collapsed = !grp.collapsed;
    setTreeRevision((r) => r + 1);
    setTimelineScrollY(vp.scrollY);
    vp.markAllDirty();
    requestAnimationFrame(() => updateLaneTreeUtilization());
  };

  const handleTogglePin = (trackIdx: number, e: React.MouseEvent) => {
    e.stopPropagation();
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    store.tracks[trackIdx].pinned = !store.tracks[trackIdx].pinned;
    setTreeRevision((r) => r + 1);
    setTimelineScrollY(vp.scrollY);
    vp.markAllDirty();
    requestAnimationFrame(() => updateLaneTreeUtilization());
  };

  const handleToggleHighlightTrack = (trackIdx: number) => {
    const vp = vpRef.current;
    if (!vp) return;
    const next = vp.highlightedTrackIdx === trackIdx ? null : trackIdx;
    vp.highlightedTrackIdx = next;
    setHighlightedTrackIdx(next);
    vp.markDirty('base', 'data');
    chipDirtyRef.current = true;
  };

  const activeLineage = useMemo(() => {
    if (!lineageMode) return null;
    const st = storeRef.current;
    const vp = vpRef.current;
    if (!st || !vp) return null;
    return computeDataLineage(st, selectedEvent, selectedBufId, vp.playhead);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lineageMode, selectedEvent, selectedBufId, mode, dataRevision]);

  const handleLineageHopClick = (hop: LineageHop) => {
    const st = storeRef.current;
    const vp = vpRef.current;
    if (!st || !vp) return;
    if (hop.kind === 'buf' && hop.bufId) {
      setBufferFilter(hop.bufId);
      setActiveRightTab('buf');
      if (hop.eventId) {
        const ev = st.eventMap.get(hop.eventId) ?? null;
        if (ev) selectEvent(ev, true);
      }
    } else if (hop.kind === 'unit' && hop.unitId) {
      const card = st.hardwareProfile.computeCards[hop.unitId];
      const tr = st.tracks[card.trackIdx];
      if (tr) {
        const grp = st.groups.find((g) => g.id === tr.group);
        if (grp && grp.collapsed) {
          grp.collapsed = false;
          setTreeRevision((r) => r + 1);
        }
      }
      vp.highlightedTrackIdx = card.trackIdx;
      setHighlightedTrackIdx(card.trackIdx);
      vp.markDirty('base', 'data');
      chipDirtyRef.current = true;
      setBufferFilter(null);
      const ev = hop.eventId ? (st.eventMap.get(hop.eventId) ?? null) : null;
      if (ev) {
        selectEvent(ev, true);
      }
    }
  };

  const handleClearChipFocus = () => {
    const vp = vpRef.current;
    setBufferFilter(null);
    selectEvent(null, false);
    if (vp) {
      vp.highlightedTrackIdx = null;
      vp.markDirty('base', 'data', 'overlay');
    }
    setHighlightedTrackIdx(null);
    chipDirtyRef.current = true;
  };

  const handleFocusStallItem = (item: LiveStallItem) => {
    const st = storeRef.current;
    const vp = vpRef.current;
    if (!st || !vp) return;
    const tr = st.tracks[item.trackIdx];
    if (tr) {
      const grp = st.groups.find((g) => g.id === tr.group);
      if (grp && grp.collapsed) {
        grp.collapsed = false;
        setTreeRevision((r) => r + 1);
      }
    }
    vp.highlightedTrackIdx = item.trackIdx;
    setHighlightedTrackIdx(item.trackIdx);
    vp.markDirty('base', 'data');
    chipDirtyRef.current = true;
    const { rows } = st.getLayoutRows();
    const targetRow = rows.find((r) => r.type === 'lane' && r.trackIdx === item.trackIdx);
    if (targetRow) {
      setTimelineScrollY(Math.max(0, targetRow.y - Math.max(24, (vp.height - targetRow.h) * 0.42)));
    }
    if (item.ev) {
      setBufferFilter(null);
      selectEvent(item.ev, false);
      ensureEventVisible(item.ev);
    }
  };

  const handleFocusBottleneckTrack = (trackIdx: number) => {
    const st = storeRef.current;
    const vp = vpRef.current;
    if (!st || !vp) return;
    const tr = st.tracks[trackIdx];
    if (tr) {
      const grp = st.groups.find((g) => g.id === tr.group);
      if (grp && grp.collapsed) {
        grp.collapsed = false;
        setTreeRevision((r) => r + 1);
      }
    }
    vp.highlightedTrackIdx = trackIdx;
    setHighlightedTrackIdx(trackIdx);
    vp.markDirty('base', 'data');
    chipDirtyRef.current = true;
    const { rows } = st.getLayoutRows();
    const targetRow = rows.find((r) => r.type === 'lane' && r.trackIdx === trackIdx);
    if (targetRow) {
      setTimelineScrollY(Math.max(0, targetRow.y - Math.max(24, (vp.height - targetRow.h) * 0.42)));
    }
    const rs = vp.rangeSelection;
    const [ws, we] =
      rs && Math.abs(rs.endT - rs.startT) > 1e-4
        ? [Math.min(rs.startT, rs.endT), Math.max(rs.startT, rs.endT)]
        : vp.getVisibleDomain();
    const inWin = st.queryTrackVisible(trackIdx, ws, we);
    const pick =
      inWin.find((ev) => ev.stallDur > 0) ??
      inWin.find((ev) => ev.start <= vp.playhead && vp.playhead <= ev.end) ??
      inWin[0] ??
      null;
    if (pick) {
      setBufferFilter(null);
      selectEvent(pick, false);
    }
  };

  const handleToggleWatermark = (id: WatermarkBufferId) => {
    const vp = vpRef.current;
    if (!vp) return;
    const next = !vp.watermarkVisible[id];
    vp.watermarkVisible[id] = next;
    setWatermarkVis((prev) => ({ ...prev, [id]: next }));
    vp.markDirty('counter');
  };

  const selectInspectorEvent = (ev: PipelineEvent) => {
    selectEvent(ev, true);
    const store = storeRef.current!;
    const vp = vpRef.current!;
    const group = store.groups.find(g => g.id === store.tracks[ev.trackIdx]?.group);
    if (group?.collapsed) {
      group.collapsed = false;
      vp.markAllDirty();
      setTreeRevision(r => r + 1);
    }
    const row = store.getLayoutRows().rows.find(r => r.type === 'lane' && r.trackIdx === ev.trackIdx);
    if (!row) return;
    const y = row.y + store.eventSubrow(ev) * LANE_HEIGHT;
    if (y < vp.scrollY || y + LANE_HEIGHT > vp.scrollY + vp.height) {
      setTimelineScrollY(y - (vp.height - LANE_HEIGHT) / 2);
    }
  };

  const handleClickIRLine = (lineNo: number, toggle = true) => {
    const store = storeRef.current;
    const vp = vpRef.current;
    if (!store || !vp) return;
    const already = vp.highlightedIrLine === lineNo;
    if (toggle && already) {
      vp.highlightedIrLine = null;
      setActiveIrLine(null);
      vp.markDirty('data', 'memory');
    } else {
      const match = store.events.find((e) => e.irLine === lineNo && !e.syncInstruction)
        ?? store.events.find((e) => e.irLine === lineNo);
      if (match) selectInspectorEvent(match);
      else selectEvent(null, false);
      vp.highlightedIrLine = lineNo;
      setActiveIrLine(lineNo);
      vp.markDirty('data', 'memory');
      return match ?? null;
    }
  };

  const handleClickBufferRow = (bufId: string, activeEv: PipelineEvent | null) => {
    toggleBufferFilter(bufId);
    if (activeEv) {
      selectEvent(activeEv, false);
    }
  };

  const store = storeRef.current!;
  const mappedIrLines = useMemo(() => new Set(store.events.map(e => e.irLine).filter(n => n > 0)), [store.events]);
  const layoutRows = useMemo(() => {
    void treeRevision;
    return store.getLayoutRows().rows;
  }, [store, treeRevision, dataRevision, mode]);

  const { unit: unitLabel, format: fmtTime } = timeDisplay;
  const activeUnitClass = 'text-[13px] font-semibold';
  const inactiveUnitClass = 'text-[10px] font-normal text-slate-500 dark:text-slate-400';
  const blockId = store.bundle.onChipPmu?.blockId ?? store.bundle.compilerDump?.memorySource?.blockId;
  const pmuScope = blockId == null ? '全算子' : `Block ${blockId}`;
  const hoveredSlotStream = tooltip?.kind === 'chip' && tooltip.hit.kind === 'slot' ? tooltip.hit.stream : undefined;
  const hoveredSlotColor = hoveredSlotStream ? streamColor(hoveredSlotStream) : undefined;
  const transferHit = tooltip?.kind === 'chip' && (tooltip.hit.kind === 'bus' || tooltip.hit.kind === 'port') ? tooltip.hit : undefined;
  const transferRoutes = transferHit?.kind === 'bus' ? [transferHit.routeKey] : transferHit?.port.routes ?? [];
  const hoveredTransfer = transferHit?.active && streamColor(transferStream(transferHit.active.ev,
    transferRoutes, store.hardwareProfile, transferHit.active.payloadProgress));
  const scopeOperands = transferHit?.active && vfRouteOperands(transferHit.active.ev, transferRoutes, store.hardwareProfile);
  const transferName = scopeOperands?.length ? <span className="inline-flex flex-wrap justify-end gap-x-2">
    {scopeOperands.map(o => <span key={o.direction + o.buffer + o.stream} style={{color: streamColor(o.stream).hex}}>{o.buffer}</span>)}
  </span> : transferHit?.active?.ev.gmTensor?.name ?? transferHit?.active?.ev.gmOperandName ?? hoveredTransfer?.name;
  const addressRows = (ev: PipelineEvent) => {
    const {source, destination} = transferAddresses(ev, transferRoutes, store.hardwareProfile, store.bufferPlanMap);
    if (!source.length || !destination.length) return null;
    return <dl aria-label="搬运地址" className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 text-[10px] font-mono tabular-nums">
      <dt className="text-slate-500 dark:text-slate-400">源地址</dt>
      <dd className="text-right break-words">{source.join('；')}</dd>
      <dt className="text-slate-500 dark:text-slate-400">目的地址</dt>
      <dd className="text-right break-words">{destination.join('；')}</dd>
      {ev.memoryInference && <dd className="col-span-2 text-slate-500 dark:text-slate-400">{ev.memoryInference}</dd>}
    </dl>;
  };
  const overlappingTransfers = transferHit && transferHit.samples.length > 1 && (
    <div className="space-y-0.5 text-[10px] font-mono tabular-nums">
      <div>{transferHit.samples.length} 条指令区间重叠 · 点击依次定位</div>
      <div className="text-slate-500 dark:text-slate-400">
        硬件并发数未知，搬运进度按区间推算。{store.bundle.captureSource?.dataLoss && '本次采集报告丢数。'}
      </div>
      {transferHit.samples.map(({ev, payloadProgress}) => <div key={ev.id}>
        <div style={{color: streamColor(transferStream(ev, transferRoutes, store.hardwareProfile, payloadProgress)).hex}}>
        {ev.gmTensor?.name ?? ev.gmOperandName ?? ev.name} · {ev.pc} · {Math.floor(payloadProgress * 100)}%
        </div>
        {addressRows(ev)}
      </div>)}
    </div>
  );
  const heatmapScope = windowHeatmap?.windowSource === 'pmu' ? pmuScope : '窗口';
  const bottleneckTarget = windowHeatmap?.bottleneckTarget;

  const selectedTrack = selectedEvent ? store.tracks[selectedEvent.trackIdx] : null;
  const originalStage = openPackage?.capture.stages[openPackage.stageIndex].profile;
  const vfProfile = store.bundle.vfAccessCapture ? store.bundle
    : originalStage?.addressReplay === store.bundle ? originalStage : undefined;
  const vfAccess = vfProfile?.vfAccessCapture;
  const vfLine = selectedEvent?.mnemonic === 'VF' && store.bundle === vfProfile ? selectedEvent.irLine : undefined;
  const upstreamEdges = selectedEvent ? (store.upstreamMap.get(selectedEvent.id) ?? []) : [];
  const downstreamEdges = selectedEvent ? (store.downstreamMap.get(selectedEvent.id) ?? []) : [];

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-slate-50 dark:bg-slate-950 text-slate-800 dark:text-slate-100 select-none">
      {/* ==================== 1. TOP CONTROL BAR ==================== */}
      <header className="h-12 shrink-0 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-3 flex items-center justify-between gap-2 z-30 shadow-2xs">
        {/* Left: Brand, CANN Data Source, Layout Switcher & Timebase */}
        <div className="flex items-center gap-2 min-w-0">
          <div className="flex items-center gap-[7px] shrink-0">
            <img src={`${import.meta.env.BASE_URL}ascend-profile-viewer.svg`} width={28} height={28} alt="" />
            <h1 className="sr-only md:not-sr-only">
              <span className="sr-only">Ascend Profile Viewer</span>
              <span aria-hidden="true" className="block w-[166px] aspect-[161.5/13.3] bg-[#101827] dark:bg-[#f1f5fa] [mask:url('/ascend-profile-wordmark.svg')_center/contain_no-repeat]" />
            </h1>
          </div>

          <div className="h-4 w-px bg-slate-200 dark:bg-slate-700 shrink-0 hidden sm:block" />

          {/* CANN Dataset Source Selector */}
          <select
            aria-label="CANN 数据源场景"
            title={`当前数据源：${openPackage?.capture.label ?? store.bundle.label}\n切换 CANN 采集场景`}
            value={loadingSource ?? sourceId}
            aria-busy={loadingSource !== null}
            onChange={e => void selectSource(e.target.value as SourceId)}
            className="h-7 w-[168px] flex-none truncate text-[11.5px] font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-800 dark:text-slate-100 px-2 focus:outline-none focus:ring-2 focus:ring-blue-500/30 cursor-pointer"
          >
            <option value="sim_full">CAModel + 编译表 (完整还原)</option>
            <option value="sim_no_debug">仅 CAModel Trace (无 -g/PlanMemory)</option>
            <option value="onchip_pmu">真机 msprof PMU + 静态 IR</option>
            {Object.entries(bundledCaptures).map(([id, { label }]) =>
              <option key={id} value={id}>{loadingSource === id ? '正在加载 · ' : ''}{label}</option>)}
            <option value="custom">自定义 JSON ({packages.custom.capture.label})</option>
          </select>
          {sourceError && <span role="alert" className="text-xs text-red-600">{sourceError}</span>}
          {!loadingSource && packageId && openPackage && openPackage.capture.stages.length > 1 && (
            <select aria-label="内部函数" title={openPackage.capture.stages[openPackage.stageIndex].profile.kernelName} value={openPackage.stageIndex}
              className="h-7 w-40 flex-none truncate rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2 text-xs cursor-pointer"
              onChange={e => {
                const index = Number(e.target.value);
                applyCannBundle(openPackage.capture.stages[index].profile);
                setPackages(previous => ({ ...previous, [packageId]: { ...openPackage, stageIndex: index, useAddressReplay: false } }));
              }}>
              {openPackage.capture.stages.map(({ id }, index) => <option key={id} value={index}>{id}</option>)}
            </select>
          )}
          {!loadingSource && packageId && openPackage?.capture.stages[openPackage.stageIndex].profile.addressReplay && (
            <select aria-label="回放运行" title={store.bundle.captureSource?.addressProbe
              ? `地址实采 · ${store.bundle.captureSource.addressProbe.sites} 个站点，${store.bundle.captureSource.addressProbe.resolvedIntervals} 条指令区间已定位。切换后从该次运行的起点播放。`
              : '原始运行查看性能，地址实采查看探针定位的槽位。切换后从该次运行的起点播放。'}
              className="h-7 shrink-0 rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-1 text-xs"
              value={openPackage.useAddressReplay ? 'probe' : 'original'} onChange={e => {
                const useAddressReplay = e.target.value === 'probe';
                const original = openPackage.capture.stages[openPackage.stageIndex].profile;
                applyCannBundle(useAddressReplay ? original.addressReplay! : original);
                setPackages(previous => ({ ...previous, [packageId]: { ...openPackage, useAddressReplay } }));
              }}>
              <option value="original">原始运行</option><option value="probe">地址实采</option>
            </select>
          )}

          {/* IR Micro-Op Folding Toggle (when CAModel trace + IR map available) */}
          {store.audit.capabilities.hasCycleTimeline && store.audit.capabilities.hasIrMapping && (
            <button
              type="button"
              onClick={() => handleToggleFoldMicroOps(!foldMicroOps)}
              title={
                foldMicroOps
                  ? '当前按同一核、流水、IR 行和迭代聚合相邻微指令。点击展开原始指令'
                  : '当前：已展开 msprof 原始微指令流；点击重新折叠为 IR 级语义块'
              }
              className={`hidden xl:flex items-center gap-1 h-7 px-2 rounded-md border text-[11px] font-medium transition cursor-pointer whitespace-nowrap shrink-0 ${
                foldMicroOps
                  ? 'border-blue-500/45 bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300'
                  : 'border-amber-500/50 bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300'
              }`}
            >
              <Layers className="w-3.5 h-3.5 shrink-0" />
              <span>{foldMicroOps ? 'IR 聚合' : '微指令展开'}</span>
            </button>
          )}

          {/* Open CANN Data Acquisition & Provenance Modal */}
          <button
            type="button"
            onClick={() => setDataModalOpen(true)}
            title="查看 CANN 原始采集报文、前端推算审计表或导入自定义 JSON"
            className="h-7 px-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 text-[11.5px] font-medium flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap shrink-0"
          >
            <Database className="w-3.5 h-3.5 text-blue-600 dark:text-blue-400 shrink-0" />
            <span>数据与溯源</span>
          </button>

          <div className="h-4 w-px bg-slate-200 dark:bg-slate-700 shrink-0 hidden lg:block" />

          {/* Layout Mode Switcher */}
          <div className="hidden lg:flex items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 text-[11px] font-medium shrink-0">
            {(
              [
                ['dual', '双视图'],
                ['chip', '芯片'],
                ['timeline', '泳道'],
                ['memory', '内存'],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => handleLayoutModeChange(m)}
                className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
                  layoutMode === m
                    ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white shadow-2xs font-semibold'
                    : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Time-axis Mode */}
          <select
            aria-label="时间轴模式"
            title={
              store.audit.capabilities.hasCycleTimeline
                ? '切换真实 Cycle 流水线或静态 IR 逻辑步序'
                : '真机 PMU 模式不含逐指令时间戳，已自动锁定静态 IR Step 视图'
            }
            value={mode}
            onChange={(e) => handleModeChange(e.target.value as TimelineMode)}
            className="hidden md:block h-7 text-[11.5px] font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-800 dark:text-slate-100 px-2 focus:outline-none focus:ring-2 focus:ring-blue-500/30 cursor-pointer shrink-0"
          >
            <option value="cycle" disabled={!store.audit.capabilities.hasCycleTimeline}>
              {store.audit.capabilities.hasCycleTimeline
                ? 'Cycle 并行流水'
                : 'Cycle 并行流水 (真机无 trace)'}
            </option>
            <option value="step">Step 静态程序序</option>
          </select>

          {/* Focus Presets */}
          <select
            aria-label="聚焦区间"
            value={focusPreset}
            onChange={(e) => handleFocusPresetChange(e.target.value as FocusPreset)}
            className="hidden 2xl:block h-7 text-[11.5px] font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-800 dark:text-slate-100 px-2 focus:outline-none focus:ring-2 focus:ring-blue-500/30 cursor-pointer shrink-0"
          >
            <option value="all">聚焦: 全览</option>
            <option value="prologue">Prologue 预热</option>
            <option value="steady">Steady 稳态</option>
            <option value="stall">Stall 异常区间</option>
            <option value="epilogue">Epilogue 收尾</option>
          </select>
        </div>

        {/* Right: Playback Controller, Live Timestamp, Theme & Drawer */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="flex items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => stepPlayhead(-1)}
              title="上一微步 (←)"
              className="h-6 px-1.5 rounded text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-700 transition cursor-pointer"
            >
              ←
            </button>
            <button
              type="button"
              onClick={togglePlayback}
              aria-keyshortcuts="Space"
              title="播放 / 暂停 (Space)"
              className="h-6 px-2.5 rounded font-semibold bg-blue-600 text-white hover:bg-blue-700 mx-0.5 flex items-center gap-1 transition cursor-pointer whitespace-nowrap"
            >
              <span>{isPlaying ? '⏸' : '▶'}</span>
              <span>{isPlaying ? '暂停' : '播放'}</span>
            </button>
            <button
              type="button"
              onClick={() => stepPlayhead(1)}
              title="下一微步 (→)"
              className="h-6 px-1.5 rounded text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-700 transition cursor-pointer"
            >
              →
            </button>
            <select
              aria-label="播放速度"
              title="播放速度"
              value={speed}
              onChange={(e) => setSpeed(parseFloat(e.target.value))}
              className="h-6 text-[10.5px] font-mono bg-transparent text-slate-700 dark:text-slate-200 px-1 border-l border-slate-300 dark:border-slate-700 focus:outline-none cursor-pointer"
            >
              <option value="0.1">0.1x</option>
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="1">1x</option>
              <option value="2">2x</option>
              <option value="5">5x</option>
            </select>
          </div>

          <button
            type="button"
            ref={liveTimePillRef}
            aria-label={mode === 'step' ? '回放步序' : '以微秒显示回放时间'}
            aria-pressed={unitLabel === 'µs'}
            disabled={mode === 'step' || !validFrequency(freqGHz)}
            title={mode === 'step' ? 'Step 表示静态指令步序' : !validFrequency(freqGHz)
              ? '缺少有效时钟频率，显示周期'
              : `按 ${freqGHz} GHz 换算，点击切换为${showElapsed ? '周期（cys）' : '微秒（µs）'}`}
            onClick={() => setShowElapsed(current => !current)}
            className="inline-flex h-7 min-w-[22ch] items-baseline justify-center gap-1 font-mono font-semibold text-[11px] leading-none px-2 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-100 shrink-0 tabular-nums whitespace-nowrap enabled:cursor-pointer enabled:hover:border-blue-500 focus-visible:outline-blue-500"
          >
            <span>T = <span ref={liveTimeValueRef}>0</span></span>
            {unitLabel === 'step' ? <span>step</span> : (
              <span>
                <span className={unitLabel === 'cyc' ? activeUnitClass : inactiveUnitClass}>cys</span>
                <span className={inactiveUnitClass}>/</span>
                <span className={unitLabel === 'µs' ? activeUnitClass : inactiveUnitClass}>µs</span>
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={handleToggleTheme}
            title={
              themeMode === 'auto'
                ? '主题：自动（跟随系统）'
                : themeMode === 'light'
                  ? '主题：浅色'
                  : '主题：深色'
            }
            aria-label={
              themeMode === 'auto'
                ? '主题：自动（跟随系统）'
                : themeMode === 'light'
                  ? '主题：浅色'
                  : '主题：深色'
            }
            className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 flex items-center justify-center transition cursor-pointer shrink-0"
          >
            {themeMode === 'auto' ? (
              <Monitor className="w-3.5 h-3.5" />
            ) : themeMode === 'light' ? (
              <Sun className="w-3.5 h-3.5" />
            ) : (
              <Moon className="w-3.5 h-3.5" />
            )}
          </button>

          <button
            type="button"
            onClick={() => setDrawerOpen((prev) => !prev)}
            title={drawerOpen ? '收起右侧检视面板' : '展开右侧检视面板'}
            aria-label={drawerOpen ? '收起右侧检视面板' : '展开右侧检视面板'}
            className="h-7 w-7 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 flex items-center justify-center transition cursor-pointer shrink-0"
          >
            {drawerOpen ? (
              <PanelRightClose className="w-3.5 h-3.5" />
            ) : (
              <PanelRightOpen className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </header>

      {/* ==================== 2. MAIN WORKSPACE ==================== */}
      <div className="flex-1 flex min-h-0 overflow-hidden relative">
        {/* 2A. CENTER SPLIT PANE (CHIP INTERNAL ARCHITECTURE TOP + PIPELINE TIMELINE BOTTOM) */}
        <div
          ref={centerWorkspaceRef}
          className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden"
        >
          {/* ===== UPPER PANEL: FINE-GRAINED CHIP INTERNAL ARCHITECTURE ===== */}
          <section
            style={{
              height: layoutMode === 'chip' ? '100%' : `${chipPanePct}%`,
            }}
            className={`${
              layoutMode === 'timeline' || layoutMode === 'memory' ? 'hidden' : 'flex'
            } flex-col min-h-0 overflow-hidden bg-slate-50 dark:bg-slate-950 shrink-0`}
          >
            {/* Chip Datapath Sub-Toolbar */}
            <div className="shrink-0 bg-white dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800 px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex items-center gap-2 flex-wrap">
                <div className="inline-flex shrink-0 items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5">
                  <span ref={chipZoomBadgeRef} title="芯片缩放比例"
                    className="w-[5ch] text-center font-mono text-[10px] tabular-nums text-slate-600 dark:text-slate-300">
                    100%
                  </span>
                  <button type="button" aria-label="重置视角" title="重置视角，缩放并居中显示全芯片"
                    onClick={() => handleCameraPreset('reset')}
                    className="inline-flex h-5 w-5 items-center justify-center rounded text-slate-500 hover:bg-white hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-700 dark:hover:text-slate-200 focus-visible:outline-blue-500">
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
                {/* Camera Focus Presets */}
                <div className="flex items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 text-[10.5px] font-medium">
                  {(
                    [
                      ['all', '全芯片'],
                      ['aic', '聚焦 AIC'],
                      ['aiv0', '聚焦 AIV 0'],
                      ['aiv1', '聚焦 AIV 1'],
                    ] as const
                  ).map(([cam, label]) => (
                    <button
                      key={cam}
                      type="button"
                      onClick={() => handleCameraPreset(cam)}
                      className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
                        cameraFocus === cam
                          ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white font-semibold shadow-2xs'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {/* Flow Animation Mode Toggle */}
                <div className="flex items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 p-0.5 text-[10.5px] font-medium">
                  <button
                    type="button"
                    onClick={() => setFlowStyle('dots')}
                    className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
                      flowStyle === 'dots'
                        ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white font-semibold shadow-2xs'
                        : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                    }`}
                  >
                    圆点流
                  </button>
                  <button
                    type="button"
                    onClick={() => setFlowStyle('blocks')}
                    className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
                      flowStyle === 'blocks'
                        ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white font-semibold shadow-2xs'
                        : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                    }`}
                  >
                    搬运方块
                  </button>
                </div>

                {/* Data Lineage Highlight Toggle */}
                <button
                  type="button"
                  onClick={() => setLineageMode((prev) => !prev)}
                  title="选中张量或指令时，淡化无关通路并高亮该数据的完整上下游链路"
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10.5px] font-medium transition cursor-pointer whitespace-nowrap ${
                    lineageMode
                      ? 'border-blue-500/50 bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300 font-semibold'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  <GitBranch className="w-3 h-3 shrink-0" />
                  <span>数据血缘</span>
                </button>

                {/* Cross-Core Sync Flag & 3-State Stall Overlay Toggle */}
                <button
                  type="button"
                  onClick={() => setShowSyncStall((prev) => !prev)}
                  title="显示 AIC → AIV0/AIV1 跨核 Sync Flag 脉冲与计算单元/MTE 阻塞停顿三态"
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10.5px] font-medium transition cursor-pointer whitespace-nowrap ${
                    showSyncStall
                      ? 'border-amber-500/50 bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 font-semibold'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  <Zap className="w-3 h-3 shrink-0" />
                  <span>同步与停顿</span>
                </button>

                {/* Window-Level Bottleneck Heatmap & Bandwidth Overlay Toggle */}
                <button
                  type="button"
                  onClick={() => setHeatmapMode((prev) => !prev)}
                  disabled={!store.hasTimedWindow && !store.bundle.onChipPmu}
                  title={!store.hasTimedWindow && !store.bundle.onChipPmu ? '计算利用率需要执行周期区间或真机 PMU 数据'
                    : store.bundle.onChipPmu && (store.bundle.captureSource || !store.hasTimedWindow || store.addressLives)
                    ? `显示${pmuScope} PMU 统计`
                    : '按当前时间轴可见窗口（或 Shift 选区）统计总线带宽占空比、计算/MTE 利用率与停顿占比'}
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10.5px] font-medium transition cursor-pointer whitespace-nowrap ${
                    heatmapMode
                      ? 'border-rose-500/50 bg-rose-50 dark:bg-rose-950/50 text-rose-700 dark:text-rose-300 font-semibold'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  <Flame className="w-3 h-3 shrink-0" />
                  <span>热力图</span>
                </button>

                <ChipFillLegend />
                {vfAccess && <button type="button" aria-pressed={showVfAccess} title="查看独立诊断运行中 VF 内部指令实际访问的 UB 字节范围"
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 px-2 py-0.5 dark:border-slate-700 aria-pressed:text-blue-600"
                  onClick={() => setShowVfAccess(v => !v)}><Grid2X2 size={12} aria-hidden="true"/>{showVfAccess ? '返回芯片回放' : 'VF 访存实采'}</button>}
              </div>

              {heatmapMode && (
                <div className="flex items-center gap-2.5 flex-wrap text-[10px] text-slate-500 dark:text-slate-400">
                  <span className="flex items-center gap-1.5 font-mono tabular-nums">
                    <span className="font-sans text-slate-600 dark:text-slate-300 font-medium">
                      {heatmapScope}热力
                    </span>
                    <span>0%</span>
                    <span
                      className="w-24 h-2 rounded-full"
                      style={{
                        background:
                          'linear-gradient(90deg, #0284c7 0%, #0d9488 38%, #d97706 72%, #dc2626 100%)',
                      }}
                    />
                    <span>100%</span>
                  </span>
                  <span className="h-3 w-px bg-slate-300 dark:bg-slate-600" />
                  <span>线宽 = 占空比/带宽</span>
                  <span>≈ 推算值</span>
                  <span className="flex items-center gap-1">
                    <span className="w-3 h-1.5 rounded-[1px] bg-amber-500" />
                    停顿占比
                  </span>
                  {showSyncStall && (
                    <span className="flex items-center gap-1">
                      <span className="w-3.5 h-[2px] bg-sky-500 rounded-full" />
                      Sync脉冲
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Chip HiDPI Interactive Canvas */}
            {showVfAccess && vfAccess && <VfAccessMap key={vfAccess.readbackSha256 + '/' + (vfLine ?? '')}
              capture={vfAccess} plan={vfProfile.compilerDump?.memoryPlan ?? []} capacity={store.hardwareProfile.bufferCaps.UB0*1024}
              initialScope={vfLine} initialLane={vfLine && selectedTrack?.group === 'AIV-1' ? 1 : 0} events={store.events} />}
            <div
              ref={chipViewportRef}
              className={`flex-1 relative overflow-hidden cursor-grab active:cursor-grabbing bg-slate-50 dark:bg-slate-950 ${showVfAccess && vfAccess ? 'hidden' : ''}`}
            >
              <canvas ref={canvasChipRef} className="w-full h-full block" />
              <div ref={gmPagerLayerRef} className="pointer-events-none absolute left-0 top-0 origin-top-left">
                {Object.entries(store.gmStats).map(([id, stat]) => {
                  if (!stat.gmGroup) return null;
                  const { title, allocations } = stat.gmGroup;
                  const vp = store.hardwareProfile.memModules[id].vp;
                  const layout = gmPageLayout(vp.h, allocations.length, gmPages[id]);
                  if (layout.pages === 1) return null;
                  const changePage = (delta: number) => {
                    const pages = gmPagesRef.current;
                    updateGmPages({
                      ...pages, [id]: Math.max(0, Math.min(layout.pages - 1, (pages[id] ?? 0) + delta)),
                    });
                    setTooltip(null);
                  };
                  const buttonStyle = 'pointer-events-auto h-full w-7 inline-flex items-center justify-center rounded text-slate-600 hover:bg-slate-100 focus-visible:outline-blue-500 dark:text-slate-300 dark:hover:bg-slate-800 disabled:opacity-30';
                  return (
                    <div key={id} role="group" aria-label={`${title} 分页`}
                      className="absolute flex items-center justify-center gap-1 text-[11px] text-slate-600 dark:text-slate-300 tabular-nums"
                      style={{ left: vp.x, top: vp.y + layout.rowsHeight + 3, width: vp.w, height: layout.footerHeight }}>
                      <button type="button" aria-label={`${title} 上一页`} title="上一页" className={buttonStyle}
                        disabled={layout.page === 0} onClick={() => changePage(-1)}><ChevronLeft size={14} /></button>
                      <span aria-live="polite">{layout.page + 1} / {layout.pages}</span>
                      <button type="button" aria-label={`${title} 下一页`} title="下一页" className={buttonStyle}
                        disabled={layout.page + 1 === layout.pages} onClick={() => changePage(1)}><ChevronRight size={14} /></button>
                    </div>
                  );
                })}
              </div>
              {/* Interactive Heatmap Diagnosis / Data Lineage / Buffer Filter / Lane Focus / Live Stall Overlay */}
              {((heatmapMode && windowHeatmap) ||
                activeLineage ||
                selectedBufId ||
                highlightedTrackIdx !== null ||
                (showSyncStall && liveStalls.length > 0)) && (
                <div className="absolute top-2 left-2.5 right-2.5 z-10 pointer-events-none flex items-center gap-2 flex-wrap">
                  {heatmapMode && windowHeatmap && (
                    <div
                      className={`pointer-events-auto flex items-center gap-2 px-2.5 py-1 rounded-md border backdrop-blur-sm shadow-sm text-[10.5px] flex-wrap ${
                        windowHeatmap.verdict === 'mte-bound'
                          ? 'border-rose-500/45 bg-white/95 dark:bg-slate-900/95 text-slate-700 dark:text-slate-200'
                          : windowHeatmap.verdict === 'stall-bound'
                            ? 'border-amber-500/50 bg-white/95 dark:bg-slate-900/95 text-slate-700 dark:text-slate-200'
                            : windowHeatmap.verdict === 'compute-bound'
                              ? 'border-indigo-500/45 bg-white/95 dark:bg-slate-900/95 text-slate-700 dark:text-slate-200'
                              : 'border-emerald-500/45 bg-white/95 dark:bg-slate-900/95 text-slate-700 dark:text-slate-200'
                      }`}
                    >
                      <span
                        className={`font-bold whitespace-nowrap ${
                          windowHeatmap.verdict === 'mte-bound'
                            ? 'text-rose-600 dark:text-rose-400'
                            : windowHeatmap.verdict === 'stall-bound'
                              ? 'text-amber-600 dark:text-amber-400'
                              : windowHeatmap.verdict === 'compute-bound'
                                ? 'text-indigo-600 dark:text-indigo-400'
                                : 'text-emerald-600 dark:text-emerald-400'
                        }`}
                      >
                        {windowHeatmap.verdictTitle}
                      </span>
                      <span className="h-3 w-px bg-slate-200 dark:bg-slate-700 shrink-0" />
                      <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums whitespace-nowrap">
                        {windowHeatmap.windowSource === 'pmu'
                          ? `${pmuScope} · ${windowHeatmap.totalCycles?.toLocaleString('en-US') ?? '未采集'} 周期`
                          : `${windowHeatmap.windowSource === 'range' ? '选区' : '视窗'} [${fmtTime(windowHeatmap.winStart)}–${fmtTime(windowHeatmap.winEnd)} ${unitLabel}]`}
                      </span>
                      <span className="text-slate-300 dark:text-slate-600">·</span>
                      <span className="font-mono text-[10px] tabular-nums whitespace-nowrap">
                        <span className="text-slate-400 dark:text-slate-500 font-sans mr-1">
                          GM 总带宽（推算）
                        </span>
                        <span className="font-semibold text-slate-800 dark:text-slate-100">
                          {formatBandwidth(windowHeatmap.aggregateGmGBs)}
                        </span>
                      </span>
                      <span className="text-slate-300 dark:text-slate-600">·</span>
                      <span className="font-mono text-[10px] tabular-nums whitespace-nowrap">
                        <span className="text-slate-400 dark:text-slate-500 font-sans mr-1">
                          {windowHeatmap.windowSource === 'pmu' ? '计算活跃率（实测）' : '计算峰值'}
                        </span>
                        <span className="font-semibold text-slate-800 dark:text-slate-100">
                          {windowHeatmap.peakCompute?.label} {formatHeatPercent(windowHeatmap.peakCompute?.pct)}
                        </span>
                      </span>
                      <span className="text-slate-300 dark:text-slate-600">·</span>
                      <span className="font-mono text-[10px] tabular-nums whitespace-nowrap">
                        <span className="text-slate-400 dark:text-slate-500 font-sans mr-1">
                          {windowHeatmap.windowSource === 'pmu' ? 'MTE 活跃率（实测）' : '访存峰值'}
                        </span>
                        <span className="font-semibold text-slate-800 dark:text-slate-100">
                          {windowHeatmap.peakMte?.label} {formatHeatPercent(windowHeatmap.peakMte?.pct)}
                        </span>
                      </span>
                      {windowHeatmap.windowSource === 'pmu' && store.bundle.onChipPmu?.resourceConflict && <button
                        type="button" onClick={() => { setActiveRightTab('pmu'); setDrawerOpen(true); }}
                        className="shrink-0 text-blue-600 dark:text-blue-400 hover:underline">
                        等待与冲突
                      </button>}
                      {bottleneckTarget && <button
                        type="button"
                        onClick={() =>
                          handleFocusBottleneckTrack(bottleneckTarget.trackIdx)
                        }
                        title={windowHeatmap.verdictDetail}
                        className="ml-0.5 px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 font-mono text-[10px] font-semibold text-slate-800 dark:text-slate-100 cursor-pointer whitespace-nowrap transition"
                      >
                        定位 {bottleneckTarget.label}
                      </button>}
                    </div>
                  )}

                  {activeLineage ? (
                    <div className="pointer-events-auto max-w-full flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 backdrop-blur-sm shadow-sm text-[10.5px] overflow-x-auto">
                      <span
                        className="w-2 h-2 rounded-[2px] shrink-0"
                        style={{ backgroundColor: activeLineage.accentHex }}
                      />
                      <span className="font-semibold text-slate-800 dark:text-slate-100 whitespace-nowrap shrink-0">
                        数据血缘
                      </span>
                      {activeLineage.iterId !== null && (
                        <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400 whitespace-nowrap shrink-0 tabular-nums">
                          Iter #{activeLineage.iterId} ({activeLineage.slot})
                        </span>
                      )}
                      <span className="h-3 w-px bg-slate-200 dark:bg-slate-700 mx-0.5 shrink-0" />
                      <div className="flex items-center gap-0.5 font-mono">
                        {activeLineage.hops.map((hop, idx) => (
                          <span key={hop.id} className="flex items-center gap-0.5 shrink-0">
                            {idx > 0 && (
                              <span className="text-slate-400 dark:text-slate-500 text-[9.5px] px-0.5">
                                →
                              </span>
                            )}
                            <button
                              type="button"
                              onClick={() => handleLineageHopClick(hop)}
                              className={`px-1 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
                                hop.isSeed
                                  ? 'bg-blue-50 dark:bg-blue-950/70 text-blue-700 dark:text-blue-300 font-bold underline decoration-blue-400/60 underline-offset-2'
                                  : 'text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 font-medium'
                              }`}
                            >
                              {hop.label}
                            </button>
                          </span>
                        ))}
                      </div>
                      <button
                        type="button"
                        onClick={handleClearChipFocus}
                        title="清除血缘高亮 (Esc)"
                        className="ml-1 pl-1.5 border-l border-slate-200 dark:border-slate-700 text-slate-400 hover:text-rose-600 font-bold cursor-pointer shrink-0"
                      >
                        ✕
                      </button>
                    </div>
                  ) : selectedBufId ? (
                    <div className="pointer-events-auto flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-blue-500/40 bg-white/95 dark:bg-slate-900/95 shadow-sm text-blue-600 dark:text-blue-400 font-mono text-[11px] font-medium">
                      <span>筛选缓冲区: {selectedBufId}</span>
                      <button
                        type="button"
                        onClick={() => setBufferFilter(null)}
                        className="font-bold hover:text-rose-600 ml-1 cursor-pointer"
                      >
                        ✕
                      </button>
                    </div>
                  ) : null}

                  {highlightedTrackIdx !== null && store.tracks[highlightedTrackIdx] && (
                    <div className="pointer-events-auto flex items-center gap-1.5 px-2 py-1 rounded-md border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 shadow-sm text-[10.5px] font-mono text-slate-700 dark:text-slate-200">
                      <span className="text-slate-400 dark:text-slate-500 font-sans">聚焦泳道</span>
                      <span className="font-semibold text-blue-600 dark:text-blue-400">
                        {store.tracks[highlightedTrackIdx].group} · {store.tracks[highlightedTrackIdx].label}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleToggleHighlightTrack(highlightedTrackIdx)}
                        className="font-bold text-slate-400 hover:text-rose-600 ml-0.5 cursor-pointer"
                      >
                        ✕
                      </button>
                    </div>
                  )}

                  {showSyncStall && liveStalls.length > 0 && (
                    <div className="pointer-events-auto flex items-center gap-1.5 px-2 py-1 rounded-md border border-amber-500/50 bg-amber-50/95 dark:bg-amber-950/90 backdrop-blur-sm shadow-sm text-[10.5px] text-amber-800 dark:text-amber-200">
                      <span className="font-bold whitespace-nowrap shrink-0">
                        当前阻塞 ({liveStalls.length})
                      </span>
                      <span className="h-3 w-px bg-amber-400/50 shrink-0" />
                      <div className="flex items-center gap-1 flex-wrap font-mono">
                        {liveStalls.map((stItem) => (
                          <button
                            key={stItem.id}
                            type="button"
                            onClick={() => handleFocusStallItem(stItem)}
                            className="px-1.5 py-0.5 rounded bg-white/80 dark:bg-amber-900/60 hover:bg-white dark:hover:bg-amber-900 border border-amber-400/50 text-[10px] font-semibold text-amber-900 dark:text-amber-100 cursor-pointer whitespace-nowrap transition"
                          >
                            {stItem.unit}: {stItem.reason}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* ===== DRAGGABLE HORIZONTAL SPLITTER ===== */}
          {layoutMode === 'dual' && (
            <div
              onMouseDown={handleSplitterMouseDown}
              title="上下拖拽调整芯片架构与流水线高度比例"
              className={`splitter-h shrink-0 z-20 ${isSplitting ? 'dragging' : ''}`}
            />
          )}

          {/* ===== LOWER PANEL: MULTI-CORE PIPELINE TIMELINE + 6-BUFFER WATERMARK ===== */}
          <section
            ref={timelinePanelRef}
            className={`${
              layoutMode === 'chip' ? 'hidden' : 'flex'
            } flex-1 flex-col min-h-0 overflow-hidden bg-white dark:bg-slate-950`}
          >
            {/* Timeline Controls & Minimap Bar (36px) */}
            <div className="h-[36px] shrink-0 border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/80 flex items-stretch">
              <div className="w-[236px] shrink-0 border-r border-slate-200 dark:border-slate-800 px-1.5 flex items-center text-[10.5px]">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => handleColorModeChange(colorMode === 'pipe' ? 'iter' : 'pipe')}
                    title={colorMode === 'pipe'
                      ? '当前按数据用途着色，例如矩阵 A、矩阵 B 和向量计算结果各用一种颜色。点击可切换为「按迭代」，让同一轮循环里的指令使用同一种颜色。'
                      : '当前按迭代着色，同一轮循环里的指令使用同一种颜色。点击可切换为「按语义」，按数据用途区分颜色。'}
                    className="px-1.5 py-0.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:border-blue-400 font-medium cursor-pointer whitespace-nowrap"
                  >
                    {colorMode === 'pipe' ? '按语义' : '按迭代'}
                  </button>
                  <button
                    type="button"
                    onClick={handleToggleSpotlight}
                    title={spotlight
                      ? '悬停指令时，突出各泳道中同一轮循环的指令，其余变淡。移开后跟随选中指令，再次点击可关闭高亮。'
                      : '点击开启高亮，突出与悬停或选中指令属于同一轮循环的指令。'}
                    className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold cursor-pointer whitespace-nowrap transition ${
                      spotlight
                        ? 'border-blue-500/60 bg-blue-50 dark:bg-blue-950/60 text-blue-600 dark:text-blue-400'
                        : 'border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    高亮
                  </button>
                  <select
                    aria-label="同步线模式"
                    title="箭头从发送指令指向等待指令。橙色实线表示核内同步，红色虚线表示跨核同步。点击连线可查看两端指令。可显示全部、只看选中指令的同步链或隐藏。"
                    value={syncMode}
                    onChange={(e) => handleDependencyModeChange('sync', e.target.value as SyncMode)}
                    className="h-[22px] rounded border border-amber-500/50 bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 text-[10px] font-semibold px-0 focus:outline-none cursor-pointer"
                  >
                    <option value="selected">同步:选中</option>
                    <option value="all">同步:全部</option>
                    <option value="none">同步:隐藏</option>
                  </select>
                  {layoutMode !== 'memory' && (
                    <select
                      aria-label="读写依赖线模式"
                      title="蓝色箭头从先访问内存的指令指向后访问者。点击连线查看两端指令、内存区域及读写依赖类型。可只看选中指令的直接上下游、显示全部或隐藏。"
                      value={memoryDependencyMode}
                      onChange={e => handleDependencyModeChange('memory', e.target.value as SyncMode)}
                      className="h-[22px] rounded border border-blue-400/60 bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300 text-[10px] font-semibold px-0 cursor-pointer"
                    >
                      <option value="selected">读写:选中</option>
                      <option value="all">读写:全部</option>
                      <option value="none">读写:隐藏</option>
                    </select>
                  )}
                </div>
              </div>

              <div ref={minimapContainerRef} className="flex-1 relative overflow-hidden cursor-crosshair">
                <canvas ref={canvasMinimapRef} className="w-full h-full block" />
                <div
                  ref={minimapShadeLeftRef}
                  className="absolute top-0 bottom-0 left-0 bg-slate-900/15 dark:bg-black/45 pointer-events-none"
                />
                <div
                  ref={minimapShadeRightRef}
                  className="absolute top-0 bottom-0 right-0 bg-slate-900/15 dark:bg-black/45 pointer-events-none"
                />
                <div
                  ref={minimapBrushRef}
                  className="absolute top-0 bottom-0 border-x-2 border-blue-600 dark:border-blue-400 bg-blue-500/10 cursor-grab active:cursor-grabbing"
                >
                  <div data-handle="left" className="minimap-handle -left-[4px]" />
                  <div data-handle="right" className="minimap-handle -right-[4px]" />
                </div>
                <div
                  onMouseDown={(e) => e.stopPropagation()}
                  className="absolute right-2 top-1/2 -translate-y-1/2 z-10 flex items-center gap-0.5 rounded bg-white/90 dark:bg-slate-900/90 border border-slate-200 dark:border-slate-700 p-0.5 shadow-2xs"
                >
                  <button
                    type="button"
                    onClick={() => handleZoomBy(1 / 1.4)}
                    title="缩小时间轴 (S / Ctrl+滚轮)"
                    aria-label="缩小时间轴"
                    className="w-5 h-5 rounded flex items-center justify-center text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white cursor-pointer"
                  >
                    <ZoomOut className="w-3 h-3" />
                  </button>
                  <span
                    ref={minimapZoomBadgeRef}
                    className="font-mono text-[10px] px-1 text-slate-600 dark:text-slate-300 tabular-nums select-none"
                  >
                    1.0x
                  </span>
                  <button
                    type="button"
                    onClick={() => handleZoomBy(1.4)}
                    title="放大时间轴 (W / Ctrl+滚轮)"
                    aria-label="放大时间轴"
                    className="w-5 h-5 rounded flex items-center justify-center text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white cursor-pointer"
                  >
                    <ZoomIn className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={handleResetView}
                    title="重置时间线缩放与筛选"
                    aria-label="重置时间线缩放与筛选"
                    className="w-5 h-5 rounded flex items-center justify-center text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>

            {/* Middle Split: Left Track Tree + Center Ruler & 3-Layer Canvas */}
            <div
              className={`${
                layoutMode === 'memory' ? 'h-[26px] shrink-0' : 'flex-1 min-h-0'
              } flex overflow-hidden`}
            >
              {/* Left Lane Header Tree */}
              <div className="w-[236px] shrink-0 border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col min-h-0">
                <div className="h-[26px] shrink-0 border-b border-slate-200 dark:border-slate-800 px-2.5 flex items-center justify-between text-[10.5px] font-semibold text-slate-500 dark:text-slate-400 bg-slate-50 dark:bg-slate-900/90">
                  <span>{layoutMode === 'memory' ? '共享时间标尺 (拖拽刷选 T)' : '核心 / Pipe 队列'}</span>
                  {layoutMode !== 'memory' && <span>占比</span>}
                </div>

                <div
                  ref={laneTreeScrollRef}
                  className={`${layoutMode === 'memory' ? 'hidden' : 'flex-1'} overflow-hidden relative`}
                >
                  <div ref={laneTreeInnerRef} className="w-full">
                    {layoutRows.map((row) => {
                      if (row.type === 'pinned-header') {
                        return (
                          <div
                            key="pinned-header"
                            style={{ height: `${row.h}px` }}
                            className="px-2.5 flex items-center justify-between bg-blue-50 dark:bg-blue-950/60 border-b border-blue-200 dark:border-blue-900 text-[10.5px] font-bold text-blue-700 dark:text-blue-300"
                          >
                            <span>{row.label}</span>
                          </div>
                        );
                      }
                      if (row.type === 'group') {
                        return (
                          <div
                            key={row.group.id}
                            style={{ height: `${row.h}px` }}
                            onClick={() => handleToggleGroup(row.group.id)}
                            className="px-2.5 flex items-center justify-between bg-slate-100 dark:bg-slate-800/90 border-b border-slate-200 dark:border-slate-700 cursor-pointer hover:bg-slate-200/70 dark:hover:bg-slate-800 transition text-[10.5px] font-bold text-slate-700 dark:text-slate-200"
                          >
                            <span className="flex items-center gap-1">
                              {row.group.collapsed ? (
                                <ChevronRight className="w-3.5 h-3.5 text-slate-500 dark:text-slate-400" />
                              ) : (
                                <ChevronDown className="w-3.5 h-3.5 text-slate-500 dark:text-slate-400" />
                              )}
                              {row.group.label}
                            </span>
                          </div>
                        );
                      }

                      const color = PIPE_COLORS[row.track.pipe];
                      const isRowHi = highlightedTrackIdx === row.trackIdx;
                      const expanded = store.expandedTracks.has(row.trackIdx);
                      const depth = store.trackDepths[row.trackIdx];
                      const expandLabel = `${expanded ? '收起' : '展开'} ${row.track.group} ${row.track.label} 的重叠指令`;
                      return (
                        <div
                          key={row.track.id}
                          style={{ height: `${row.h}px` }}
                          onClick={() => handleToggleHighlightTrack(row.trackIdx)}
                          className={`lane-row px-2 flex items-start justify-between border-b border-slate-200/70 dark:border-slate-800 text-[10.5px] cursor-pointer transition ${
                            isRowHi
                              ? 'bg-blue-50/90 dark:bg-blue-950/50'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                          }`}
                        >
                          <span className="h-[27px] flex items-center gap-1 min-w-0">
                            <button
                              type="button"
                              onClick={(e) => handleTogglePin(row.trackIdx, e)}
                              title={row.track.pinned ? '取消置顶' : '置顶此泳道'}
                              className={`pin-btn cursor-pointer ${row.track.pinned ? 'pinned' : ''}`}
                            >
                              <PinIcon pinned={row.track.pinned} />
                            </button>
                            <span
                              className="w-2 h-2 rounded-full shrink-0"
                              style={{ backgroundColor: color }}
                            />
                            <span className="truncate text-slate-700 dark:text-slate-300 font-medium">
                              {row.track.label}
                            </span>
                          </span>
                          <span className="h-[27px] flex items-center gap-1 shrink-0 ml-1">
                            <span className="w-7 h-1.5 rounded-full bg-slate-200 dark:bg-slate-700 overflow-hidden">
                              <span
                                ref={(el) => {
                                  utilBarRefs.current[row.trackIdx] = el;
                                }}
                                className="block h-full rounded-full"
                                style={{ backgroundColor: color, width: '0%' }}
                              />
                            </span>
                            <span
                              ref={(el) => {
                                utilTxtRefs.current[row.trackIdx] = el;
                              }}
                              className="font-mono text-[9.5px] text-slate-500 dark:text-slate-400 w-7 text-right tabular-nums"
                            >
                              0%
                            </span>
                            <span className="w-5">
                              {depth > 1 && (
                                <button type="button" aria-label={expandLabel} aria-expanded={expanded}
                                  title={expanded ? '收起为单行' : `展开为 ${depth} 行`}
                                  className="size-5 flex items-center justify-center rounded text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-700 cursor-pointer"
                                  onClick={e => {
                                    e.stopPropagation();
                                    if (expanded) store.expandedTracks.delete(row.trackIdx);
                                    else store.expandedTracks.add(row.trackIdx);
                                    setTreeRevision(r => r + 1);
                                    const vp = vpRef.current!;
                                    setTimelineScrollY(vp.scrollY);
                                    vp.markAllDirty();
                                  }}>
                                  {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                                </button>
                              )}
                            </span>
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Center Adaptive Ruler + 3-Layer HiDPI Timeline */}
              <div className="flex-1 flex flex-col min-w-0 min-h-0 relative bg-white dark:bg-slate-950">
                <div
                  title="点击或左右拖拽标尺直接刷选播放头时间 T"
                  className="h-[26px] shrink-0 border-b border-slate-200 dark:border-slate-800 relative bg-slate-50 dark:bg-slate-900/90 overflow-hidden cursor-ew-resize"
                >
                  <canvas ref={canvasRulerRef} aria-label="回放时间标尺" className="w-full h-full block" />
                </div>

                <div
                  ref={viewportRef}
                  className={`${
                    layoutMode === 'memory' ? 'hidden' : 'flex-1'
                  } relative overflow-hidden cursor-grab active:cursor-grabbing`}
                >
                  <canvas ref={canvasLayer0Ref} className="absolute inset-0 w-full h-full block pointer-events-none" />
                  <canvas ref={canvasLayer1Ref} className="absolute inset-0 w-full h-full block pointer-events-none" />
                  <canvas ref={canvasLayer2Ref} className="absolute inset-0 w-full h-full block" />

                  {/* Draggable Vertical Scrollbar */}
                  <div
                    ref={vScrollTrackRef}
                    onMouseDown={handleVScrollMouseDown}
                    title="拖拽上下滚动泳道"
                    style={{ opacity: 0, pointerEvents: 'none' }}
                    className="absolute right-0.5 top-1 bottom-3 w-2.5 z-15 rounded-full bg-slate-200/45 dark:bg-slate-800/50 hover:bg-slate-200/80 dark:hover:bg-slate-800/80 transition-opacity cursor-pointer"
                  >
                    <div
                      ref={vScrollThumbRef}
                      className="w-full rounded-full bg-slate-400/75 dark:bg-slate-500/80 hover:bg-blue-500/80 dark:hover:bg-blue-400/80 transition-colors cursor-grab active:cursor-grabbing"
                    />
                  </div>

                  {/* Draggable Horizontal Scrollbar */}
                  <div
                    ref={hScrollTrackRef}
                    onMouseDown={handleHScrollMouseDown}
                    title="拖拽左右平移时间轴"
                    style={{ opacity: 0, pointerEvents: 'none' }}
                    className="absolute left-1 right-3.5 bottom-0.5 h-2.5 z-15 rounded-full bg-slate-200/45 dark:bg-slate-800/50 hover:bg-slate-200/80 dark:hover:bg-slate-800/80 transition-opacity cursor-pointer"
                  >
                    <div
                      ref={hScrollThumbRef}
                      className="h-full rounded-full bg-slate-400/75 dark:bg-slate-500/80 hover:bg-blue-500/80 dark:hover:bg-blue-400/80 transition-colors cursor-grab active:cursor-grabbing"
                    />
                  </div>

                  {/* Range Measurement Floating Summary Card (click-through so it never blocks Shift+drag) */}
                  {rangeStats && (
                    <div
                      className={`absolute top-2 left-1/2 -translate-x-1/2 z-20 bg-white/92 dark:bg-slate-900/92 backdrop-blur-md border border-blue-400/70 dark:border-blue-500/60 rounded-lg shadow-lg px-3.5 py-2 text-xs pointer-events-none transition-opacity ${
                        isRangeDragging ? 'opacity-85' : 'opacity-100'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-4 mb-1.5">
                        <span className="font-bold text-blue-600 dark:text-blue-400 flex items-center gap-1.5">
                          <span>📐 区间测距</span>
                          <span className="font-mono text-slate-900 dark:text-white tabular-nums">
                            {rangeStats.spanLabel}
                          </span>
                        </span>
                        <button
                          type="button"
                          onClick={clearRangeSelection}
                          className={`text-[11px] text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer ${
                            isRangeDragging ? 'pointer-events-none' : 'pointer-events-auto'
                          }`}
                        >
                          ✕ 清除
                        </button>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-600 dark:text-slate-300 tabular-nums">
                        <span className="px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800">
                          指令数: <b>{rangeStats.totalOps}</b>
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300">
                          Cube: <b>{formatHeatPercent(rangeStats.cubePct)}</b>
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300">
                          Vector: <b>{formatHeatPercent(rangeStats.vectorPct)}</b>
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300">
                          MTE2: <b>{formatHeatPercent(rangeStats.mte2Pct)}</b>
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Draggable Splitter above Unified On-Chip Memory Panel (Works for BOTH Total Curve & Address × Time) */}
            {layoutMode !== 'memory' && !counterCollapsed && (
              <div
                onMouseDown={handleMemorySplitterMouseDown}
                title="上下拖拽调整片上内存视图高度（总量曲线 / 地址×时间共用）"
                className={`splitter-h shrink-0 z-20 ${isResizingMemory ? 'dragging' : ''}`}
              />
            )}

            {/* Unified Shared-X On-Chip Memory Panel (Single Control for Total Watermark Curve + Y-Axis AND 2D Address × Time) */}
            <div
              ref={memoryPanelRef}
              style={
                layoutMode === 'memory'
                  ? undefined
                  : counterCollapsed
                    ? { height: '28px' }
                    : { height: memoryHeight ?? (layoutMode === 'dual' ? '36%' : 206) }
              }
              className={`${
                layoutMode === 'memory' ? 'flex-1 min-h-0' : 'shrink-0'
              } border-t border-slate-200 dark:border-slate-800 flex items-stretch bg-slate-50/70 dark:bg-slate-900/70 overflow-hidden`}
            >
              <MemoryLifetimePanel
                key={dataRevision}
                store={store}
                timeDisplay={timeDisplay}
                vp={vpRef.current!}
                dataRevision={dataRevision}
                fullMode={layoutMode === 'memory'}
                panelMode={memoryPanelMode}
                lifetimeVisible={visibleMemoryMode === 'lifetime'}
                onPanelModeChange={(next) => {
                  setMemoryPanelMode(next);
                  setCounterCollapsed(false);
                  requestAnimationFrame(() => {
                    rendererRef.current?.syncCanvasSizes();
                    vpRef.current?.markAllDirty();
                  });
                }}
                collapsed={layoutMode !== 'memory' && counterCollapsed}
                onToggleCollapse={() => {
                  setCounterCollapsed((prev) => !prev);
                  requestAnimationFrame(() => {
                    rendererRef.current?.syncCanvasSizes();
                    vpRef.current?.markAllDirty();
                  });
                }}
                selectedBuffer={memoryBuffer}
                onSelectBuffer={setMemoryBuffer}
                planMode={memoryPlanMode}
                onPlanModeChange={setMemoryPlanMode}
                selectedEvent={selectedEvent}
                selectedBufId={selectedBufId}
                onSelectEvent={selectEvent}
                onSelectBufFilter={setBufferFilter}
                onFocusRange={(tS, tE) => focusDomain(tS, tE, true)}
                onPanByPx={handleMemoryPanByPx}
                onZoomWheel={handleMemoryZoomWheel}
                onHoverHit={handleMemoryHoverHit}
                onJumpPlayhead={(t) => {
                  setIsPlaying(false);
                  playingRef.current = false;
                  setPlayhead(t);
                }}
                rendererTriggerRef={memoryRenderTriggerRef}
                counterContainerRef={counterContainerRef}
                canvasCounterRef={canvasCounterRef}
                canvasCounterAxisRef={canvasCounterAxisRef}
                watermarkVis={watermarkVis}
                watermarkValRefs={watermarkValRefs}
                onToggleWatermark={handleToggleWatermark}
              />
            </div>
          </section>
        </div>

        {/* 2B. DRAGGABLE RIGHT INSPECTOR SPLITTER & DRAWER */}
        {drawerOpen && (
          <>
            <div
              onMouseDown={handleDrawerResizeMouseDown}
              title="左右拖拽调整右侧检视面板宽度"
              className={`splitter-v shrink-0 z-20 ${isResizingDrawer ? 'dragging' : ''}`}
            />
            <RightInspectorDrawer
              pmu={store.bundle.onChipPmu}
              instructionProfile={store.bundle.instructionProfile}
              width={drawerWidth}
              activeTab={activeRightTab}
              onTabChange={setActiveRightTab}
              selectedEvent={selectedEvent}
              selectedTrack={selectedTrack}
              gmInstruction={selectedEvent ? gmInstructionLabel(selectedEvent, store.hardwareProfile) : undefined}
              selectedDependency={selectedDependency}
              upstreamEdges={upstreamEdges}
              memoryEdges={selectedEvent ? store.memoryDependencies.filter(edge =>
                edge.fromEventId === selectedEvent.id || edge.toEventId === selectedEvent.id) : []}
              downstreamEdges={downstreamEdges}
              getEventById={(id) => store.eventMap.get(id)}
              onSelectEvent={selectInspectorEvent}
              timeDisplay={timeDisplay}
              irLines={store.irLines}
              events={store.events}
              tritonSource={store.bundle.compilerDump?.kernelSource ?? store.bundle.compilerDump?.tritonSource}
              codeKind={store.bundle.compilerDump?.codeKind}
              mappedIrLines={mappedIrLines}
              irFileName={store.bundle.compilerDump?.irFileName ?? '无 -g 符号'}
              activeIrLine={activeIrLine}
              liveIrLines={liveIrLines}
              isPlaying={isPlaying}
              onClickIrLine={handleClickIRLine}
              irScrollRef={irScrollRef}
              bufFilter={bufFilter}
              onBufFilterChange={setBufFilter}
              bufferRegions={store.hardwareProfile.bufferRegions}
              bufStates={bufStatesSnapshot}
              selectedBufId={selectedBufId}
              onClickBufferRow={handleClickBufferRow}
              audit={store.audit}
              provenance={store.provenance}
              onOpenDataModal={() => setDataModalOpen(true)}
            />
          </>
        )}
      </div>

      {/* ==================== 3. BOTTOM STATUS BAR ==================== */}
      <footer ref={statusBarRef} className="h-[25px] shrink-0 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-3 flex items-center justify-between text-[10.5px] text-slate-500 dark:text-slate-400 z-20">
        <div className="flex items-center gap-2.5 overflow-x-auto whitespace-nowrap">
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              Space
            </kbd>{' '}
            播放/暂停
          </span>
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              ←/→
            </kbd>{' '}
            微步
          </span>
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              拖拽标尺
            </kbd>{' '}
            刷选 T
          </span>
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              拖拽/滚轮
            </kbd>{' '}
            泳道平移滚动
          </span>
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              Ctrl+滚轮/W/S
            </kbd>{' '}
            缩放
          </span>
          <span>
            <kbd className="px-1 rounded bg-slate-100 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 font-mono text-[9.5px]">
              Shift+拖拽
            </kbd>{' '}
            框选测距
          </span>
        </div>
        <div className="flex items-center gap-3 font-mono text-[10px] shrink-0 tabular-nums">
          <button
            type="button"
            onClick={() => setDataModalOpen(true)}
            className="text-slate-600 dark:text-slate-300 hover:text-blue-600 dark:hover:text-blue-400 transition cursor-pointer"
          >
            {store.bundle.compilerDump?.memorySource?.blockId != null && `Block ${store.bundle.compilerDump.memorySource.blockId} · `}
            {store.audit.rawMicroOpCount > 0
              ? `原始 ${store.audit.rawMicroOpCount} ops → ${store.audit.foldedEventCount} 事件 · ${store.audit.pairedIntraCoreEdges + store.audit.pairedCrossCoreEdges} FIFO 同步边`
              : `真机 PMU 聚合 + ${store.audit.foldedEventCount} 静态 IR 步`}
          </button>
          <span className="text-slate-300 dark:text-slate-700">·</span>
          <span ref={statusRangeRef}>视口: 0 – 0</span>
          <span ref={statusCulledRef}>绘制: 0 / 0</span>
        </div>
      </footer>

      {/* Floating Tooltip (Timeline Event, Chip Memory Slot, OR Address × Time Memory Block) */}
      {tooltip && (
        <div
          ref={tooltipRef}
          style={{ left: `${tooltipPos.left}px`, top: `${tooltipPos.top}px` }}
          className="fixed z-50 pointer-events-none max-w-[320px] rounded-lg border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 backdrop-blur-md shadow-xl px-2.5 py-2 text-[11px] text-slate-700 dark:text-slate-200"
        >
          {tooltip.kind === 'event' ? (
            <>
              <div className="font-mono font-bold text-slate-900 dark:text-white flex items-center justify-between gap-3">
                <span>{tooltip.event.name}</span>
                <span
                  className="text-[10px] px-1.5 py-0.5 rounded text-white"
                  style={{ backgroundColor: streamColor(tooltip.event.stream).hex }}
                >
                  {tooltip.event.pipe}
                </span>
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400 mt-0.5">
                {store.tracks[tooltip.event.trackIdx]?.group} · {store.audit.inferredIterations
                  ? `Iter #${tooltip.event.iterId} (${tooltip.event.slot})` : '静态指令 · 迭代未知'}
                {tooltip.event.pc ? ` · PC ${tooltip.event.pc}` : ''}
                {tooltip.event.traceLane && ` · ${tooltip.event.traceLane}`}
                {tooltip.event.microOpCount && tooltip.event.microOpCount > 1
                  ? ` · 折叠 ${tooltip.event.microOpCount} ops`
                  : ''}
              </div>
              <div className="font-mono text-[10.5px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 flex justify-between gap-3 tabular-nums">
                <span>
                  [{fmtTime(tooltip.event.start)} → {fmtTime(tooltip.event.end)}]
                </span>
                <span className="font-semibold text-blue-600 dark:text-blue-400">
                  {tooltip.event.timestampOnly || !store.audit.capabilities.hasCycleTimeline ? '执行时长未采集'
                    : mode === 'step' ? `耗时 ${tooltip.event.cycleEnd - tooltip.event.cycleStart} cyc`
                    : `耗时 ${fmtTime(tooltip.event.end - tooltip.event.start)} ${unitLabel}`}
                </span>
              </div>
              {tooltip.event.waitDurationCycles !== undefined && <div>
                WAIT 耗时 {tooltip.event.waitDurationCycles} cyc · 硬件停顿 {tooltip.event.realStallCycles == null ? '未采集' : `${tooltip.event.realStallCycles} cyc`}
              </div>}
              {tooltip.event.waitDurationCycles === undefined && tooltip.event.stallDur > 0 && tooltip.event.stallReason && (
                <div className="mt-1 text-[10px] text-rose-600 dark:text-rose-400 font-medium">
                  阻塞推算: {tooltip.event.stallReason}
                </div>
              )}
            </>
          ) : tooltip.kind === 'memory' ? (
            tooltip.hit.kind === 'access' ? (
              <div className="font-mono space-y-1">
                <strong>{tooltip.hit.memId} · {accessLabel(tooltip.hit.range.hint)}</strong>
                <div>{tooltip.hit.range.hint.allocation ? '分配起点' : tooltip.hit.range.hint.candidateOffsetsBytes ? '候选起点' : '起点'} {formatHexAddr(tooltip.hit.range.offsetBytes / 1024)}</div>
                <div>[{fmtTime(tooltip.hit.range.start)}, {fmtTime(tooltip.hit.range.end)}) {unitLabel}</div>
              </div>
            ) : tooltip.hit.kind === 'alloc' ? (
              <>
                <div className="font-mono font-bold text-slate-900 dark:text-white flex items-center justify-between gap-3">
                  <span className="flex items-center gap-1.5">
                    <span
                      className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                      style={{ backgroundColor: streamColor(tooltip.hit.alloc.stream).hex }}
                    />
                    {tooltip.hit.alloc.tensorName}
                  </span>
                  <span className="text-[10px] font-semibold text-slate-500 dark:text-slate-400">
                    {tooltip.hit.alloc.bufId} · {tooltip.hit.alloc.slot}
                  </span>
                </div>
                <div className="font-mono text-[10px] text-slate-600 dark:text-slate-300 mt-1 tabular-nums">
                  地址区间: [{formatKiB(tooltip.hit.alloc.addrStartKiB)}, {formatKiB(tooltip.hit.alloc.addrEndKiB)}) ·{' '}
                  <b>{formatKiB(tooltip.hit.alloc.sizeKiB)}</b>
                </div>
                <div className="font-mono text-[9.5px] text-slate-400 tabular-nums">
                  Hex: {formatHexAddr(tooltip.hit.alloc.addrStartKiB)} – {formatHexAddr(tooltip.hit.alloc.addrEndKiB)}
                </div>
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">存活区间</span>
                    <span>
                      [{fmtTime(tooltip.hit.alloc.birth)} → {fmtTime(tooltip.hit.alloc.death)}] (
                      {fmtTime(tooltip.hit.alloc.death - tooltip.hit.alloc.birth)} {unitLabel})
                    </span>
                  </div>
                  {tooltip.hit.alloc.kind === 'inferred' && <div>编译器分配范围，存活区间按首次与末次访问推算。</div>}
                  {tooltip.hit.alloc.kind !== 'reserved' && tooltip.hit.alloc.kind !== 'inferred' && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">写入 / 读取</span>
                      <span>
                        {tooltip.hit.alloc.producerName} → {tooltip.hit.alloc.consumerName}
                      </span>
                    </div>
                  )}
                  {tooltip.hit.alloc.reuseGap !== null && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">同槽复用间隔</span>
                      <span
                        className={
                          tooltip.hit.alloc.reuseGap < 0
                            ? 'font-bold text-rose-600 dark:text-rose-400'
                            : 'font-semibold text-emerald-600 dark:text-emerald-400'
                        }
                      >
                        {tooltip.hit.alloc.reuseGap < 0
                          ? `冲突重叠 ${fmtTime(tooltip.hit.alloc.reuseGap)} ${unitLabel}`
                          : `+${fmtTime(tooltip.hit.alloc.reuseGap)} ${unitLabel}`}
                      </span>
                    </div>
                  )}
                </div>
              </>
            ) : tooltip.hit.kind === 'conflict' ? (
              <>
                <div className="font-bold text-rose-600 dark:text-rose-400 flex items-center justify-between gap-3">
                  <span>生命周期冲突 (地址重叠)</span>
                  <span className="font-mono text-[10px]">{tooltip.hit.memId}</span>
                </div>
                <div className="font-mono text-[10px] text-slate-700 dark:text-slate-200 mt-1 tabular-nums">
                  重叠地址: [{formatHexAddr(tooltip.hit.conflict.addrStartKiB)}, {formatHexAddr(tooltip.hit.conflict.addrEndKiB)}) ·{' '}
                  <b>{formatKiB(tooltip.hit.conflict.overlapKiB)}</b>
                </div>
                <div className="font-mono text-[10px] text-slate-600 dark:text-slate-300 tabular-nums">
                  重叠时段: [{fmtTime(tooltip.hit.conflict.tStart)}, {fmtTime(tooltip.hit.conflict.tEnd)}) (
                  {fmtTime(tooltip.hit.conflict.overlapDur)} {unitLabel})
                </div>
                <div className="mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 text-[10px] space-y-0.5">
                  <div className="font-mono text-slate-800 dark:text-slate-100">
                    {tooltip.hit.conflict.allocALabel} × {tooltip.hit.conflict.allocBLabel}
                  </div>
                  <div className="text-rose-600 dark:text-rose-400">{tooltip.hit.conflict.reason}</div>
                </div>
              </>
            ) : tooltip.hit.kind === 'spill' ? (
              <>
                <div className="font-bold text-amber-600 dark:text-amber-400 flex items-center justify-between gap-3">
                  <span>Spill / Reload 换出轨迹</span>
                  <span className="font-mono text-[10px]">{tooltip.hit.spill.tensorName}</span>
                </div>
                <div className="font-mono text-[10px] text-slate-700 dark:text-slate-200 mt-1 tabular-nums">
                  换出容量: <b>{formatKiB(tooltip.hit.spill.sizeKiB)}</b> · 目标 {tooltip.hit.spill.gmOffsetStr}
                </div>
                <div className="font-mono text-[10px] text-slate-600 dark:text-slate-300 tabular-nums">
                  换出→重载: [{fmtTime(tooltip.hit.spill.spillOutTime)} → {fmtTime(tooltip.hit.spill.reloadTime)}] (+
                  {fmtTime(tooltip.hit.spill.penaltyCycles)} {unitLabel})
                </div>
                <div className="mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 text-[10px] text-slate-500 dark:text-slate-400">
                  {tooltip.hit.spill.reason}
                </div>
              </>
            ) : (
              <>
                <div className="font-bold text-amber-700 dark:text-amber-300 flex items-center justify-between gap-3">
                  <span>内存碎片空洞</span>
                  <span className="font-mono text-[10px]">{tooltip.hit.memId}</span>
                </div>
                <div className="font-mono text-[10px] text-slate-700 dark:text-slate-200 mt-1 tabular-nums">
                  空洞区间: [{formatKiB(tooltip.hit.hole.addrStartKiB)}, {formatKiB(tooltip.hit.hole.addrEndKiB)}) ·{' '}
                  <b>{formatKiB(tooltip.hit.hole.sizeKiB)}</b>
                </div>
                <div className="font-mono text-[10px] text-slate-600 dark:text-slate-300 tabular-nums">
                  持续时段: [{fmtTime(tooltip.hit.hole.tStart)} → {fmtTime(tooltip.hit.hole.tEnd)}] (
                  {fmtTime(tooltip.hit.hole.tEnd - tooltip.hit.hole.tStart)} {unitLabel})
                </div>
                <div className="mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 text-[10px] text-slate-500 dark:text-slate-400">
                  {tooltip.hit.hole.reason}
                </div>
              </>
            )
          ) : tooltip.hit.kind === 'unlocatedTransfers' ? (
            <>
              <div className="font-semibold">{tooltip.hit.mod.title} · 访问槽位待定位</div>
              {tooltip.hit.transfers.map(({ev, hint, color}, i) => (
                <div key={i}>
                  <span className="mr-1.5 inline-block h-2 w-2 rounded-sm" style={{backgroundColor: color}} />
                  {accessLabel(hint)}
                  <div className="font-mono text-[10.5px]">{ev.pipe} · {ev.pc ? `PC ${ev.pc}` : ev.name}</div>
                  {hint.candidateOffsetsBytes?.length ? <div>候选起点 {hint.candidateOffsetsBytes.map(n => formatHexAddr(n / 1024)).join(' / ')}</div> : null}
                </div>
              ))}
              <div className="text-slate-500 dark:text-slate-400">格子和占用数值只计入已定位的范围。点击可选中对应指令。</div>
            </>
          ) : tooltip.hit.kind === 'gmEmpty' ? (
            <div>{tooltip.hit.rowName} · {tooltip.hit.gap ? '行间空隙，本次采集未访问' : '超出该张量的分配范围'}</div>
          ) : tooltip.hit.kind === 'gmAllocation' ? (
            <>
              <div className="font-semibold">{tooltip.hit.allocation.name} · {tooltip.hit.allocation.accessRanges
                ? `访问范围合计 ${formatGmSize(gmFootprintKiB(tooltip.hit.allocation))}，地址跨度 ${formatGmSize(tooltip.hit.allocation.sizeKiB)}`
                : tooltip.hit.allocation.operandOnly ? '分配大小未知' : `已分配 ${formatGmSize(tooltip.hit.allocation.sizeKiB)}`}</div>
              <div><span ref={gmTooltipBytesRef} className="font-mono tabular-nums" /></div>
              <div className="text-slate-500 dark:text-slate-400">{tooltip.hit.allocation.detail}</div>
            </>
          ) : tooltip.hit.kind === 'slot' ? (
            <>{hoveredSlotColor && <div className="flex items-center gap-1.5 font-semibold">
              <span className="h-2.5 w-2.5 rounded-[3px]" style={{backgroundColor: hoveredSlotColor.hex}} />
              {hoveredSlotColor.name}
            </div>}{tooltip.hit.tensor && <div className="font-mono text-[10.5px]">
              {tooltip.hit.tensor.names.join(' / ')} · {formatGmSize(tooltip.hit.tensor.sizeBytes / 1024)}<br />
              UB [0x{tooltip.hit.tensor.offsetBytes.toString(16)}, 0x{(tooltip.hit.tensor.offsetBytes + tooltip.hit.tensor.sizeBytes).toString(16)}) · 编译器分配
            </div>}{tooltip.hit.dma && <div className="font-mono text-[10.5px]">
              {gmDmaPath(tooltip.hit.dma, store)} · {formatGmSize(tooltip.hit.dma.gmAccess!.bytes / 1024)}
            </div>}{tooltip.hit.accessHints?.filter(h => !h.buffer).map(h => (
              <div key={`${h.direction}-${h.offsetBytes}`} className="font-mono text-[10.5px]">
                {h.mem} {h.direction === 'read' ? '读' : '写'} · 0x{h.offsetBytes?.toString(16)} · {h.inferredBytes ? `推算 ${h.inferredBytes} B` : '字节数未知'}
              </div>
            ))}{tooltip.hit.accessHints?.filter(h => h.buffer).map((h, i) => {
              const byte = tooltip.hit.kind === 'slot' ? tooltip.hit.addressByte : undefined;
              const segment = h.burstCount && byte != null ? accessSegments(h).find(start =>
                byte >= start && byte < start + (h.accessBytes ?? 0)) : undefined;
              return (
              <div key={i} className="font-mono text-[10.5px]">
                {h.mem} · {accessLabel(h)}
                <div>{segment != null ? `${h.candidateOffsetsBytes ? '候选段' : '本段'} [${formatHexAddr(segment / 1024)}, ${formatHexAddr((segment + h.accessBytes!) / 1024)})`
                  : h.allocation ? `[${formatHexAddr(h.allocation.start / 1024)}, ${formatHexAddr((h.allocation.start + h.allocation.bytes) / 1024)})`
                  : (h.candidateOffsetsBytes ?? (h.offsetBytes == null ? [] : [h.offsetBytes])).map(n => formatHexAddr(n / 1024)).join(' · ')}</div>
              </div>
            );})}
              {tooltip.hit.accessHints?.some(h => h.scopeFootprint) && <div className="text-slate-500">VF 内各次读写的周期未采集</div>}
{tooltip.hit.buf && tooltip.hit.state ? (
              <>
                <div className="font-bold flex items-center justify-between gap-2 text-slate-900 dark:text-white">
                  <span className="flex items-center gap-1.5">
                    <span
                      className="w-2.5 h-2.5 rounded-[3px] bg-[#cbd5e1] dark:bg-[#475569]"
                      style={{ backgroundColor: hoveredSlotColor?.hex }}
                    />
                    {tooltip.hit.buf.id}
                  </span>
                  <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                    {tooltip.hit.mod.title} ({tooltip.hit.row},{tooltip.hit.col})
                  </span>
                </div>
                <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                  {tooltip.hit.buf.addressKiB
                    ? `地址 [${formatHexAddr(tooltip.hit.buf.addressKiB[0])}, ${formatHexAddr(tooltip.hit.buf.addressKiB[1])}) · `
                    : ''}{tooltip.hit.buf.bytesStr}
                </div>
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 flex justify-between gap-2">
                  <span>
                    版本: <b>{tooltip.hit.state.latestWrite}</b>
                  </span>
                  <span
                    style={{ color: hoveredSlotColor?.hex }}
                    className="font-semibold"
                  >
                    {tooltip.hit.dma?.gmAccess?.direction === 'write' ? '读取中 · 写回 GM'
                      : tooltip.hit.readOnly ? '已观测读取 · 写入未采集'
                      : tooltip.hit.filled === false ? '预留 / 待写入' : tooltip.hit.state.status === 'writing'
                      ? `写入中 (${Math.round(tooltip.hit.state.progress * 100)}%) · L${tooltip.hit.state.irLine}`
                      : tooltip.hit.state.activeReaders > 0
                        ? '读取中'
                        : tooltip.hit.state.status === 'committed'
                          ? '已提交'
                          : tooltip.hit.filled ? '已写入（推算）' : '预留 / 待写入'}
                  </span>
                </div>
                <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                  点击筛选缓冲区并高亮完整数据血缘
                </div>
              </>
            ) : !tooltip.hit.tensor && !tooltip.hit.accessHints?.length && (
              <div className="font-bold text-slate-900 dark:text-white">
                {tooltip.hit.mod.title} · 空闲槽位 ({tooltip.hit.row}, {tooltip.hit.col})
              </div>
            )}</>
          ) : tooltip.hit.kind === 'bus' ? (
            <>
              <div className="font-bold flex items-center justify-between gap-3 text-slate-900 dark:text-white">
                <span>{tooltip.hit.route.name}</span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    tooltip.hit.active?.isStalled
                      ? 'text-amber-600 dark:text-amber-400'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {tooltip.hit.active?.isStalled
                    ? tooltip.hit.active.stallLabel ?? '阻塞停顿'
                    : tooltip.hit.route.pipe}
                </span>
              </div>
              <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                通路: {tooltip.hit.route.srcLabel} → {tooltip.hit.route.dstLabel} · 峰值 {tooltip.hit.route.peakGBs} GB/s
              </div>
              {overlappingTransfers}
              {tooltip.hit.active ? (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">搬运张量</span>
                    <span
                      className="font-semibold"
                      style={{ color: hoveredTransfer?.hex }}
                    >
                      {transferName} ({tooltip.hit.active.ev.name})
                    </span>
                  </div>
                  {scopeOperands && scopeOperands.length > 1 && <div className="text-slate-500">色带列出本条 VF 的操作数，各张量的访问时刻未采集。</div>}
                  {!overlappingTransfers && addressRows(tooltip.hit.active.ev)}
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">
                      {tooltip.hit.active.isStalled ? '阻塞阶段' : '指令平均带宽（推算）'}
                    </span>
                    {tooltip.hit.active.isStalled ? (
                      <span className="font-semibold text-amber-600 dark:text-amber-400">
                        {tooltip.hit.active.stallLabel} ({Math.round(tooltip.hit.active.stallProgress * 100)}%)
                      </span>
                    ) : (
                      <span className="font-semibold text-slate-900 dark:text-white">
                        {formatBandwidth(tooltip.hit.throughputGBs)}
                        {tooltip.hit.bytesPerCyc !== null && ` · ${tooltip.hit.bytesPerCyc.toFixed(2)} B/cyc（${formatHeatPercent(tooltip.hit.bwPct)}）`}
                      </span>
                    )}
                  </div>
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">载荷 / 进度</span>
                    <span>
                      {tooltip.hit.payloadBytes === null ? '未采集' : formatGmSize(tooltip.hit.payloadBytes / 1024)} · {Math.floor(tooltip.hit.active.payloadProgress * 100)}%
                      {tooltip.hit.active.ev.irLine > 0 && ` · L${tooltip.hit.active.ev.irLine}`}
                    </span>
                  </div>
                  {tooltip.hit.active.ev.stallDur > 0 && tooltip.hit.active.ev.stallReason && (
                    <div className="text-amber-700 dark:text-amber-300 font-medium">
                      {tooltip.hit.active.ev.stallReason}
                    </div>
                  )}
                </div>
              ) : (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 flex justify-between gap-3 text-slate-500 dark:text-slate-400 tabular-nums">
                  <span>状态: 空闲</span>
                  <span>单 Tile: {tooltip.hit.route.nominalKiB} KiB</span>
                </div>
              )}
              {heatmapMode && windowHeatmap?.busStats[tooltip.hit.routeKey] && (
                <HeatmapMetrics stat={windowHeatmap.busStats[tooltip.hit.routeKey]} pmu={windowHeatmap.windowSource === 'pmu'} />
              )}
              <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                点击高亮泳道 {store.tracks[tooltip.hit.route.trackIdx]?.label} 并追踪血缘
              </div>
            </>
          ) : tooltip.hit.kind === 'compute' ? (
            <>
              <div className="font-bold flex items-center justify-between gap-3 text-slate-900 dark:text-white">
                <span className="flex items-center gap-1.5">
                  <span
                    className="w-2.5 h-2.5 rounded-[3px]"
                    style={{
                      backgroundColor: tooltip.hit.active?.isStalled
                        ? '#d97706'
                        : tooltip.hit.card.activeBg,
                    }}
                  />
                  {tooltip.hit.card.coreGroup} · {tooltip.hit.card.title}
                </span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    tooltip.hit.active?.isStalled
                      ? 'text-amber-600 dark:text-amber-400'
                      : tooltip.hit.active
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : 'text-slate-400'
                  }`}
                >
                  {tooltip.hit.active?.isStalled
                    ? '阻塞停顿'
                    : tooltip.hit.active
                      ? '执行中'
                      : '空闲'}
                </span>
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                {tooltip.hit.card.spec}
              </div>
              {tooltip.hit.active ? (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">当前指令</span>
                    <span className="font-semibold text-slate-900 dark:text-white">
                      {tooltip.hit.active.ev.name} (L{tooltip.hit.active.ev.irLine})
                    </span>
                  </div>
                  {tooltip.hit.active.isStalled && (
                    <div className="flex justify-between gap-3 text-amber-700 dark:text-amber-300">
                      <span>等待条件</span>
                      <span className="font-semibold">
                        {tooltip.hit.active.stallLabel} ({Math.round(tooltip.hit.active.stallProgress * 100)}%)
                      </span>
                    </div>
                  )}
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">进度 / 耗时</span>
                    <span>
                      {Math.round(tooltip.hit.active.progress * 100)}% ·{' '}
                      {fmtTime(tooltip.hit.active.ev.end - tooltip.hit.active.ev.start)} {unitLabel}
                    </span>
                  </div>
                  {tooltip.hit.active.ev.srcBuf && tooltip.hit.active.ev.dstBuf && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">数据通路</span>
                      <span>
                        {tooltip.hit.active.ev.srcBuf} → {tooltip.hit.active.ev.dstBuf}
                      </span>
                    </div>
                  )}
                  {tooltip.hit.active.ev.stallDur > 0 && tooltip.hit.active.ev.stallReason && (
                    <div className="text-amber-700 dark:text-amber-300 font-medium pt-0.5">
                      {tooltip.hit.active.ev.stallReason}
                    </div>
                  )}
                </div>
              ) : null}
              {heatmapMode && windowHeatmap?.computeStats[tooltip.hit.card.id] && (
                <HeatmapMetrics stat={windowHeatmap.computeStats[tooltip.hit.card.id]} pmu={windowHeatmap.windowSource === 'pmu'} />
              )}
              <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                点击定位泳道 {store.tracks[tooltip.hit.trackIdx]?.label} 并高亮数据血缘
              </div>
            </>
          ) : tooltip.hit.kind === 'port' ? (
            <>
              <div className="font-bold flex items-center justify-between gap-3 text-slate-900 dark:text-white">
                <span>
                  {tooltip.hit.port.coreGroup} · {tooltip.hit.port.title}
                </span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    tooltip.hit.active?.isStalled
                      ? 'text-amber-600 dark:text-amber-400'
                      : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  {tooltip.hit.active?.isStalled
                    ? tooltip.hit.active.stallLabel ?? '阻塞停顿'
                    : `峰值 ${tooltip.hit.port.peakGBs} GB/s`}
                </span>
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                {tooltip.hit.port.subtitle}
              </div>
              {overlappingTransfers}
              {tooltip.hit.active?.ev.controlOperation ? (
                <div className="mt-1 font-mono text-[10px]">
                  {tooltip.hit.active.ev.mnemonic} · {tooltip.hit.active.ev.controlOperation}
                </div>
              ) : tooltip.hit.active ? (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">搬运张量</span>
                    <span
                      className="font-semibold"
                      style={{ color: hoveredTransfer?.hex }}
                    >
                      {transferName} ({Math.floor(tooltip.hit.active.payloadProgress * 100)}%)
                    </span>
                  </div>
                  {!overlappingTransfers && addressRows(tooltip.hit.active.ev)}
                  <div className="flex justify-between gap-3">
                    <span className="text-slate-500 dark:text-slate-400">
                      {tooltip.hit.active.isStalled ? '阻塞阶段' : '指令平均带宽（推算）'}
                    </span>
                    {tooltip.hit.active.isStalled ? (
                      <span className="font-semibold text-amber-600 dark:text-amber-400">
                        {tooltip.hit.active.stallLabel} ({Math.round(tooltip.hit.active.stallProgress * 100)}%)
                      </span>
                    ) : (
                      <span className="font-semibold text-slate-900 dark:text-white">
                        {formatBandwidth(tooltip.hit.throughputGBs)}
                        {tooltip.hit.bytesPerCyc !== null && ` · ${tooltip.hit.bytesPerCyc.toFixed(2)} B/cyc（${formatHeatPercent(tooltip.hit.bwPct)}）`}
                      </span>
                    )}
                  </div>
                  {tooltip.hit.active.ev.stallDur > 0 && tooltip.hit.active.ev.stallReason && (
                    <div className="text-amber-700 dark:text-amber-300 font-medium">
                      {tooltip.hit.active.ev.stallReason}
                    </div>
                  )}
                </div>
              ) : (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400">
                  状态: 空闲 · 单次载荷 {tooltip.hit.port.nominalKiB} KiB
                </div>
              )}
              {heatmapMode && windowHeatmap?.portStats[tooltip.hit.port.id] && (
                <HeatmapMetrics stat={windowHeatmap.portStats[tooltip.hit.port.id]} pmu={windowHeatmap.windowSource === 'pmu'} />
              )}
              <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                点击高亮下方 {store.tracks[tooltip.hit.port.trackIdx]?.label} 泳道
              </div>
            </>
          ) : tooltip.hit.kind === 'sync' ? (
            <>
              <div className="font-bold flex items-center justify-between gap-3 text-slate-900 dark:text-white">
                <span>
                  AIC → {tooltip.hit.sync.targetCore} · {tooltip.hit.sync.flagName}
                </span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    tooltip.hit.sync.status === 'waiting'
                      ? 'text-amber-600 dark:text-amber-400'
                      : tooltip.hit.sync.status === 'pulsing'
                        ? 'text-sky-600 dark:text-sky-400'
                        : tooltip.hit.sync.status === 'acked'
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-slate-400'
                  }`}
                >
                  {tooltip.hit.sync.status === 'waiting'
                    ? '等待 AIC 信号'
                    : tooltip.hit.sync.status === 'pulsing'
                      ? `脉冲传递 (${Math.round(tooltip.hit.sync.pulseProgress * 100)}%)`
                      : tooltip.hit.sync.status === 'acked'
                        ? '已同步释放'
                        : '待机'}
                </span>
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                AIC FixPipe 写回完成后触发跨核 Sync Flag 唤醒 {tooltip.hit.sync.targetCore}
              </div>
              {(tooltip.hit.sync.producerEvent || tooltip.hit.sync.waitEvent) && (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 space-y-0.5 tabular-nums">
                  {tooltip.hit.sync.iterId !== null && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">迭代轮次</span>
                      <span className="font-semibold text-slate-900 dark:text-white">
                        Iter #{tooltip.hit.sync.iterId}
                      </span>
                    </div>
                  )}
                  {tooltip.hit.sync.producerEvent && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">发送源 (Set)</span>
                      <span>{tooltip.hit.sync.producerEvent.name}</span>
                    </div>
                  )}
                  {tooltip.hit.sync.waitEvent && (
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-500 dark:text-slate-400">等待端 (Wait)</span>
                      <span>{tooltip.hit.sync.waitEvent.name}</span>
                    </div>
                  )}
                  {tooltip.hit.sync.waitDur > 0 && (
                    <div className="flex justify-between gap-3 text-amber-700 dark:text-amber-300">
                      <span>同步等待区间（推算）</span>
                      <span className="font-semibold">
                        +{fmtTime(tooltip.hit.sync.waitDur)} {unitLabel}
                      </span>
                    </div>
                  )}
                  {tooltip.hit.sync.waitReason && (
                    <div className="text-amber-700 dark:text-amber-300 font-medium pt-0.5">
                      {tooltip.hit.sync.waitReason}
                    </div>
                  )}
                </div>
              )}
              <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                点击定位泳道 {store.tracks[tooltip.hit.sync.trackIdx]?.group} ·{' '}
                {store.tracks[tooltip.hit.sync.trackIdx]?.label}
              </div>
            </>
          ) : (
            <>
              <div className="font-bold flex items-center justify-between gap-3 text-slate-900 dark:text-white">
                <span>{tooltip.hit.subunit.label}</span>
                <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                  {tooltip.hit.subunit.cap}
                </span>
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">
                {tooltip.hit.subunit.desc}
              </div>
              {tooltip.hit.active && (
                <div className="font-mono text-[10px] mt-1 pt-1 border-t border-slate-200 dark:border-slate-700 text-blue-600 dark:text-blue-400">
                  执行中: {tooltip.hit.active.ev.name} (Iter #{tooltip.hit.active.ev.iterId})
                </div>
              )}
              {heatmapMode && windowHeatmap && tooltip.hit.subunit.id === 'Scalar' && (
                <HeatmapMetrics stat={windowHeatmap.scalarStat} pmu={windowHeatmap.windowSource === 'pmu'} />
              )}
              <div className="mt-1 text-[9.5px] text-slate-400 dark:text-slate-500">
                {tooltip.hit.trackIdx !== null
                  ? `点击定位泳道 ${store.tracks[tooltip.hit.trackIdx]?.label}`
                  : '点击聚焦 AIC Cube 核视图'}
              </div>
            </>
          )}
        </div>
      )}

      {/* CANN Data Acquisition, Raw Payload & Provenance Modal */}
      <CannDataModal
        open={dataModalOpen}
        onClose={() => setDataModalOpen(false)}
        activeBundle={store.bundle}
        tracks={store.tracks}
        capture={openPackage?.capture}
        audit={store.audit}
        provenance={store.provenance}
        foldMicroOps={foldMicroOps}
        onToggleFoldMicroOps={handleToggleFoldMicroOps}
        onSelectPreset={handleSelectPreset}
        onImportCustomBundle={handleImportCustomBundle}
      />
    </div>
  );
}
