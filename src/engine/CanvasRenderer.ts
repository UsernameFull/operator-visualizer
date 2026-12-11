import * as d3 from 'd3';
import { leadingStallSpan } from './ReplayProgress';
import {
  ITER_COLORS,
  streamColor,
  hexToRgba,
} from '../data/chipGeometry';
import type {
  LayoutRow,
  TimelineDependency,
  MemorySample,
  PipelineEvent,
  SyncEdge,
  WatermarkBufferId,
} from '../types/pipeline';
import { LANE_HEIGHT, TIMELINE_MARKER_PX, type TimelineStore } from './TimelineStore';
import type { ViewportController } from './ViewportController';
import type { TimeDisplay } from './TimeDisplay';
import { formatOccupancy } from './MemoryOccupancy';

export interface RendererElements {
  layer0: HTMLCanvasElement;
  layer1: HTMLCanvasElement;
  layer2: HTMLCanvasElement;
  ruler: HTMLCanvasElement;
  minimap: HTMLCanvasElement;
  counter: HTMLCanvasElement;
  counterAxis: HTMLCanvasElement | null;
  minimapBrush: HTMLDivElement | null;
  minimapShadeLeft: HTMLDivElement | null;
  minimapShadeRight: HTMLDivElement | null;
  minimapZoomBadge: HTMLSpanElement | null;
  watermarkValEls: Record<WatermarkBufferId, HTMLSpanElement | null>;
  statusRange: HTMLSpanElement | null;
  statusCulled: HTMLSpanElement | null;
  statusFps: HTMLSpanElement | null;
}

type CanvasKey = 'layer0' | 'layer1' | 'layer2' | 'ruler' | 'minimap' | 'counter' | 'counterAxis';

interface CanvasMetrics {
  cssW: number;
  cssH: number;
  scaleX: number;
  scaleY: number;
}

export class CanvasRenderer {
  store: TimelineStore;
  vp: ViewportController;
  canvases: Record<CanvasKey, HTMLCanvasElement | null>;
  ctxs: Record<CanvasKey, CanvasRenderingContext2D | null>;
  metrics: Record<CanvasKey, CanvasMetrics>;
  dom: RendererElements;

  charWidth = 6.3;
  lastCulledCount = 0;
  lastFrameMs = 0;
  private dependencyHitPaths: {
    edge: TimelineDependency; path: Path2D; arrow: Path2D;
    left: number; right: number; top: number; bottom: number; lineWidth: number;
  }[] = [];
  private lastDpr = 0;
  hatchPatternLight: CanvasPattern | null;
  hatchPatternDark: CanvasPattern | null;

  constructor(store: TimelineStore, vp: ViewportController, elements: RendererElements) {
    this.store = store;
    this.vp = vp;
    this.dom = elements;

    this.canvases = {
      layer0: elements.layer0,
      layer1: elements.layer1,
      layer2: elements.layer2,
      ruler: elements.ruler,
      minimap: elements.minimap,
      counter: elements.counter,
      counterAxis: elements.counterAxis,
    };

    this.ctxs = {
      layer0: elements.layer0.getContext('2d')!,
      layer1: elements.layer1.getContext('2d')!,
      layer2: elements.layer2.getContext('2d')!,
      ruler: elements.ruler.getContext('2d')!,
      minimap: elements.minimap.getContext('2d')!,
      counter: elements.counter.getContext('2d')!,
      counterAxis: elements.counterAxis ? elements.counterAxis.getContext('2d') : null,
    };

    const initM = (): CanvasMetrics => ({ cssW: 1, cssH: 1, scaleX: 2, scaleY: 2 });
    this.metrics = {
      layer0: initM(),
      layer1: initM(),
      layer2: initM(),
      ruler: initM(),
      minimap: initM(),
      counter: initM(),
      counterAxis: initM(),
    };

    this.hatchPatternLight = this.createHatchPattern(false);
    this.hatchPatternDark = this.createHatchPattern(true);
  }

  private getRenderScale(): number {
    return Math.min(3, Math.max(window.devicePixelRatio || 1, 1));
  }

  createHatchPattern(isDark: boolean): CanvasPattern | null {
    const scale = 2;
    const p = document.createElement('canvas');
    p.width = 8 * scale;
    p.height = 8 * scale;
    const c = p.getContext('2d');
    if (!c) return null;
    c.scale(scale, scale);
    c.strokeStyle = isDark ? 'rgba(255,255,255,0.42)' : 'rgba(255,255,255,0.58)';
    c.lineWidth = 1.6;
    c.beginPath();
    c.moveTo(-2, 10);
    c.lineTo(10, -2);
    c.moveTo(-2, 2);
    c.lineTo(2, -2);
    c.moveTo(6, 10);
    c.lineTo(10, 6);
    c.stroke();
    const pattern = c.createPattern(p, 'repeat');
    if (pattern && typeof DOMMatrix !== 'undefined' && pattern.setTransform) {
      pattern.setTransform(new DOMMatrix().scale(1 / scale));
    }
    return pattern;
  }

  isDark(): boolean {
    return document.documentElement.classList.contains('dark');
  }

  syncCanvasSizes(): void {
    const dpr = this.getRenderScale();
    this.lastDpr = dpr;
    for (const [k, el] of Object.entries(this.canvases) as [CanvasKey, HTMLCanvasElement | null][]) {
      if (!el) continue;
      const ctx = this.ctxs[k];
      if (!ctx) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) continue;
      const bw = Math.max(1, Math.round(rect.width * dpr));
      const bh = Math.max(1, Math.round(rect.height * dpr));
      if (el.width !== bw || el.height !== bh) {
        el.width = bw;
        el.height = bh;
      }
      const scaleX = bw / rect.width;
      const scaleY = bh / rect.height;
      this.metrics[k] = { cssW: rect.width, cssH: rect.height, scaleX, scaleY };
      ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);
    }
  }

  private resetCtx(k: CanvasKey): CanvasRenderingContext2D {
    const m = this.metrics[k];
    const ctx = this.ctxs[k]!;
    ctx.setTransform(m.scaleX, 0, 0, m.scaleY, 0, 0);
    return ctx;
  }

  renderFrame(timeDisplay: TimeDisplay, lanesVisible: boolean, curveVisible: boolean): void {
    const curDpr = this.getRenderScale();
    if (this.lastDpr !== curDpr) {
      this.syncCanvasSizes();
      this.vp.markAllDirty();
    }

    const d = this.vp.dirty;
    const drawLanes = lanesVisible && (d.base || d.data || d.overlay);
    if (!drawLanes && !d.ruler && !d.minimap && !(curveVisible && d.counter)) return;

    const t0 = performance.now();
    if (drawLanes) {
      const layout = this.store.getLayoutRows();
      if (d.base)    { this.drawLayer0(layout); d.base = false; }
      if (d.data)    { this.drawLayer1(layout); d.data = false; }
      if (d.overlay) { this.drawLayer2(layout); d.overlay = false; }
    }
    if (d.ruler)   { this.drawRuler(timeDisplay); d.ruler = false; }
    if (d.minimap) { this.drawMinimap();      d.minimap = false; }
    if (curveVisible && d.counter) { this.drawCounter(); d.counter = false; }

    this.lastFrameMs = performance.now() - t0;
    this.updateStatusBar(timeDisplay);
  }

  /** Layer 0: Zebra rows, group bars, pinned section & vertical dashed grid */
  drawLayer0(layout: { rows: LayoutRow[]; totalHeight: number }): void {
    const ctx = this.resetCtx('layer0');
    const { width, height, scrollY, currentXScale, highlightedTrackIdx } = this.vp;
    const dark = this.isDark();

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = dark ? '#020617' : '#ffffff';
    ctx.fillRect(0, 0, width, height);

    let laneParity = 0;
    for (const row of layout.rows) {
      const y = row.y - scrollY;
      if (y + row.h < 0 || y > height) {
        if (row.type === 'lane') laneParity++;
        continue;
      }

      if (row.type === 'pinned-header') {
        ctx.fillStyle = dark ? '#172554' : '#eff6ff';
        ctx.fillRect(0, y, width, row.h);
        ctx.strokeStyle = dark ? '#1e3a8a' : '#bfdbfe';
        ctx.beginPath();
        ctx.moveTo(0, y + row.h - 0.5);
        ctx.lineTo(width, y + row.h - 0.5);
        ctx.stroke();
      } else if (row.type === 'group') {
        ctx.fillStyle = dark ? '#0f172a' : '#f1f5f9';
        ctx.fillRect(0, y, width, row.h);
        ctx.strokeStyle = dark ? '#1e293b' : '#e2e8f0';
        ctx.beginPath();
        ctx.moveTo(0, y + row.h - 0.5);
        ctx.lineTo(width, y + row.h - 0.5);
        ctx.stroke();
      } else {
        const isRowHi = highlightedTrackIdx === row.trackIdx;
        ctx.fillStyle = isRowHi
          ? dark
            ? 'rgba(37, 99, 235, 0.14)'
            : 'rgba(37, 99, 235, 0.06)'
          : laneParity % 2 === 0
            ? dark
              ? '#020617'
              : '#ffffff'
            : dark
              ? '#0b1120'
              : '#f8fafc';
        ctx.fillRect(0, y, width, row.h);
        ctx.strokeStyle = dark ? 'rgba(30,41,59,0.55)' : 'rgba(226,232,240,0.75)';
        ctx.beginPath();
        ctx.moveTo(0, y + row.h - 0.5);
        ctx.lineTo(width, y + row.h - 0.5);
        ctx.stroke();
        laneParity++;
      }
    }

    // Vertical dashed grid aligned with ruler ticks
    const ticks = currentXScale.ticks(Math.max(4, Math.floor(width / 110)));
    ctx.save();
    ctx.strokeStyle = dark ? 'rgba(51,65,85,0.45)' : 'rgba(203,213,225,0.65)';
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    for (const tick of ticks) {
      const x = Math.round(currentXScale(tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Layer 1: Instruction blocks with O(log N) culling, LOD merging, buffer filter & spotlight */
  drawLayer1(layout: { rows: LayoutRow[]; totalHeight: number }): void {
    const ctx = this.resetCtx('layer1');
    const {
      width,
      height,
      scrollY,
      currentXScale,
      colorMode,
      spotlight,
      hoveredEvent,
      selectedEvent,
      selectedBufId,
      highlightedIrLine,
      highlightedTrackIdx,
    } = this.vp;
    const dark = this.isDark();
    const [, viewEnd] = this.vp.getVisibleDomain();

    ctx.clearRect(0, 0, width, height);

    const focusIter = spotlight ? (hoveredEvent?.iterId ?? selectedEvent?.iterId ?? null) : null;
    const hatch = dark ? this.hatchPatternDark : this.hatchPatternLight;
    let drawnCount = 0;

    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.textBaseline = 'middle';

    for (const row of layout.rows) {
      if (row.type !== 'lane') continue;
      const y = row.y - scrollY;
      if (y + row.h < 0 || y > height) continue;

      const rowDimmed = highlightedTrackIdx !== null && highlightedTrackIdx !== row.trackIdx;
      const visible = this.store.queryTrackVisible(row.trackIdx, currentXScale.invert(-TIMELINE_MARKER_PX), viewEnd);
      const padY = 4;
      const rectH = LANE_HEIGHT - padY * 2;

      let mergedX = -1;
      let mergedEnd = -1;
      let mergedY = 0;
      let mergedColor: string | null = null;

      const flushMerged = () => {
        if (mergedX >= 0 && mergedColor) {
          ctx.fillStyle = mergedColor;
          ctx.fillRect(mergedX, mergedY + padY, Math.max(1.2, mergedEnd - mergedX), rectH);
          mergedX = -1;
        }
      };

      for (let i = 0; i < visible.length; i++) {
        const ev = visible[i];
        const eventY = y + this.store.eventSubrow(ev) * LANE_HEIGHT;
        const x1 = Math.max(-2, currentXScale(ev.start));
        const x2 = Math.min(width + 2, currentXScale(ev.end) + (this.store.isCycleMarker(ev) ? TIMELINE_MARKER_PX : 0));
        const w = x2 - x1;
        if (w <= 0) continue;

        const baseColor =
          colorMode === 'pipe'
            ? streamColor(ev.stream).hex
            : ITER_COLORS[ev.iterId % ITER_COLORS.length];

        const bufMatch =
          !selectedBufId ||
          ev.srcBuf === selectedBufId ||
          ev.dstBuf === selectedBufId ||
          ev.auxBuf === selectedBufId;
        const irMatch = highlightedIrLine === null || ev.irLine === highlightedIrLine;
        const iterMatch = focusIter === null || ev.iterId === focusIter;
        const isDimmed = rowDimmed || !bufMatch || !irMatch || !iterMatch;

        // Pixel-merging LOD when width < 1.5px and not filtered
        if (w < 1.5 && !isDimmed && focusIter === null) {
          if (mergedX >= 0 && eventY === mergedY && x1 <= mergedEnd + 0.8 && mergedColor === baseColor) {
            mergedEnd = Math.max(mergedEnd, x2);
          } else {
            flushMerged();
            mergedX = x1;
            mergedY = eventY;
            mergedEnd = x2;
            mergedColor = baseColor;
          }
          drawnCount++;
          continue;
        }

        flushMerged();

        ctx.save();
        ctx.globalAlpha = isDimmed ? (dark ? 0.22 : 0.24) : 0.96;

        const rad = Math.min(4.5, w / 2, rectH / 2);
        const rx = w >= 4 ? Math.round(x1) : x1;
        const rw = w >= 4 ? Math.max(4, Math.round(x2) - rx) : Math.max(1.2, w);
        const ry = Math.round(eventY + padY);
        ctx.fillStyle = baseColor;
        if (w >= 4) {
          this.roundRect(ctx, rx, ry, rw, rectH, rad);
          ctx.fill();
        } else {
          ctx.fillRect(rx, ry, rw, rectH);
        }

        // Diagonal hatched pattern for leading Stall segment in Dynamic Cycle mode
        if (ev.stallDur > 0 && this.store.mode === 'cycle' && w >= 4) {
          const stallW = Math.min(rw, currentXScale(ev.start + leadingStallSpan(ev, false)) - rx);
          if (stallW > 2) {
            ctx.save();
            this.roundRect(ctx, rx, ry, rw, rectH, rad);
            ctx.clip();
            ctx.fillStyle = 'rgba(15, 23, 42, 0.28)';
            ctx.fillRect(rx, ry, stallW, rectH);
            if (hatch) {
              ctx.fillStyle = hatch;
              ctx.fillRect(rx, ry, stallW, rectH);
            }
            ctx.restore();
          }
        }

        // Adaptive in-block text (> 34px)
        if (rw > 34) {
          const maxChars = Math.floor((rw - 9) / this.charWidth);
          if (maxChars >= 2) {
            const label = ev.name.length <= maxChars ? ev.name : `${ev.name.slice(0, maxChars - 1)}…`;
            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, rx + 5, Math.round(eventY + LANE_HEIGHT / 2) + 0.5);
          }
        }

        ctx.restore();
        drawnCount++;
      }

      flushMerged();
    }

    this.lastCulledCount = drawnCount;
  }

  hitTestDependency(x: number, y: number): TimelineDependency | null {
    if (!this.dependencyHitPaths.length) return null;
    const ctx = this.ctxs.layer2!;
    ctx.save();
    // Paths and pointer coordinates are in CSS pixels, independent of canvas backing scale.
    ctx.resetTransform();
    ctx.setLineDash([]);
    let hit: TimelineDependency | null = null;
    for (const exact of [true, false]) {
      for (let i = this.dependencyHitPaths.length - 1; i >= 0; i--) {
        const p = this.dependencyHitPaths[i];
        if (x < p.left - 4 || x > p.right + 4 || y < p.top - 4 || y > p.bottom + 4) continue;
        const mode = 'syncType' in p.edge ? this.vp.syncMode : this.vp.memoryDependencyMode;
        if (mode === 'none') continue;
        ctx.lineWidth = exact ? p.lineWidth : 8;
        ctx.setLineDash(exact && 'syncType' in p.edge && p.edge.syncType === 'CROSS_CORE' ? [5, 3] : []);
        if (ctx.isPointInPath(p.arrow, x, y) || ctx.isPointInStroke(p.path, x, y)) {
          hit = p.edge;
          break;
        }
      }
      if (hit) break;
    }
    ctx.restore();
    return hit;
  }

  /** Layer 2: Range Band, Bezier Sync Arrows, Hover/Select Highlights, Crosshair & Live Playhead */
  drawLayer2(layout: { rows: LayoutRow[]; totalHeight: number }): void {
    const ctx = this.resetCtx('layer2');
    const {
      width,
      height,
      scrollY,
      currentXScale,
      hoveredEvent,
      selectedEvent,
      cursorX,
      syncMode,
      rangeSelection,
      playhead,
    } = this.vp;
    const dark = this.isDark();

    ctx.clearRect(0, 0, width, height);

    const trackYMap = new Map<number, { y: number; h: number }>();
    for (const row of layout.rows) {
      if (row.type === 'lane') trackYMap.set(row.trackIdx, { y: row.y - scrollY, h: row.h });
    }

    // 1. Shift+Drag Range Selection Band
    if (rangeSelection) {
      const rx1 = currentXScale(Math.min(rangeSelection.startT, rangeSelection.endT));
      const rx2 = currentXScale(Math.max(rangeSelection.startT, rangeSelection.endT));
      ctx.save();
      ctx.fillStyle = dark ? 'rgba(59, 130, 246, 0.16)' : 'rgba(37, 99, 235, 0.11)';
      ctx.fillRect(rx1, 0, rx2 - rx1, height);
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(rx1 + 0.5, 0); ctx.lineTo(rx1 + 0.5, height);
      ctx.moveTo(rx2 + 0.5, 0); ctx.lineTo(rx2 + 0.5, height);
      ctx.stroke();
      ctx.restore();
    }

    const memoryMode = this.vp.memoryDependencyMode;
    const selectedEdge = this.vp.selectedDependency;
    let selectedEdgeColor: string | null = null;
    this.dependencyHitPaths.length = 0;
    if (syncMode !== 'none' || memoryMode !== 'none') {
      let edgesToDraw: TimelineDependency[] = [];
      if (syncMode === 'all') {
        const [vs, ve] = this.vp.getVisibleDomain();
        edgesToDraw = this.store.edges.filter((e) => {
          const a = this.store.eventMap.get(e.fromEventId);
          const b = this.store.eventMap.get(e.toEventId);
          if (!a || !b) return false;
          const targetT = e.toWaitEnd ? b.end : b.start;
          return Math.max(a.end, targetT) >= vs && Math.min(a.end, targetT) <= ve;
        });
      } else if (syncMode === 'selected') {
        const target = selectedEvent || hoveredEvent;
        if (target) {
          const visited = new Set<SyncEdge>();
          const collect = (evId: number, dir: 'up' | 'down') => {
            const list = dir === 'up' ? this.store.upstreamMap.get(evId) : this.store.downstreamMap.get(evId);
            if (!list) return;
            for (const edge of list) {
              if (visited.has(edge)) continue;
              visited.add(edge);
              edgesToDraw.push(edge);
              collect(dir === 'up' ? edge.fromEventId : edge.toEventId, dir);
            }
          };
          collect(target.id, 'up');
          collect(target.id, 'down');
        }
      }

      const target = selectedEvent || hoveredEvent;
      if (memoryMode === 'all') edgesToDraw = edgesToDraw.concat(this.store.memoryDependencies);
      else if (memoryMode === 'selected' && target) {
        edgesToDraw = edgesToDraw.concat(this.store.memoryDependencies.filter(e =>
          e.fromEventId === target.id || e.toEventId === target.id));
      }
      if (selectedEdge && edgesToDraw.includes(selectedEdge)) {
        edgesToDraw = [...edgesToDraw.filter(edge => edge !== selectedEdge), selectedEdge];
      }
      for (const edge of edgesToDraw) {
        const fromEv = this.store.eventMap.get(edge.fromEventId);
        const toEv = this.store.eventMap.get(edge.toEventId);
        if (!fromEv || !toEv) continue;
        const m1 = trackYMap.get(fromEv.trackIdx);
        const m2 = trackYMap.get(toEv.trackIdx);
        if (!m1 || !m2) continue;

        const isMemory = 'reasons' in edge;
        const fromY = m1.y + this.store.eventSubrow(fromEv) * LANE_HEIGHT;
        const toY = m2.y + this.store.eventSubrow(toEv) * LANE_HEIGHT;
        const sameLane = isMemory && fromY === toY;
        const x1 = currentXScale(sameLane ? (fromEv.start + fromEv.end) / 2 : fromEv.end);
        const y1 = fromY + LANE_HEIGHT / 2;
        const targetTime = 'toWaitEnd' in edge && edge.toWaitEnd ? toEv.end : toEv.start;
        const x2 = currentXScale(sameLane ? (toEv.start + toEv.end) / 2 : targetTime);
        const y2 = toY + LANE_HEIGHT / 2;

        if ((x1 < -50 && x2 < -50) || (x1 > width + 50 && x2 > width + 50)) continue;

        const isCross = !isMemory && edge.syncType === 'CROSS_CORE';
        const color = isMemory ? (dark ? '#93c5fd' : '#1d4ed8') : isCross ? '#e11d48' : dark ? '#fbbf24' : '#d97706';

        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = (isMemory ? memoryMode : syncMode) === 'all' ? 1.2 : 1.8;
        if (edge === selectedEdge) {
          selectedEdgeColor = color;
          ctx.lineWidth = 3;
        }
        if (isCross) ctx.setLineDash([5, 3]);

        const dx = sameLane ? (x2 - x1) * 0.35 : Math.max(24, Math.abs(x2 - x1) * 0.45);
        const path = new Path2D();
        path.moveTo(x1, y1);
        const lift = sameLane ? LANE_HEIGHT * 0.65 : 0;
        path.bezierCurveTo(x1 + dx, y1 - lift, x2 - dx, y2 - lift, x2, y2);
        ctx.stroke(path);
        const angle = Math.atan2(lift, dx);
        const cos = Math.cos(angle), sin = Math.sin(angle);
        const baseX = x2 - 6 * cos, baseY = y2 - 6 * sin;
        const arrow = new Path2D();
        arrow.moveTo(x2, y2);
        arrow.lineTo(baseX + 3.2 * sin, baseY - 3.2 * cos);
        arrow.lineTo(baseX - 3.2 * sin, baseY + 3.2 * cos);
        arrow.closePath();
        ctx.fill(arrow);
        const top = Math.min(y1 - lift, y2 - lift, y2 - 7);
        const bottom = Math.max(y1, y2 + 7);
        if (bottom >= -4 && top <= height + 4) {
          this.dependencyHitPaths.push({
            edge, path, arrow, top, bottom, lineWidth: ctx.lineWidth,
            left: Math.min(x1, x1 + dx, x2 - dx, x2 - 7),
            right: Math.max(x1, x1 + dx, x2 - dx, x2 + 7),
          });
        }
        ctx.restore();
      }
    }

    // 3. Hover & Selected Block Outlines
    const drawHighlight = (ev: PipelineEvent | null, strokeColor: string, lineWidth: number) => {
      if (!ev) return;
      const m = trackYMap.get(ev.trackIdx);
      if (!m) return;
      const x1 = currentXScale(ev.start);
      const x2 = currentXScale(ev.end);
      const w = Math.max(3, x2 - x1);
      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      const y = m.y + this.store.eventSubrow(ev) * LANE_HEIGHT;
      this.roundRect(ctx, x1 - 0.5, y + 3.5, w + 1, LANE_HEIGHT - 7, 4.5);
      ctx.stroke();
      ctx.restore();
    };

    if (hoveredEvent && hoveredEvent !== selectedEvent) {
      drawHighlight(hoveredEvent, dark ? '#f8fafc' : '#0f172a', 1.7);
    }
    if (selectedEvent) {
      drawHighlight(selectedEvent, '#2563eb', 2.2);
    }
    if (selectedEdge && selectedEdgeColor) {
      drawHighlight(this.store.eventMap.get(selectedEdge.fromEventId) ?? null, selectedEdgeColor, 2.5);
      drawHighlight(this.store.eventMap.get(selectedEdge.toEventId) ?? null, selectedEdgeColor, 2.5);
    }

    // 4. Vertical Crosshair
    if (cursorX !== null && cursorX >= 0 && cursorX <= width) {
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(148,163,184,0.42)' : 'rgba(71,85,105,0.42)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(cursorX) + 0.5, 0);
      ctx.lineTo(Math.round(cursorX) + 0.5, height);
      ctx.stroke();
      ctx.restore();
    }

    // 5. Red Synchronized Playhead Line
    const px = Math.round(currentXScale(playhead)) + 0.5;
    if (px >= -2 && px <= width + 2) {
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
      ctx.restore();
    }
  }

  /** Top Adaptive Ruler with Red Scrubbing Playhead Handle */
  drawRuler({ format, unit }: TimeDisplay): void {
    const ctx = this.resetCtx('ruler');
    const { width, currentXScale, cursorX, playhead } = this.vp;
    const h = this.metrics.ruler.cssH > 4 ? this.metrics.ruler.cssH : 25;
    const dark = this.isDark();

    ctx.clearRect(0, 0, width, h);
    const ticks = currentXScale.ticks(Math.max(4, Math.floor(width / 110)));

    ctx.strokeStyle = dark ? '#475569' : '#94a3b8';
    ctx.fillStyle = dark ? '#94a3b8' : '#475569';
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textBaseline = 'top';
    ctx.lineWidth = 1;

    for (const tick of ticks) {
      const x = Math.round(currentXScale(tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, h - 7);
      ctx.lineTo(x, h);
      ctx.stroke();
      ctx.fillText(`${format(tick)} ${unit}`, Math.round(x) + 4, 4);
    }

    // Cursor timestamp pill
    if (cursorX !== null && cursorX >= 0 && cursorX <= width) {
      const tVal = Math.max(0, currentXScale.invert(cursorX));
      const text = `${format(tVal)} ${unit}`;
      const pillW = Math.round(text.length * 6.2 + 10);
      const px = Math.round(Math.min(width - pillW - 2, Math.max(2, cursorX - pillW / 2)));
      ctx.fillStyle = '#2563eb';
      this.roundRect(ctx, px, 3, pillW, 18, 4);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, px + 5, 6);
    }

    // Red playhead triangle marker
    const headX = Math.round(currentXScale(playhead)) + 0.5;
    if (headX >= -8 && headX <= width + 8) {
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.moveTo(headX - 5, h - 9);
      ctx.lineTo(headX + 5, h - 9);
      ctx.lineTo(headX, h);
      ctx.closePath();
      ctx.fill();
    }
  }

  /** Top Minimap Overview with Live Playhead Marker */
  drawMinimap(): void {
    const ctx = this.resetCtx('minimap');
    const w = this.metrics.minimap.cssW;
    const h = this.metrics.minimap.cssH;
    if (w < 2 || h < 2) return;

    ctx.clearRect(0, 0, w, h);
    const xScale = d3.scaleLinear().domain([this.store.minTime, this.store.maxTime]).range([0, w]);
    const rowH = (h - 4) / this.store.tracks.length;

    for (const ev of this.store.events) {
      const x1 = xScale(ev.start);
      const x2 = xScale(ev.end);
      const y = 2 + ev.trackIdx * rowH;
      ctx.fillStyle = streamColor(ev.stream).hex;
      ctx.globalAlpha = ev.stallDur > 0 ? 1 : 0.72;
      ctx.fillRect(x1, y, Math.max(1.2, x2 - x1), Math.max(1.5, rowH - 0.8));
    }
    ctx.globalAlpha = 1;

    // Live red playhead line
    const px = xScale(this.vp.playhead);
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();

    // Sync HTML brush overlay positions
    const [vs, ve] = this.vp.getVisibleDomain();
    const leftPx = Math.max(0, xScale(vs));
    const rightPx = Math.min(w, xScale(ve));
    const brushW = Math.max(14, rightPx - leftPx);

    if (this.dom.minimapBrush) {
      this.dom.minimapBrush.style.left = `${leftPx}px`;
      this.dom.minimapBrush.style.width = `${brushW}px`;
    }
    if (this.dom.minimapShadeLeft) {
      this.dom.minimapShadeLeft.style.width = `${leftPx}px`;
    }
    if (this.dom.minimapShadeRight) {
      this.dom.minimapShadeRight.style.width = `${Math.max(0, w - (leftPx + brushW))}px`;
    }
    if (this.dom.minimapZoomBadge) {
      this.dom.minimapZoomBadge.textContent = `${this.vp.transform.k.toFixed(1)}x`;
    }
  }

  /** Bottom Shared-X 6-Buffer Memory Watermark Sub-Track with Adaptive Y-Axis */
  drawCounter(): void {
    const ctx = this.resetCtx('counter');
    const w = this.metrics.counter.cssW;
    const h = this.metrics.counter.cssH;
    if (h <= 4 || w <= 4) return;

    const { currentXScale, cursorX, playhead, watermarkVisible, rangeSelection } = this.vp;
    const dark = this.isDark();
    ctx.clearRect(0, 0, w, h);

    const padTop = 10;
    const padBot = 10;
    const plotH = Math.max(14, h - padTop - padBot);
    const ratioToY = (r: number) => padTop + (1 - Math.max(0, Math.min(1, r))) * plotH;

    const tickRatios =
      plotH >= 115
        ? [0, 0.25, 0.5, 0.75, 1]
        : plotH >= 56
          ? [0, 0.5, 1]
          : [0, 1];

    // Horizontal Y-axis gridlines
    ctx.save();
    for (let i = 0; i < tickRatios.length; i++) {
      const r = tickRatios[i];
      const y = Math.round(ratioToY(r)) + 0.5;
      const isBound = i === 0 || i === tickRatios.length - 1;
      ctx.strokeStyle = isBound
        ? dark
          ? 'rgba(71,85,105,0.65)'
          : 'rgba(148,163,184,0.65)'
        : dark
          ? 'rgba(51,65,85,0.45)'
          : 'rgba(203,213,225,0.7)';
      ctx.setLineDash(isBound ? [] : [3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Vertical time grid aligned with timeline ruler
    const xTicks = currentXScale.ticks(Math.max(4, Math.floor(w / 110)));
    ctx.strokeStyle = dark ? 'rgba(51,65,85,0.32)' : 'rgba(203,213,225,0.5)';
    ctx.setLineDash([3, 3]);
    for (const tick of xTicks) {
      const x = Math.round(currentXScale(tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
    }
    ctx.restore();

    // Shift+Drag Range Selection Band
    if (rangeSelection) {
      const rx1 = currentXScale(Math.min(rangeSelection.startT, rangeSelection.endT));
      const rx2 = currentXScale(Math.max(rangeSelection.startT, rangeSelection.endT));
      ctx.save();
      ctx.fillStyle = dark ? 'rgba(59, 130, 246, 0.14)' : 'rgba(37, 99, 235, 0.09)';
      ctx.fillRect(rx1, 0, rx2 - rx1, h);
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(rx1 + 0.5, 0);
      ctx.lineTo(rx1 + 0.5, h);
      ctx.moveTo(rx2 + 0.5, 0);
      ctx.lineTo(rx2 + 0.5, h);
      ctx.stroke();
      ctx.restore();
    }

    const drawSeries = (series: MemorySample[], maxVal: number, color: string) => {
      if (!series.length) return;
      const baseY = ratioToY(0);
      ctx.beginPath();
      const defined = (s: MemorySample) => Number.isFinite(s.val);
      const x = (s: MemorySample) => currentXScale(s.t);
      const y = (s: MemorySample) => ratioToY(s.val / maxVal);
      d3.area<MemorySample>().defined(defined).x(x).y0(baseY).y1(y).context(ctx)(series);
      ctx.fillStyle = hexToRgba(color, dark ? 0.16 : 0.1);
      ctx.fill();

      ctx.beginPath();
      d3.line<MemorySample>().defined(defined).x(x).y(y).context(ctx)(series);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    };

    const activeBufs = this.store.hardwareProfile.watermarkBuffers.filter((b) => watermarkVisible[b.id]);
    for (const buf of activeBufs) {
      drawSeries(this.store.occupancy[buf.id].curve, buf.capKiB, buf.color);
    }

    // Crosshair markers follow the pointer. Legend values use the chip's playback time.
    const sampleT =
      cursorX !== null && cursorX >= 0 && cursorX <= w
        ? Math.max(0, Math.min(this.store.maxTime, currentXScale.invert(cursorX)))
        : playhead;

    // Playhead line on counter
    const headX = Math.round(currentXScale(playhead)) + 0.5;
    if (headX >= -2 && headX <= w + 2) {
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(headX, 0);
      ctx.lineTo(headX, h);
      ctx.stroke();
    }

    // Crosshair on counter
    if (cursorX !== null && cursorX >= 0 && cursorX <= w) {
      ctx.strokeStyle = dark ? 'rgba(148,163,184,0.45)' : 'rgba(71,85,105,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(cursorX) + 0.5, 0);
      ctx.lineTo(Math.round(cursorX) + 0.5, h);
      ctx.stroke();
    }

    // Live intersection dots at sampleT
    const sampleX = currentXScale(sampleT);
    if (sampleX >= -4 && sampleX <= w + 4) {
      for (const buf of activeBufs) {
        const val = this.store.occupancy[buf.id].at(sampleT);
        if (!Number.isFinite(val)) continue;
        const dotY = ratioToY(val / buf.capKiB);
        ctx.fillStyle = buf.color;
        ctx.beginPath();
        ctx.arc(sampleX, dotY, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = dark ? '#020617' : '#ffffff';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    for (const buf of this.store.hardwareProfile.watermarkBuffers) {
      const el = this.dom.watermarkValEls[buf.id];
      if (el) {
        el.textContent = formatOccupancy(this.store.occupancy[buf.id].at(playhead));
      }
    }

    // Draw synchronized Y-Axis canvas (54px strip aligned with Address × Time Y-axis)
    const axisCtx = this.ctxs.counterAxis;
    if (axisCtx && this.canvases.counterAxis) {
      const am = this.metrics.counterAxis;
      const aw = am.cssW;
      const ah = am.cssH;
      if (aw > 4 && ah > 4) {
        axisCtx.setTransform(am.scaleX, 0, 0, am.scaleY, 0, 0);
        axisCtx.fillStyle = dark ? '#0f172a' : '#f8fafc';
        axisCtx.fillRect(0, 0, aw, ah);

        // Adapt label unit: KiB when all visible buffers share identical capacity, else %
        const sharedCap =
          activeBufs.length > 0 && activeBufs.every((b) => b.capKiB === activeBufs[0].capKiB)
            ? activeBufs[0].capKiB
            : null;

        axisCtx.font = '500 9px "JetBrains Mono", monospace';
        axisCtx.fillStyle = dark ? '#94a3b8' : '#475569';
        axisCtx.strokeStyle = dark ? '#475569' : '#94a3b8';
        axisCtx.lineWidth = 1;
        axisCtx.textAlign = 'right';
        axisCtx.textBaseline = 'middle';

        for (const r of tickRatios) {
          const y = Math.round(ratioToY(r)) + 0.5;
          axisCtx.beginPath();
          axisCtx.moveTo(aw - 4, y);
          axisCtx.lineTo(aw, y);
          axisCtx.stroke();

          const label =
            sharedCap !== null
              ? `${Math.round(sharedCap * r)}K`
              : `${Math.round(r * 100)}%`;
          axisCtx.fillText(label, aw - 7, y);
        }

        // Live occupancy markers along right edge of Y-axis for active curves
        for (const buf of activeBufs) {
          const val = this.store.occupancy[buf.id].at(sampleT);
          if (!Number.isFinite(val)) continue;
          const y = ratioToY(val / buf.capKiB);
          axisCtx.fillStyle = buf.color;
          axisCtx.fillRect(aw - 3.5, y - 1.5, 3.5, 3);
        }
        axisCtx.textAlign = 'left';
      }
    }
  }

  roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }

  updateStatusBar({ format, unit }: TimeDisplay): void {
    const [vs, ve] = this.vp.getVisibleDomain();
    if (this.dom.statusRange) {
      this.dom.statusRange.textContent = `视口: ${format(Math.max(0, vs))} – ${format(ve)} ${unit}`;
    }
    if (this.dom.statusCulled) {
      this.dom.statusCulled.textContent = `绘制: ${this.lastCulledCount} / 总计: ${this.store.events.length}`;
    }
    if (this.dom.statusFps) {
      this.dom.statusFps.textContent = `${this.lastFrameMs.toFixed(1)} ms`;
    }
  }
}
