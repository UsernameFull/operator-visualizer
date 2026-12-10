import { ITER_COLORS, STREAM_COLORS, streamColor, UB_ACCESS_COLORS, hexToRgba } from '../data/chipGeometry';
import { formatKiB } from './MemoryLifetimeAnalyzer';
import type {
  MemoryAllocation,
  MemoryBufferDataset,
  MemoryColorMode,
  MemoryHit,
} from '../types/pipeline';
import type { ViewportController } from './ViewportController';

export interface MemoryRenderOptions {
  datasets: MemoryBufferDataset[];
  colorMode: MemoryColorMode;
  showHoles: boolean;
  showSpills: boolean;
  showPhases: boolean;
  showWatermarkLine: boolean;
  hoveredHit: MemoryHit | null;
  selectedAllocId: string | null;
  unit: 'cyc' | 'step';
  formatTime: (value: number) => string;
}

interface SubPlotRect {
  dataset: MemoryBufferDataset;
  top: number;
  height: number;
  headerH: number;
  spillBandTop: number;
  spillBandH: number;
  plotTop: number;
  plotBottom: number;
  plotH: number;
}

const SLOT_COLORS: Record<MemoryAllocation['slot'], string> = {
  Ping: '#2563eb',
  Pong: '#0d9488',
  Shared: '#ea580c',
  Reserved: '#0f766e',
  Spill: '#e11d48',
};

export class MemoryLifetimeRenderer {
  private plotCanvas: HTMLCanvasElement;
  private axisCanvas: HTMLCanvasElement | null;
  private plotCtx: CanvasRenderingContext2D;
  private axisCtx: CanvasRenderingContext2D | null;
  private vp: ViewportController;

  private cssW = 100;
  private cssH = 100;
  private axisW = 64;
  private dpr = 2;

  private lastPlots: SubPlotRect[] = [];
  private holePatternLight: CanvasPattern | null;
  private holePatternDark: CanvasPattern | null;
  private conflictPattern: CanvasPattern | null;
  private accessPatterns: Record<'read' | 'write', CanvasPattern | null>;

  constructor(
    plotCanvas: HTMLCanvasElement,
    axisCanvas: HTMLCanvasElement | null,
    vp: ViewportController
  ) {
    this.plotCanvas = plotCanvas;
    this.axisCanvas = axisCanvas;
    this.plotCtx = plotCanvas.getContext('2d')!;
    this.axisCtx = axisCanvas ? axisCanvas.getContext('2d') : null;
    this.vp = vp;

    this.holePatternLight = this.createDiagonalPattern('rgba(217, 119, 6, 0.28)', 8, 1.2);
    this.holePatternDark = this.createDiagonalPattern('rgba(251, 191, 36, 0.24)', 8, 1.2);
    this.conflictPattern = this.createDiagonalPattern('rgba(255, 255, 255, 0.72)', 7, 1.6);
    this.accessPatterns = {
      read: this.createDiagonalPattern(UB_ACCESS_COLORS.read, 7, 1),
      write: this.createDiagonalPattern(UB_ACCESS_COLORS.write, 7, 1),
    };
  }

  private getRenderScale(): number {
    return Math.min(3, Math.max(window.devicePixelRatio || 1, 2));
  }

  private isDark(): boolean {
    return document.documentElement.classList.contains('dark');
  }

  private createDiagonalPattern(
    stroke: string,
    size: number,
    lineWidth: number
  ): CanvasPattern | null {
    const scale = 2;
    const c = document.createElement('canvas');
    c.width = size * scale;
    c.height = size * scale;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.scale(scale, scale);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(-2, size + 2);
    ctx.lineTo(size + 2, -2);
    ctx.moveTo(-2, 2);
    ctx.lineTo(2, -2);
    ctx.moveTo(size - 2, size + 2);
    ctx.lineTo(size + 2, size - 2);
    ctx.stroke();
    const pattern = ctx.createPattern(c, 'repeat');
    if (pattern && typeof DOMMatrix !== 'undefined' && pattern.setTransform) {
      pattern.setTransform(new DOMMatrix().scale(1 / scale));
    }
    return pattern;
  }

  syncSize(): boolean {
    const dpr = this.getRenderScale();
    this.dpr = dpr;
    let resized = false;

    const pRect = this.plotCanvas.getBoundingClientRect();
    if (pRect.width > 4 && pRect.height > 4) {
      const bw = Math.max(1, Math.round(pRect.width * dpr));
      const bh = Math.max(1, Math.round(pRect.height * dpr));
      if (this.plotCanvas.width !== bw || this.plotCanvas.height !== bh) {
        this.plotCanvas.width = bw;
        this.plotCanvas.height = bh;
        resized = true;
      }
      this.cssW = pRect.width;
      this.cssH = pRect.height;
    }

    if (this.axisCanvas) {
      const aRect = this.axisCanvas.getBoundingClientRect();
      if (aRect.width > 4 && aRect.height > 4) {
        const bw = Math.max(1, Math.round(aRect.width * dpr));
        const bh = Math.max(1, Math.round(aRect.height * dpr));
        if (this.axisCanvas.width !== bw || this.axisCanvas.height !== bh) {
          this.axisCanvas.width = bw;
          this.axisCanvas.height = bh;
          resized = true;
        }
        this.axisW = aRect.width;
      }
    }

    return resized;
  }

  private computeSubPlots(opts: MemoryRenderOptions): SubPlotRect[] {
    const count = opts.datasets.length;
    if (count === 0) return [];
    const totalH = this.cssH;
    const gap = count > 1 ? 6 : 0;
    const eachH = Math.max(60, (totalH - gap * (count - 1)) / count);
    const showHeader = count > 1;

    return opts.datasets.map((dataset, idx) => {
      const top = idx * (eachH + gap);
      const headerH = showHeader ? 20 : 0;
      const hasSpillBand = opts.showSpills && dataset.spills.length > 0;
      const spillBandH = hasSpillBand ? 20 : 0;
      const spillBandTop = top + headerH + 2;
      const plotTop = spillBandTop + spillBandH + (hasSpillBand ? 4 : 4);
      const plotBottom = top + eachH - 6;
      const plotH = Math.max(24, plotBottom - plotTop);

      return {
        dataset,
        top,
        height: eachH,
        headerH,
        spillBandTop,
        spillBandH,
        plotTop,
        plotBottom,
        plotH,
      };
    });
  }

  private addrToY(plot: SubPlotRect, addrKiB: number): number {
    const ratio = Math.max(0, Math.min(1, addrKiB / plot.dataset.capKiB));
    return plot.plotBottom - ratio * plot.plotH;
  }

  private getAllocColor(alloc: MemoryAllocation, colorMode: MemoryColorMode): string {
    if (alloc.kind === 'reserved') return STREAM_COLORS.Rsv.hex;
    if (colorMode === 'iter') {
      return ITER_COLORS[Math.max(0, alloc.iterId) % ITER_COLORS.length];
    }
    if (colorMode === 'slot') {
      return SLOT_COLORS[alloc.slot] ?? '#2563eb';
    }
    return streamColor(alloc.stream).hex;
  }

  render(opts: MemoryRenderOptions): void {
    this.syncSize();
    if (this.cssW < 8 || this.cssH < 8) return;

    const plots = this.computeSubPlots(opts);
    this.lastPlots = plots;

    const dark = this.isDark();
    const ctx = this.plotCtx;
    const scaleX = this.plotCanvas.width / this.cssW;
    const scaleY = this.plotCanvas.height / this.cssH;
    ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);

    // Clear plot canvas
    ctx.fillStyle = dark ? '#020617' : '#ffffff';
    ctx.fillRect(0, 0, this.cssW, this.cssH);

    // Clear axis canvas
    if (this.axisCtx && this.axisCanvas) {
      const aScaleX = this.axisCanvas.width / this.axisW;
      const aScaleY = this.axisCanvas.height / this.cssH;
      this.axisCtx.setTransform(aScaleX, 0, 0, aScaleY, 0, 0);
      this.axisCtx.fillStyle = dark ? '#0f172a' : '#f8fafc';
      this.axisCtx.fillRect(0, 0, this.axisW, this.cssH);
    }

    for (let idx = 0; idx < plots.length; idx++) {
      const plot = plots[idx];
      this.drawSingleSubPlot(ctx, plot, opts, dark);
      if (this.axisCtx) {
        this.drawSingleYAxis(this.axisCtx, plot, opts, dark);
      }

      // Subtle divider between stacked multi-buffer plots
      if (idx < plots.length - 1) {
        const divY = Math.round(plot.top + plot.height + 3) + 0.5;
        ctx.strokeStyle = dark ? '#1e293b' : '#e2e8f0';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, divY);
        ctx.lineTo(this.cssW, divY);
        ctx.stroke();

        if (this.axisCtx) {
          this.axisCtx.strokeStyle = dark ? '#1e293b' : '#e2e8f0';
          this.axisCtx.lineWidth = 1;
          this.axisCtx.beginPath();
          this.axisCtx.moveTo(0, divY);
          this.axisCtx.lineTo(this.axisW, divY);
          this.axisCtx.stroke();
        }
      }
    }

    // Draw shared vertical overlays (Range selection, Crosshair, Red Playhead) across full height
    this.drawSharedOverlays(ctx, plots, dark);
  }

  private drawSingleSubPlot(
    ctx: CanvasRenderingContext2D,
    plot: SubPlotRect,
    opts: MemoryRenderOptions,
    dark: boolean
  ): void {
    const { dataset } = plot;
    const {
      currentXScale,
      selectedBufId,
      highlightedIrLine,
      spotlight,
      hoveredEvent,
      selectedEvent,
    } = this.vp;
    const [viewStart, viewEnd] = this.vp.getVisibleDomain();
    const w = this.cssW;

    // 1. Optional multi-buffer sub-header strip
    if (plot.headerH > 0) {
      ctx.fillStyle = dark ? '#0f172a' : '#f1f5f9';
      ctx.fillRect(0, plot.top, w, plot.headerH);
      ctx.strokeStyle = dark ? '#1e293b' : '#e2e8f0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, plot.top + plot.headerH - 0.5);
      ctx.lineTo(w, plot.top + plot.headerH - 0.5);
      ctx.stroke();

      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillStyle = dark ? '#cbd5e1' : '#334155';
      ctx.textBaseline = 'middle';
      const summary = `${dataset.title}  ·  峰值水位 ${formatKiB(dataset.stats.peakWatermarkKiB)}/${formatKiB(dataset.capKiB)} (${dataset.stats.peakWatermarkPct}%)  ·  平均碎片 ${dataset.stats.avgFragPct}%  ·  Spill ${dataset.stats.spillCount}  ·  冲突 ${dataset.stats.conflictCount}`;
      ctx.fillText(summary, 10, plot.top + plot.headerH / 2 + 0.5);
    }

    // 2. GM/HBM Spill Band background (top strip when spills exist)
    if (plot.spillBandH > 0) {
      ctx.fillStyle = dark ? 'rgba(217, 119, 6, 0.08)' : 'rgba(254, 243, 199, 0.55)';
      ctx.fillRect(0, plot.spillBandTop, w, plot.spillBandH);
      ctx.strokeStyle = dark ? 'rgba(245, 158, 11, 0.35)' : 'rgba(217, 119, 6, 0.35)';
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(plot.spillBandTop + plot.spillBandH) + 0.5);
      ctx.lineTo(w, Math.round(plot.spillBandTop + plot.spillBandH) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3. Plot background subtle address bands & horizontal gridlines
    const ticks = this.getAddressTicks(dataset.capKiB, plot.plotH);
    ctx.save();
    for (let i = 0; i < ticks.length; i++) {
      const y = Math.round(this.addrToY(plot, ticks[i])) + 0.5;
      const isBound = i === 0 || i === ticks.length - 1;
      ctx.strokeStyle = isBound
        ? dark
          ? 'rgba(71, 85, 105, 0.7)'
          : 'rgba(148, 163, 184, 0.65)'
        : dark
          ? 'rgba(30, 41, 59, 0.7)'
          : 'rgba(226, 232, 240, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Vertical time grid aligned with timeline ruler
    const xTicks = currentXScale.ticks(Math.max(4, Math.floor(w / 110)));
    ctx.strokeStyle = dark ? 'rgba(51, 65, 85, 0.35)' : 'rgba(203, 213, 225, 0.55)';
    ctx.setLineDash([3, 3]);
    for (const tick of xTicks) {
      const x = Math.round(currentXScale(tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, plot.plotTop);
      ctx.lineTo(x, plot.plotBottom);
      ctx.stroke();
    }
    ctx.restore();

    // 4. Fragmentation Holes Layer (hatched empty regions below address watermark)
    if (opts.showHoles) {
      const holePat = dark ? this.holePatternDark : this.holePatternLight;
      for (const hole of dataset.holes) {
        if (hole.tEnd < viewStart || hole.tStart > viewEnd) continue;
        const x1 = Math.max(0, currentXScale(hole.tStart));
        const x2 = Math.min(w, currentXScale(hole.tEnd));
        const rw = x2 - x1;
        if (rw < 1.5) continue;

        const yTop = this.addrToY(plot, hole.addrEndKiB);
        const yBot = this.addrToY(plot, hole.addrStartKiB);
        const rh = Math.max(2, yBot - yTop);
        const isHov = opts.hoveredHit?.kind === 'hole' && opts.hoveredHit.hole.id === hole.id;

        ctx.save();
        ctx.fillStyle = isHov
          ? dark
            ? 'rgba(245, 158, 11, 0.22)'
            : 'rgba(245, 158, 11, 0.18)'
          : dark
            ? 'rgba(245, 158, 11, 0.08)'
            : 'rgba(254, 243, 199, 0.52)';
        ctx.fillRect(x1, yTop, rw, rh);
        if (holePat) {
          ctx.fillStyle = holePat;
          ctx.fillRect(x1, yTop, rw, rh);
        }
        ctx.strokeStyle = isHov
          ? '#f59e0b'
          : dark
            ? 'rgba(245, 158, 11, 0.36)'
            : 'rgba(217, 119, 6, 0.38)';
        ctx.lineWidth = isHov ? 1.4 : 0.8;
        ctx.setLineDash([3, 2]);
        ctx.strokeRect(x1 + 0.5, yTop + 0.5, Math.max(1, rw - 1), Math.max(1, rh - 1));
        ctx.setLineDash([]);

        if (rw > 48 && rh > 13) {
          ctx.font = '500 9px "JetBrains Mono", monospace';
          ctx.fillStyle = dark ? '#fbbf24' : '#b45309';
          ctx.textBaseline = 'middle';
          const lbl = rw > 76 ? `空洞 ${formatKiB(hole.sizeKiB)}` : formatKiB(hole.sizeKiB);
          ctx.fillText(lbl, x1 + 4, yTop + rh / 2 + 0.5);
        }
        ctx.restore();
      }
    }

    // Determine spotlight focus iteration & hovered/selected slot chain
    const focusIter = spotlight
      ? (hoveredEvent?.iterId ?? selectedEvent?.iterId ?? null)
      : null;
    const hoveredAlloc =
      opts.hoveredHit?.kind === 'alloc' ? opts.hoveredHit.alloc : null;
    const selectedAlloc = opts.selectedAllocId
      ? dataset.allocations.find((a) => a.id === opts.selectedAllocId) ?? null
      : null;
    const focusSlotBuf = hoveredAlloc?.bufId ?? selectedAlloc?.bufId ?? selectedBufId;

    // 5. Tensor Allocation Blocks (Address × Time 2D rectangles)
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textBaseline = 'middle';

    for (const alloc of dataset.allocations) {
      if (alloc.death < viewStart || alloc.birth > viewEnd) continue;
      const x1 = Math.max(-2, currentXScale(alloc.birth));
      const x2 = Math.min(w + 2, currentXScale(alloc.death));
      const rw = x2 - x1;
      if (rw <= 0.8) continue;

      const yTop = this.addrToY(plot, alloc.addrEndKiB) + 0.75;
      const yBot = this.addrToY(plot, alloc.addrStartKiB) - 0.75;
      const rh = Math.max(2.5, yBot - yTop);

      const baseColor = this.getAllocColor(alloc, opts.colorMode);
      const isReserved = alloc.kind === 'reserved';

      // Match filters
      const bufMatch = !selectedBufId || alloc.bufId === selectedBufId;
      const irMatch = highlightedIrLine === null || alloc.irLine === highlightedIrLine;
      const iterMatch = focusIter === null || isReserved || alloc.iterId === focusIter;
      const isSelected =
        opts.selectedAllocId === alloc.id ||
        (selectedEvent !== null &&
          (alloc.producerEventId === selectedEvent.id ||
            alloc.consumerEventIds.includes(selectedEvent.id)));
      const isHovered = hoveredAlloc?.id === alloc.id;
      const isDimmed = !isReserved && (!bufMatch || !irMatch || !iterMatch) && !isSelected && !isHovered;

      ctx.save();
      const rad = Math.min(3.5, rw / 2, rh / 2);

      if (isReserved) {
        // Static reserved region: clean dashed outline matching chip view
        ctx.fillStyle = hexToRgba(baseColor, dark ? 0.14 : 0.08);
        ctx.fillRect(x1, yTop, rw, rh);
        ctx.strokeStyle = hexToRgba(baseColor, dark ? 0.55 : 0.5);
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x1 + 0.5, yTop + 0.5, Math.max(1, rw - 1), Math.max(1, rh - 1));
        ctx.setLineDash([]);

        if (rw > 90 && rh > 13) {
          ctx.font = '500 9px "JetBrains Mono", monospace';
          ctx.fillStyle = dark ? '#5eead4' : '#0f766e';
          ctx.fillText(
            `${alloc.bufId} · 预留 ${formatKiB(alloc.sizeKiB)}`,
            Math.max(6, x1 + 6),
            yTop + rh / 2 + 0.5
          );
        }
        ctx.restore();
        continue;
      }

      ctx.globalAlpha = isDimmed ? (dark ? 0.24 : 0.26) : 1;

      // Full lifetime body (Hold + Read phase)
      const bodyAlpha = opts.showPhases ? (dark ? 0.48 : 0.36) : dark ? 0.85 : 0.86;
      ctx.fillStyle = hexToRgba(baseColor, bodyAlpha);
      this.roundRect(ctx, x1, yTop, rw, rh, rad);
      ctx.fill();

      // Leading write phase [birth -> writeEnd] in deeper solid fill
      if (opts.showPhases && alloc.writeEnd > alloc.birth) {
        const xWriteEnd = Math.min(x2, Math.max(x1, currentXScale(alloc.writeEnd)));
        const writeW = xWriteEnd - x1;
        if (writeW >= 1.5) {
          ctx.save();
          this.roundRect(ctx, x1, yTop, rw, rh, rad);
          ctx.clip();
          ctx.fillStyle = hexToRgba(baseColor, dark ? 0.88 : 0.9);
          ctx.fillRect(x1, yTop, writeW, rh);

          // Consumer read start tick line
          if (alloc.readStart > alloc.writeEnd + 0.5 && alloc.readStart < alloc.death - 0.5) {
            const rx = Math.round(currentXScale(alloc.readStart)) + 0.5;
            if (rx > x1 + 2 && rx < x2 - 2) {
              ctx.strokeStyle = dark ? 'rgba(255,255,255,0.45)' : 'rgba(15,23,42,0.28)';
              ctx.setLineDash([2, 2]);
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(rx, yTop + 1);
              ctx.lineTo(rx, yTop + rh - 1);
              ctx.stroke();
              ctx.setLineDash([]);
            }
          }
          ctx.restore();
        }
      }

      // Crisp border
      ctx.strokeStyle = isSelected
        ? '#2563eb'
        : isHovered
          ? dark
            ? '#f8fafc'
            : '#0f172a'
          : alloc.kind === 'reload'
            ? '#e11d48'
            : hexToRgba(baseColor, dark ? 0.95 : 0.88);
      ctx.lineWidth = isSelected ? 2 : isHovered ? 1.6 : alloc.kind === 'reload' ? 1.4 : 1;
      if (alloc.kind === 'reload' && !isSelected) {
        ctx.setLineDash([3, 2]);
      }
      this.roundRect(ctx, x1 + 0.5, yTop + 0.5, Math.max(1, rw - 1), Math.max(1, rh - 1), rad);
      ctx.stroke();
      ctx.setLineDash([]);

      // Adaptive label inside tensor block
      if (rw > 34 && rh >= 12) {
        const prefix = alloc.kind === 'reload' ? '↺ ' : '';
        const fullText =
          rw > 112
            ? `${prefix}${alloc.tensorName} · ${formatKiB(alloc.sizeKiB)}`
            : `${prefix}${alloc.tensorName}`;
        const maxChars = Math.floor((rw - 8) / 5.8);
        if (maxChars >= 2) {
          const text =
            fullText.length <= maxChars ? fullText : `${fullText.slice(0, maxChars - 1)}…`;
          ctx.font = '600 9.5px "JetBrains Mono", monospace';
          // Choose high-contrast label color based on whether write phase covers label start
          const writeRatio =
            opts.showPhases && alloc.death > alloc.birth
              ? (alloc.writeEnd - alloc.birth) / (alloc.death - alloc.birth)
              : 1;
          ctx.fillStyle =
            !opts.showPhases || writeRatio > 0.32 || dark ? '#ffffff' : '#0f172a';
          ctx.fillText(text, x1 + 4, yTop + rh / 2 + 0.5);
        }
      }

      ctx.restore();
    }

    // Candidate addresses describe an instruction, not an allocation lifetime.
    for (const range of dataset.accessRanges ?? []) {
      if (range.end <= viewStart || range.start >= viewEnd || range.end <= range.start) continue;
      const x = Math.max(0, currentXScale(range.start));
      const width = Math.max(1, Math.min(w, currentXScale(range.end)) - x);
      const bottom = this.addrToY(plot, range.offsetBytes / 1024);
      const top = this.addrToY(plot, (range.offsetBytes + (range.hint.allocation?.bytes ?? range.hint.accessBytes ?? 0)) / 1024);
      const height = Math.max(1, bottom - top);
      const color = UB_ACCESS_COLORS[range.hint.direction];
      ctx.save();
      if (range.hint.candidateOffsetsBytes) {
        ctx.fillStyle = this.accessPatterns[range.hint.direction] ?? color;
        ctx.fillRect(x, top, width, height);
      } else if (range.hint.allocation) ctx.setLineDash([3, 2]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(x, top, width, height);
      ctx.restore();
    }

    // 6. Ping/Pong Same-Slot Reuse Handoff Bridges when a slot is focused/hovered
    if (focusSlotBuf) {
      const slotAllocs = dataset.allocations
        .filter((a) => a.bufId === focusSlotBuf && a.kind !== 'reserved')
        .sort((a, b) => a.birth - b.birth);

      const byId = new Map(slotAllocs.map(a => [a.id, a]));
      for (const cur of slotAllocs) {
        const prev = cur.prevAllocId ? byId.get(cur.prevAllocId) : undefined;
        if (!prev || cur.reuseGap === null) continue;
        if (cur.birth < viewStart && prev.death < viewStart) continue;
        if (prev.death > viewEnd && cur.birth > viewEnd) continue;

        const xA = currentXScale(prev.death);
        const xB = currentXScale(cur.birth);
        const midAddr = (cur.addrStartKiB + cur.addrEndKiB) * 0.5;
        const y = Math.round(this.addrToY(plot, midAddr)) + 0.5;
        const gap = cur.reuseGap;

        ctx.save();
        if (gap >= 0 && xB - xA >= 8) {
          const isTight = gap <= (opts.unit === 'step' ? 6 : 60);
          const col = isTight ? '#10b981' : '#f59e0b';
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 2]);
          ctx.beginPath();
          ctx.moveTo(xA, y);
          ctx.lineTo(xB, y);
          ctx.stroke();
          ctx.setLineDash([]);

          // Gap pill readout when bridge is wide enough
          const bridgeW = xB - xA;
          if (bridgeW > 38) {
            const label = `+${opts.formatTime(gap)}`;
            const pillW = label.length * 5.6 + 8;
            const px = (xA + xB) * 0.5 - pillW * 0.5;
            ctx.fillStyle = dark ? '#0f172a' : '#ffffff';
            this.roundRect(ctx, px, y - 7.5, pillW, 15, 3);
            ctx.fill();
            ctx.strokeStyle = col;
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.font = '600 8.5px "JetBrains Mono", monospace';
            ctx.fillStyle = col;
            ctx.textAlign = 'center';
            ctx.fillText(label, (xA + xB) * 0.5, y + 0.5);
            ctx.textAlign = 'left';
          }
        }
        ctx.restore();
      }
    }

    // 7. Lifetime Conflict Overlap Hazard Regions (Crimson Diagonal Hatch)
    for (const conf of dataset.conflicts) {
      if (conf.tEnd < viewStart || conf.tStart > viewEnd) continue;
      const x1 = Math.max(0, currentXScale(conf.tStart));
      const x2 = Math.min(w, currentXScale(conf.tEnd));
      const rw = Math.max(4, x2 - x1);
      const yTop = this.addrToY(plot, conf.addrEndKiB);
      const yBot = this.addrToY(plot, conf.addrStartKiB);
      const rh = Math.max(4, yBot - yTop);
      const isHov =
        opts.hoveredHit?.kind === 'conflict' && opts.hoveredHit.conflict.id === conf.id;

      ctx.save();
      ctx.fillStyle = isHov ? 'rgba(220, 38, 38, 0.85)' : 'rgba(220, 38, 38, 0.72)';
      ctx.fillRect(x1, yTop, rw, rh);
      if (this.conflictPattern) {
        ctx.fillStyle = this.conflictPattern;
        ctx.fillRect(x1, yTop, rw, rh);
      }
      ctx.strokeStyle = '#991b1b';
      ctx.lineWidth = isHov ? 2.2 : 1.5;
      ctx.strokeRect(x1 + 0.5, yTop + 0.5, rw - 1, rh - 1);

      if (rw > 28 && rh >= 12) {
        ctx.font = '700 9px "JetBrains Mono", monospace';
        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'center';
        ctx.fillText(rw > 56 ? '⚠ 冲突' : '!', x1 + rw / 2, yTop + rh / 2 + 0.5);
        ctx.textAlign = 'left';
      }
      ctx.restore();
    }

    // 8. Spill / Reload Trajectories into Top GM/HBM Band
    if (opts.showSpills && plot.spillBandH > 0) {
      for (const sp of dataset.spills) {
        if (sp.reloadTime < viewStart - 40 || sp.spillOutTime > viewEnd + 40) continue;
        const xOut = currentXScale(sp.spillOutTime);
        const xIn = currentXScale(sp.reloadTime);
        const bandY = plot.spillBandTop + 3;
        const bandH = plot.spillBandH - 6;
        const fromY = this.addrToY(plot, (sp.fromAddrStartKiB + sp.fromAddrEndKiB) * 0.5);
        const toY = this.addrToY(plot, (sp.toAddrStartKiB + sp.toAddrEndKiB) * 0.5);
        const isHov = opts.hoveredHit?.kind === 'spill' && opts.hoveredHit.spill.id === sp.id;
        const col = isHov ? '#e11d48' : '#d97706';

        ctx.save();
        // Dashed vertical rise (Spill Out ↑)
        ctx.strokeStyle = col;
        ctx.lineWidth = isHov ? 2 : 1.5;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(xOut, fromY);
        ctx.lineTo(xOut, bandY + bandH);
        ctx.stroke();

        // Dashed vertical descent (Reload ↓)
        ctx.beginPath();
        ctx.moveTo(xIn, bandY + bandH);
        ctx.lineTo(xIn, toY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Up arrow at spill out top
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(xOut, bandY + bandH + 1);
        ctx.lineTo(xOut - 4, bandY + bandH + 6);
        ctx.lineTo(xOut + 4, bandY + bandH + 6);
        ctx.closePath();
        ctx.fill();

        // Down arrow at reload target
        ctx.beginPath();
        ctx.moveTo(xIn, toY);
        ctx.lineTo(xIn - 4, toY - 6);
        ctx.lineTo(xIn + 4, toY - 6);
        ctx.closePath();
        ctx.fill();

        // GM Residency Bar in top spill band
        const bx = Math.min(xOut, xIn);
        const bw = Math.max(12, Math.abs(xIn - xOut));
        ctx.fillStyle = isHov ? '#e11d48' : dark ? '#b45309' : '#f59e0b';
        this.roundRect(ctx, bx, bandY, bw, bandH, 3);
        ctx.fill();

        if (bw > 44) {
          ctx.font = '600 8.5px "JetBrains Mono", monospace';
          ctx.fillStyle = '#ffffff';
          ctx.textBaseline = 'middle';
          const lbl =
            bw > 110
              ? `↑ Spill→GM (${sp.tensorName} · ${formatKiB(sp.sizeKiB)}) ↓`
              : `Spill ${formatKiB(sp.sizeKiB)}`;
          ctx.fillText(lbl, bx + 4, bandY + bandH / 2 + 0.5);
        }
        ctx.restore();
      }
    }

    // 9. Peak Address High-Water Envelope Line
    if (opts.showWatermarkLine && dataset.watermarkCurve.length > 1) {
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(96, 165, 250, 0.65)' : 'rgba(37, 99, 235, 0.55)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < dataset.watermarkCurve.length; i++) {
        const pt = dataset.watermarkCurve[i];
        const x = currentXScale(pt.t);
        const y = this.addrToY(plot, pt.highWaterKiB);
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          // Step-hold curve matching exact allocation transitions
          const prevY = this.addrToY(plot, dataset.watermarkCurve[i - 1].highWaterKiB);
          ctx.lineTo(x, prevY);
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  private drawSingleYAxis(
    ctx: CanvasRenderingContext2D,
    plot: SubPlotRect,
    opts: MemoryRenderOptions,
    dark: boolean
  ): void {
    const { dataset } = plot;
    const aw = this.axisW;

    if (plot.headerH > 0) {
      ctx.fillStyle = dark ? '#1e293b' : '#e2e8f0';
      ctx.fillRect(0, plot.top, aw, plot.headerH);
      ctx.font = '700 9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = dark ? '#e2e8f0' : '#0f172a';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(dataset.memId, aw - 6, plot.top + plot.headerH / 2 + 0.5);
      ctx.textAlign = 'left';
    }

    if (plot.spillBandH > 0) {
      ctx.font = '600 8.5px "JetBrains Mono", monospace';
      ctx.fillStyle = dark ? '#fbbf24' : '#b45309';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('GM Spill', aw - 6, plot.spillBandTop + plot.spillBandH / 2 + 0.5);
      ctx.textAlign = 'left';
    }

    // Address ticks
    const ticks = this.getAddressTicks(dataset.capKiB, plot.plotH);
    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = dark ? '#94a3b8' : '#475569';
    ctx.strokeStyle = dark ? '#475569' : '#94a3b8';
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    for (const tick of ticks) {
      const y = Math.round(this.addrToY(plot, tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(aw - 4, y);
      ctx.lineTo(aw, y);
      ctx.stroke();
      ctx.fillText(formatKiB(tick), aw - 7, y);
    }

    // Live playhead address occupancy strip along right edge of Y-axis (3px bar showing active bands at T = playhead)
    const t = this.vp.playhead;
    for (const alloc of dataset.allocations) {
      if (alloc.birth <= t && alloc.death >= t) {
        const yTop = this.addrToY(plot, alloc.addrEndKiB);
        const yBot = this.addrToY(plot, alloc.addrStartKiB);
        ctx.fillStyle = this.getAllocColor(alloc, opts.colorMode);
        ctx.globalAlpha = alloc.kind === 'reserved' ? 0.35 : 0.95;
        ctx.fillRect(aw - 3, yTop, 3, Math.max(2, yBot - yTop));
      }
    }
    ctx.globalAlpha = 1;
    ctx.textAlign = 'left';
  }

  private drawSharedOverlays(
    ctx: CanvasRenderingContext2D,
    plots: SubPlotRect[],
    dark: boolean
  ): void {
    const { currentXScale, cursorX, playhead, rangeSelection } = this.vp;
    const w = this.cssW;
    const h = this.cssH;

    // Shift+Drag Range Selection band
    if (rangeSelection) {
      const rx1 = currentXScale(Math.min(rangeSelection.startT, rangeSelection.endT));
      const rx2 = currentXScale(Math.max(rangeSelection.startT, rangeSelection.endT));
      ctx.save();
      ctx.fillStyle = dark ? 'rgba(59, 130, 246, 0.14)' : 'rgba(37, 99, 235, 0.09)';
      ctx.fillRect(rx1, 0, rx2 - rx1, h);
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(rx1 + 0.5, 0);
      ctx.lineTo(rx1 + 0.5, h);
      ctx.moveTo(rx2 + 0.5, 0);
      ctx.lineTo(rx2 + 0.5, h);
      ctx.stroke();
      ctx.restore();
    }

    // Vertical Crosshair
    if (cursorX !== null && cursorX >= 0 && cursorX <= w) {
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(148, 163, 184, 0.45)' : 'rgba(71, 85, 105, 0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(cursorX) + 0.5, 0);
      ctx.lineTo(Math.round(cursorX) + 0.5, h);
      ctx.stroke();
      ctx.restore();
    }

    // Red Synchronized Playhead Line
    const px = Math.round(currentXScale(playhead)) + 0.5;
    if (px >= -2 && px <= w + 2) {
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      // Highlight live intersection dots at top of active watermark
      for (const plot of plots) {
        const live = plot.dataset.allocations.filter(
          (a) => a.kind !== 'reserved' && a.birth <= playhead && a.death >= playhead
        );
        if (live.length > 0) {
          const maxA = Math.max(...live.map((a) => a.addrEndKiB));
          const py = this.addrToY(plot, maxA);
          ctx.fillStyle = '#ef4444';
          ctx.beginPath();
          ctx.arc(px, py, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
  }

  /** Priority hit test: Conflict -> Spill -> Tensor Allocation -> Fragmentation Hole */
  hitTest(mx: number, my: number, opts: MemoryRenderOptions): MemoryHit | null {
    const { currentXScale } = this.vp;
    const t = currentXScale.invert(mx);

    for (const plot of this.lastPlots) {
      if (my < plot.top || my > plot.top + plot.height) continue;
      const { dataset } = plot;

      // 1. Spill band hit test
      if (opts.showSpills && plot.spillBandH > 0) {
        if (my >= plot.spillBandTop - 2 && my <= plot.spillBandTop + plot.spillBandH + 4) {
          for (const sp of dataset.spills) {
            const x1 = Math.min(currentXScale(sp.spillOutTime), currentXScale(sp.reloadTime)) - 6;
            const x2 = Math.max(currentXScale(sp.spillOutTime), currentXScale(sp.reloadTime)) + 6;
            if (mx >= x1 && mx <= x2) {
              return { kind: 'spill', memId: dataset.memId, spill: sp };
            }
          }
        }
      }

      if (my < plot.plotTop || my > plot.plotBottom) continue;
      const addrKiB = ((plot.plotBottom - my) / plot.plotH) * dataset.capKiB;

      // 2. Conflict overlap hit test (highest priority inside plot)
      for (let i = dataset.conflicts.length - 1; i >= 0; i--) {
        const c = dataset.conflicts[i];
        if (
          t >= c.tStart &&
          t <= c.tEnd &&
          addrKiB >= c.addrStartKiB &&
          addrKiB <= c.addrEndKiB
        ) {
          return { kind: 'conflict', memId: dataset.memId, conflict: c };
        }
      }

      for (const range of dataset.accessRanges ?? []) {
        if (t < range.start || t >= range.end) continue;
        const size = range.hint.allocation?.bytes ?? range.hint.accessBytes;
        const over = size == null ? Math.abs(my - this.addrToY(plot, range.offsetBytes / 1024)) <= 2
          : addrKiB * 1024 >= range.offsetBytes && addrKiB * 1024 < range.offsetBytes + size;
        if (over) return {kind: 'access', memId: dataset.memId, range};
      }

      // 3. Tensor allocation hit test (non-reserved first, then reserved)
      for (let i = dataset.allocations.length - 1; i >= 0; i--) {
        const a = dataset.allocations[i];
        if (a.kind === 'reserved') continue;
        if (t >= a.birth && t <= a.death && addrKiB >= a.addrStartKiB && addrKiB <= a.addrEndKiB) {
          return { kind: 'alloc', memId: dataset.memId, alloc: a };
        }
      }

      for (let i = dataset.allocations.length - 1; i >= 0; i--) {
        const a = dataset.allocations[i];
        if (a.kind !== 'reserved') continue;
        if (t >= a.birth && t <= a.death && addrKiB >= a.addrStartKiB && addrKiB <= a.addrEndKiB) {
          return { kind: 'alloc', memId: dataset.memId, alloc: a };
        }
      }

      // 4. Fragmentation hole hit test
      if (opts.showHoles) {
        for (let i = dataset.holes.length - 1; i >= 0; i--) {
          const h = dataset.holes[i];
          if (
            t >= h.tStart &&
            t <= h.tEnd &&
            addrKiB >= h.addrStartKiB &&
            addrKiB <= h.addrEndKiB
          ) {
            return { kind: 'hole', memId: dataset.memId, hole: h };
          }
        }
      }
    }

    return null;
  }

  private getAddressTicks(capKiB: number, plotH: number): number[] {
    if (plotH < 95) {
      return [0, capKiB * 0.5, capKiB];
    }
    if (capKiB === 512) {
      return [0, 128, 256, 384, 512];
    }
    return [0, 64, 128, 192, 256];
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ): void {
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
}
