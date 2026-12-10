import * as d3 from 'd3';
import type {
  ColorMode,
  DirtyLayer,
  PipelineEvent,
  RangeSelection,
  TimelineDependency,
  SyncMode,
  WatermarkBufferId,
} from '../types/pipeline';
import type { TimelineStore } from './TimelineStore';

export class ViewportController {
  store: TimelineStore;
  width = 800;
  height = 300;
  scrollY = 0;
  transform: d3.ZoomTransform = d3.zoomIdentity;
  baseXScale: d3.ScaleLinear<number, number>;
  currentXScale: d3.ScaleLinear<number, number>;

  // Shared Playback & Analysis State
  playhead = 0;
  colorMode: ColorMode = 'pipe';
  spotlight = true;
  syncMode: SyncMode = 'selected';
  memoryDependencyMode: SyncMode = 'selected';
  hoveredEvent: PipelineEvent | null = null;
  selectedEvent: PipelineEvent | null = null;
  selectedDependency: TimelineDependency | null = null;
  selectedBufId: string | null = null;
  highlightedIrLine: number | null = null;
  highlightedTrackIdx: number | null = null;
  cursorX: number | null = null;
  rangeSelection: RangeSelection | null = null;
  watermarkVisible: Record<WatermarkBufferId, boolean>;

  // Dirty flags for rAF scheduler
  dirty: Record<DirtyLayer, boolean> = {
    base: true,
    data: true,
    overlay: true,
    ruler: true,
    minimap: true,
    counter: true,
    memory: true,
    treeStats: true,
  };

  constructor(store: TimelineStore) {
    this.store = store;
    this.baseXScale = d3.scaleLinear().domain([store.minTime, store.maxTime]).range([0, this.width]);
    this.currentXScale = this.baseXScale.copy();
    this.watermarkVisible = this.store.hardwareProfile.watermarkBuffers.reduce(
      (acc, b) => {
        acc[b.id] = b.defaultVisible;
        return acc;
      },
      {} as Record<WatermarkBufferId, boolean>
    );
  }

  resize(width: number, height: number): void {
    this.width = Math.max(100, width);
    this.height = Math.max(80, height);
    this.baseXScale.domain([this.store.minTime, this.store.maxTime]).range([0, this.width]);
    this.currentXScale = this.transform.rescaleX(this.baseXScale);
    this.markAllDirty();
  }

  setTransform(t: d3.ZoomTransform): void {
    this.transform = t;
    this.currentXScale = this.transform.rescaleX(this.baseXScale);
    this.markAllDirty();
  }

  setPlayhead(t: number): void {
    this.playhead = Math.max(0, Math.min(this.store.maxTime, t));
    this.markDirty('overlay', 'ruler', 'minimap', 'counter', 'memory');
  }

  getVisibleDomain(): [number, number] {
    return [this.currentXScale.invert(0), this.currentXScale.invert(this.width)];
  }

  markDirty(...keys: DirtyLayer[]): void {
    for (const k of keys) this.dirty[k] = true;
  }

  markAllDirty(): void {
    for (const k of Object.keys(this.dirty) as DirtyLayer[]) {
      this.dirty[k] = true;
    }
  }
}
