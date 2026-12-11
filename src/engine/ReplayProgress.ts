import type { PipelineEvent } from '../types/pipeline';

/** Fraction of the payload completed after the initial stall, in the current timeline's units. */
export function executionProgress(time: number, begin: number, end: number): number {
  if (time <= begin || end <= begin) return 0;
  return time >= end ? 1 : (time - begin) / (end - begin);
}

/** A duration above the per-PC median does not locate a stall inside the instruction. */
export function leadingStallSpan(ev: PipelineEvent, stepMode: boolean): number {
  if (ev.stallAttribution === 'heuristic_bandwidth' || ev.stallDur <= 0) return 0;
  const duration = Math.max(0, ev.end - ev.start);
  if (!stepMode) return Math.min(duration, ev.stallDur);
  return duration * Math.min(0.85, ev.stallDur / Math.max(1, ev.cycleEnd - ev.cycleStart));
}

