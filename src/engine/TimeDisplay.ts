import type { TimelineMode } from '../types/pipeline';

export interface TimeDisplay {
  unit: 'cyc' | 'µs' | 'step';
  format: (timelineValue: number) => string;
}

export function validFrequency(freqGHz: unknown): freqGHz is number {
  return typeof freqGHz === 'number' && Number.isFinite(freqGHz) && freqGHz > 0;
}

export function createTimeDisplay(mode: TimelineMode, freqGHz: number | undefined, showElapsed: boolean): TimeDisplay {
  if (mode === 'step') return { unit: 'step', format: value => value.toFixed(1) };
  if (showElapsed && validFrequency(freqGHz)) {
    const cyclesPerMicrosecond = freqGHz * 1000;
    return { unit: 'µs', format: value => String(Number((value / cyclesPerMicrosecond).toFixed(4))) };
  }
  return { unit: 'cyc', format: value => String(Math.round(value)) };
}
