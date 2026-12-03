// All times have already been projected relative to the timeline's origin.
function pipelineClamp(value, lo, hi) {
  return Math.max(lo, Math.min(value, hi));
}

function pipelineFocus(domain, focus) {
  if (!focus) return domain;
  const lo = pipelineClamp(focus.start, domain.lo, domain.hi);
  const hi = pipelineClamp(focus.end, lo, domain.hi);
  return {lo, hi};
}

export function createPipelineState({domain, focus}) {
  const bounds = {lo: domain.start, hi: domain.end};
  return {domain: bounds, viewport: pipelineFocus(bounds, focus), range: null, selectedIndex: null};
}

function pipelineScale({lo, hi}, width) {
  const span = hi - lo;
  return {
    xAt: time => span ? (time - lo) / span * width : width / 2,
    timeAt: x => {
      if (x <= 0 || !width) return lo;
      if (x >= width) return hi;
      return lo + x / width * span;
    },
  };
}

// Keep the span when a move reaches an edge; do not clamp its ends separately.
function pipelineWindow(domain, start, span) {
  if (span >= domain.hi - domain.lo) return domain;
  if (start <= domain.lo) return {lo: domain.lo, hi: domain.lo + span};
  if (start >= domain.hi - span) return {lo: domain.hi - span, hi: domain.hi};
  return {lo: start, hi: start + span};
}

/** For a drag, supply the pointer-down state and the total CSS-pixel delta. */
export function updatePipelineState(state, action, width) {
  const {domain, viewport} = state;
  const {lo, hi} = viewport;
  const span = hi - lo;
  if (action.type === 'select') return {...state, selectedIndex: action.index};
  if (action.type === 'clearRange') return {...state, range: null};
  if (action.type === 'reset') return {...state, viewport: pipelineFocus(domain, action.focus)};
  if (!(width > 0) || !Number.isFinite(width)) return state;
  const {timeAt} = pipelineScale(viewport, width);
  switch (action.type) {
    case 'range': {
      const a = timeAt(action.x0), b = timeAt(action.x1);
      return {...state, range: {lo: Math.min(a, b), hi: Math.max(a, b)}};
    }
    case 'zoom': {
      if (!(action.factor > 0) || !Number.isFinite(action.factor) || action.factor === 1) return state;
      const x = pipelineClamp(action.x, 0, width);
      const anchor = timeAt(x);
      // At a point focus, zoom-out must still be able to open the window.
      const quantum = Math.max(Number.MIN_VALUE, Math.abs(anchor) * Number.EPSILON);
      if (!span && action.factor < 1) return state;
      const fullSpan = domain.hi - domain.lo;
      const target = Math.min(fullSpan,
        Math.max(quantum, (span || fullSpan / width) * action.factor));
      return {...state, viewport: pipelineWindow(domain, anchor - x / width * target, target)};
    }
    case 'pan':
      return {...state, viewport: pipelineWindow(domain, lo - action.dx / width * span, span)};
    case 'overview': {
      const delta = action.dx / width * (domain.hi - domain.lo);
      if (action.part === 'lo') return {...state, viewport: {lo: pipelineClamp(lo + delta, domain.lo, hi), hi}};
      if (action.part === 'hi') return {...state, viewport: {lo, hi: pipelineClamp(hi + delta, lo, domain.hi)}};
      if (action.part === 'body') return {...state, viewport: pipelineWindow(domain, lo + delta, span)};
      return state;
    }
    default:
      return state;
  }
}

function pipelineTicks({lo, hi}, width, unit, xAt) {
  if (!width) return [];
  if (hi === lo) return [{value: lo, x: xAt(lo)}];
  const count = pipelineClamp(Math.floor(width / 80), 1, 100);
  const raw = Math.max(Number.MIN_VALUE, (hi - lo) / count);
  const power = Math.max(Number.MIN_VALUE, 10 ** Math.floor(Math.log10(raw)));
  const multiple = [1, 2, 5, 10].find(n => n * power >= raw);
  const step = Math.max(unit === 'step' ? 1 : Number.MIN_VALUE, multiple * power);
  const first = Math.ceil(lo / step);
  const ticks = [];
  for (let i = 0; i <= count + 1; i++) {
    const value = (first + i) * step;
    if (!Number.isFinite(value) || value > hi) break;
    if (value >= lo && value !== ticks.at(-1)?.value) ticks.push({value, x: xAt(value)});
  }
  return ticks;
}

function pipelineStrip(interval, viewport, xAt) {
  if (!interval || interval.hi < viewport.lo || interval.lo > viewport.hi) return null;
  const x = xAt(Math.max(interval.lo, viewport.lo));
  return {x, width: xAt(Math.min(interval.hi, viewport.hi)) - x};
}

/** lanes maps visible lane IDs to {y,height} in local CSS px, including vertical scroll. */
export function pipelineGeometry(projection, state, {width, lanes}) {
  width = Math.max(0, width);
  const {viewport, domain} = state;
  const {xAt, timeAt} = pipelineScale(viewport, width);
  const bars = [];
  for (const event of projection.events) {
    const lane = lanes.get(event.laneId);
    if (!width || !lane || !(lane.height > 0)) continue;
    const strip = pipelineStrip({lo: event.start, hi: event.end}, viewport, xAt);
    if (!strip) continue;
    const barWidth = Math.min(width, Math.max(1, strip.width));
    const x = pipelineClamp(strip.x - (barWidth - strip.width) / 2, 0, width - barWidth);
    bars.push({index: event.index, laneId: event.laneId, x, y: lane.y, width: barWidth, height: lane.height, event});
  }
  // Reverse paint order is hit priority, including when projections share one pixel.
  bars.sort((a, b) => (b.event.end - b.event.start) - (a.event.end - a.event.start) || b.index - a.index);
  const overview = domain.lo === domain.hi ? {x: 0, width}
    : pipelineStrip(viewport, domain, pipelineScale(domain, width).xAt);
  return {
    bars, ticks: pipelineTicks(viewport, width, projection.unit, xAt),
    range: pipelineStrip(state.range, viewport, xAt), overview, xAt, timeAt,
  };
}

export function hitPipelineEvent(bars, x, y) {
  for (let i = bars.length - 1; i >= 0; i--) {
    const bar = bars[i];
    if (x >= bar.x && x <= bar.x + bar.width && y >= bar.y && y < bar.y + bar.height) return bar.index;
  }
  return null;
}
