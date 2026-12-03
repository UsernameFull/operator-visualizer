export function clockDecimal(value) {
  if (!['number', 'string', 'bigint'].includes(typeof value)) throw Error('invalid clock value');
  const source = String(value).trim();
  const match = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:e([+-]?\d+))?$/i.exec(source);
  if (!match || !Number.isFinite(Number(source))) throw Error('invalid clock value: ' + source);
  const fraction = match[3] ?? match[4] ?? '';
  const exponent = Number(match[5] ?? 0) - fraction.length;
  if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 10000) throw Error('clock exponent out of range');
  const coefficient = BigInt(match[1] + (match[2] ?? '0') + fraction);
  if (coefficient !== 0n && Number(source) === 0) throw Error('clock underflow');
  return {source, coefficient, exponent};
}

function scaled(value, exponent) {
  return value.coefficient * 10n ** BigInt(value.exponent - exponent);
}

function sameClock(a, b) {
  const exponent = Math.min(a.exponent, b.exponent);
  return scaled(a, exponent) === scaled(b, exponent);
}

// A JSON Number can only attest to the rounded projection of its lexical token.
function checkClockProjection(value, precise) {
  const parsed = clockDecimal(value);
  if (typeof value === 'number' ? value !== Number(precise.source) : !sameClock(parsed, precise)) {
    throw Error('conflicting clock representations');
  }
}

function recordClocks(timeline, record) {
  const raw = record.raw;
  const profiler = timeline.kind === 'msprof' || (raw && 'task_start(us)' in raw);
  const simulator = timeline.kind === 'npusim' || (raw && 'ph' in raw);
  function field(name, column) {
    const value = record[name], exact = record[name + 'Exact'];
    const hasRaw = raw != null && (profiler || simulator);
    const original = hasRaw ? raw[column] : undefined;
    if (value == null) {
      if (exact != null || original != null) throw Error('missing ' + name);
      return null;
    }
    if (hasRaw && original == null) throw Error('missing raw ' + column);
    const precise = clockDecimal(exact ?? original ?? value);
    checkClockProjection(value, precise);
    if (hasRaw) checkClockProjection(original, precise);
    return precise;
  }
  try {
    const start = field('start', profiler ? 'task_start(us)' : 'ts');
    const duration = field('duration', profiler ? 'task_time(us)' : 'dur');
    if (profiler && raw && 'task_stop(us)' in raw) {
      const stop = clockDecimal(raw['task_stop(us)']);
      if (!start || !duration) throw Error('missing interval for raw stop');
      const power = Math.min(start.exponent, duration.exponent, stop.exponent);
      if (scaled(start, power) + scaled(duration, power) !== scaled(stop, power)) {
        throw Error('raw stop disagrees with start and duration');
      }
    }
    if (duration && (!start || duration.coefficient < 0n)) throw Error('invalid duration');
    return {start, duration: duration ?? clockDecimal(0)};
  } catch (error) {
    throw Error(timeline.id + '[' + record.index + '] record clock: ' + error.message);
  }
}

export function validateRecordTime(timeline, record) {
  recordClocks(timeline, record);
}

export function captureRecordRole(timeline, record) {
  if (timeline.kind === 'npusim') {
    if (record.raw?.ph === 'M') return 'metadata';
    if ((record.raw?.name ?? record.name) === 'TICK_START_EVENT') return 'control';
  }
  if (timeline.kind === 'msprof' && /^PROFILING_/.test(record.raw?.kernel_type ?? record.name)) return 'control';
  return 'activity';
}

function plotNumber(value, exponent) {
  const number = Number(value + 'e' + exponent);
  if (!Number.isFinite(number)) throw Error('relative clock out of range');
  return number;
}

/** Pass the complete timeline before filtering. Untimed records have no plot coordinate. */
export function relativeTimeAxis(records, unit) {
  const byIndex = new Map();
  const timed = [];
  let origin;
  for (const record of records) {
    const {start, duration} = recordClocks({id: 'axis'}, record);
    if (!start) continue;
    timed.push({index: record.index, start, duration});
    if (!origin) origin = start;
    const exponent = Math.min(start.exponent, origin.exponent);
    if (scaled(start, exponent) < scaled(origin, exponent)) origin = start;
  }
  for (const {index, start, duration} of timed) {
    const exponent = Math.min(start.exponent, duration.exponent, origin.exponent);
    const offset = scaled(start, exponent) - scaled(origin, exponent);
    const length = scaled(duration, exponent);
    byIndex.set(index, {
      start: plotNumber(offset, exponent),
      duration: plotNumber(length, exponent),
      end: plotNumber(offset + length, exponent),
    });
  }
  return {origin: origin?.source ?? null, unit, byIndex};
}
