function decimal(value) {
  if (!['number', 'string', 'bigint'].includes(typeof value)) throw Error('invalid clock value');
  const source = String(value).trim();
  const match = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:e([+-]?\d+))?$/i.exec(source);
  if (!match) throw Error('invalid clock value: ' + source);
  const fraction = match[3] ?? match[4] ?? '';
  const exponent = Number(match[5] ?? 0) - fraction.length;
  if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 10000) throw Error('clock exponent out of range');
  return {source, coefficient: BigInt(match[1] + (match[2] ?? '0') + fraction), exponent};
}

function scaled(value, exponent) {
  return value.coefficient * 10n ** BigInt(value.exponent - exponent);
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
    if (record.start == null) continue;
    const start = decimal(record.startExact ?? record.start);
    const duration = decimal(record.durationExact ?? record.duration ?? 0);
    if (duration.coefficient < 0n) throw Error('negative clock duration');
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
