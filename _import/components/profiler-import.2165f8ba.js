/** Read-only adapters. Measured kernel intervals never imply measured tensor traffic. */
export const MAX_INPUT_BYTES = 20 * 1024 * 1024;
export const MAX_EVENTS = 5000;

function* csvRows(text) {
  let row = [], field = '', quoted = false;
  const input = String(text).replace(/^\uFEFF/, '');
  for (let i = 0; i < input.length; i++) {
    const c = input[i];
    if (quoted) {
      if (c === '"' && input[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"' && field.length === 0) quoted = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && input[i + 1] === '\n') i++;
      row.push(field); if (row.some(value => value.trim() !== '')) yield row;
      row = []; field = '';
    } else field += c;
  }
  if (quoted) throw new Error('Unclosed quoted CSV field');
  if (field !== '' || row.length) { row.push(field); yield row; }
}

export function parseCsv(text) {
  return [...csvRows(text)];
}

// CANN CSV timestamps can contain fractional microseconds at epoch ~10^15 us.
// Subtract integer nanoseconds before converting to Number to retain those fractions.
function nanosecondsFromUs(value) {
  const text = String(value ?? '').trim();
  if (!/^[+-]?\d+(?:\.\d+)?$/.test(text)) throw new Error(`Invalid timestamp: ${text}`);
  const negative = text.startsWith('-');
  const [whole, fraction = ''] = text.replace(/^[+-]/, '').split('.');
  const result = BigInt(whole) * 1000n + BigInt((fraction + '000').slice(0, 3));
  return negative ? -result : result;
}

function intervalUnion(events) {
  let result = 0, begin, end;
  for (const event of events) {
    if (begin === undefined || event.startMs > end) {
      if (begin !== undefined) result += end - begin;
      begin = event.startMs; end = event.endMs;
    } else end = Math.max(end, event.endMs);
  }
  return result + (begin === undefined ? 0 : end - begin);
}

function* csvIntervals(input) {
  const rows = csvRows(input);
  const headers = rows.next().value ?? [];
  const indices = new Map(headers.map((name, i) => [name.trim().toLowerCase(), i]));
  const column = (...names) => names.map(name => indices.get(name.toLowerCase())).find(i => i !== undefined);
  const name = column('Name', 'Kernel Name', 'Op Name');
  const start = column('Start Time(us)', 'Task Start Time(us)', 'Start Time (us)');
  const duration = column('Duration(us)', 'Task Duration(us)', 'Duration (us)');
  if ([name, start, duration].some(i => i === undefined)) {
    throw new Error('Kernel CSV requires Name, Start Time(us), and Duration(us) columns');
  }
  const step = column('Step Id'), device = column('Device_id', 'Device Id');
  const blocks = column('Block Num'), stream = column('Stream Id', 'Stream ID');
  let sourceRow = 1;
  for (const row of rows) {
    yield {
      name: row[name], sourceStartUs: row[start]?.trim(), durationUs: Number(row[duration]),
      step: step === undefined ? undefined : row[step]?.trim(),
      device: device === undefined ? undefined : row[device]?.trim(),
      tid: stream === undefined ? undefined : row[stream]?.trim(),
      blockNum: blocks === undefined ? undefined : Number(row[blocks]),
      sourceRow: ++sourceRow, scope: 'kernel', category: 'device kernel'
    };
  }
}

function* chromeIntervals(input) {
  const parsed = typeof input === 'string' ? JSON.parse(input.replace(/^\uFEFF/, '')) : input;
  const events = Array.isArray(parsed) ? parsed : parsed?.traceEvents;
  if (!Array.isArray(events)) throw new Error('Chrome trace requires an event array or traceEvents array');
  for (const [index, event] of events.entries()) {
    if (event?.ph !== 'X') continue;
    const category = typeof event.cat === 'string' ? event.cat : '';
    yield {
      name: event.name ?? '(unnamed)', sourceStartUs: event.ts, durationUs: event.dur,
      category, pid: event.pid, tid: event.tid,
      device: event.args?.['Device Id'] ?? event.args?.device_id,
      scope: /kernel|aicore|aivector/i.test(category) ? 'kernel' : 'trace range',
      sourceIndex: index
    };
  }
}

/**
 * @param {string|object|Array} input Chrome complete X events or a kernel_details CSV.
 * @param {object} options format: 'chrome'|'csv'|'auto'; step/namePattern select records.
 * stepWindow selects a CSV row window through following empty-step rows, retaining their original step value.
 * All output starts/durations are milliseconds, relative to the first selected start.
 */
export function importProfiler(input, options = {}) {
  let format = options.format ?? 'auto';
  if (format === 'auto') format = typeof input !== 'string' || /^[\s\uFEFF]*[\[{]/.test(input) ? 'chrome' : 'csv';
  if (!['chrome', 'csv'].includes(format)) throw new Error(`Unsupported profiler format: ${format}`);
  const warnings = [];
  const pattern = options.namePattern instanceof RegExp ? options.namePattern
    : options.namePattern ? new RegExp(options.namePattern) : undefined;
  const limit = options.limit ?? Infinity, warningLimit = options.warningLimit ?? Infinity;
  if (options.limit !== undefined && (!Number.isInteger(limit) || limit < 0)) {
    throw new Error('limit must be a nonnegative integer');
  }
  if (options.stepWindow !== undefined && format !== 'csv') throw new Error('stepWindow requires a kernel CSV');
  const selectedStep = options.stepWindow === undefined ? undefined : String(options.stepWindow);
  let windowState = 'before', validCount = 0, invalidCount = 0;
  const selected = [];
  const byStart = (a, b) => a.startNs < b.startNs ? -1 : a.startNs > b.startNs ? 1 : 0;
  const intervals = format === 'csv' ? csvIntervals(input) : chromeIntervals(input);
  const shorten = value => typeof value === 'string' && value.length > options.labelLimit
    ? value.slice(0, options.labelLimit - 1) + '?' : value;
  for (const event of intervals) {
    if (selectedStep !== undefined) {
      if (windowState === 'before' && event.step === selectedStep) windowState = 'inside';
      if (windowState === 'inside' && event.step && event.step !== selectedStep) windowState = 'after';
      if (windowState !== 'inside') continue;
    }
    if (options.step !== undefined && String(event.step) !== String(options.step)) continue;
    if (pattern) {
      pattern.lastIndex = 0;
      if (!pattern.test(event.name)) continue;
    }
    try {
      event.durationUs = Number(event.durationUs);
      if (!Number.isFinite(event.durationUs) || event.durationUs < 0) throw new Error('invalid duration');
      if (options.labelLimit !== undefined && !['string', 'number'].includes(typeof event.sourceStartUs)) {
        throw new Error('invalid timestamp');
      }
      event.sourceStartUs = String(event.sourceStartUs ?? '');
      if (event.sourceStartUs.length > options.labelLimit) throw new Error('timestamp is too long');
      event.startNs = nanosecondsFromUs(event.sourceStartUs);
      validCount++;
      if (limit === 0) continue;
      if (options.labelLimit !== undefined) {
        for (const key of ['name', 'category', 'step', 'device', 'pid', 'tid']) {
          const value = event[key];
          event[key] = typeof value === 'string' ? shorten(value)
            : typeof value === 'number' ? value : undefined;
        }
        event.name = String(event.name ?? '(unnamed)');
      }
      selected.push(event);
      // Keep the earliest records, preserving input order for equal timestamps.
      if (selected.length === 2 * limit) {
        selected.sort(byStart);
        selected.length = limit;
      }
    } catch (error) {
      invalidCount++;
      if (warnings.length < warningLimit) {
        const where = event.sourceRow ? 'CSV row ' + event.sourceRow : 'trace index ' + event.sourceIndex;
        warnings.push('Skipped ' + (shorten(event.name) ?? '(unnamed)') + ' at ' + where + ': ' + shorten(error.message));
      }
    }
  }
  selected.sort(byStart);
  if (selected.length > limit) selected.length = limit;
  if (invalidCount > warnings.length) warnings.push('Additional invalid intervals: ' + (invalidCount - warnings.length));
  if (selected.length < validCount) warnings.push('Selection limited to ' + selected.length + ' of ' + validCount + ' intervals');
  const origin = selected[0]?.startNs ?? 0n;
  const events = selected.map(({startNs, durationUs, ...event}, i) => {
    const startMs = Number(startNs - origin) / 1e6, durationMs = durationUs / 1000;
    return {id: `measured-${i + 1}`, ...event, startMs, durationMs, endMs: startMs + durationMs, timeBasis: 'measured'};
  });
  const sumDurationMs = events.reduce((total, event) => total + event.durationMs, 0);
  const busyMs = intervalUnion(events);
  const spanMs = events.reduce((end, event) => Math.max(end, event.endMs), 0);
  if (![sumDurationMs, busyMs, spanMs].every(Number.isFinite)) throw new Error('Interval timings exceed the supported range');
  return {
    version: 1, kind: 'kernel-profile', timeUnit: 'ms', timeBasis: 'measured',
    source: {format, timestampUnit: 'us', originStartUs: selected[0]?.sourceStartUs ?? null, ...options.metadata},
    selection: {step: options.step ?? null, stepWindow: options.stepWindow ?? null, namePattern: pattern?.source ?? null, limit: options.limit ?? null},
    events,
    summary: {count: events.length, spanMs,
      busyMs, sumDurationMs, overlapMs: Math.max(0, sumDurationMs - busyMs)},
    warnings,
    limits: ['Measured intervals describe kernels or trace ranges only.',
      'No tensor location, transfer bytes, core-level overlap, or current-source attribution is inferred.',
      'Interval union accounts for overlap; durations on concurrent streams must not simply be added.']
  };
}
