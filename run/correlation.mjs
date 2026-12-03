import {captureRecordRole, clockDecimal, validateRecordTime} from './time-axis.mjs';

function requireEvidence(condition, message) {
  if (!condition) throw Error(message);
}

const evidenceText = value => typeof value === 'string' && value.trim().length > 0;
const evidenceDigest = value => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
const captureId = value => Number.isSafeInteger(value) && value >= 0;

export function instructionPC(value) {
  if (typeof value === 'number') return captureId(value) ? value : null;
  if (typeof value !== 'string' || !/^(?:0x[0-9a-f]+|[0-9]+)$/i.test(value)) return null;
  const pc = BigInt(value);
  if (pc > 0xffffffffffffffffn) return null;
  return pc <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(pc) : pc.toString();
}

export function validateRecordPC(timeline, record, sourceToken) {
  const pc = record.raw?.args?.pc;
  if (timeline.kind !== 'npusim' || typeof pc !== 'number') return;
  const message = timeline.id + '[' + record.index +
    '] unsafe numeric PC; rebuild from the exact source with the PC as an exact integer string';
  requireEvidence(captureId(pc), message);
  if (sourceToken === undefined) return;

  // A fractional token can round to a safe-looking integer during JSON parsing.
  let decimal;
  try {
    decimal = clockDecimal(sourceToken);
  } catch {
    throw Error(message);
  }
  const {coefficient, exponent} = decimal;
  requireEvidence(coefficient * 10n ** BigInt(Math.max(0, exponent)) ===
    BigInt(pc) * 10n ** BigInt(Math.max(0, -exponent)), message);
}

function uniqueTick(value, frequency) {
  const time = clockDecimal(value);
  if (time.coefficient < 0n) return null;
  // Chrome trace timestamps are in us even when displayTimeUnit is ns.
  // One unit of the last printed digit spans numerator / denominator DB ticks.
  const exponent = time.exponent + frequency.exponent + 3;
  const numerator = frequency.coefficient * 10n ** BigInt(Math.max(0, exponent));
  const denominator = 10n ** BigInt(Math.max(0, -exponent));
  const center = time.coefficient * numerator;
  const nearest = (2n * center + denominator) / (2n * denominator);
  const tick = Number(nearest);
  if (!captureId(tick)) return null;
  const delta = center - nearest * denominator;
  const distance = delta < 0n ? -delta : delta;
  if (2n * (denominator - distance) <= numerator) return null;
  if (distance === 0n || (typeof value === 'string' && 2n * distance < numerator)) return tick;
  // The archived ProfRunner serializes tick * (1 / ticksPerUs) as binary64.
  // Match its printed decimal exactly, including equivalent trailing-zero forms.
  const period = 1 / (Number(frequency.source) * 1000);
  const printed = tick * period;
  if (!Number.isFinite(printed) || (tick + 1) * period === printed ||
      (tick > 0 && (tick - 1) * period === printed)) return null;
  const projection = clockDecimal(printed);
  const power = Math.min(time.exponent, projection.exponent);
  return time.coefficient * 10n ** BigInt(time.exponent - power) ===
    projection.coefficient * 10n ** BigInt(projection.exponent - power) ? tick : null;
}

export function npusimInstructionKey(raw, frequencyGHz, start = raw?.ts, duration = raw?.dur) {
  if (raw?.ph !== 'X' || raw.name === 'TICK_START_EVENT' || typeof raw.name !== 'string' ||
      !Number.isFinite(frequencyGHz) || frequencyGHz <= 0 || start == null || duration == null) return null;
  const pc = instructionPC(raw.args?.pc);
  if (pc == null) return null;
  const frequency = clockDecimal(frequencyGHz);
  const tick = uniqueTick(start, frequency), durationTicks = uniqueTick(duration, frequency);
  if (tick == null || durationTicks == null) return null;
  return JSON.stringify([raw.name, pc, tick, durationTicks]);
}

/** Validate an external link against the imported session and the original record fields. */
export function validateCorrelation(graph, timeline, record, link) {
  requireEvidence(graph && timeline && record && link && link.timeline === timeline.id && link.index === record.index,
    'missing correlation endpoint');
  requireEvidence(evidenceText(link.basis), 'missing link evidence');
  const binding = timeline.launchBinding;
  const launch = record.launch;
  requireEvidence(binding && launch && evidenceDigest(binding.captureDigest) &&
    binding.captureDigest === timeline.sourceDigest && evidenceText(binding.session) &&
    launch.session === binding.session && launch.captureDigest === binding.captureDigest && launch.recordIndex === record.index,
    'missing record-bound launch evidence');
  const identity = graph.identity;
  for (const key of ['build', 'target', 'launch']) {
    requireEvidence(evidenceText(identity?.[key]) && identity[key] === timeline.identity?.[key] &&
      identity[key] === binding[key], 'identity mismatch: ' + key);
  }
  requireEvidence(evidenceDigest(binding.build), 'missing launch build digest');
  requireEvidence(evidenceText(binding.entry) && binding.entry === graph.name, 'kernel mismatch: launch entry');

  const raw = record.raw;
  validateRecordTime(timeline, record);
  requireEvidence(captureRecordRole(timeline, record) === 'activity', 'invalid capture event role');
  if (timeline.kind === 'msprof') {
    requireEvidence(raw?.kernel_name === binding.entry && record.name === binding.entry && record.level === 'kernel',
      'kernel mismatch: profiler record');
    requireEvidence(evidenceDigest(binding.summaryDigest) && captureId(launch.summaryIndex) &&
      binding.launches?.some(row => row.index === record.index && row.summaryIndex === launch.summaryIndex &&
        row.device === launch.device && row.stream === launch.stream && row.task === launch.task &&
        row.start === launch.start && row.duration === launch.duration), 'missing profiler launch coordinates');
    for (const [key, field] of [['device', 'Device_id'], ['stream', 'stream_id'], ['task', 'task_id']]) {
      requireEvidence(captureId(launch[key]) && typeof raw[field] === 'string' && raw[field].trim() === String(launch[key]),
        'profiler launch mismatch: ' + key);
    }
    requireEvidence(String(record.device) === String(launch.device) && raw['task_start(us)']?.trim?.() === launch.start &&
      raw['task_time(us)']?.trim?.() === launch.duration,
      'profiler launch mismatch: record clock or device');
    requireEvidence(link.level === 'kernel' && link.node === undefined && link.stage === undefined, 'invalid profiler evidence granularity');
  } else if (timeline.kind === 'npusim') {
    const kernel = timeline.kernelEvidence;
    requireEvidence(kernel?.field === 'KernelInfo.name' && kernel.kernel === binding.entry &&
      evidenceDigest(kernel.databaseDigest) && binding.databaseDigest === kernel.databaseDigest &&
      kernel.traceDigest === timeline.sourceDigest, 'kernel mismatch: trace-bound database');
    for (const name of [raw?.kernel_name, raw?.args?.kernel_name]) {
      requireEvidence(name == null || name === binding.entry, 'kernel mismatch: trace record');
    }
    requireEvidence(captureId(launch.launchId) && launch.launchId === kernel.launchId && captureId(launch.core) &&
      launch.core === record.core && kernel.cores?.includes(launch.core) &&
      binding.launches?.some(point => point.launchId === launch.launchId && point.core === launch.core),
      'NPUSim launch mismatch: launch or core');
    for (const point of [raw, raw?.args]) {
      requireEvidence((point?.launch_id == null || point.launch_id === launch.launchId) &&
        (point?.core_id == null || point.core_id === launch.core), 'NPUSim launch mismatch: raw launch or core');
    }
    const key = npusimInstructionKey(raw, kernel.frequencyGHz, record.startExact, record.durationExact);
    const instruction = binding.instructionsByIndex?.[record.index];
    requireEvidence(key && launch.instructionKey === key && instruction?.instructionKey === key &&
      evidenceText(launch.instructionId) && instruction.instructionId === launch.instructionId &&
      instruction.start === record.startExact && instruction.duration === record.durationExact &&
      record.name === raw.name && record.start === raw.ts && record.duration === raw.dur && record.level === 'instruction',
      'missing NPUSim instruction evidence');
    requireEvidence(link.node === undefined && link.level === 'stage' &&
      evidenceText(link.stage) && graph.nodes?.some(node => node.stage === link.stage),
      'invalid NPUSim evidence granularity');
  } else {
    throw Error('unknown external timeline: ' + timeline.kind);
  }
  return link;
}

/** An unbound record remains visible on its own timeline. */
export function correlateRecord(graph, timeline, record, link) {
  if (!record?.launch) return null;
  return validateCorrelation(graph, timeline, record, {...link, timeline: timeline.id, index: record.index});
}
