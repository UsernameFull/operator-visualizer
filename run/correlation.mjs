function requireEvidence(condition, message) {
  if (!condition) throw Error(message);
}

const evidenceText = value => typeof value === 'string' && value.trim().length > 0;
const evidenceDigest = value => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
const captureId = value => Number.isSafeInteger(value) && value >= 0;

/** ProfRunner exports DB instruction ticks as Chrome trace microseconds. */
export function npusimInstructionKey(raw, frequencyGHz) {
  if (raw?.ph !== 'X' || typeof raw.name !== 'string' || !/^0x[0-9a-f]+$/i.test(raw.args?.pc ?? '') ||
      !Number.isFinite(frequencyGHz) || frequencyGHz <= 0) return null;
  const micros = [raw.ts, raw.dur];
  if (!micros.every(value => typeof value === 'number' && Number.isFinite(value) && value >= 0)) return null;
  const ticks = micros.map(value => value * frequencyGHz * 1000);
  const [tick, durationTicks] = ticks.map(Math.round);
  const pc = Number(raw.args.pc);
  if (![pc, tick, durationTicks].every(captureId) || ticks.some(value => Math.abs(value - Math.round(value)) > 1e-5)) return null;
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
      raw['task_time(us)']?.trim?.() === launch.duration && record.start === launch.start && record.duration === launch.duration &&
      (record.startExact ?? record.start) === launch.start && (record.durationExact ?? record.duration) === launch.duration,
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
    const key = npusimInstructionKey(raw, kernel.frequencyGHz);
    const instruction = binding.instructionsByIndex?.[record.index];
    requireEvidence(key && launch.instructionKey === key && instruction?.instructionKey === key &&
      evidenceText(launch.instructionId) && instruction.instructionId === launch.instructionId &&
      instruction.start === record.startExact && instruction.duration === record.durationExact &&
      record.name === raw.name && record.start === raw.ts && record.duration === raw.dur && record.level === 'instruction',
      'missing NPUSim instruction evidence');
    requireEvidence(link.node === undefined && ((link.level === 'kernel' && link.stage === undefined) ||
      (link.level === 'stage' && evidenceText(link.stage) && graph.nodes?.some(node => node.stage === link.stage))),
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
