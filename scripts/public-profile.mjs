// Bundled profiles are public attachments. Export the measured intervals and their provenance.
function pick(record, keys) {
  return Object.fromEntries(keys.filter(key => Object.hasOwn(record, key)).map(key => [key, record[key]]));
}

export function publicProfile(profile) {
  const source = pick(profile.source, [
    'format', 'timestampUnit', 'id', 'title', 'fileName', 'captureDate', 'captureTimezone',
    'measuredCommit', 'sourceHashBasis', 'provenancePath', 'sourceHashManifestPath', 'attribution', 'rowWindowNote',
    'executionModelAssociation', 'tensorEvidence', 'sha256', 'bytes'
  ]);
  if (profile.source.device) source.device = pick(profile.source.device, ['soc', 'cubeCores', 'vectorCores']);
  if (profile.source.config) source.config = pick(profile.source.config, [
    'case', 'batch', 'tokens', 'heads', 'keyDim', 'valueDim', 'chunk', 'inputDtype',
    'initialStateDtype', 'finalStateDtype', 'sequences', 'profileLevel', 'warmupSteps',
    'recordedCalls', 'selectedStep', 'selectedStepWindow', 'KDA_PROFILE', 'OMP_NUM_THREADS',
    'MKL_NUM_THREADS', 'python', 'torch', 'torchNpu', 'cann'
  ]);
  if (profile.source.sourceHashes) {
    source.sourceHashes = profile.source.sourceHashes.map(item => pick(item, [
      'path', 'measuredSha256', 'currentSha256', 'matchesCurrentWorkspace', 'currentStatus'
    ]));
  }
  return {
    ...pick(profile, ['version', 'kind', 'timeUnit', 'timeBasis']),
    source,
    selection: pick(profile.selection ?? {}, ['step', 'stepWindow', 'namePattern', 'limit']),
    events: profile.events.map(event => pick(event, [
      'id', 'name', 'step', 'blockNum', 'sourceRow', 'sourceIndex', 'scope', 'category',
      'startMs', 'durationMs', 'endMs', 'timeBasis'
    ])),
    summary: pick(profile.summary, ['count', 'spanMs', 'busyMs', 'sumDurationMs', 'overlapMs']),
    warnings: profile.warnings?.length ? [profile.warnings.length + ' import warnings in the original profile'] : [],
    limits: [
      'Measured intervals describe kernels or trace ranges only.',
      'Tensor location, transfer bytes, core-level overlap, and current-source attribution are unknown.',
      'Interval union accounts for overlap; durations on concurrent streams must not simply be added.'
    ]
  };
}
