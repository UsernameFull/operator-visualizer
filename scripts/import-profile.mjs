import {sourceRoot} from './source-root.mjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {importProfiler} from '../observable/src/components/profiler-import.js';

import {publicProfile} from './public-profile.mjs';

const project = fileURLToPath(sourceRoot);
const visualizer = fileURLToPath(new URL('../', import.meta.url));
const args = process.argv.slice(2), flags = new Map();
for (let i = 0; i < args.length; i += 2) {
  if (!args[i].startsWith('--') || args[i + 1] === undefined) throw new Error('Arguments use --key value');
  flags.set(args[i].slice(2), args[i + 1]);
}
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
let input, output, metadata = {}, step = flags.get('step'), stepWindow = flags.get('step-window');
const historical = flags.get('preset') === 'kda-h96-20261016';
let expectedInputSha256;
if (historical) {
  input = path.join(visualizer, 'sources/profile-history/kda-h96-20261016/kernel_details.csv');
  output = path.join(visualizer, 'examples/profiles/kda-h96-20261016.json');
  if (step === undefined) stepWindow ??= '1';
  const historyPath = 'sources/profile-provenance/kda-h96-20261016.json';
  const history = JSON.parse(await fs.readFile(path.join(visualizer, historyPath), 'utf8'));
  expectedInputSha256 = history.csvSha256;
  const sourceHashes = await Promise.all(Object.entries(history.sourceHashes).map(async ([file, sha256]) => {
    let currentSha256 = null;
    try { currentSha256 = digest(await fs.readFile(path.join(project, file))); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
    return {path: file, measuredSha256: sha256, currentSha256,
      matchesCurrentWorkspace: currentSha256 === sha256,
      currentStatus: currentSha256 === null ? 'historical path no longer exists' : 'available'};
  }));
  metadata = {
    id: 'kda-h96-20261016', title: '历史 A3 · H96 fixed · 2026-10-16 · 第 1 次 profiler 调用',
    fileName: 'kernel_details.csv', captureDate: '2026-10-16', captureTimezone: 'Asia/Shanghai',
    measuredCommit: history.measuredCommit,
    sourceHashBasis: history.sourceHashBasis,
    device: {soc: 'Ascend910_9382', cubeCores: 24, vectorCores: 48},
    config: {case: 'h96-fixed', batch: 1, tokens: 8192, heads: 96, keyDim: 128, valueDim: 128,
      chunk: 64, inputDtype: 'BF16', initialStateDtype: 'FP32', finalStateDtype: 'FP32',
      sequences: 1, profileLevel: 'torch_npu / CANN Level0', warmupSteps: 1, recordedCalls: 12,
      selectedStep: step ?? null, selectedStepWindow: stepWindow ?? null, KDA_PROFILE: 0, OMP_NUM_THREADS: 1, MKL_NUM_THREADS: 1,
      python: '3.11.15', torch: '2.7.1+cpu', torchNpu: '2.7.1.post8', cann: '9.1.0'},
    provenancePath: 'docs/profile-history.md', sourceHashManifestPath: historyPath, sourceHashes,
    attribution: 'Historical A3 capture; not a measurement of current workspace or Ascend 950.',
    rowWindowNote: 'The source CSV leaves K2 Step Id empty. The selected window starts at Step 1 and ends before Step 2; original empty step values are retained, not relabeled.',
    executionModelAssociation: null, tensorEvidence: 'none'
  };
} else if (flags.has('preset')) throw new Error(`Unknown preset: ${flags.get('preset')}`);
input = flags.has('input') ? path.resolve(flags.get('input')) : input;
output = flags.has('output') ? path.resolve(flags.get('output')) : output;
if (!input || !output) throw new Error('Use --input <file> --output <file>, or --preset kda-h96-20261016');
if (path.resolve(input) === path.resolve(output)) throw new Error('Output must differ from the measured source');
if (flags.has('metadata')) metadata = {...metadata, ...JSON.parse(await fs.readFile(flags.get('metadata'), 'utf8'))};
let bytes;
try {
  bytes = await fs.readFile(input);
} catch (error) {
  if (historical && error.code === 'ENOENT') {
    console.error('Historical A3 CSV is unavailable. Pass --input <local kernel_details.csv>. The bundled sample is ready to use.');
    process.exit(1);
  }
  throw error;
}
const inputSha256 = digest(bytes);
if (historical && inputSha256 !== expectedInputSha256) {
  throw new Error('Historical A3 CSV SHA-256 differs from the recorded capture');
}
const profile = importProfiler(bytes.toString('utf8'), {
  format: flags.get('format') ?? 'auto', step, stepWindow, namePattern: flags.get('match'),
  ...(flags.has('limit') ? {limit: Number(flags.get('limit'))} : {}),
  metadata: {...metadata, ...(historical ? {} : {originalAbsolutePath: input}), sha256: inputSha256, bytes: bytes.length}
});
await fs.mkdir(path.dirname(output), {recursive: true});
await fs.writeFile(output, JSON.stringify(historical ? publicProfile(profile) : profile, null, 2) + '\n');
console.log(`${profile.events.length} measured intervals → ${output}`);
