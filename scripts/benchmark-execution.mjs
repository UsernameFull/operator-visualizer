import {readFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {compileExecution, sampleExecution} from '../observable/src/components/execution-model.js';
import {loadHardware} from './check.mjs';

if (!global.gc) throw new Error('Run with node --expose-gc scripts/benchmark-execution.mjs');
function heapBytes() {
  global.gc();
  return process.memoryUsage().heapUsed;
}

const ids = ['kda-a3-recurrence', 'vector-add-double'];
if (!process.argv[2]) {
  for (const id of ids) execFileSync(process.execPath, ['--expose-gc', fileURLToPath(import.meta.url), id], {stdio: 'inherit'});
} else {
  const id = process.argv[2];
  if (!ids.includes(id)) throw new Error(`Unknown benchmark: ${id}`);
  const spec = JSON.parse(await readFile(new URL(`../examples/executions/${id}.json`, import.meta.url)));
  const hardware = await loadHardware(spec.hardware);
  // Measure retained heap across several live plans. Sampling then runs on one plan.
  const count = id === 'vector-add-double' ? 32 : 8;
  compileExecution(spec, hardware);
  const emptyHeap = heapBytes();
  const compileStart = performance.now();
  const plans = Array.from({length: count}, () => compileExecution(spec, hardware));
  const compileMs = (performance.now() - compileStart) / count;
  const retainedBytes = (heapBytes() - emptyHeap) / count;
  const [plan] = plans;
  const times = Array.from({length: 240}, (_, i) => (i * 173 % 240) / 239 * plan.durationMs);
  for (const time of times.slice(0, 40)) sampleExecution(plan, time);
  const intervals = times.map(time => {
    const start = performance.now();
    sampleExecution(plan, time);
    return performance.now() - start;
  }).sort((a, b) => a - b);
  const percentile = p => intervals[Math.ceil(intervals.length * p) - 1].toFixed(3);
  console.log(JSON.stringify({node: process.version, id, events: plan.events.length, slots: plan.slots.length,
    samples: times.length, p50Ms: percentile(.5), p95Ms: percentile(.95), compileMs: +compileMs.toFixed(3),
    retainedBytesPerPlan: Math.round(retainedBytes), plans: plans.length}));
}
