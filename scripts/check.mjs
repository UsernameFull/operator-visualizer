#!/usr/bin/env node
/** Validate source data with the same pure models used by Observable. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {compileHardware, viewForPlan} from '../observable/src/components/hardware-model.js';

import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';
import {checkSourceEvidence} from './check-source-evidence.mjs';

const directory = fileURLToPath(new URL('../', import.meta.url));
const hardwareDirectory = path.join(directory, 'hardware');
const nonnegative = (value, name) => {
  if (!Number.isFinite(value) || value < 0) throw new Error(`${name}: expected a nonnegative finite number`);
};
const matches = (value, expected, name) => {
  if (!Number.isFinite(value) || Math.abs(value - expected) > 1e-9 * Math.max(1, expected)) {
    throw new Error(`${name}: expected ${expected}, received ${value}`);
  }
};

const hardwareCache = new Map();

/** Load the repository document and compiled hardware by id. */
export async function loadHardwareDocument(id) {
  const key = String(id);
  if (!/^[a-z0-9][a-z0-9-]*$/.test(key)) throw new Error(`hardware: expected a document id, received ${JSON.stringify(id)}`);
  if (!hardwareCache.has(key)) {
    const filename = path.join(hardwareDirectory, `${key}.json`);
    let bytes, raw;
    try {
      bytes = await fs.readFile(filename);
      raw = JSON.parse(bytes.toString('utf8'));
    }
    catch (error) { throw new Error(`hardware: cannot read ${key}.json (${error.code ?? error.message})`); }
    if (raw.id !== key) throw new Error(`hardware: expected ${key} in ${key}.json`);
    hardwareCache.set(key, {bytes, compiled: compileHardware(raw)});
  }
  return hardwareCache.get(key);
}

export async function loadHardware(id) {
  return (await loadHardwareDocument(id)).compiled;
}

export async function listHardwareIds() {
  const files = await fs.readdir(hardwareDirectory, {withFileTypes: true});
  return files.filter(entry => entry.isFile() && entry.name.endsWith('.json'))
    .map(entry => path.basename(entry.name, '.json')).sort();
}

export async function listHardware() {
  return Promise.all((await listHardwareIds()).map(loadHardware));
}

/** Imported profiles retain their measured interval granularity; no tensor inference. */
export function validateKernelProfile(spec) {
  if (spec.version !== 1 || spec.kind !== 'kernel-profile' || spec.timeUnit !== 'ms' || spec.timeBasis !== 'measured') {
    throw new Error('Expected kernel-profile version 1 with measured millisecond intervals');
  }
  if (!spec.source || !['csv', 'chrome'].includes(spec.source.format) || spec.source.timestampUnit !== 'us') {
    throw new Error('source: expected original csv/chrome format and microsecond timestamp units');
  }
  if (spec.source.sha256 !== undefined && !/^[0-9a-f]{64}$/i.test(spec.source.sha256)) throw new Error('source.sha256: invalid digest');
  if (!Array.isArray(spec.events) || !spec.summary) throw new Error('Profile requires events and summary');
  const ids = new Set();
  for (const [index, event] of spec.events.entries()) {
    const prefix = `events[${index}]`;
    if (!event || typeof event.id !== 'string' || !event.id.trim() || ids.has(event.id)) throw new Error(`${prefix}.id: expected a unique nonempty ID`);
    ids.add(event.id);
    if (typeof event.name !== 'string' || event.timeBasis !== 'measured') throw new Error(`${prefix}: expected a measured named interval`);
    for (const field of ['startMs', 'durationMs', 'endMs']) nonnegative(event[field], `${prefix}.${field}`);
    matches(event.endMs, event.startMs + event.durationMs, `${prefix}.endMs`);
  }
  let busyMs = 0, begin, end;
  for (const event of [...spec.events].sort((a, b) => a.startMs - b.startMs)) {
    if (begin === undefined || event.startMs > end) {
      if (begin !== undefined) busyMs += end - begin;
      begin = event.startMs; end = event.endMs;
    } else end = Math.max(end, event.endMs);
  }
  if (begin !== undefined) busyMs += end - begin;
  const sumDurationMs = spec.events.reduce((total, event) => total + event.durationMs, 0);
  const summary = {count: spec.events.length, spanMs: spec.events.reduce((value, event) => Math.max(value, event.endMs), 0),
    busyMs, sumDurationMs, overlapMs: Math.max(0, sumDurationMs - busyMs)};
  for (const [field, value] of Object.entries(summary)) matches(spec.summary[field], value, `summary.${field}`);
  if (spec.warnings !== undefined && (!Array.isArray(spec.warnings) || spec.warnings.some(warning => typeof warning !== 'string'))) {
    throw new Error('warnings: expected an array of strings');
  }
  return summary;
}

export async function collectExampleFiles(folder) {
  const files = [];
  for (const entry of (await fs.readdir(folder, {withFileTypes: true})).sort((a, b) => a.name.localeCompare(b.name))) {
    if (entry.name.startsWith('.')) continue;
    const filename = path.join(folder, entry.name);
    if (entry.isDirectory()) files.push(...await collectExampleFiles(filename));
    else if (entry.isFile() && path.extname(filename).toLowerCase() === '.json') files.push(filename);
  }
  return files;
}

/** Shared by CLI checks and attachment preparation. */
export async function readExample(filename) {
  const spec = JSON.parse(await fs.readFile(filename, 'utf8'));
  if (spec.kind === 'execution') {
    const hardware = await loadHardware(spec.hardware);
    const plan = compileExecution(spec, hardware);
    if (!viewForPlan(hardware, plan)) throw new Error(`hardware ${hardware.id}: no view covers this execution`);
    return {spec, warnings: [], label: `${plan.id}: valid (${plan.events.length} events; ${plan.timeBasis}; ${hardware.id})`};
  }
  if (spec.kind === 'kernel-profile') {
    const summary = validateKernelProfile(spec);
    return {spec, warnings: spec.warnings ?? [], label: `${spec.source.id ?? path.basename(filename)}: valid (${summary.count} measured intervals)`};
  }
  throw new Error(`kind: unsupported input ${spec.kind}`);
}

export async function verifyWorkflows(specs) {
  const manifests = {};
  for (const [hardware, stages] of [
    ['ascend-a3', ['pregram', 'solve', 'recurrence'].map(stage => 'kda-a3-' + stage)],
    ['ascend-950', ['pregram', 'solve', 'recurrence'].map(stage => 'kda-950-' + stage)],
    ['cuda-sm90', ['kda-cuda-prepare', 'kda-cuda-recurrence']]
  ]) {
    const workflow = stages.map(id => {
      const spec = specs.find(item => item.id === id);
      if (!spec || spec.hardware !== hardware) throw new Error('Missing KDA workflow stage ' + id + ' for ' + hardware);
      return spec;
    });
    const result = executionWorkflowManifest(workflow, await loadHardware(hardware));
    manifests[hardware] = result;
    console.log(hardware + ': ' + result.edges.length + ' verified KDA stage handoffs');
  }
  return manifests;
}

export function executionPickerGroups(specs, workflows) {
  const entries = new Map();
  for (const {id, title, hardware, comparisonGroup, metadata} of specs) {
    if (entries.has(id)) throw new Error('Duplicate execution id ' + id);
    entries.set(id, {id, title, hardware, comparisonGroup, stage: metadata?.stage, scope: metadata?.scope});
  }
  function entry(id) {
    if (!entries.has(id)) throw new Error('Missing execution attachment ' + id);
    return entries.get(id);
  }
  const kda = [
    ['kda-950-full','ascend-950','Ascend 950 · 完整默认流程'],
    ['kda-a3-full','ascend-a3','A3 · 完整默认流程'],
    ['kda-cuda-full','cuda-sm90','CUDA SM90（H200）· Prepare / Recurrence']
  ].map(([id, chip, label]) => {
    const {stages, edges} = workflows[chip];
    const incoming = Object.fromEntries(stages.map(({id}) => [
      id, [...new Set(edges.filter(edge => edge.to === id).map(edge => edge.key.split('.').at(-1)))]
    ]));
    return {id, label, stages: stages.map(({id, outputCount}) => ({...entry(id), outputCount})), incoming};
  });
  return [
    {id:'kda', label:'KDA', variants:kda},
    {id:'add', label:'Vector Add', variants:[
      ['vector-add-double','双缓冲 · 3 × 4 KiB'],
      ['vector-add-small-tiles','小 Tile · 6 × 2 KiB'],
      ['vector-add-single','单缓冲 · 3 × 4 KiB'],
      ['vector-add-inplace','原位复用 · 3 × 4 KiB']
    ].map(([id,label]) => ({...entry(id), label}))},
    {id:'exp', label:'Exp', variants:[{...entry('exp-double'), label:'双缓冲 · Exp'}]},
    {id:'reduce', label:'Reduce Sum', variants:[{...entry('reduce-sum'), label:'按 Tile 求和'}]},
    {id:'data-paths', label:'硬件数据通路', variants:[
      'ascend-950-vf-reuse', 'h200-lsu-vector-add', 'b200-tcgen05-mma', 'b300-tcgen05-mma'
    ].map(id => {
      const spec = entry(id);
      return {...spec, label:spec.title};
    })}
  ];
}

async function main() {
  const args = process.argv.slice(2);
  let failed = false;
  const executions = [];
  for (const hardware of await listHardware()) {
    console.log(`${hardware.id}: hardware valid (${hardware.units.length} units; ${Object.keys(hardware.views).join(', ')})`);
  }
  const files = args.length ? args.map(filename => path.resolve(filename)) : await collectExampleFiles(path.join(directory, 'examples'));
  for (const filename of files) {
    try {
      const result = await readExample(filename);
      if (result.spec.kind === 'execution') executions.push(result.spec);
      for (const warning of result.warnings) console.warn(`${filename}: ${warning}`);
      console.log(result.label);
    } catch (error) {
      console.error(`${filename}: ${error.message}`);
      failed = true;
    }
  }
  if (failed) process.exitCode = 1;
  else {
    const excerpts = await checkSourceEvidence(executions);
    console.log(Object.keys(excerpts.entries).length + ' verified KDA source excerpts');
    if (!args.length) executionPickerGroups(executions, await verifyWorkflows(executions));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await main(); } catch (error) { console.error(error.message); process.exitCode = 1; }
}
