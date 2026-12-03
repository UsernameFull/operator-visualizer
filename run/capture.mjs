import {empty,validate} from './model.mjs';
import {sha} from './hivm.mjs';
import {instructionPC, npusimInstructionKey} from './correlation.mjs';
import {clockDecimal, validateRecordTime} from './time-axis.mjs';
import {spawnSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';

function csvRows(input){
  const rows=[];let row=[],value='',quoted=false;
  for(let i=0;i<input.length;i++){
    const c=input[i];
    if(c==='"'){
      if(quoted && input[i+1]==='"'){value+='"';i++}else quoted=!quoted;
    }else if(!quoted && (c===','||c==='\n')){
      row.push(value.replace(/\r$/,''));value='';if(c==='\n'){rows.push(row);row=[]}
    }else value+=c;
  }
  if(quoted)throw Error('unterminated quoted CSV field');
  if(value||row.length)rows.push([...row,value.replace(/\r$/,'')]);
  return rows;
}

function csvRecords(bytes, fields) {
  const [header = [], ...rows] = csvRows(bytes.toString('utf8').replace(/^\uFEFF/,''));
  if (new Set(header).size !== header.length) throw Error('duplicate profiler column');
  for (const field of fields) if (!header.includes(field)) throw Error('missing profiler column ' + field);
  return rows.map((row, index) => {
    if (row.length !== header.length) throw Error('invalid CSV row ' + (index + 2));
    return Object.fromEntries(header.map((field, column) => [field, row[column]]));
  });
}

function verifiedFile(configPath, descriptor, label) {
  const bytes = readFileSync(resolve(dirname(configPath), descriptor.file));
  if (sha(bytes) !== descriptor.sha256) throw Error(label + ' SHA-256 mismatch');
  return bytes;
}

function verifiedBinding(meta, configPath) {
  const declared = meta.binding;
  if (!configPath || !declared) return null;
  const {session, captureDigest, target, entry, build, launches} = declared;
  if (![session, target, entry, meta.identity?.launch].every(value => typeof value === 'string' && value.trim()) ||
      !build?.file || !Array.isArray(launches)) return null;
  if (captureDigest !== meta.sha256 || target !== meta.identity.target || build.sha256 !== meta.identity.build) {
    throw Error('capture launch identity mismatch');
  }
  verifiedFile(configPath, build, 'launch build');
  return {session, captureDigest, target, entry, build: build.sha256, launch: meta.identity.launch};
}

function attachProfilerLaunches(timeline, declared, binding, configPath) {
  if (!binding || !declared.summary?.file) return;
  const summary = csvRecords(verifiedFile(configPath, declared.summary, 'profiler summary'),
    ['Device_id', 'Stream ID', 'Task ID', 'Op Name', 'Task Start Time(us)', 'Task Duration(us)']);
  const usedRecords = new Set();
  const usedSummaries = new Set();
  const launches = [];
  for (const point of declared.launches) {
    const {index, device, stream, task, summaryIndex} = point;
    if (![index, device, stream, task, summaryIndex].every(value => Number.isSafeInteger(value) && value >= 0)) continue;
    const record = timeline.records[index];
    const peer = summary[summaryIndex];
    if (!record || !peer || record.raw.kernel_name !== binding.entry || peer['Op Name'] !== binding.entry) continue;
    const raw = record.raw;
    if (raw.Device_id.trim() !== String(device) || peer.Device_id.trim() !== String(device) ||
        raw.stream_id.trim() !== String(stream) || peer['Stream ID'].trim() !== String(stream) ||
        raw.task_id.trim() !== String(task) || peer['Task ID'].trim() !== String(task) ||
        record.start !== peer['Task Start Time(us)'].trim() || record.duration !== peer['Task Duration(us)'].trim()) continue;
    if (usedRecords.has(index) || usedSummaries.has(summaryIndex)) throw Error('duplicate profiler launch binding');
    usedRecords.add(index);
    usedSummaries.add(summaryIndex);
    const coordinates = {device, stream, task, summaryIndex, start: record.start, duration: record.duration};
    launches.push({index, ...coordinates});
    record.launch = {session: binding.session, captureDigest: binding.captureDigest, recordIndex: index, ...coordinates};
  }
  if (launches.length) timeline.launchBinding = {...binding, summaryDigest: declared.summary.sha256, launches};
}

function simulatorTokens(input) {
  // Retain the decimal token alongside the legacy numeric value in parsed trace records.
  const tokens = /("(?:[^"\\]|\\.)*")(\s*:\s*)(-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)|"(?:[^"\\]|\\.)*"/g;
  return JSON.parse(input.replace(tokens, (token, key, separator, value) => {
    if (key && ['ts', 'dur', 'pc'].includes(JSON.parse(key))) return key + separator + JSON.stringify(value);
    return token;
  })).traceEvents;
}

function attachSimulatorLaunches(timeline, declared, binding, core, instructions) {
  const kernel = timeline.kernelEvidence;
  if (!binding || !kernel || kernel.kernel !== binding.entry || !kernel.cores.includes(core) ||
      !Number.isSafeInteger(kernel.launchId) || kernel.launchId < 0 ||
      !declared.launches.some(point => point.launchId === kernel.launchId && point.core === core)) return;
  const matches = new Map();
  for (const {core: instructionCore, id, name, pc, tick, durationTicks} of instructions) {
    if (instructionCore !== core) continue;
    const address = instructionPC(pc);
    if (address == null || ![tick, durationTicks].every(Number.isSafeInteger)) continue;
    const key = JSON.stringify([name, address, tick, durationTicks]);
    matches.set(key, matches.has(key) ? null : id);
  }
  const candidates = new Map();
  for (const record of timeline.records) {
    const raw = record.raw;
    if ([raw, raw.args].some(point => (point?.launch_id != null && point.launch_id !== kernel.launchId) ||
      (point?.core_id != null && point.core_id !== core) || (point?.kernel_name != null && point.kernel_name !== binding.entry))) continue;
    const instructionKey = npusimInstructionKey(raw, kernel.frequencyGHz, record.startExact, record.durationExact);
    if (matches.get(instructionKey)) candidates.set(instructionKey, candidates.has(instructionKey) ? null : record);
  }
  const instructionsByIndex = {};
  for (const [instructionKey, record] of candidates) {
    if (!record) continue;
    const instructionId = matches.get(instructionKey);
    instructionsByIndex[record.index] = {instructionId, instructionKey, start: record.startExact, duration: record.durationExact};
    record.launch = {session: binding.session, captureDigest: binding.captureDigest, recordIndex: record.index,
      launchId: kernel.launchId, core, instructionId, instructionKey};
  }
  if (Object.keys(instructionsByIndex).length) timeline.launchBinding = {...binding, databaseDigest: kernel.databaseDigest,
    launches: [{launchId: kernel.launchId, core}], instructionsByIndex};
}

export function capture(bytes,meta,configPath){
  const {kind,identity,hardware,id,core}=meta;
  if(sha(bytes)!==meta.sha256)throw Error('capture SHA-256 mismatch');
  const binding = verifiedBinding(meta, configPath);
  const run=empty(hardware),t={id,kind,identity,unit:'us',sourceDigest:meta.sha256,records:[]};
  if(kind==='npusim'){
    const input = bytes.toString('utf8');
    const raw=JSON.parse(input), exact=simulatorTokens(input), names=new Map();
    let instructions = [];
    for(const r of raw.traceEvents)if(r.ph==='M' && r.name==='process_name')names.set(r.pid,r.args.name);
    if(meta.database && configPath){
      const path=resolve(dirname(configPath),meta.database.file);
      const args = [fileURLToPath(new URL('./kernel-info.py',import.meta.url)), path, meta.database.sha256];
      if (binding) args.push('--instructions');
      const proc=spawnSync(process.env.PYTHON || (process.platform==='win32'?'python':'python3'),args,{encoding:'utf8',maxBuffer:64*1024*1024});
      if(proc.status!==0)throw Error(proc.error?.message||proc.stderr);
      const {instructions: extracted = [], ...kernelEvidence} = JSON.parse(proc.stdout);
      t.kernelEvidence={...kernelEvidence,traceDigest:t.sourceDigest};
      instructions = extracted;
    }
    t.displayTimeUnit=raw.displayTimeUnit;
    t.records=raw.traceEvents.map((r,index)=>({index,name:r.name,start:r.ts??null,duration:r.dur??null,
      ...(r.ts != null && {startExact:exact[index].ts}), ...(r.dur != null && {durationExact:exact[index].dur}),
      lane:names.get(r.pid)??String(r.pid),core:core??null,level:r.ph==='X'?'instruction':'record',raw:r}));
    for (const record of t.records) {
      validateRecordTime(t, record);
      const pc = record.raw.args?.pc;
      if (typeof pc === 'number') {
        // Even a fractional JSON token can round to a safe-looking integer.
        const token = exact[record.index].args.pc;
        let integer = false;
        if (instructionPC(pc) != null) {
          const {coefficient, exponent} = clockDecimal(token);
          integer = coefficient * 10n ** BigInt(Math.max(0, exponent)) ===
            BigInt(pc) * 10n ** BigInt(Math.max(0, -exponent));
        }
        if (!integer) throw Error(t.id + '[' + record.index + '] unsafe numeric PC; supply an exact integer string');
      }
    }
    attachSimulatorLaunches(t, meta.binding, binding, core, instructions);
  }else if(kind==='msprof'){
    const rows=csvRecords(bytes,['Device_id','kernel_name','task_time(us)','task_start(us)','task_stop(us)','kernel_type','task_id','stream_id']);
    t.records=rows.map((raw,index)=>({index,name:raw.kernel_name==='N/A'?raw.kernel_type:raw.kernel_name,
      start:raw['task_start(us)'].trim(),duration:raw['task_time(us)'].trim(),lane:raw.kernel_type,core:null,
      device:raw.Device_id,level:raw.kernel_name==='N/A'?'record':'kernel',raw}));
    for (const record of t.records) validateRecordTime(t, record);
    attachProfilerLaunches(t, meta.binding, binding, configPath);
  }else throw Error('unknown capture adapter '+kind);
  run.timelines.push(t);return validate(run);
}

