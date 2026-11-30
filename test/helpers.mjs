/** Shared test helpers: the hardware document is the only source of units. */
import fs from 'node:fs/promises';
import {compileHardware} from '../observable/src/components/hardware-model.js';
import {compileExecution} from '../observable/src/components/execution-model.js';

const cache = new Map();

export async function hardware(id='ascend-a3') {
  if (!cache.has(id)) {
    cache.set(id, compileHardware(JSON.parse(await fs.readFile(new URL(`../hardware/${id}.json`, import.meta.url), 'utf8'))));
  }
  return cache.get(id);
}

export async function compile(spec) {
  return compileExecution(spec, await hardware(spec.hardware));
}

/** Minimal hardware document for synthetic scheduling fixtures. */
export function fixtureHardware(id='test-unary', units=[], views={test:{label:'Test'}}) {
  return compileHardware({version:1, kind:'hardware', id, label:'Test', units, views});
}

export const unaryUnits = [
  {id:'gm', kind:'memory', label:'GM', offchip:true, cellBytes:8192},
  {id:'ub', kind:'memory', label:'UB', capacityBytes:192*1024, cellBytes:1024},
  {id:'mte2', kind:'transfer', label:'MTE2'},
  {id:'vec', kind:'compute', label:'Vector'},
  {id:'mte3', kind:'transfer', label:'MTE3'},
  {id:'second', kind:'compute', label:'Second'},
  {id:'queue', kind:'sync', label:'Q'},
  {id:'other', kind:'sync', label:'Other'}
];