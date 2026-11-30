import test from 'node:test';
import {compile} from './helpers.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {sampleExecution} from '../observable/src/components/execution-model.js';
import {analyzeExecution, compareContributions, displayRanges} from '../observable/src/components/execution-analysis.js';

const load = async name => JSON.parse(await fs.readFile(new URL(`../examples/executions/${name}.json`, import.meta.url), 'utf8'));

test('Add comparison accounts for identical GM traffic and different allocations', async () => {
  const a=analyzeExecution(await compile(await load('vector-add-double')));
  const b=analyzeExecution(await compile(await load('vector-add-single')));
  assert.equal(a.gmRead, 3*2*4096);
  assert.equal(a.gmWrite, 3*4096);
  assert.equal(a.allocated, 24576);
  assert.equal(b.allocated, 12288);
  assert.equal(a.repeated, 0);
  const delta=compareContributions(a,b);
  assert.equal(delta.reduce((n,item)=>n+item.gmReadBytes,0),a.gmRead-b.gmRead);
  assert.equal(delta.reduce((n,item)=>n+item.gmWriteBytes,0),a.gmWrite-b.gmWrite);
});

test('repeat counter counts overlapping bytes once per transfer with event attribution', async () => {
  const spec=await load('vector-add-single');
  const first=spec.events.find(event=>event.kind==='transfer');
  spec.events.push({...structuredClone(first),id:'explicit-repeat',label:'repeat first half',after:[spec.events.at(-1).id],
    reads:first.reads.map(ref=>({...ref,bytes:512})),writes:first.writes.map(ref=>({...ref,bytes:512}))});
  // Repeat is written as a fresh destination version: source identity stays the same.
  const original=spec.versions.find(version=>version.id===first.writes[0].version);
  spec.versions.push({...original,id:'repeat-output'});
  spec.events.at(-1).writes[0].version='repeat-output';
  const analysis=analyzeExecution(await compile(spec));
  assert.equal(analysis.repeated,512);
  assert.equal(analysis.events.find(event=>event.id==='explicit-repeat').repeatedBytes,512);
});

test('future aliases never obscure current version; active writes show translucent reservation', () => {
  const slot={segments:[{start:0,end:1024,version:'old'}],pending:[
    {start:0,end:512,version:'next',state:'active'},
    {start:0,end:1024,version:'much-later',state:'pending'},
    {start:1024,end:2048,version:'next',state:'pending'}]};
  assert.deepEqual(displayRanges(slot).map(({start,end,version,displayState,overlay})=>({start,end,version,displayState,overlay:Boolean(overlay)})),[
    {start:0,end:1024,version:'old',displayState:'valid',overlay:false},
    {start:1024,end:2048,version:'next',displayState:'reserved',overlay:false},
    {start:0,end:512,version:'next',displayState:'writing',overlay:true}]);
});

test('seek reconstructs same visible ranges after a later sample', async () => {
  const plan=await compile(await load('vector-add-double'));
  const visible=time=>sampleExecution(plan,time).slots.map(slot=>({id:slot.id,ranges:displayRanges(slot)}));
  const before=visible(3300);
  visible(plan.durationMs);
  assert.deepEqual(visible(3300),before);
});
