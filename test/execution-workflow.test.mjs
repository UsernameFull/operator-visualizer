import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';
import {sampleExecution} from '../observable/src/components/execution-model.js';
import {compile, fixtureHardware, hardware} from './helpers.mjs';

const HW=fixtureHardware('test-workflow',[
  {id:'gm',kind:'memory',label:'GM',offchip:true,cellBytes:4},
  {id:'ub',kind:'memory',label:'UB',capacityBytes:64,cellBytes:4},
  {id:'vec',kind:'compute',label:'Vector'}
]);

function fixture() {
  const base={version:3,kind:'execution',hardware:'test-workflow',title:'Workflow fixture',tensors:[{id:'x',dtype:'BF16',shape:[2],bytes:4}],slots:[{id:'g',memory:'gm',offsetBytes:0,bytes:4}]};
  return [
    {...structuredClone(base),id:'producer',versions:[{id:'out',tensor:'x',slot:'g'}],events:[{id:'write',kind:'compute',resource:'vec',durationMs:1,timeBasis:'demo',writes:[{version:'out'}]}],metadata:{stage:'pregram',boundary:{inputs:[],outputs:[{key:'X',version:'out'}]}}},
    {...structuredClone(base),id:'consumer',versions:[{id:'in',tensor:'x',slot:'g',initial:true}],events:[],metadata:{stage:'solve',boundary:{inputs:[{key:'X',version:'in'}],outputs:[]}}}
  ];
}

test('workflow validates producers, external constants, dtype, shapes and unique ports',()=>{
  assert.equal(executionWorkflowManifest(fixture(),HW).edges.length,1);
  for(const [change,pattern] of [
    [s=>{s[1].metadata.boundary.inputs[0].key='missing';},/no producer/],
    [s=>{s[1].versions[0].initial=false;},/not initially/],
    [s=>{s[1].tensors[0].dtype='FP32';},/dtype/],
    [s=>{s[1].tensors[0].shape=[1,2];},/shape/],
    [s=>{s[1].tensors[0].bytes=8;},/bytes/],
    [s=>{s[1].metadata.boundary.inputs.push({...s[1].metadata.boundary.inputs[0]});},/duplicate input/],
    [s=>{s[0].metadata.boundary.outputs.push({...s[0].metadata.boundary.outputs[0]});},/duplicate output/],
    [s=>{s[0].events=[];},/unwritten/],
    [s=>{s[1].slots[0].memory='ub';},/GM version/]
  ]) {const stages=fixture();change(stages);assert.throws(()=>executionWorkflowManifest(stages,HW),pattern);}
  const external=fixture();external[1].metadata.boundary.inputs[0]={key:'eye',version:'in',external:true};
  assert.equal(executionWorkflowManifest(external,HW).edges.length,0);
});

test('workflow rejects partial, released and overwritten GM outputs',()=>{
  const partial=fixture();partial[0].events[0].writes[0].bytes=2;
  assert.throws(()=>executionWorkflowManifest(partial,HW),/not fully available/);
  const released=fixture();released[0].events.push({id:'release',kind:'release',after:['write'],releases:['out'],durationMs:0});
  assert.throws(()=>executionWorkflowManifest(released,HW),/not fully available/);
  const overwritten=fixture();overwritten[0].versions.push({id:'alias',tensor:'x',slot:'g'});
  overwritten[0].events.push({id:'overwrite',kind:'compute',resource:'vec',after:['write'],writes:[{version:'alias'}],durationMs:1,timeBasis:'demo'});
  assert.throws(()=>executionWorkflowManifest(overwritten,HW),/not fully available/);
});

for(const arch of ['a3','950'])test(`${arch} complete workflow has ready byte-exact handoffs and final outputs`,async()=>{
  const stages=await Promise.all(['pregram','solve','recurrence'].map(async stage=>JSON.parse(await fs.readFile(new URL(`../examples/executions/kda-${arch}-${stage}.json`,import.meta.url),'utf8'))));
  const manifest=executionWorkflowManifest(stages,await hardware(arch==='950'?'ascend-950':'ascend-a3'));
  assert.deepEqual(manifest.stages.map(s=>s.stage),['pregram','solve','recurrence']);
  assert.equal(stages[0].metadata.boundary.outputs.length,28);
  assert.equal(stages[1].metadata.boundary.outputs.length,8);
  assert.equal(manifest.edges.length,36); // 12 Pre→Solve + 16 Pre→K2 + 8 Solve→K2.
  for(const spec of stages){
    const plan=await compile(spec),done=sampleExecution(plan,plan.durationMs);
    for(const port of spec.metadata.boundary.outputs){
      const v=plan.versions.find(v=>v.id===port.version);
      const bytes=done.slotById[v.slot].segments.filter(s=>s.version===v.id).reduce((n,s)=>n+s.end-s.start,0);
      assert.equal(bytes,v.bytes,`${spec.id}: ${port.key} must remain fully ready for handoff`);
    }
  }
  assert.equal(stages[2].metadata.boundary.outputs.length,12);
});
