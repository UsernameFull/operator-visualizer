import test from 'node:test';
import {compile} from './helpers.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {compileExecution,sampleExecution} from '../observable/src/components/execution-model.js';
import {compileFlowPackets,sampleExecutionFlow,EXECUTION_FLOW_CADENCE} from '../observable/src/components/execution-flow.js';
import {deriveExecutionTopology,topologyLinkId} from '../observable/src/components/execution-topology.js';

const load=async name=>compile(JSON.parse(await fs.readFile(new URL(`../examples/executions/${name}.json`,import.meta.url),'utf8')));
const project=(index,event,progress,speedOf)=>sampleExecutionFlow(index,{activeEvents:[{...event,progress}],transfers:event.kind==='transfer'?[{...event,progress}]:[]},speedOf);
const groupedBytes=(groups,direction)=>groups.filter(group=>group.direction===direction).flatMap(group=>group.ranges).reduce((sum,range)=>sum+range.bytes,0);

test('Add shares the UB read route but staggers input colors and retains concurrent MTE traffic',async()=>{
  const plan=await load('vector-add-double'),before=JSON.stringify(plan),index=compileFlowPackets(plan);
  const event=plan.events.find(event=>event.kind==='compute'),groups=index.byEvent[event.id];
  assert.equal(groups.length,2);assert.equal(groups[0].ranges.length,2);
  const inputs=project(index,event,.225);
  assert.equal(inputs.length,2);assert.deepEqual(inputs.map(packet=>packet.tensor),['A','B']);
  assert.notEqual(inputs[0].progress,inputs[1].progress);
  assert(inputs.every(packet=>packet.direction==='read'&&packet.bytes===256&&packet.from==='ub0'&&packet.to==='aiv0'));
  const outputs=project(index,event,.775);
  assert.equal(outputs.length,1);assert.equal(outputs[0].tensor,'C');assert.equal(outputs[0].bytes,256);
  assert.equal(outputs[0].linkId,topologyLinkId('aiv0','aiv0','ub0','write'));
  const stable=sampleExecutionFlow(index,sampleExecution(plan,3300));
  assert.deepEqual(new Set(stable.map(packet=>packet.resource)),new Set(['aiv0-mte2','aiv0','aiv0-mte3']));
  assert.equal(JSON.stringify(plan),before);
});

test('Exp has one input; Reduce consumes four KiB and emits one four-byte output',async()=>{
  const exp=await load('exp-double'),event=exp.events.find(event=>event.kind==='compute'),index=compileFlowPackets(exp);
  assert.equal(project(index,event,.225).length,1);assert.equal(project(index,event,.775).length,1);
  const reduce=await load('reduce-sum'),compute=reduce.events.find(event=>event.kind==='compute'),reduction=compileFlowPackets(reduce);
  assert.equal(groupedBytes(reduction.byEvent[compute.id],'read'),4096);
  assert.equal(groupedBytes(reduction.byEvent[compute.id],'write'),4);
  assert.equal(reduction.byEvent[compute.id].find(group=>group.direction==='read').packetCount,4);
  const scalar=project(reduction,compute,.8);assert.equal(scalar.length,1);assert.equal(scalar[0].bytes,4);
  assert.equal(project(reduction,compute,.5).length,0);
});

for(const architecture of ['a3','950'])test(`${architecture} Cube and Vector packet links follow actual event read/write directions`,async()=>{
  const plan=await load(`kda-${architecture}-solve`),index=compileFlowPackets(plan),topology=deriveExecutionTopology(plan);
  const links=new Set([...topology.transfers,...topology.computes].map(link=>link.id));
  for(const event of plan.events.filter(event=>event.kind==='compute')){
    const groups=index.byEvent[event.id];
    assert.equal(groupedBytes(groups,'read'),event.reads.reduce((sum,ref)=>sum+ref.bytes,0));
    assert.equal(groupedBytes(groups,'write'),event.writes.reduce((sum,ref)=>sum+ref.bytes,0));
    for(const progress of [.225,.775])for(const packet of project(index,event,progress)){
      assert(links.has(packet.linkId));assert(packet.bytes>0&&packet.bytes<=1024);
      assert(packet.progress>=0&&packet.progress<1);
    }
  }
  const cube=plan.events.find(event=>event.resource==='aic'&&event.kind==='compute');
  assert.deepEqual(new Set(project(index,cube,.225).map(packet=>packet.from)),new Set(['l0a','l0b']));
  assert.deepEqual(new Set(project(index,cube,.775).map(packet=>packet.to)),new Set(['l0c']));
});

test('packet trains retain repeated references, exact offsets/tails, bounded concurrency and deterministic seeking',()=>{
  const event={id:'work',kind:'compute',resource:'unit',label:'arbitrary',reads:[
    {version:'x',memory:'bank',offsetBytes:17,bytes:5000},
    {version:'x',memory:'bank',offsetBytes:17,bytes:19}],writes:[{version:'y',memory:'result',offsetBytes:7,bytes:3}]};
  const plan={kind:'execution-plan',versions:[{id:'x',tensor:'input'},{id:'y',tensor:'output'}],events:[event]};
  const index=compileFlowPackets(plan),group=index.byEvent.work.find(group=>group.direction==='read');
  assert.equal(group.packetCount,6);assert.equal(groupedBytes(index.byEvent.work,'read'),5019);
  assert(Object.isFrozen(index.byEvent.work));assert(Object.isFrozen(group.ranges));
  const seen=new Map(),positions=new Map();
  for(let step=0;step<1000;step++){
    const packets=project(index,event,step/1000*.45);
    assert(packets.length<=EXECUTION_FLOW_CADENCE.inFlightPerLink);
    for(const packet of packets){
      assert(packet.progress>=(positions.get(packet.packetIndex)??0));positions.set(packet.packetIndex,packet.progress);
      seen.set(packet.packetIndex,{offset:packet.offsetBytes,bytes:packet.bytes});
    }
  }
  assert.deepEqual([...seen.values()],[{offset:17,bytes:1024},{offset:1041,bytes:1024},{offset:2065,bytes:1024},{offset:3089,bytes:1024},{offset:4113,bytes:904},{offset:17,bytes:19}]);
  assert.equal([...seen.values()].reduce((sum,item)=>sum+item.bytes,0),5019);
  const before=project(index,event,.3);project(index,event,.9);assert.deepEqual(project(index,event,.3),before);
  assert.equal(project(index,event,1).length,0);assert.equal(project(index,event,-1).length,0);
});

test('transfer ref pairing preserves versions, colors, endpoints, exact tails and one-packet positions',()=>{
  const event={id:'copy',kind:'transfer',resource:'mover',label:'copy',reads:[
    {version:'a',memory:'source-a',offsetBytes:4,bytes:700},
    {version:'b',memory:'source-b',offsetBytes:0,bytes:324}],writes:[
    {version:'c',memory:'dest',offsetBytes:8,bytes:1024}]};
  const index=compileFlowPackets({kind:'execution-plan',versions:[{id:'a',tensor:'A'},{id:'b',tensor:'B'},{id:'c',tensor:'C'}],events:[event]});
  const packets=project(index,event,.25);
  assert.deepEqual(packets.map(packet=>({from:packet.from,to:packet.to,tensor:packet.tensor,bytes:packet.bytes,targetOffset:packet.targetOffsetBytes,progress:packet.progress})),[
    {from:'source-a',to:'dest',tensor:'A',bytes:700,targetOffset:8,progress:.25},
    {from:'source-b',to:'dest',tensor:'B',bytes:324,targetOffset:708,progress:.25}]);
  assert.equal(sampleExecutionFlow(index,{activeEvents:[{...event,kind:'sync',progress:.5}],transfers:[]}).length,0);
});
test('a bandwidth speed factor makes packets cross faster and drops arrived ones',async()=>{
  const plan=await load('vector-add-double'),index=compileFlowPackets(plan);
  const event=plan.events.find(item=>item.kind==='transfer'&&item.id.startsWith('t0-load'));
  const base=project(index,event,.3),fast=project(index,event,.3,()=>4);
  assert.ok(base.length>0);
  assert.ok(fast.length<=base.length);
  for(const packet of fast){
    const twin=base.find(item=>item.packetIndex===packet.packetIndex);
    assert.ok(twin);
    assert.ok(packet.progress>=twin.progress);
    assert.ok(packet.progress<1);
  }
  assert.equal(project(index,event,.3,()=>1e6).length,0);
});