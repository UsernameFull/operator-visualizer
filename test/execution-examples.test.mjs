import test from 'node:test';
import {compile} from './helpers.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {buildExecutionExample,exampleDefinitions} from '../scripts/build-execution-examples.mjs';
import {compileExecution,sampleExecution} from '../observable/src/components/execution-model.js';

const plans=Object.fromEntries(await Promise.all(exampleDefinitions.map(async({options})=>[options.id,await compile(buildExecutionExample(options))])));
const ubBytes=plan=>plan.metrics.memoryPeaks.ub0.peakAllocatedBytes;
const gmOutputs=plan=>plan.versions.filter(version=>version.slot.startsWith('gm-')&&!version.initial);
function overlapEvents(plan,predicates){
  function walk(index,selected){
    if(index===predicates.length){
      const startMs=Math.max(...selected.map(event=>event.startMs));
      const endMs=Math.min(...selected.map(event=>event.endMs));
      return startMs<endMs?{events:selected,timeMs:(startMs+endMs)/2,startMs,endMs}:null;
    }
    for(const event of plan.events.filter(predicates[index])){const result=walk(index+1,[...selected,event]);if(result)return result;}
    return null;
  }
  return walk(0,[]);
}
const triple=plan=>overlapEvents(plan,[event=>event.id.startsWith('t2-load'),event=>event.id.startsWith('t1-compute'),event=>event.id.startsWith('t0-store')]);

test('all generated execution JSON matches its shared builder and compiles into byte-safe plans',async()=>{
  for(const {filename,options} of exampleDefinitions){
    const source=JSON.parse(await fs.readFile(new URL(`../examples/executions/${filename}`,import.meta.url),'utf8'));
    assert.deepEqual(source,buildExecutionExample(options));
    const plan=await compile(source),last=sampleExecution(plan,plan.durationMs);
    assert.equal(plan.timeBasis,'demo');assert.equal(last.complete,true);
    for(const output of gmOutputs(plan)){
      const slot=last.slotById[output.slot];
      assert.equal(slot.segments.filter(segment=>segment.version===output.id).reduce((sum,segment)=>sum+segment.end-segment.start,0),output.bytes);
    }
    for(const event of plan.events){
      if(event.kind==='transfer'){
        const read=event.reads.reduce((sum,ref)=>sum+ref.bytes,0),write=event.writes.reduce((sum,ref)=>sum+ref.bytes,0);
        assert.ok(read>0&&read<=1024);assert.equal(read,write);
      }
      assert.equal(event.timeBasis,'demo');
      assert.ok(event.evidence.every(item=>item.kind!=='measured'));
    }
  }
});

test('Add uses six independent UB slots to prove legal three-tile load/compute/store overlap',()=>{
  const plan=plans['vector-add-double'];
  assert.equal(ubBytes(plan),24*1024);
  assert.equal(plan.slots.filter(slot=>slot.memory==='ub0').length,6);
  const found=triple(plan);assert.ok(found);
  const sample=sampleExecution(plan,found.timeMs);
  for(const event of found.events)assert.equal(sample.events.find(item=>item.id===event.id).state,'active');
  assert.deepEqual(new Set(found.events.map(event=>event.resource)),new Set(['aiv0-mte2','aiv0','aiv0-mte3']));
  const tile2=plan.events.find(event=>event.id==='t2-load-A-0');
  const release=plan.events.find(event=>event.id==='t0-release-inputs');
  assert.ok(tile2.after.includes(release.id));assert.ok(tile2.startMs>=release.endMs);
  assert.equal(plan.versions.find(version=>version.id==='A-ub-t0').slot,plan.versions.find(version=>version.id==='A-ub-t2').slot);
});

test('teaching checkpoints and comparison groups match their actual schedule and semantics',()=>{
  const specs=Object.fromEntries(exampleDefinitions.map(({options})=>[options.id,buildExecutionExample(options)]));
  const spec=specs['vector-add-double'],plan=plans['vector-add-double'];
  assert.deepEqual(spec.checkpoints.map(item=>item.timeMs),[500,3300,9325]);
  const middle=sampleExecution(plan,spec.checkpoints[1].timeMs);
  assert.deepEqual(new Set(middle.activeEvents.map(event=>event.resource)),new Set(['aiv0-mte2','aiv0','aiv0-mte3']));
  const tail=sampleExecution(plan,spec.checkpoints[2].timeMs);
  assert.equal(tail.activeEvents.length,1);assert.equal(tail.activeEvents[0].resource,'aiv0-mte3');
  assert.equal(spec.comparisonGroup,specs['vector-add-single'].comparisonGroup);
  assert.equal(spec.comparisonGroup,specs['vector-add-inplace'].comparisonGroup);
  assert.equal(spec.comparisonGroup,specs['vector-add-small-tiles'].comparisonGroup);
  assert.notEqual(spec.comparisonGroup,specs['exp-double'].comparisonGroup);
  assert.notEqual(spec.comparisonGroup,specs['reduce-sum'].comparisonGroup);
});

test('smaller Add tiles preserve the same 3072-element algorithm and GM bytes with half the UB allocation',()=>{
  const original=plans['vector-add-double'],small=plans['vector-add-small-tiles'];
  assert.deepEqual(original.tensors.map(tensor=>tensor.shape),[[3072],[3072],[3072]]);
  assert.deepEqual(small.tensors.map(tensor=>tensor.shape),[[3072],[3072],[3072]]);
  assert.deepEqual(plans['exp-double'].tensors.map(tensor=>tensor.shape),[[3072],[3072]]);
  assert.equal(original.metrics.gmReadBytes,small.metrics.gmReadBytes);
  assert.equal(original.metrics.gmWriteBytes,small.metrics.gmWriteBytes);
  assert.equal(small.metrics.gmReadBytes,24576);assert.equal(small.metrics.gmWriteBytes,12288);
  assert.equal(ubBytes(original),24576);assert.equal(ubBytes(small),12288);
  assert.equal(new Set(small.versions.map(version=>version.tile)).size,6);
  assert.ok(small.versions.every(version=>version.bytes===2048&&version.shape.length===1&&version.shape[0]===512));
  assert.ok(original.versions.every(version=>version.bytes===4096&&version.shape.length===1&&version.shape[0]===1024));
  const opts=exampleDefinitions.find(item=>item.options.id==='vector-add-small-tiles').options;
  const spec=buildExecutionExample(opts);assert.match(spec.title,/6×2 KiB/);
  assert.equal(spec.comparisonGroup,buildExecutionExample({id:'default',operator:'add'}).comparisonGroup);
  assert.notEqual(spec.comparisonGroup,buildExecutionExample({id:'longer',operator:'add',tileCount:4}).comparisonGroup);
  const reduce=buildExecutionExample({id:'reduce',operator:'reduce'});
  const reduceSmall=buildExecutionExample({id:'reduce-small',operator:'reduce',tileCount:6,tileBytes:2048});
  assert.deepEqual(reduce.tensors.at(-1).shape,[3]);assert.deepEqual(reduceSmall.tensors.at(-1).shape,[6]);
  assert.notEqual(reduce.comparisonGroup,reduceSmall.comparisonGroup);
});

test('single queues and in-place storage never claim the double-buffer three-tile overlap',()=>{
  const single=plans['vector-add-single'],inplace=plans['vector-add-inplace'];
  assert.equal(ubBytes(single),12*1024);assert.equal(ubBytes(inplace),8*1024);
  assert.equal(triple(single),null);assert.equal(triple(inplace),null);
  assert.ok(single.durationMs>plans['vector-add-double'].durationMs);
  assert.ok(inplace.durationMs>single.durationMs);
  for(let tile=0;tile<3;tile++)assert.equal(inplace.versions.find(version=>version.id===`A-ub-t${tile}`).slot,inplace.versions.find(version=>version.id===`C-ub-t${tile}`).slot);
  const next=inplace.events.find(event=>event.id==='t1-load-A-0');
  assert.ok(next.after.includes('t0-release-output'));
});

test('Add reads two 256-byte operands; Exp uses one input without a fictitious second operand',()=>{
  const add=plans['vector-add-double'],exp=plans['exp-double'];
  const addComputes=add.events.filter(event=>event.kind==='compute'),expComputes=exp.events.filter(event=>event.kind==='compute');
  assert.equal(addComputes.length,48);assert.equal(expComputes.length,48);
  for(const event of addComputes){assert.equal(event.reads.length,2);assert.deepEqual(event.reads.map(ref=>ref.bytes),[256,256]);assert.equal(event.writes[0].bytes,256);}
  for(const event of expComputes){assert.equal(event.reads.length,1);assert.equal(event.reads[0].bytes,256);assert.equal(event.writes[0].bytes,256);assert.ok(!event.evidence.some(item=>item.url?.endsWith('/Add.md')));}
  assert.equal(exp.metrics.gmReadBytes,3*4096);assert.equal(exp.metrics.gmWriteBytes,3*4096);
  assert.equal(add.metrics.gmReadBytes,3*2*4096);assert.equal(add.metrics.gmWriteBytes,3*4096);
});

test('Reduce explicitly consumes 4096 bytes and emits a four-byte scalar and tail transfer',()=>{
  const plan=plans['reduce-sum'];
  assert.equal(ubBytes(plan),8192+64);
  for(const slot of plan.slots.filter(slot=>slot.memory==='ub0'))assert.equal(slot.offsetBytes%32,0);
  for(const slot of plan.slots.filter(slot=>slot.memory==='ub0'&&slot.id.startsWith('ub-S')))assert.equal(slot.bytes,32);
  const computes=plan.events.filter(event=>event.kind==='compute');assert.equal(computes.length,3);
  for(const event of computes){assert.equal(event.reads.reduce((sum,ref)=>sum+ref.bytes,0),4096);assert.equal(event.writes.reduce((sum,ref)=>sum+ref.bytes,0),4);}
  const stores=plan.events.filter(event=>event.id.includes('-store-'));assert.equal(stores.length,3);
  for(const event of stores){assert.equal(event.reads[0].bytes,4);assert.equal(event.writes[0].bytes,4);}
  assert.equal(plan.metrics.gmReadBytes,3*4096);assert.equal(plan.metrics.gmWriteBytes,12);
  for(const version of gmOutputs(plan))assert.deepEqual(version.shape,[1]);
});

test('reservations remain stable through version release and seeking does not change a plan',()=>{
  const plan=plans['vector-add-double'];
  const before=JSON.stringify(plan);
  for(const time of [0,3241,plan.durationMs,100,0]){
    const sample=sampleExecution(plan,time);
    assert.equal(sample.memoryById.ub0.allocatedBytes,24*1024);
    assert.equal(sample.slots.filter(slot=>slot.memory==='ub0').length,6);
  }
  assert.equal(JSON.stringify(plan),before);
  const end=sampleExecution(plan,plan.durationMs);
  assert.equal(end.memoryById.ub0.validBytes,0);
});
