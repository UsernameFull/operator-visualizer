import assert from 'node:assert/strict';
import test from 'node:test';
import {compileExecution, sampleExecution, executionMetrics, EXECUTION_LIMITS} from '../observable/src/components/execution-model.js';
import {fixtureHardware, unaryUnits} from './helpers.mjs';

const HW = fixtureHardware('test-unary', unaryUnits);
const run = spec => compileExecution(spec, HW);

function fixture() {
  return {
    version:3,kind:'execution',id:'unary-pipeline',hardware:'test-unary',title:'Unary pipeline',
    tensors:[{id:'X',label:'Input',dtype:'FP32',shape:[256],color:'--blue'},{id:'Y',label:'Result',dtype:'FP32',shape:[256],color:'--green'}],
    slots:[{id:'gx',memory:'gm',offsetBytes:0,bytes:1024},{id:'gy',memory:'gm',offsetBytes:1024,bytes:1024},{id:'ux',memory:'ub',offsetBytes:0,bytes:1024},{id:'uy',memory:'ub',offsetBytes:1024,bytes:1024}],
    versions:[{id:'input',tensor:'X',tile:0,slot:'gx',initial:true},{id:'loaded',tensor:'X',tile:0,slot:'ux'},{id:'result',tensor:'Y',tile:0,slot:'uy'},{id:'output',tensor:'Y',tile:0,slot:'gy'}],
    events:[
      {id:'load',label:'Load tile',kind:'transfer',resource:'mte2',reads:[{version:'input'}],writes:[{version:'loaded'}],durationMs:10,timeBasis:'demo',route:{from:'gm',to:'ub',label:'MTE2'},evidence:[{kind:'assumption',label:'Display timing'}]},
      {id:'exp',label:'Exp',kind:'compute',resource:'vec',after:['load'],reads:[{version:'loaded'}],writes:[{version:'result'}],releases:['loaded'],durationMs:4,timeBasis:'demo'},
      {id:'store',label:'Store tile',kind:'transfer',resource:'mte3',after:['exp'],reads:[{version:'result'}],writes:[{version:'output'}],releases:['result'],durationMs:10,timeBasis:'demo'}
    ]
  };
}

test('execution v3 preserves source metadata, infers bytes, and separates reservation from live bytes',()=>{
  const spec=fixture(),plan=run(spec);
  assert.deepEqual(plan.events.map(event=>[event.id,event.startMs,event.endMs]),[['load',0,10],['exp',10,14],['store',14,24]]);
  assert.equal(plan.versions[0].bytes,1024);
  assert.equal(plan.versions[0].color,'--blue');
  assert.deepEqual(plan.events[0].route,{from:'gm',to:'ub',label:'MTE2'});
  assert.equal(plan.events[0].evidence[0].label,'Display timing');
  assert(Object.isFrozen(plan.events[0].reads[0]));
  spec.events[0].durationMs=100;
  assert.equal(plan.durationMs,24);
  const start=sampleExecution(plan,0);
  assert.equal(start.memoryById.ub.allocatedBytes,2048);
  assert.equal(start.memoryById.ub.validBytes,0);
  assert.equal(start.slotById.ux.writing,true);
  const calculated=sampleExecution(plan,14);
  assert.equal(calculated.slotById.ux.validBytes,0);
  assert.equal(calculated.slotById.uy.validBytes,1024);
  assert.equal(calculated.slotById.uy.reading,true);
  const done=sampleExecution(plan,24);
  assert.equal(done.complete,true);
  assert.equal(done.memoryById.ub.allocatedBytes,2048);
  assert.equal(done.memoryById.ub.validBytes,0);
  assert.equal(done.memoryById.gm.validBytes,2048);
});

test('sampling has exact boundaries, progress and wait reasons and deterministically rewinds',()=>{
  const plan=run(fixture());
  const sample=sampleExecution(plan,5);
  assert.equal(sample.transfers[0].progress,0.5);
  assert.deepEqual(sample.events[1].waitReasons,[{kind:'dependency',id:'load',label:'Load tile'}]);
  assert.equal(sample.slotById.ux.validBytes,0);
  assert.equal(sample.slotById.ux.pending[0].progress,0.5);
  assert.equal(sampleExecution(plan,10).slotById.ux.validBytes,1024);
  assert.deepEqual(sampleExecution(plan,5),sample);
  assert.equal(sampleExecution(plan,-5).timeMs,0);
  assert.equal(sampleExecution(plan,1000).timeMs,24);
  assert.throws(()=>sampleExecution(plan,NaN),/timeMs/);
});

test('exclusive resources serialize independent events while different resources overlap',()=>{
  const spec=fixture();
  spec.events=[
    {id:'a',kind:'sync',durationMs:10,resource:'queue'},
    {id:'b',kind:'sync',durationMs:5,resource:'queue'},
    {id:'c',kind:'sync',durationMs:20,resource:'other'}
  ];
  const plan=run(spec);
  assert.deepEqual(plan.events.map(event=>[event.startMs,event.endMs]),[[0,10],[10,15],[0,20]]);
  assert.deepEqual(sampleExecution(plan,5).events[1].waitReasons,[{kind:'resource',id:'a',label:'a',resource:'queue'}]);
  assert.equal(sampleExecution(plan,5).activeEvents.length,2);
});

test('stable topological order supports forward references and zero duration barriers',()=>{
  const spec=fixture();
  spec.events=[{id:'last',kind:'sync',after:['barrier'],durationMs:0},{id:'barrier',kind:'sync',after:['load'],durationMs:0},spec.events[0]];
  const plan=run(spec);
  assert.equal(plan.events[0].startMs,10);
  assert.equal(sampleExecution(plan,10).complete,true);
  assert.equal(sampleExecution(plan,10).slotById.ux.validBytes,1024);
});

test('partial writes become ready by byte range and tail data retains its exact shape',()=>{
  const spec=fixture();
  spec.events=[{...spec.events[0],reads:[{version:'input',bytes:300}],writes:[{version:'loaded',bytes:300}]},
    {id:'tail',kind:'compute',resource:'vec',after:['load'],reads:[{version:'loaded',offsetBytes:256,bytes:44}],writes:[{version:'result',offsetBytes:256,bytes:44}],durationMs:2}];
  const plan=run(spec),sample=sampleExecution(plan,11);
  assert.equal(sample.slotById.ux.validBytes,300);
  assert.deepEqual(sample.slotById.ux.segments.map(item=>[item.start,item.end,item.shape]),[[0,300,[256]]]);
  assert.equal(sample.slotById.uy.pending[0].end-sample.slotById.uy.pending[0].start,44);
  const invalid=structuredClone(spec);
  invalid.events[1].reads[0].bytes=45;
  assert.throws(()=>run(invalid),error=>error.code==='readiness'&&error.path==='events[1].reads[0]');
});

test('Reduce supports many input bytes and a scalar output without binary-operation assumptions',()=>{
  const spec=fixture();
  spec.tensors[0].shape=[1024];spec.tensors[1].shape=[];
  spec.slots[0].bytes=4096;spec.slots[1].offsetBytes=4096;spec.slots[1].bytes=4;
  spec.slots[2].bytes=4096;spec.slots[3].offsetBytes=4096;spec.slots[3].bytes=4;
  spec.events=Array.from({length:4},(_,i)=>({...spec.events[0],id:`load${i}`,reads:[{version:'input',offsetBytes:i*1024,bytes:1024}],writes:[{version:'loaded',offsetBytes:i*1024,bytes:1024}]}));
  spec.events.push({id:'reduce',kind:'compute',resource:'vec',after:['load3'],reads:[{version:'loaded'}],writes:[{version:'result'}],durationMs:4});
  const plan=run(spec);
  assert.equal(plan.events.at(-1).reads[0].bytes,4096);
  assert.equal(plan.events.at(-1).writes[0].bytes,4);
  assert.equal(sampleExecution(plan,plan.durationMs).slotById.uy.validBytes,4);
  assert.equal(executionMetrics(plan).gmReadBytes,4096);
});

test('in-place range replacement permits later disjoint reads and release of overwritten aliases',()=>{
  const spec=fixture();
  spec.versions.find(v=>v.id==='result').slot='ux';
  spec.events=[spec.events[0],...Array.from({length:4},(_,i)=>({id:`q${i}`,kind:'compute',resource:'vec',after:[i?`q${i-1}`:'load'],reads:[{version:'loaded',offsetBytes:i*256,bytes:256}],writes:[{version:'result',offsetBytes:i*256,bytes:256}],...(i===3?{releases:['loaded']}:{}),durationMs:1}))];
  const plan=run(spec);
  const midway=sampleExecution(plan,12);
  assert.equal(midway.slotById.ux.validBytes,1024);
  assert.deepEqual(midway.slotById.ux.segments.map(item=>[item.start,item.end,item.version]),[[0,512,'result'],[512,1024,'loaded']]);
  const final=sampleExecution(plan,14);
  assert.deepEqual(final.slotById.ux.segments.map(item=>[item.start,item.end,item.version]),[[0,1024,'result']]);
  assert.equal(final.slotById.ux.reusable,true);
});

test('overwriting a still-needed version fails at its future read with a source path',()=>{
  const spec=fixture();spec.versions.find(v=>v.id==='result').slot='ux';
  spec.events=[spec.events[0],spec.events[1],{id:'late-read',kind:'compute',resource:'vec',after:['exp'],reads:[{version:'loaded'}],durationMs:1}];
  assert.throws(()=>run(spec),error=>error.code==='readiness'&&error.path==='events[2].reads[0]'&&/overwritten/.test(error.message));
});

test('concurrent writes and read/write collisions are rejected even on different resources',()=>{
  const spec=fixture();
  spec.events=[spec.events[0],{id:'reader',kind:'compute',resource:'vec',after:['load'],reads:[{version:'loaded'}],durationMs:10},{id:'writer',kind:'compute',resource:'second',after:['load'],writes:[{version:'loaded'}],durationMs:5}];
  assert.throws(()=>run(spec),error=>error.code==='hazard'&&/reader/.test(error.message));
  const release=fixture();
  release.events=[release.events[0],{id:'reader',kind:'compute',resource:'vec',after:['load'],reads:[{version:'loaded'}],durationMs:10},{id:'free',kind:'release',after:['load'],releases:['loaded'],durationMs:1}];
  assert.throws(()=>run(release),error=>error.code==='hazard'&&/Release/.test(error.message));
});

test('future consumers protect current data while fixed reservations can be reused after final use',()=>{
  const plan=run(fixture());
  const atLoad=sampleExecution(plan,0);
  assert.equal(atLoad.slotById.gx.reusable,false);
  assert.deepEqual(atLoad.slotById.gx.protectedBy,['load']);
  assert.equal(atLoad.slotById.gy.reusable,true);
  assert.equal(atLoad.slotById.gy.state,'reserved','empty space with a future write is reserved even when current data may be replaced');
  const beforeStore=sampleExecution(plan,13);
  assert.equal(beforeStore.slotById.ux.reading,true);
  const done=sampleExecution(plan,24);
  assert.equal(done.slotById.gx.reusable,true);
  assert.equal(done.slotById.gx.allocatedBytes,1024);
  assert.equal(done.slotById.ux.state,'reusable','no valid data or future writes remain after release');
});

test('releases cannot race active writers or revive a version in later writes',()=>{
  const racing=fixture();
  racing.events=[racing.events[0],{id:'early-free',kind:'release',releases:['loaded'],durationMs:1}];
  assert.throws(()=>run(racing),error=>error.code==='hazard'&&/accessor load/.test(error.message));
  const revived=fixture();
  revived.events=[revived.events[0],{id:'free',kind:'release',after:['load'],releases:['loaded'],durationMs:0},{id:'revive',kind:'compute',resource:'vec',after:['free'],writes:[{version:'loaded'}],durationMs:1}];
  assert.throws(()=>run(revived),error=>error.code==='lifetime'&&error.path==='events[2].writes[0]');
});

test('metrics attribute GM traffic to explicit transfers and distinguish peak live from reserved',()=>{
  const plan=run(fixture()),metrics=executionMetrics(plan);
  assert.equal(metrics.gmReadBytes,1024);assert.equal(metrics.gmWriteBytes,1024);
  assert.equal(metrics.transferBytes,2048);assert.equal(metrics.transferEvents,2);
  assert.equal(metrics.memoryPeaks.ub.peakLiveBytes,1024);
  assert.equal(metrics.memoryPeaks.ub.peakAllocatedBytes,2048);
  assert.equal(metrics.transfers[0].event,'load');
  assert.equal(metrics.transfers[0].evidence[0].kind,'assumption');
  assert(Object.isFrozen(metrics));
});

test('invalid references, cycles, bounds, capacities and conservation produce located errors',()=>{
  for(const [change,path] of [
    [spec=>spec.events[0].reads[0].version='absent','events[0].reads[0].version'],
    [spec=>spec.events[0].after=['store'],'events[0].after'],
    [spec=>{spec.events[0].reads[0].offsetBytes=1;spec.events[0].reads[0].bytes=1024;},'events[0].reads[0].bytes'],
    [spec=>spec.slots[2].offsetBytes=192*1024,'slots[2].bytes'],
    [spec=>spec.slots[3].offsetBytes=0,'slots[3].offsetBytes'],
    [spec=>spec.events[0].writes[0].bytes=512,'events[0]'],
    [spec=>spec.events[0].resource='vec','events[0].resource'],
    [spec=>spec.tensors[0].bytes=3,'tensors[0].bytes'],
    [spec=>spec.events[0].timeBasis='cycles','events[0].timeBasis']
  ]) {const spec=fixture();change(spec);assert.throws(()=>run(spec),error=>error.path===path, path);}
});

test('unready reads, released reads and overlapping initial aliases are rejected',()=>{
  const missing=fixture();missing.events[1].after=[];
  assert.throws(()=>run(missing),error=>error.code==='readiness');
  const released=fixture();released.events[0].releases=['loaded'];
  assert.throws(()=>run(released),error=>error.code==='readiness');
  const overlap=fixture();overlap.versions[1].slot='gx';overlap.versions[1].initial=true;
  assert.throws(()=>run(overlap),error=>error.path==='versions[1].initial');
});

test('large plans are bounded before scheduling and executable or cyclic input is rejected',()=>{
  const oversized=fixture();oversized.events=Array(EXECUTION_LIMITS.events+1).fill({id:'x'});
  assert.throws(()=>run(oversized),error=>error.path==='events'&&error.code==='limit');
  const cyclic=fixture();cyclic.loop=cyclic;
  assert.throws(()=>run(cyclic),/Cyclic/);
  const accessor=fixture();Object.defineProperty(accessor,'trap',{enumerable:true,get(){throw new Error('must not run');}});
  assert.throws(()=>run(accessor),/Accessors/);
});
