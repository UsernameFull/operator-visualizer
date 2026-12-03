import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {lower} from './cli.mjs';
import {validate,join} from './model.mjs';
import {capture} from './capture.mjs';
const path=p=>fileURLToPath(new URL(p,import.meta.url));
const json=p=>JSON.parse(readFileSync(path(p)));
const result=n=>json('results/'+n+'.json');
import {bufferState} from './replay.mjs';
import {associate} from './cli.mjs';
const options=json('evidence/triton/graph.json');
test('reject malformed, reversed, disconnected and nonexistent hardware paths',()=>{
 const bad=json('verification/bad-route.json'), node=bad.graph.nodes[0];
 assert.throws(()=>validate(bad),/invalid route at n0.paths.AIV0\[0\]/);
 for(const route of [
   {from:'ub0',to:'gm',resource:'aiv0-mte2'},
   {from:'gm',to:'missing',resource:'aiv0-mte2'},
   {from:'gm',to:'ub0',resource:'not-in-catalog'}
 ]){
   node.paths.AIV0=[route]; assert.throws(()=>validate(bad),/unknown directed route/);
 }
 const valid={from:'gm',to:'ub0',resource:'aiv0-mte2'};
 node.paths.AIV0=[valid,valid];assert.throws(()=>validate(bad),/disconnected/);
 node.paths.AIV0={};assert.throws(()=>validate(bad),/invalid n0.paths/);
 delete node.paths;assert.doesNotThrow(()=>validate(bad));
});
test('PTO capture identity comes from DB, graph from selected symbol',()=>{
 const evidence='evidence/pto950/';
 const cfg=json(evidence+'graph.json');
 const wrong=lower('pto-stage',path(evidence+'tadd.pto'),{...cfg,entry:'TADD_f32_32x32'});
 const c=result('pto950-capture'), manifest=json(evidence+'links.json');
 assert.equal(c.timelines[0].kernelEvidence.kernel,'TADD_f32_16x64');
 assert.throws(()=>associate(wrong,c,manifest),/kernel mismatch/);
 const mixed=result('pto950');mixed.graph=wrong.graph;
 assert.throws(()=>validate(mixed),/kernel mismatch/);
 assert.doesNotThrow(()=>join(wrong,c));
 assert.equal(c.timelines[0].records.length-result('pto950').links.filter(l=>l.level==='stage').length,238);
 const forged=result('tilelang');forged.timelines[1].records[4].raw.kernel_name='different';
 assert.throws(()=>validate(forged),/kernel mismatch/);
});
test('byte ranges pending until flag consumption; same slot A then C',()=>{
 const g=result('tilelang').graph;
 const slot=i=>bufferState(g,g.nodes[i]).find(s=>s.start===0 && s.base==='UB/block0');
 assert.equal(slot(0).value,'A');assert.equal(slot(0).readyLine,undefined);
 assert.equal(slot(3).readyLine,25);assert.equal(slot(4).value,'C');
 assert.deepEqual(slot(4).previous,['A@n0']);assert.equal(slot(4).readyLine,undefined);
 assert.equal(slot(6).readyLine,29);assert.equal(slot(6).end,1024);
 const [{from,to,resource}]=g.nodes[0].paths.AIV0;
 assert.deepEqual({from,to,resource},{from:'gm',to:'ub0',resource:'aiv0-mte2'});
});
function graph(file,extra){return lower('hivm',path(file),{...options,sourceDigest:null,...extra}).graph}
for(const language of ['tilelang','triton']){
 test(language+' full tile byte accounting and FP32 adds',()=>{
  const r=result(language);validate(r);
  for(let tile=0;tile<16;tile++){
   const events=r.graph.nodes.filter(n=>n.tile===tile);
   assert.equal(events.filter(n=>n.stage==='load').reduce((s,n)=>s+n.reads[0].size,0),2048);
   assert.equal(events.find(n=>n.stage==='store').writes[0].size,1024);
   const add=events.find(n=>n.stage==='vadd');
   assert.equal(add.fp32Adds,256);
   assert.equal(add.reads[0].start===add.writes[0].start,language==='tilelang');
   assert.ok(events.some(n=>n.stage==='wait_flag' && n.after.some(id=>r.graph.nodes.find(e=>e.id===id).flag===n.flag)));
  }
 });
}
test('Triton loop reuses physical banks on successive iterations',()=>{
 const {nodes}=graph('evidence/triton/graph-sync.mlir',{grid:[16,6,1],blocks:40});
 const adds=nodes.filter(n=>n.block===0&&n.stage==='vadd');
 assert.deepEqual(adds.map(n=>[n.tile,n.reads[0].start]),[[0,0],[40,3072],[80,0]]);
 assert.ok(nodes.filter(n=>n.block===0&&n.tile===80).some(n=>n.after.length>=2));
});
test('native-verified test fixture with 4093 bound pads tail, computes full vector',()=>{
 const {nodes}=graph('evidence/fixture-tail/tail.mlir',{elements:4093});
 const tail=nodes.filter(n=>n.tile===15);
 assert.deepEqual(tail.filter(n=>n.stage==='load').map(n=>n.reads[0].size),[1012,1012]);
 assert.equal(tail.filter(n=>n.stage==='vbrc').length,2);
 assert.equal(tail.find(n=>n.stage==='vadd').fp32Adds,256);
 assert.equal(tail.find(n=>n.stage==='store').writes[0].size,1012);
});
test('located runtime and GM bounds diagnostics',()=>{
 assert.throws(()=>graph('evidence/triton/graph-sync.mlir',{grid:undefined}),/mlir:1:\d+:.*grid/);
 assert.throws(()=>graph('evidence/tilelang/graph-sync.mlir',{elements:4093}),/mlir:\d+:\d+: range/);
});
test('independent PTO frontend builds operand dependencies',()=>{
 const g=result('pto950').graph;
 assert.equal(g.name,'TADD_f32_16x64');
 assert.deepEqual(g.nodes.map(n=>n.stage),['load','load','vadd','store']);
 assert.deepEqual(g.nodes[2].after,['n0','n1']);
 assert.equal(g.source.split('\n')[g.nodes[2].line-1].trim().startsWith('pto.tadd'),true);
});
test('real trace clock, original index, core, source granularity, standalone import',()=>{
 const raw=json('evidence/pto950/trace_core0.json'),r=result('pto950-capture');validate(r);
 assert.equal(r.graph,null);const t=r.timelines[0];assert.equal(t.unit,'us');assert.equal(t.displayTimeUnit,'ns');
 assert.equal(t.records.length,raw.traceEvents.length);
 const add=t.records.find(r=>r.name==='RV_VADD');
 assert.deepEqual(add.raw,raw.traceEvents[add.index]);assert.equal(add.start,add.raw.ts);assert.equal(add.core,0);
 const combined=result('pto950');assert.equal(combined.links.filter(l=>l.level==='stage').length,19);
 assert.ok(t.records.some(r=>!combined.links.some(l=>l.timeline===t.id&&l.index===r.index)));
});
test('real profiler preserves decimal timestamps and kernel-only attribution',()=>{
 const r=result('tilelang');const t=r.timelines.find(t=>t.kind==='msprof'),k=t.records[4];
 assert.equal(k.duration,'6.180');assert.equal(k.start,'1796298079625889.790');assert.equal(k.core,null);
 assert.deepEqual(r.links.filter(l=>l.timeline===t.id).map(l=>l.level),['kernel']);
});
test('refuse build, launch and target mismatch on association',()=>{
 const graph=result('tilelang');graph.timelines=graph.timelines.slice(0,1);graph.links=graph.links.filter(l=>l.timeline==='program');
 for(const key of ['build','target','launch']){
  const c=result('tilelang-capture');c.timelines[0].identity[key]='wrong';
  assert.throws(()=>join(graph,c,[{timeline:'msprof-6',index:4,level:'kernel',basis:'test'}]),new RegExp(key));
 }
});
test('reject changed capture bytes and invalid link endpoints',()=>{
 assert.throws(()=>capture(Buffer.from('{}'),json('evidence/pto950/capture.json')),/SHA-256/);
 const r=result('pto950');r.links[0].index=1e9;assert.throws(()=>validate(r),/endpoint/);
});
test('CLI graph, capture, join, check through separate processes',()=>{
 const cmd=(...args)=>{const p=spawnSync(process.execPath,[path('cli.mjs'),...args],{encoding:'utf8',maxBuffer:5e6});assert.equal(p.status,0,p.stderr);return p.stdout};
 assert.equal(JSON.parse(cmd('graph','--adapter','hivm','--in',path('evidence/tilelang/graph-sync.mlir'),'--config',path('evidence/tilelang/graph.json'))).graph.nodes.length,144);
 assert.equal(JSON.parse(cmd('capture','--in',path('evidence/pto950/trace_core0.json'),'--config',path('evidence/pto950/capture.json'))).timelines[0].records.length,257);
 assert.equal(cmd('check','--in',path('results/pto950.json')).trim(),'OK');
 const bad=spawnSync(process.execPath,[path('cli.mjs'),'join','--base',path('results/triton.json'),'--in',path('results/tilelang-capture.json'),'--map',path('evidence/profiler/links.json')],{encoding:'utf8'});
 assert.equal(bad.status,1);assert.match(bad.stderr,/digest mismatch/);
});

import {timelineView} from './viewer.js';
import {relativeTimeAxis} from './time-axis.mjs';

test('device focus and filtered views retain the full recording origin',()=>{
 const sample=result('tilelang'),timeline=sample.timelines.find(t=>t.kind==='msprof');
 const axis=relativeTimeAxis(timeline.records,timeline.unit);
 for(const filter of ['', 'add']){
   const view=timelineView(timeline,axis,sample.links,filter);
   assert.equal(view.first,4);
   assert.equal(view.focus.lo,axis.byIndex.get(4).start);
   assert.equal(view.focus.hi,axis.byIndex.get(4).end);
   assert.equal(axis.byIndex.get(4).duration,6.180);
   assert.deepEqual(view.all,{lo:0,hi:36044701.02});
 }
});

test('capture-only focus prefers timed activity and metadata remains searchable',()=>{
 const timeline={id:'sim',kind:'npusim',records:[
   {index:98,name:'thread_name',raw:{ph:'M'}},
   {index:2,name:'TICK_START_EVENT',start:0,duration:0},
   {index:21,name:'untimed'},
   {index:4,name:'point',start:2,duration:0},
   {index:32,name:'instruction',start:5,duration:1}
 ]};
 const axis=relativeTimeAxis(timeline.records,'µs');
 const view=timelineView(timeline,axis,[]);
 assert.deepEqual(view.records.map(r=>r.index),[2,21,4,32]);
 assert.equal(view.first,32);
 assert.deepEqual(view.focus,{lo:5,hi:6});
 assert.deepEqual(view.all,{lo:0,hi:6});
 for(const [term,index] of [['untimed',21],['thread_name',98]]){
   const found=timelineView(timeline,axis,[],term);
   assert.equal(found.first,index);
   assert.equal(found.focus,null);
 }
 assert.equal(timelineView(timeline,axis,[],'missing').records.length,0);
});
