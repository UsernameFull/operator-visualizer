import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import test from 'node:test';
import {lower} from './cli.mjs';
import {empty, program, validate} from './model.mjs';
import {bufferState} from './replay.mjs';
import {mlirOwnership} from './mlir-ownership.mjs';
import {pto} from './pto.mjs';

const read = name => JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8'));
const archived = name => read('results/' + name + '.json');
const graphOnly = name => {
  const {graph, hardware} = archived(name);
  return { ...empty(hardware), graph };
};

test('reports a missing GM to UB write even with repaired dependency references', () => {
  const run = graphOnly('tilelang');
  const [load] = run.graph.nodes.splice(0, 1);
  for (const node of run.graph.nodes) node.after = node.after.filter(id => id !== load.id);
  assert.throws(() => validate(run), /uninitialized read ub\/UB\/block0 \[0, 1024\) at .*:26:3 \(n4\)/);
});

test('requires pipeline ordering, write dependencies and flag completion', () => {
  const noDependencies = graphOnly('tilelang');
  for (const node of noDependencies.graph.nodes) node.after = [];
  assert.throws(() => validate(noDependencies), /missing pipeline dependency.*:22:3 \(n1\)/);

  const noWait = graphOnly('tilelang');
  const wait = noWait.graph.nodes.splice(3, 1)[0];
  for (const node of noWait.graph.nodes) node.after = node.after.filter(id => id !== wait.id);
  assert.throws(() => validate(noWait), /unsynchronized read.*:26:3 \(n4\)/);

  const wrongFlag = graphOnly('tilelang');
  wrongFlag.graph.nodes[3].flag = 'PIPE_MTE2/PIPE_V/1';
  assert.throws(() => validate(wrongFlag), /missing set dependency.*:25:3 \(n3\)/);
});

test('rejects a catalog-valid reverse transfer and checks declared segment kind', () => {
  const run = graphOnly('tilelang');
  const [node] = run.graph.nodes;
  node.paths.AIV0 = [{from:'ub0',to:'gm',resource:'aiv0-mte3',kind:'transfer'}];
  assert.throws(() => validate(run), /route does not match load at n0.paths.AIV0 .*:19:3/);
  node.paths.AIV0 = [{from:'gm',to:'ub0',resource:'aiv0-mte2',kind:'read'}];
  assert.throws(() => validate(run), /unknown directed route at n0.paths.AIV0\[0\]/);
});

test('requires known graph hardware without paths while standalone capture may omit its ID', () => {
  const run = graphOnly('tilelang');
  run.hardware = 'unknown-chip';
  for (const node of run.graph.nodes) delete node.paths;
  assert.throws(() => validate(run), /unknown graph hardware: unknown-chip/);
  const capture = archived('tilelang-capture');
  capture.hardware = '';
  assert.doesNotThrow(() => validate(capture));
});

test('keeps the committed TileLang input while its in-place output is pending', () => {
  const {graph} = graphOnly('tilelang');
  const slot = i => bufferState(graph,graph.nodes[i]).find(s => s.space==='ub' && s.start===0);
  assert.equal(slot(0).pending.value,'A');
  assert.equal(slot(0).committed,undefined);
  assert.equal(slot(3).committed.readyLine,25);
  assert.equal(slot(4).committed.value,'A');
  assert.equal(slot(4).pending.value,'C');
  assert.deepEqual(slot(4).previous,['A@n0']);
  assert.equal(slot(6).committed.value,'C');
  assert.equal(slot(6).pending,undefined);
});

test('optional paths preserve write semantics and the replayed TileLang result', () => {
  const run = archived('tilelang');
  const {graph} = run;
  const add = graph.nodes.find(node => node.stage==='vadd');
  const commit = graph.nodes.find(node => node.stage==='wait_flag' && node.flag.startsWith('PIPE_V/PIPE_MTE3/'));
  const [output] = add.writes;
  delete add.paths;
  validate(run);
  const slot = bufferState(graph,commit).find(s => s.space===output.space &&
    s.base===output.base && s.start===output.start && s.end===output.start+output.size);
  assert.equal(slot.committed.writer,add.id);
  assert.equal(slot.committed.value,'C');
  assert.equal(slot.committed.readyLine,29);
  assert.equal(slot.pending,undefined);
  add.writes = [];
  assert.throws(() => validate(run), /missing vadd compute writes at graph-sync\.mlir:26:3 \(n4\)/);
});

test('physical access requirements apply without route projection', () => {
  const mutate = (stage,edit,expected) => {
    const run = graphOnly('tilelang');
    const node = run.graph.nodes.find(node=>node.stage===stage);
    delete node.paths;
    edit(node);
    assert.throws(() => validate(run),expected);
  };
  mutate('load',node=>{node.writes=[]},/missing load transfer reads or writes at .*:19:3/);
  mutate('store',node=>{node.reads=[]},/missing store transfer reads or writes at .*:30:3/);
  mutate('vadd',node=>{node.reads.pop()},/invalid vadd vector reads or writes at .*:26:3/);
  mutate('load',node=>{node.stage='custom-copy'; node.writes=[]},/missing custom-copy transfer reads or writes/);
  mutate('vadd',node=>{node.stage='custom-compute'; node.writes=[]},/missing custom-compute compute writes/);
});

test('physical range capability agrees with the adapter', () => {
  const physical = graphOnly('tilelang');
  physical.graph.capabilities = {physicalRanges:false,representativeRoutes:false};
  for (const node of physical.graph.nodes) {
    delete node.paths;
    node.reads=[];
    node.writes=[];
  }
  assert.throws(() => validate(physical), /invalid physicalRanges for hivm graph graph-sync\.mlir/);
  const logical = graphOnly('pto950');
  validate(logical);
  logical.graph.capabilities.physicalRanges = true;
  assert.throws(() => validate(logical), /invalid physicalRanges for pto-stage graph/);
});

test('accepts zero-byte physical ranges and access-free synchronization', () => {
  const graph = overlaps();
  for (const node of graph.nodes) {
    for (const access of [...node.reads,...node.writes]) access.size=0;
  }
  assert.doesNotThrow(() => program(graph,'ascend-a3'));
  const barrier = graph.nodes.at(-1);
  assert.deepEqual(bufferState(graph,barrier),[]);
  delete barrier.pipe;
  assert.throws(() => program(graph,'ascend-a3'), /missing barrier pipeline at overlap:4:1 \(ready\)/);
});

test('replays Triton banks and the third tile reuses the first bank', () => {
  const input = new URL('evidence/triton/graph-sync.mlir',import.meta.url);
  const opts = read('evidence/triton/graph.json');
  const {graph} = lower('hivm',fileURLToPath(input),{...opts,grid:[16,6,1],blocks:40});
  const adds = graph.nodes.filter(n => n.block===0 && n.stage==='vadd');
  const states = adds.map(node => {
    const [write] = node.writes;
    return bufferState(graph,node).find(s => s.space==='ub' && s.start===write.start);
  });
  assert.equal(states[0].start,states[2].start);
  assert.notEqual(states[0].start,states[1].start);
  assert.equal(states[2].committed.writer,states[0].writer);
  assert.equal(states[2].pending.writer,adds[2].id);
});

function overlaps() {
  const access = (space,start,size) => ({space,base:'same',start,size,limit:32});
  const node = (id,line,stage,pipe,reads,writes,after) => ({id,line,stage,pipe,reads,writes,after});
  return {
    name:'overlap',source:'copy\npatch\nobserved\nread',identity:{build:'b',target:'t',launch:'l'},
    nodes:[
      node('gm',1,'seed',undefined,[],[access('gm',0,16)],[]),
      node('ub',2,'load','PIPE_MTE2',[access('gm',0,16)],[access('ub',0,16)],['gm']),
      node('patch',3,'vbrc','PIPE_MTE2',[],[access('ub',4,8)],['ub']),
      node('ready',4,'barrier','PIPE_ALL',[],[],['patch']),
    ]
  };
}

test('splits partially overwritten intervals and distinguishes the same base in GM and UB', () => {
  const graph = overlaps();
  assert.doesNotThrow(() => program(graph,'ascend-a3'));
  const pending = bufferState(graph,graph.nodes[2]);
  assert.deepEqual(pending.map(s=>[s.space,s.start,s.end,s.writer]),[
    ['gm',0,16,'gm'],['ub',0,4,'ub'],['ub',4,12,'patch'],['ub',12,16,'ub'],
  ]);
  assert.equal(pending[2].pending.writer,'patch');
  assert.equal(pending[2].committed,undefined);
  const committed = bufferState(graph,graph.nodes[3]);
  assert.equal(committed[2].committed.writer,'patch');
  assert.equal(committed[2].pending,undefined);
  assert.equal(committed[3].committed.writer,'ub');
});

test('rejects reuse while a different pipeline still holds an overlapping read', () => {
  const graph = overlaps();
  graph.nodes.push(
    {id:'read',line:4,stage:'inspect',pipe:'PIPE_V',reads:[{space:'ub',base:'same',start:4,size:8,limit:32}],writes:[],after:['ready']},
    {id:'reuse',line:4,stage:'vbrc',pipe:'PIPE_MTE2',reads:[],writes:[{space:'ub',base:'same',start:8,size:8,limit:32}],after:['read','ready']},
  );
  assert.throws(() => program(graph,'ascend-a3'), /unsynchronized reuse after reader.*\(reuse\)/);
});

test('logical PTO stage dependencies still validate without physical addresses or routes', () => {
  const run = graphOnly('pto950');
  run.graph.capabilities = {physicalRanges:false,representativeRoutes:false};
  for (const node of run.graph.nodes) delete node.paths;
  validate(run);
  assert.deepEqual(bufferState(run.graph,run.graph.nodes[2]),[]);
  run.graph.nodes[2].after = ['n0'];
  assert.throws(() => validate(run), /missing logical definition of %b.*:61:5 \(n2\)/);
});

test('validates an AIC transfer to L1 using the catalog lane and actual memory spaces', () => {
  const graph = overlaps();
  const load = graph.nodes[1];
  load.kind = 'transfer';
  load.coreType = 'cube';
  load.writes[0].space = 'l1';
  load.paths = {AIC:[{from:'gm',to:'l1',resource:'aic-mte2',kind:'transfer'}]};
  graph.nodes.length = 2;
  assert.doesNotThrow(() => program(graph,'ascend-a3'));
  assert.equal(bufferState(graph,load).find(s => s.space==='l1').pending.writer,load.id);
});

test('GM entry reads survive a synchronized partial overwrite, including pending old bytes',()=>{
  const graph=overlaps();
  const gm={space:'gm',base:'shared',start:0,size:16,limit:16};
  const node=(id,stage,pipe,reads,writes,after)=>({id,line:1,stage,pipe,reads,writes,after});
  graph.nodes=[
    node('first','inspect','R',[gm],[],[]),
    node('fence','barrier','PIPE_ALL',[],[],['first']),
    node('patch','fill','W',[],[{...gm,start:8,size:8}],['fence']),
    node('flush','barrier','PIPE_ALL',[],[],['patch']),
    node('follow','inspect','R',[gm],[],['flush'])
  ];
  program(graph,'ascend-a3');
  const [original,patch]=bufferState(graph,graph.nodes[2]);
  assert.deepEqual([original.start,original.end,original.committed.entry],[0,8,true]);
  assert.deepEqual([patch.start,patch.end,patch.committed.entry,patch.pending.writer],[8,16,true,'patch']);
  assert.equal(bufferState(graph,graph.nodes[4])[1].committed.writer,'patch');
  graph.nodes.splice(3,1);
  graph.nodes[3].after=['patch'];
  assert.throws(()=>program(graph,'ascend-a3'),/unsynchronized read gm\/shared/);
});

test('PIPE_ALL orders consecutive fences and the first operation on a new pipe',()=>{
  const graph=overlaps();
  graph.nodes.push({id:'again',line:4,stage:'barrier',pipe:'PIPE_ALL',after:['ready'],reads:[],writes:[]},
    {id:'other',line:4,stage:'work',pipe:'NEW',after:['again'],reads:[],writes:[]});
  program(graph,'ascend-a3');
  graph.nodes.at(-1).after=['ready'];
  assert.throws(()=>program(graph,'ascend-a3'),/missing barrier dependency on again/);
  graph.nodes.at(-2).after=['patch'];
  assert.throws(()=>program(graph,'ascend-a3'),/missing barrier dependency on ready/);
});

test('checks instantiated GM and UB allocations independently of an inflated access limit',()=>{
  const file=fileURLToPath(new URL('evidence/triton/graph-sync.mlir',import.meta.url));
  for(const space of ['gm','ub']){
    const run=lower('hivm',file,read('evidence/triton/graph.json'));
    const load=run.graph.nodes.find(n=>n.stage==='load');
    const r=[...load.reads,...load.writes].find(r=>r.space===space);
    const allocation=run.graph.allocations[r.allocation];
    r.start=allocation.start+allocation.size;
    r.limit=r.start+r.size;
    assert.throws(()=>validate(run),/outside allocation at .*block 0/);
  }
  const graph=overlaps(),r=graph.nodes[1].writes[0];
  r.start=196604;r.limit=r.start+r.size;
  assert.throws(()=>program(graph,'ascend-a3'),/invalid range at .*ub\/same \[196604, 196620\)/);
});

test('links retain timeline identity and reject duplicate original indexes',()=>{
  const run=archived('tilelang');
  run.links.push({...run.links[0]});
  assert.throws(()=>validate(run),/duplicate link \["program",0\]/);
});

test('GM entry reads in another logical block do not infer a writer from array order',()=>{
  const graph=overlaps(),gm=graph.nodes[0].writes[0];
  graph.nodes=[{...graph.nodes[0],block:0},{...graph.nodes[0],id:'observe',block:1,
    reads:[gm],writes:[],after:[]}];
  program(graph,'ascend-a3');
  const [slot]=bufferState(graph,graph.nodes[1]);
  assert.deepEqual(slot.committed,{entry:true,value:gm.base});
});

test('shared MLIR ownership bounds declarations, nested regions and quoted multiline PTO entries',()=>{
  const source=['func.func private @decl()', 'func.func private @"a\\22b"(',
    '%arg: i32 {attr = "}"}',') attributes { nested = { note = "{" } } {',
    '  scf.if %cond { // }','  }', '  %a = pto.alloc_tile','  %b = pto.alloc_tile',
    '  pto.tload ins(%a : t) outs(%b : t)','}', 'func.func @other() {', '  return','}'].join('\n');
  const owners=mlirOwnership(source);
  assert.equal(owners.owner(1,1),undefined);
  assert.equal(owners.owner(9,3),'a"b');
  assert.equal(owners.owner(10,1),undefined);
  assert.equal(owners.owner(12,3),'other');
  const graph=pto({bytes:Buffer.from(source),path:'nested.pto',options:{entry:'a"b'}});
  assert.deepEqual(graph.nodes.map(n=>[n.line,n.column]),[[9,3]]);
  graph.identity=overlaps().identity;graph.adapter='pto-stage';
  program(graph,'ascend-a3');
  graph.nodes[0].line=12;
  assert.throws(()=>program(graph,'ascend-a3'),/kernel mismatch.*12:3/);
});
