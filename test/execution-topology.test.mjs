import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import test from 'node:test';
import {compile} from './helpers.mjs';

import {deriveExecutionTopology, topologyLinkId} from '../observable/src/components/execution-topology.js';

const load = async name => compile(JSON.parse(await fs.readFile(new URL(`../examples/executions/${name}.json`, import.meta.url), 'utf8')));
const relationships = links => links.map(({resource,from,to,direction}) => [resource,from,to,...(direction ? [direction] : [])]).sort();

test('Add keeps MTE2 and MTE3 on opposing GM/UB paths and Vector on UB read/write paths', async () => {
  const plan = await load('vector-add-double');
  const before = JSON.stringify(plan), topology = deriveExecutionTopology(plan);
  assert.deepEqual(relationships(topology.transfers), [['aiv0-mte2','gm','ub0'],['aiv0-mte3','ub0','gm']]);
  assert.deepEqual(relationships(topology.computes), [['aiv0','aiv0','ub0','write'],['aiv0','ub0','aiv0','read']]);
  assert.deepEqual(topology.controls, []);
  assert.equal(topology.transfers[0].eventIds.length, 24);
  assert.equal(topology.transfers[1].eventIds.length, 12);
  assert.equal(topology.computes.find(link=>link.direction==='read').eventIds.length, 48);
  assert.equal(topology.computes.find(link=>link.direction==='write').eventIds.length, 48);
  for (const link of [...topology.transfers,...topology.computes]) {
    assert.equal(link.id,topologyLinkId(link.resource,link.from,link.to,link.direction));
    assert.equal(new Set(link.eventIds).size,link.eventIds.length);
  }
  assert.equal(JSON.stringify(plan), before);
});

for (const architecture of ['a3','950']) test(`${architecture} KDA derives exactly its selected C/V and GM paths`, async () => {
  const plan = await load(`kda-${architecture}-recurrence`), topology = deriveExecutionTopology(plan);
  const expected = [
    ['aic-mte2','gm','l1'], ['aic-mte1','l1','l0a'], ['aic-mte1','l1','l0b'],
    ...[0,1].flatMap(iv=>[[`aiv${iv}-mte2`,'gm',`ub${iv}`],[`aiv${iv}-mte3`,`ub${iv}`,'gm']]),
    ...(architecture==='950'
      ? [0,1].flatMap(iv=>[[`aiv${iv}-mte3`,`ub${iv}`,'l1']]).concat([['fixpipe','l0c','ub0'],['fixpipe','l0c','ub1']])
      : [['fixpipe','l0c','gm']])
  ];
  assert.deepEqual(relationships(topology.transfers), expected.sort());
  assert.deepEqual(relationships(topology.computes), [
    ['aic','l0a','aic','read'], ['aic','l0b','aic','read'], ['aic','aic','l0c','write'],
    ...[0,1].flatMap(iv=>[[`aiv${iv}`,`ub${iv}`,`aiv${iv}`,'read'],[`aiv${iv}`,`aiv${iv}`,`ub${iv}`,'write']])
  ].sort());
  assert.deepEqual(topology.controls,[...new Set(plan.events.filter(event=>event.kind==='sync'&&event.resource!==undefined).map(event=>event.resource))]);
  const links = [...topology.transfers,...topology.computes];
  const linkedEvents = new Set(links.flatMap(link=>link.eventIds));
  for (const event of plan.events) assert.equal(linkedEvents.has(event.id),event.kind==='transfer'||event.kind==='compute',event.id);
  assert(links.every(link=>link.resource!=='sync'));
});

test('arbitrary IDs and labels preserve graph relationships without architecture or operator branches', async () => {
  const plan = await load('kda-950-solve'), original = deriveExecutionTopology(plan);
  const renamed = structuredClone(plan);
  const memoryId = id => `bank:${id}:arbitrary`, resourceId = id => `unit:${id}:arbitrary`, eventId = id => `action:${id}:arbitrary`;
  for (const memory of renamed.memories) { memory.id=memoryId(memory.id); memory.label='storage'; }
  for (const resource of renamed.resources) { resource.id=resourceId(resource.id); resource.label='engine'; }
  for (const event of renamed.events) {
    event.id=eventId(event.id); event.label='work'; if(event.resource!==undefined)event.resource=resourceId(event.resource);
    for (const ref of [...event.reads,...event.writes]) ref.memory=memoryId(ref.memory);
    event.route={from:'ignored route name',to:'ignored route name',label:'ignored route label'};
  }
  const mapped={
    transfers:original.transfers.map(link=>({id:topologyLinkId(resourceId(link.resource),memoryId(link.from),memoryId(link.to)),resource:resourceId(link.resource),from:memoryId(link.from),to:memoryId(link.to),eventIds:link.eventIds.map(eventId)})),
    computes:original.computes.map(link=>{
      const from=link.direction==='read'?memoryId(link.from):resourceId(link.from),to=link.direction==='read'?resourceId(link.to):memoryId(link.to);
      return {id:topologyLinkId(resourceId(link.resource),from,to,link.direction),resource:resourceId(link.resource),from,to,direction:link.direction,eventIds:link.eventIds.map(eventId)};
    }),
    controls:original.controls.map(resourceId)
  };
  assert.deepEqual(deriveExecutionTopology(renamed),mapped);
});

test('sync and release never invent data paths and unused resources do not invent links', () => {
  const refs=[{memory:'bank',bytes:256}];
  const plan={resources:[{id:'unused',kind:'transfer'},{id:'unused-control',kind:'sync'}],events:[
    {id:'flag',kind:'sync',resource:'control',reads:refs,writes:refs},
    {id:'flag-again',kind:'sync',resource:'control',reads:[],writes:[]},
    {id:'anonymous-flag',kind:'sync',reads:[],writes:[]},
    {id:'release',kind:'release',resource:'release-unit',reads:refs,writes:refs},
    {id:'empty-observation',kind:'compute',resource:'empty-unit',reads:[{memory:'bank',bytes:0}],writes:[]}
  ]};
  assert.deepEqual(deriveExecutionTopology(plan),{transfers:[],computes:[],controls:['control']});
});

test('link IDs preserve direction and cannot collide on delimiter-like resource or memory names', () => {
  assert.notEqual(topologyLinkId('a:b','c','d'),topologyLinkId('a','b:c','d'));
  assert.notEqual(topologyLinkId('v','ub','v','read'),topologyLinkId('v','v','ub','write'));
  assert.deepEqual(JSON.parse(topologyLinkId('m','source','target')),['m','source','target','transfer']);
});
