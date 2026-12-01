import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import test from 'node:test';
import {compileHardware, linkSpeedMap, selectView, viewForPlan} from '../observable/src/components/hardware-model.js';
import {deriveExecutionTopology, topologyLinkId} from '../observable/src/components/execution-topology.js';
import {fitExecutionHardwareView} from '../observable/src/components/execution-layout.js';
import {capacityGrid} from '../observable/src/components/execution-memory-grid.js';
import {compile, hardware} from './helpers.mjs';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {listHardwareIds} from '../scripts/check.mjs';

const names = ['vector-add-double','vector-add-small-tiles','vector-add-single','vector-add-inplace','exp-double','reduce-sum',
  'kda-a3-pregram','kda-a3-solve','kda-a3-recurrence','kda-950-pregram','kda-950-solve','kda-950-recurrence',
  'kda-cuda-prepare','kda-cuda-recurrence','ascend-950-vf-reuse','h200-lsu-vector-add','b200-tcgen05-mma','b300-tcgen05-mma'];
const load = async name => JSON.parse(await fs.readFile(new URL(`../examples/executions/${name}.json`, import.meta.url), 'utf8'));
const overlaps = (a,b) => a.x<b.x+b.w-1e-6 && a.x+a.w>b.x+1e-6 && a.y<b.y+b.h-1e-6 && a.y+a.h>b.y+1e-6;
const inside = (a,b) => a.x>=b.x && a.y>=b.y && a.x+a.w<=b.x+b.w && a.y+a.h<=b.y+b.h;
function crosses(a,b,r) {
  const e=1e-6;
  if (a[0]===b[0]) return a[0]>r.x+e && a[0]<r.x+r.w-e && Math.max(a[1],b[1])>r.y+e && Math.min(a[1],b[1])<r.y+r.h-e;
  assert.equal(a[1],b[1],'Every route segment is orthogonal.');
  return a[1]>r.y+e && a[1]<r.y+r.h-e && Math.max(a[0],b[0])>r.x+e && Math.min(a[0],b[0])<r.x+r.w-e;
}
const onBoundary = (point,r) => point[0]>=r.x && point[0]<=r.x+r.w && point[1]>=r.y && point[1]<=r.y+r.h
  && (point[0]===r.x || point[0]===r.x+r.w || point[1]===r.y || point[1]===r.y+r.h);

const plans = new Map();
for (const name of names) {
  const spec = await load(name);
  plans.set(name, {spec, plan: await compile(spec), hardware: await hardware(spec.hardware)});
}

test('execution JSON carries no hardware composition, capacity or layout', async () => {
  for (const name of names) {
    const spec = await load(name);
    assert.equal(spec.version, 3, name);
    assert.equal(typeof spec.hardware, 'string', name);
    for (const field of ['memories','resources','hardwareView']) assert.equal(spec[field], undefined, `${name}.${field}`);
  }
});

test('every execution resolves to exactly one hardware view that covers its routes', () => {
  for (const [name,{spec,plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan);
    assert(view, `${name}: no view covers this execution`);
    assert.equal(view.name, selectView(hardware, plan).name, `${name}: selection is deterministic`);
    const routed = new Set(view.links.map(link => topologyLinkId(link.resource, link.from, link.to, link.kind)));
    const topology = deriveExecutionTopology(plan);
    for (const link of [...topology.transfers, ...topology.computes]) assert(routed.has(link.id), `${name}: missing ${link.id}`);
    for (const memory of plan.memories) assert(view.memories[memory.id], `${name}: ${memory.id} has no card`);
    for (const resource of plan.resources.filter(item => item.kind === 'compute')) assert(view.resources[resource.id], `${name}: ${resource.id} has no card`);
    assert.equal(view.title, `${hardware.label} · ${view.label}`);
  }
});

test('every view places every memory and compute unit the hardware declares', async () => {
  for (const id of await listHardwareIds()) {
    const hardwareDocument = await hardware(id);
    for (const view of Object.values(hardwareDocument.views)) {
      for (const unit of hardwareDocument.units.filter(item => item.kind === 'memory' || item.kind === 'compute')) {
        assert(view.memories[unit.id] || view.resources[unit.id], `${id} ${view.name}: ${unit.id} is not placed`);
      }
    }
  }
});

test('every execution selects the complete view of its chip', () => {
  for (const [name,{plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan);
    assert.equal(view.name, 'cv', name);
    assert.equal(Object.keys(hardware.views).length, 1, `${name}: one complete view per chip`);
  }
});

test('the rendered cards and routes keep one fitted geometry per chip across executions', () => {
  const byChip = new Map();
  for (const [name,{plan,hardware}] of plans) {
    const fitted = fitExecutionHardwareView(viewForPlan(hardware, plan), hardware);
    const first = byChip.get(hardware.id);
    if (first) assert.deepEqual(fitted, first, name);
    else byChip.set(hardware.id, fitted);
  }
});

test('slot and tensor counts cannot change hardware geometry or route label anchors', async () => {
  for (const [chip, memory, offchip] of [
    ['ascend-a3', 'l1', 'gm'], ['ascend-950', 'l1', 'gm'], ['cuda-sm90', 'smem', 'hbm'],
    ['cuda-sm100-b200', 'tmem', 'hbm'], ['cuda-sm103-b300', 'tmem', 'hbm']
  ]) {
    const document = await hardware(chip);
    const geometries = [];
    for (const count of [0, 1, 8, 9, 512]) {
      const slots = [{id:'input', memory:offchip, bytes:1, offsetBytes:0}];
      for (let i = 0; i < count; i++) slots.push({id:`slot-${i}`, memory, bytes:1, offsetBytes:i});
      const tensors = slots.map(({id}) => ({id, dtype:'UINT8', shape:[1]}));
      const versions = slots.map(({id}) => ({id, slot:id, tensor:id, initial:true}));
      const plan = compileExecution({id:'synthetic', title:'Synthetic', hardware:chip, kind:'execution', version:3,
        slots, tensors, versions, events:[]}, document);
      const view = viewForPlan(document, plan);
      assert.equal(plan.slots.filter(slot => slot.memory === memory).length, count);
      geometries.push(fitExecutionHardwareView(view, document));
    }
    for (const candidate of geometries.slice(1)) assert.deepEqual(candidate, geometries[0], chip);
  }
});

test('core boundaries own every placed local memory and non-control resource exactly once', () => {
  for (const [name,{plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan);
    const memoryOwners = view.groups.flatMap(group => group.memories);
    const resourceOwners = view.groups.flatMap(group => group.resources);
    assert.equal(new Set(memoryOwners).size, memoryOwners.length, name);
    assert.equal(new Set(resourceOwners).size, resourceOwners.length, name);
    for (const memory of plan.memories.filter(item => !item.offchip)) assert(memoryOwners.includes(memory.id), `${name} ${memory.id}`);
    for (const resource of plan.resources.filter(item => item.kind !== 'sync')) assert(resourceOwners.includes(resource.id), `${name} ${resource.id}`);
    for (const group of view.groups) {
      for (const memory of group.memories) assert(inside(view.memories[memory], group), `${name} ${memory}`);
      for (const resource of group.resources) if (view.resources[resource]) assert(inside(view.resources[resource], group), `${name} ${resource}`);
    }
  }
});

test('local stores use capacity grids and compute units keep distinct active colors', () => {
  for (const [name,{plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan);
    for (const memory of plan.memories) assert.equal(view.memories[memory.id].display, memory.offchip ? undefined : 'capacity-grid', `${name} ${memory.id}`);
    for (const [id,resource] of Object.entries(view.resources)) {
      assert.match(resource.color, /^#[0-9a-f]{6}$/i, `${name} ${id}`);
      if (!name.startsWith('kda-cuda') && ['aic','aiv0','aiv1','fixpipe-cast'].includes(id)) assert.equal(resource.color, id === 'aic' ? '#7356ad' : id === 'fixpipe-cast' ? '#ba648d' : '#0e805d', `${name} ${id}`);
    }
  }
});

test('every route declares a sourced bandwidth and GM/L2 is the slowest class', async () => {
  for (const id of ['ascend-a3','ascend-950']) {
    const document = await hardware(id);
    const view = document.views.cv;
    for (const link of view.links) {
      const entry = document.bandwidths[link.bandwidth];
      assert(entry, `${id} ${link.resource}: ${link.from}→${link.to} has no bandwidth class`);
      assert(entry.bytesPerCycle > 0);
      assert(['official','assumption'].includes(entry.basis));
      assert(entry.source.length > 0);
    }
    const speeds = linkSpeedMap(document, view);
    const gm = view.links.find(link => link.from === 'gm' && link.to === 'l1');
    const l1l0 = view.links.find(link => link.resource === 'aic-mte1' && link.to === 'l0a');
    const gmSpeed = speeds.get(topologyLinkId(gm.resource, gm.from, gm.to, gm.kind));
    const l1Speed = speeds.get(topologyLinkId(l1l0.resource, l1l0.from, l1l0.to, l1l0.kind));
    assert.equal(gmSpeed, 1, `${id}: GM/L2 is the reference (slowest) wire`);
    assert(l1Speed >= 4, `${id}: L1→L0A is much faster than GM/L2 (${l1Speed}×)`);
  }
});

test('unused copies of a unit are fitted exactly like the used copy', async () => {
  const spec = await load('vector-add-double');
  const plan = await compile(spec);
  const view = fitExecutionHardwareView(viewForPlan(await hardware(spec.hardware), plan), await hardware(spec.hardware));
  for (const key of ['w','h','display']) assert.equal(view.memories.ub1[key], view.memories.ub0[key], key);
  assert.deepEqual(view.memories.ub1.gridLayout, view.memories.ub0.gridLayout);
});

test('hardware cards and orthogonal data paths stay in bounds without crossing any card', () => {
  for (const [name,{plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan);
    for (const candidate of [view, fitExecutionHardwareView(view, hardware)]) {
      const blocks = [...Object.values(candidate.memories), ...Object.values(candidate.resources)];
      const bounds = {x:0, y:0, w:candidate.width, h:candidate.height};
      for (const r of [...blocks, ...candidate.groups]) {
        assert(['x','y','w','h'].every(key => Number.isFinite(r[key])) && r.w > 0 && r.h > 0);
        assert(inside(r, bounds), name);
      }
      for (let i=0;i<blocks.length;i++) for (let j=i+1;j<blocks.length;j++) assert(!overlaps(blocks[i], blocks[j]), `${name}: overlapping cards`);
      for (const link of candidate.links) {
        const source = candidate.memories[link.from] ?? candidate.resources[link.from];
        const target = candidate.memories[link.to] ?? candidate.resources[link.to];
        assert(onBoundary(link.points[0], source), `${name} ${link.resource} source`);
        assert(onBoundary(link.points.at(-1), target), `${name} ${link.resource} target`);
        for (const point of link.points) assert(point.every(Number.isFinite) && point[0]>=0 && point[0]<=bounds.w && point[1]>=0 && point[1]<=bounds.h);
        for (let i=1;i<link.points.length;i++) for (const block of blocks) assert(!crosses(link.points[i-1], link.points[i], block), `${name} ${link.resource} crosses hardware card`);
        const height = link.kind === 'transfer' ? 32 : 22;
        const label = {x:link.at[0]-link.labelWidth/2, y:link.at[1]-height/2, w:link.labelWidth, h:height};
        for (const block of blocks) assert(!overlaps(label, block), `${name} ${link.resource} label covers hardware card`);
        assert(inside(label, bounds), `${name} label leaves canvas`);
      }
    }
  }
});

test('transfer labels clear other labels and core borders, and routes do not share segments', () => {
  const inflate = (r,padding) => ({x:r.x-padding, y:r.y-padding, w:r.w+2*padding, h:r.h+2*padding});
  for (const name of ['kda-a3-pregram','kda-950-pregram','kda-cuda-prepare','b200-tcgen05-mma']) {
    const {plan,hardware} = plans.get(name);
    const view = viewForPlan(hardware, plan);
    for (const candidate of [view, fitExecutionHardwareView(view, hardware)]) {
      const drawn = candidate.links;
      const labels = drawn.map(link => {const h = link.kind === 'transfer' ? 32 : 22; return {link, x:link.at[0]-link.labelWidth/2, y:link.at[1]-h/2, w:link.labelWidth, h};});
      for (const label of labels.filter(item => item.link.kind === 'transfer')) {
        const context = `${name} ${label.link.resource} ${label.link.from}→${label.link.to}`;
        for (const other of labels) if (other !== label) assert(!overlaps(inflate(label,8), other), `${context}: labels need 8px clearance`);
        // Labels are opaque tags drawn above the wires, so a route passing behind
        // one is acceptable; overlapping labels or cards are not.
        for (const group of candidate.groups) {
          const corners = [[group.x,group.y],[group.x+group.w,group.y],[group.x+group.w,group.y+group.h],[group.x,group.y+group.h]];
          for (let i=0;i<4;i++) assert(!crosses(corners[i], corners[(i+1)%4], inflate(label,12)), `${context}: label needs 12px clearance from ${group.id} border`);
        }
      }
      for (let i=0;i<drawn.length;i++) for (let j=i+1;j<drawn.length;j++) {
        const a = drawn[i], b = drawn[j];
        for (let m=1;m<a.points.length;m++) for (let n=1;n<b.points.length;n++) {
          const [p,q] = [a.points[m-1],a.points[m]], [r,s] = [b.points[n-1],b.points[n]];
          const collinear = p[0]===q[0] && r[0]===s[0] && p[0]===r[0] ? 1 : p[1]===q[1] && r[1]===s[1] && p[1]===r[1] ? 0 : undefined;
          if (collinear !== undefined) assert(Math.min(Math.max(p[collinear],q[collinear]), Math.max(r[collinear],s[collinear])) <= Math.max(Math.min(p[collinear],q[collinear]), Math.min(r[collinear],s[collinear])), `${name}: ${a.resource} and ${b.resource} share a route segment`);
        }
      }
    }
  }
});

test('memory frames shrink to square grids once, keeping capacities, inputs and route endpoints stable', () => {
  for (const [name,{plan,hardware}] of plans) {
    const view = viewForPlan(hardware, plan), before = structuredClone(view);
    const fitted = fitExecutionHardwareView(view, hardware);
    assert.deepEqual(view, before, `${name}: fitting must not mutate the hardware view`);
    assert.deepEqual(fitExecutionHardwareView(fitted, hardware), fitted, `${name}: fitting is stable`);
    for (const memory of plan.memories) {
      const card = fitted.memories[memory.id], envelope = before.memories[memory.id];
      if (card.display !== 'capacity-grid') {assert.deepEqual(card, envelope); continue;}
      assert(inside(card, envelope), `${name} ${memory.id}: card stays in its layout envelope`);
      const grid = capacityGrid({...card, capacityBytes:memory.capacityBytes, unit:memory.cellBytes, layout:card.gridLayout});
      assert.equal(grid.cells.length, Math.ceil(memory.capacityBytes/memory.cellBytes));
      const gridBottom = grid.cells.at(-1).y + grid.size;
      assert(Math.abs(card.y + card.h - 12 - gridBottom) <= 1, `${name} ${memory.id}: no empty rows below grid`);
      if (memory.capacityBytes === 192*1024) assert.deepEqual([grid.cols, grid.rows], [16,12]);
    }
  }
});

test('hardware documents are the only source of capacities and reject unknown units', async () => {
  const a3 = await hardware('ascend-a3'), h950 = await hardware('ascend-950');
  assert.equal(a3.unitById.ub0.capacityBytes, 192*1024);
  assert.equal(h950.unitById.ub0.capacityBytes, 256*1024);
  assert.equal(h950.unitById.l0c.capacityBytes, 256*1024);
  assert.equal(a3.unitById.l0c.capacityBytes, 128*1024);
  assert.equal(a3.unitById.gm.offchip, true);
  assert.throws(() => compileHardware({version:1, kind:'hardware', id:'x', label:'X', units:[{id:'a', kind:'memory', label:'A', cellBytes:1}], views:{v:{label:'V', memories:{b:{x:0,y:0,w:1,h:1}}}}}), /Unknown hardware unit/);
  assert.throws(() => compileHardware({version:1, kind:'hardware', id:'x', label:'X', units:[{id:'a', kind:'memory', label:'A', cellBytes:1}], views:{v:{label:'V', links:[{resource:'a', from:'a', to:'a', points:[[0,0],[1,1]], at:[0,0], labelWidth:10}]}}}), /does not place/);
});

test('a plan that names an unknown unit or a foreign hardware document is rejected', async () => {
  const spec = await load('vector-add-double');
  const a3 = await hardware('ascend-a3'), h950 = await hardware('ascend-950');
  assert.throws(() => compileExecution({...spec, hardware:'ascend-950'}, a3), /Plan targets ascend-950/);
  await assert.rejects(() => compile({...spec, slots:[{...spec.slots[0], memory:'nope'}]}), /Unknown hardware unit/);
  await assert.rejects(() => compile({...spec, events:[{...spec.events[0], resource:'nope'}]}), /Unknown hardware unit/);
  await assert.rejects(() => compile({...spec, memories:[]}), /remove this field/);
  await assert.rejects(() => compile({...spec, hardwareView:{}}), /remove this field/);
  assert.equal(a3.id, 'ascend-a3');
  assert.equal(h950.id, 'ascend-950');
});
