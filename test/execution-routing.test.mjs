import assert from 'node:assert/strict';
import test from 'node:test';
import {routeExecutionTransfer,pointOnPolyline} from '../observable/src/components/execution-routing.js';

const box=(id,x,y,w,h)=>({id,x,y,w,h,right:x+w,bottom:y+h});
const gm=box('gm',18,32,282,790);
const locals=Array.from({length:6},(_,index)=>box(['l1','l0a','l0b','l0c','ub0','ub1'][index],365+index%3*(910/3),32+Math.floor(index/3)*411,910/3-30,379));
const blocks=[gm,...locals];
const byId=Object.fromEntries(blocks.map(item=>[item.id,item]));
function intersects(a,b,rect){
  const eps=1e-6;
  if(a[0]===b[0])return a[0]>rect.x+eps&&a[0]<rect.right-eps&&Math.max(a[1],b[1])>rect.y+eps&&Math.min(a[1],b[1])<rect.bottom-eps;
  if(a[1]===b[1])return a[1]>rect.y+eps&&a[1]<rect.bottom-eps&&Math.max(a[0],b[0])>rect.x+eps&&Math.min(a[0],b[0])<rect.right-eps;
  throw new Error('Route must use orthogonal gutter segments.');
}
function clear(points){
  assert(points.length>=2);
  for(const point of points)assert(point.every(Number.isFinite));
  for(let i=1;i<points.length;i++)for(const block of blocks)assert(!intersects(points[i-1],points[i],block),`${JSON.stringify([points[i-1],points[i]])} crosses ${block.id}`);
}

test('UB1 to L1 crosses the empty inter-row gutter without entering other cards',()=>{
  const paths=[0,1,2].map(channel=>routeExecutionTransfer({from:byId.ub1,to:byId.l1,sourceY:700,targetY:180,channel},blocks));
  paths.forEach(clear);
  for(const points of paths){assert.equal(points[0][1],byId.ub1.y);assert.equal(points.at(-1)[1],byId.l1.bottom);assert(points.some(point=>point[1]>byId.l1.bottom&&point[1]<byId.ub1.y));}
  assert.notDeepEqual(paths[0],paths[2]);
});

test('return from rightmost UB to GM avoids intervening local cards and ends on GM boundary',()=>{
  const points=routeExecutionTransfer({from:byId.ub1,to:gm,sourceY:700,targetY:600},blocks);
  clear(points);
  assert.equal(points[0][0],byId.ub1.x);
  assert.deepEqual(points.at(-1),[gm.right,600]);
});

test('same-row forward and backward transfers keep source and target side ports',()=>{
  for(const [source,target]of[['l1','l0a'],['l0a','l1'],['l1','l0b'],['l0b','l1']]){
    const from=byId[source],to=byId[target];
    const points=routeExecutionTransfer({from,to,sourceY:180,targetY:250},blocks);
    clear(points);
    assert.equal(points[0][0],from.x<to.x?from.right:from.x);
    assert.equal(points.at(-1)[0],from.x<to.x?to.x:to.right);
  }
});

test('side ports clamp slot positions and invalid geometry fails clearly',()=>{
  const points=routeExecutionTransfer({from:gm,to:byId.l1,sourceY:-100,targetY:10000},blocks);
  clear(points);
  assert.equal(points[0][1],gm.y+gm.h*.08);
  assert.equal(points.at(-1)[1],byId.l1.y+byId.l1.h*.92);
  assert.throws(()=>routeExecutionTransfer({from:{},to:gm}),/rectangle/);
});

test('polyline interpolation follows distance across bends and clamps endpoints',()=>{
  const points=[[0,0],[30,0],[30,70]];
  assert.deepEqual(pointOnPolyline(points,0),[0,0]);
  assert.deepEqual(pointOnPolyline(points,.3),[30,0]);
  assert.deepEqual(pointOnPolyline(points,.5),[30,20]);
  assert.deepEqual(pointOnPolyline(points,1),[30,70]);
  assert.deepEqual(pointOnPolyline(points,-1),[0,0]);
  assert.deepEqual(pointOnPolyline(points,2),[30,70]);
  assert.deepEqual(pointOnPolyline([[2,3],[2,3]],.5),[2,3]);
  assert.deepEqual(pointOnPolyline([[2,3]],.5),[2,3]);
  assert.throws(()=>pointOnPolyline([],0),/point/);
});
