import assert from 'node:assert/strict';
import test from 'node:test';
import {capacityGrid,mapSlotToGrid} from '../observable/src/components/execution-memory-grid.js';
import {hardware} from './helpers.mjs';

const A3=await hardware('ascend-a3'),H950=await hardware('ascend-950');

const geometry={x:700,y:125,w:520,h:650,capacityBytes:192*1024,legendHeight:78};
const bytes=cells=>cells.reduce((sum,cell)=>sum+cell.end-cell.start,0);
const epsilon=1e-7;

test('192 KiB UB has exactly 192 capacity cells within the card, independent of slot count',()=>{
  const grid=capacityGrid(geometry),{x,y,w,h,legendHeight}=geometry;
  assert.equal(grid.unit,1024); assert.equal(grid.cells.length,192);
  assert.equal(bytes(grid.cells),192*1024);
  assert.deepEqual([grid.cols,grid.rows],[16,12]);
  assert.equal(grid.legendY,grid.cells[0].y+grid.rows*grid.pitch+21);
  for (const [index,cell] of grid.cells.entries()) {
    assert.equal(cell.index,index); assert.equal(cell.start,index*1024); assert.equal(cell.end,(index+1)*1024);
    assert(cell.x>=x+14-epsilon&&cell.x+grid.size<=x+w-14+epsilon);
    assert(cell.y>=y+70&&cell.y+grid.size<=y+h-12-legendHeight+epsilon);
    assert(grid.size<=grid.pitch);
  }
  const original=JSON.stringify(grid);mapSlotToGrid(grid,{offsetBytes:0,bytes:4096});
  assert.equal(JSON.stringify(grid),original);
});

test('current hardware cards use binary grid dimensions while 192 KiB UB stays 16×12',()=>{
  const binary=n=>Number.isInteger(Math.log2(n));
  for(const view of [A3.views.cv,H950.views.cv]){
    for(const [id,card] of Object.entries(view.memories)){
      if(card.display!=='capacity-grid')continue;
      const capacities=id.startsWith('ub')?[192,256]:id==='l1'?[512]:id==='l0c'?[128,256]:[64];
      for(const kib of capacities){
        const grid=capacityGrid({...card,capacityBytes:kib*1024});
        if(kib===192)assert.deepEqual([grid.cols,grid.rows],[16,12],id);
        else assert(binary(grid.cols)&&binary(grid.rows),`${id} ${kib} KiB grid dimensions`);
        assert.equal(grid.cols*grid.rows,kib);
        assert.equal(grid.cells.length,kib);
        assert.equal(bytes(grid.cells),kib*1024);
      }
    }
  }
});

test('a content-sized frame preserves square cells and row counts without shrinking them again',()=>{
  const original=capacityGrid({x:425,y:675,w:306,h:198,capacityBytes:192*1024});
  const w=Math.ceil(Math.max(200,(original.cols-1)*original.pitch+original.size+28));
  const h=Math.ceil(70+(original.rows-1)*original.pitch+original.size+12);
  const fitted=capacityGrid({x:425,y:675,w,h,capacityBytes:192*1024,layout:{cols:original.cols,pitch:original.pitch}});
  assert.deepEqual([fitted.cols,fitted.rows,fitted.pitch,fitted.size],[16,12,original.pitch,original.size]);
  assert.equal(bytes(fitted.cells),192*1024);
  assert(Math.abs(fitted.cells.at(-1).y+fitted.size-(675+h-12))<=1);
  assert(w<220&&h<=198);
  assert.throws(()=>capacityGrid({...geometry,layout:{cols:3,pitch:10}}),/power of two/);
  assert.throws(()=>capacityGrid({...geometry,layout:{cols:16,pitch:100}}),/exceeds the available card area/);
});

test('binary grids adapt orientation and preserve single, tail and maximum capacities',()=>{
  const wide={x:0,y:0,w:540,h:338,capacityBytes:128*1024};
  const horizontal=capacityGrid(wide),vertical=capacityGrid({...wide,w:284,h:594});
  assert.deepEqual([horizontal.cols,horizontal.rows],[16,8]);
  assert.deepEqual([vertical.cols,vertical.rows],[8,16]);
  assert.equal(horizontal.pitch,vertical.pitch);
  const single=capacityGrid({...geometry,capacityBytes:1});
  assert.deepEqual([single.cols,single.rows,single.cells.length,bytes(single.cells)],[1,1,1,1]);
  const odd=capacityGrid({...geometry,capacityBytes:65*1024});
  assert.equal(odd.cells.length,65);assert.equal(bytes(odd.cells),65*1024);
  assert.throws(()=>mapSlotToGrid(odd,{offsetBytes:65*1024,bytes:1}),/slot range exceeds grid capacity/);
  const max=capacityGrid({x:0,y:0,w:284,h:338,capacityBytes:65536,unit:1});
  assert.deepEqual([max.cols,max.rows,max.pitch,max.size],[256,256,1,1]);
  assert.equal(bytes(max.cells),65536);
  assert.throws(()=>capacityGrid({x:0,y:0,w:283,h:338,capacityBytes:65536,unit:1}),/at least one pixel/);
});

test('unaligned slots conserve exact bytes across KiB boundaries and carry cell-local insets',()=>{
  const grid=capacityGrid(geometry),slot={offsetBytes:1000,bytes:2100};
  const mapped=mapSlotToGrid(grid,slot);
  assert.equal(bytes(mapped),slot.bytes);
  assert.deepEqual(mapped.map(({index,insetBytes,start,end})=>({index,insetBytes,start,end})),[
    {index:0,insetBytes:1000,start:0,end:24},
    {index:1,insetBytes:0,start:24,end:1048},
    {index:2,insetBytes:0,start:1048,end:2072},
    {index:3,insetBytes:0,start:2072,end:2100}
  ]);
  for (const cell of mapped) {
    assert.equal(cell.x,grid.cells[cell.index].x);assert.equal(cell.y,grid.cells[cell.index].y);
    assert.equal(cell.unit,1024);assert.equal(cell.size,grid.size);
    assert(cell.insetBytes+cell.end-cell.start<=1024);
  }
});

test('a four-byte reduction result and its 32-byte reservation never become a full KiB',()=>{
  const grid=capacityGrid(geometry);
  const reserved=mapSlotToGrid(grid,{offsetBytes:4096,bytes:32});
  const valid=mapSlotToGrid(grid,{offsetBytes:4096,bytes:4});
  assert.equal(reserved.length,1);assert.equal(valid.length,1);
  assert.equal(bytes(reserved),32);assert.equal(bytes(valid),4);
  assert.deepEqual(reserved.map(({index,insetBytes,start,end})=>({index,insetBytes,start,end})),[{index:4,insetBytes:0,start:0,end:32}]);
  assert.equal((valid[0].end-valid[0].start)/valid[0].unit,4/1024);
});

test('disjoint slots share one physical grid cell without overlapping their rendered subranges',()=>{
  const grid=capacityGrid(geometry);
  const slots=[{offsetBytes:0,bytes:32},{offsetBytes:32,bytes:32},{offsetBytes:64,bytes:960},{offsetBytes:1024,bytes:32}];
  const mapped=slots.map(slot=>mapSlotToGrid(grid,slot));
  assert.deepEqual(mapped.map(cells=>cells[0].index),[0,0,0,1]);
  for (let i=0;i<3;i++)for(let j=i+1;j<3;j++) {
    const a=mapped[i][0],b=mapped[j][0];
    const aEnd=a.insetBytes+a.end-a.start,bEnd=b.insetBytes+b.end-b.start;
    assert(aEnd<=b.insetBytes||bEnd<=a.insetBytes);
    const aRight=a.x+aEnd/a.unit*a.size,bLeft=b.x+b.insetBytes/b.unit*b.size;
    assert(aRight<=bLeft+epsilon);
  }
  assert.equal(bytes(mapped.flat()),1056);
});

test('a final partial capacity cell uses its actual byte bound and rejects slots past it',()=>{
  const grid=capacityGrid({...geometry,capacityBytes:1536});
  assert.equal(grid.cells.length,2);assert.equal(grid.cells[1].end,1536);
  const mapped=mapSlotToGrid(grid,{offsetBytes:1400,bytes:136});
  assert.equal(bytes(mapped),136);assert.equal(mapped[0].insetBytes,376);
  assert.throws(()=>mapSlotToGrid(grid,{offsetBytes:1400,bytes:137}),/slot range exceeds grid capacity/);
});

test('invalid capacities, geometry and slot ranges fail with descriptive errors',()=>{
  for (const capacityBytes of [0,-1,1.5,Infinity,NaN,Number.MAX_SAFE_INTEGER+1]) assert.throws(()=>capacityGrid({...geometry,capacityBytes}),/capacityBytes.*positive safe integer/);
  for (const unit of [0,-1,1.5,NaN]) assert.throws(()=>capacityGrid({...geometry,unit}),/unit.*positive safe integer/);
  assert.throws(()=>capacityGrid({...geometry,x:NaN}),/x must be finite/);
  assert.throws(()=>capacityGrid({...geometry,w:28}),/positive grid width and height/);
  assert.throws(()=>capacityGrid({...geometry,h:100,legendHeight:20}),/positive grid width and height/);
  assert.throws(()=>capacityGrid({...geometry,legendHeight:-1}),/legendHeight must be nonnegative/);
  assert.throws(()=>capacityGrid({...geometry,w:29,h:83,legendHeight:0}),/at least one pixel/);
  assert.throws(()=>capacityGrid({...geometry,capacityBytes:65537,unit:1}),/cell count exceeds/);
  const grid=capacityGrid(geometry);
  for (const slot of [{offsetBytes:-1,bytes:32},{offsetBytes:1.5,bytes:32},{offsetBytes:0,bytes:0},{offsetBytes:0,bytes:1.5}]) assert.throws(()=>mapSlotToGrid(grid,slot),/slot\.(offsetBytes|bytes).*safe integer/);
  assert.throws(()=>mapSlotToGrid(grid,{offsetBytes:192*1024,bytes:1}),/slot range exceeds grid capacity/);
  assert.throws(()=>mapSlotToGrid(grid,{offsetBytes:Number.MAX_SAFE_INTEGER,bytes:1}),/slot range exceeds grid capacity/);
  assert.throws(()=>mapSlotToGrid({},{}),/nonempty capacity grid/);
  assert.throws(()=>mapSlotToGrid(grid,null),/expected a slot/);
});
