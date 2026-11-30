/** Capacity-grid geometry and byte-range mapping, independent of SVG and state. */
const MAX_CELLS = 65536;
function finite(value, name, scope) {
  if (!Number.isFinite(value)) throw new Error(`${scope}: ${name} must be finite.`);
  return value;
}
function integer(value, name, scope, positive = false) {
  if (!Number.isSafeInteger(value) || value < (positive ? 1 : 0)) throw new Error(`${scope}: ${name} must be a ${positive ? 'positive' : 'nonnegative'} safe integer.`);
  return value;
}

/** One cell represents unit bytes of the whole memory, including unused space. */
export function capacityGrid({x,y,w,h,capacityBytes,unit=1024,legendHeight=0,layout}) {
  const scope='capacityGrid';
  for (const [name,value] of Object.entries({x,y,w,h,legendHeight})) finite(value,name,scope);
  integer(capacityBytes,'capacityBytes',scope,true); integer(unit,'unit',scope,true);
  if (legendHeight < 0) throw new Error(`${scope}: legendHeight must be nonnegative.`);
  const areaWidth=w-28, areaHeight=h-82-legendHeight;
  if (areaWidth <= 0 || areaHeight <= 0) throw new Error(`${scope}: geometry must leave positive grid width and height after margins and legend.`);
  const count=Math.ceil(capacityBytes/unit);
  if (count>MAX_CELLS) throw new Error(`${scope}: cell count exceeds ${MAX_CELLS}.`);
  // Power-of-two columns keep binary capacities rectangular. A 192 KiB UB
  // retains its exact 192 cells (16×12 in the current cards), without padding.
  let cols=1,rows=count,fit=0;
  for(let candidate=1;candidate<=2**Math.ceil(Math.log2(count));candidate*=2){
    const candidateRows=Math.ceil(count/candidate),candidateFit=Math.min(areaWidth/candidate,areaHeight/candidateRows);
    if(candidateFit>fit){cols=candidate;rows=candidateRows;fit=candidateFit;}
  }
  let pitch=Math.min(26,areaWidth/cols,areaHeight/rows);
  if(layout!==undefined){
    if(!layout||typeof layout!=='object')throw new Error(`${scope}: layout must provide columns and pitch.`);
    integer(layout.cols,'layout.cols',scope,true);finite(layout.pitch,'layout.pitch',scope);
    if(!Number.isInteger(Math.log2(layout.cols))||layout.cols>2**Math.ceil(Math.log2(count)))throw new Error(`${scope}: layout.cols must be a power of two within the cell count.`);
    cols=layout.cols;rows=Math.ceil(count/cols);pitch=layout.pitch;
  }
  const size=Math.max(1,pitch-2);
  if (!Number.isFinite(pitch) || pitch<1) throw new Error(`${scope}: geometry cannot fit non-overlapping cells of at least one pixel.`);
  const gridWidth=(cols-1)*pitch+size,gridHeight=(rows-1)*pitch+size;
  if(gridWidth>areaWidth+1e-7||gridHeight>areaHeight+1e-7)throw new Error(`${scope}: fixed layout exceeds the available card area.`);
  const gx=x+14+(areaWidth-gridWidth)/2,gy=y+70;
  const cells=Array.from({length:count},(_,index)=>({
    x:gx+index%cols*pitch,y:gy+Math.floor(index/cols)*pitch,
    start:index*unit,end:Math.min(capacityBytes,(index+1)*unit),index
  }));
  if (![gx,gy,gy+rows*pitch+21].every(Number.isFinite)) throw new Error(`${scope}: geometry exceeds finite coordinate bounds.`);
  return {unit,size,pitch,cols,rows,cells,legendY:gy+rows*pitch+21};
}

/** Intersect a slot with capacity cells; start/end stay relative to that slot.
 * insetBytes locates its first byte inside the shared global capacity cell. */
export function mapSlotToGrid(grid,slot) {
  const scope='mapSlotToGrid';
  if (!grid || !Array.isArray(grid.cells) || !grid.cells.length) throw new Error(`${scope}: expected a nonempty capacity grid.`);
  integer(grid.unit,'grid.unit',scope,true);
  finite(grid.size,'grid.size',scope);
  if (grid.size<=0) throw new Error(`${scope}: grid.size must be positive.`);
  if (!slot || typeof slot!=='object') throw new Error(`${scope}: expected a slot with offsetBytes and bytes.`);
  integer(slot.offsetBytes,'slot.offsetBytes',scope); integer(slot.bytes,'slot.bytes',scope,true);
  const end=slot.offsetBytes+slot.bytes,capacity=grid.cells.at(-1).end;
  if (!Number.isSafeInteger(end) || !Number.isSafeInteger(capacity) || end>capacity) throw new Error(`${scope}: slot range exceeds grid capacity.`);
  const result=[];
  for (let index=Math.floor(slot.offsetBytes/grid.unit);index<Math.ceil(end/grid.unit);index++) {
    const cell=grid.cells[index];
    if (!cell || !Number.isFinite(cell.x) || !Number.isFinite(cell.y) || cell.start!==index*grid.unit || !Number.isSafeInteger(cell.end)) throw new Error(`${scope}: invalid capacity cell at index ${index}.`);
    const start=Math.max(slot.offsetBytes,cell.start),stop=Math.min(end,cell.end);
    if (stop<=start) throw new Error(`${scope}: invalid byte bounds in capacity cell ${index}.`);
    result.push({x:cell.x,y:cell.y,size:grid.size,unit:grid.unit,index,insetBytes:start-cell.start,start:start-slot.offsetBytes,end:stop-slot.offsetBytes});
  }
  return result;
}
