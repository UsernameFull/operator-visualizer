/* Execution DSL v3. Pure event scheduling, byte ownership and sampling; no DOM.
 * The plan names hardware units only; capacities, labels and geometry come from
 * the separate hardware document. */
export const EXECUTION_LIMITS = Object.freeze({events:65536, versions:65536, slots:4096, tensors:4096, references:262144});
// Byte-changing data movement (for example Fixpipe FP32→BF16) is represented
// by a compute event, with separate source/destination ranges and no fake cache.
export const isDataMovement = event => event.kind==='transfer' || (event.kind==='compute' && event.metadata?.dataMovement===true);
const TYPE_BYTES = {FP64:8, FLOAT64:8, FP32:4, FLOAT32:4, FP16:2, FLOAT16:2, BF16:2, INT64:8, UINT64:8, INT32:4, UINT32:4, INT16:2, UINT16:2, INT8:1, UINT8:1, BOOL:1};
const KINDS = new Set(['transfer','compute','sync','release']);
const TIME_BASES = new Set(['demo','estimate','measured']);
const EVIDENCE_KINDS = new Set(['source','official','assumption','measured']);
const own = (value,key) => Object.prototype.hasOwnProperty.call(value,key);
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const replayIndexes = new WeakMap();

function fail(path,message,code='invalid') {
  const error = new Error(`${path}: ${message}`);
  error.path = path;
  error.code = code;
  error.errors = [{path,message,code}];
  throw error;
}
function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const item of Object.values(value)) freeze(item);
    Object.freeze(value);
  }
  return value;
}
function copyJSON(input) {
  const active = new WeakSet();
  let count = 0;
  function copy(value,path,depth) {
    if (++count > 1000000 || depth > 128) fail(path,'Execution JSON exceeds its complexity limit.','limit');
    if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
    if (typeof value === 'number') {
      if (!Number.isFinite(value)) fail(path,'Expected a finite JSON number.');
      return value;
    }
    if (!value || typeof value !== 'object') fail(path,'Expected plain JSON data.');
    if (active.has(value)) fail(path,'Cyclic data is not JSON.');
    if (!Array.isArray(value) && ![Object.prototype,null].includes(Object.getPrototypeOf(value))) fail(path,'Expected a plain JSON object.');
    active.add(value);
    const result = Array.isArray(value) ? [] : {};
    for (const key of Reflect.ownKeys(value)) {
      if (Array.isArray(value) && key === 'length') continue;
      if (typeof key !== 'string') fail(path,'JSON keys must be strings.');
      const childPath = `${path}[${JSON.stringify(key)}]`;
      const descriptor = Object.getOwnPropertyDescriptor(value,key);
      if (descriptor.get || descriptor.set) fail(childPath,'Accessors are not JSON data.');
      Object.defineProperty(result,key,{value:copy(descriptor.value,childPath,depth+1),enumerable:true,writable:true,configurable:true});
    }
    active.delete(value);
    return result;
  }
  return copy(input,'$',0);
}
function object(value,path) { if (!record(value)) fail(path,'Expected an object.'); return value; }
function string(value,path,optional=false) {
  if (value === undefined && optional) return undefined;
  if (typeof value !== 'string' || !value.trim()) fail(path,'Expected a non-empty string.');
  return value;
}
function integer(value,path,positive=false) {
  if (!Number.isSafeInteger(value) || value < (positive?1:0)) fail(path,`Expected a ${positive?'positive':'nonnegative'} safe integer.`);
  return value;
}
function add(a,b,path) { return integer(a+b,path); }
function duration(value,path) { if (!Number.isFinite(value) || value < 0) fail(path,'Expected a nonnegative finite duration.'); return value; }
function array(value,path,limit,optional=false) {
  if (value === undefined && optional) return [];
  if (!Array.isArray(value)) fail(path,'Expected an array.');
  if (value.length > limit) fail(path,`Array exceeds the ${limit} item limit.`,'limit');
  return value;
}
function indexed(list,path,limit) {
  const result = new Map();
  array(list,path,limit).forEach((item,index) => {
    object(item,`${path}[${index}]`);
    string(item.id,`${path}[${index}].id`);
    if (result.has(item.id)) fail(`${path}[${index}].id`,`Duplicate id ${item.id}.`,'reference');
    result.set(item.id,{...item,index});
  });
  return result;
}
function reference(map,id,path) { string(id,path); if (!map.has(id)) fail(path,`Unknown id ${id}.`,'reference'); return map.get(id); }
function shape(value,path) {
  if (typeof value === 'string') return string(value,path);
  return array(value,path,32).map((dimension,index)=>integer(dimension,`${path}[${index}]`));
}
function shapeBytes(dimensions,dtype,path) {
  const size = TYPE_BYTES[String(dtype).toUpperCase()];
  if (!size || !Array.isArray(dimensions)) return undefined;
  return dimensions.reduce((bytes,dimension)=>integer(bytes*dimension,path),size);
}
function overlaps(a,b) { return a.start < b.end && a.end > b.start; }
function refRange(ref) { return {start:ref.offsetBytes,end:ref.offsetBytes+ref.bytes}; }
function slotRange(ref,version) { return {start:version.offsetBytes+ref.offsetBytes,end:version.offsetBytes+ref.offsetBytes+ref.bytes}; }
function segmentBytes(segments) { return segments.reduce((sum,item)=>sum+item.end-item.start,0); }
function mergeSegments(segments) {
  const result=[];
  for (const segment of segments.sort((a,b)=>a.start-b.start)) {
    const last=result.at(-1);
    if (last && last.end===segment.start && last.version===segment.version) last.end=segment.end;
    else if (segment.end>segment.start) result.push({...segment});
  }
  return result;
}
function paint(segments,start,end,version) {
  const result=[];
  for (const item of segments) {
    if (item.end<=start || item.start>=end) result.push(item);
    else {
      if (item.start<start) result.push({...item,end:start});
      if (item.end>end) result.push({...item,start:end});
    }
  }
  if (end>start) result.push({start,end,version});
  return mergeSegments(result);
}
function ready(segments,start,end,version) {
  if(start===end)return true;
  let cursor=start;
  for (const segment of segments) {
    if (segment.end<=cursor) continue;
    if (segment.start>cursor || segment.version!==version) return false;
    cursor=Math.min(end,segment.end);
    if (cursor>=end) return true;
  }
  return cursor>=end;
}
function initialState(plan) {
  const state = new Map(plan.slots.map(slot=>[slot.id,[]]));
  for (const version of plan.versions.filter(version=>version.initial && version.bytes)) {
    const segments=state.get(version.slot);
    const start=version.offsetBytes,end=start+version.bytes;
    if (segments.some(item=>overlaps(item,{start,end}))) fail(`versions[${version.index}].initial`,'Initial versions overlap in one reserved slot.','ownership');
    state.set(version.slot,paint(segments,start,end,version.id));
  }
  return state;
}
function milestones(events) {
  const result=[];
  for (const event of events) {
    result.push({time:event.startMs,phase:1,event});
    if (event.endMs>event.startMs) result.push({time:event.endMs,phase:0,event});
  }
  return result.sort((a,b)=>a.time-b.time || a.phase-b.phase || a.event.order-b.event.order);
}
function finish(state,event,versionMap) {
  for (const write of event.writes) {
    const version=versionMap.get(write.version),range=slotRange(write,version);
    state.set(write.slot,paint(state.get(write.slot),range.start,range.end,write.version));
  }
  for (const id of event.releases) {
    const version=versionMap.get(id);
    state.set(version.slot,state.get(version.slot).filter(item=>item.version!==id));
  }
}
function memoryLive(plan,state) {
  const result=new Map(plan.memories.map(memory=>[memory.id,0]));
  for (const slot of plan.slots) result.set(slot.memory,result.get(slot.memory)+segmentBytes(state.get(slot.id)));
  return result;
}

function buildReplayIndex(plan, versions, state) {
  // The sampler includes every completion at the requested time, with tied
  // completions in schedule order (including zero-duration events).
  const completions = plan.events.filter(event => event.writes.length || event.releases.length)
    .sort((a, b) => a.endMs - b.endMs || a.order - b.order);
  const stride = Math.max(16, Math.ceil(completions.length / 32));
  const checkpoints = [new Map(state)];
  // finish replaces arrays; untouched slot contents are shared by checkpoints.
  for (let i = 0; i < completions.length; i++) {
    finish(state, completions[i], versions);
    if ((i + 1) % stride === 0) checkpoints.push(new Map(state));
  }

  const accesses = new Map(plan.slots.map(slot => [slot.id, []]));
  const eventById = new Map(plan.events.map(event => [event.id, event]));
  const dependencies = plan.events.map(event => event.after.map(id => eventById.get(id)));
  for (const [index, event] of plan.events.entries()) {
    for (const [refs, write] of [[event.reads, false], [event.writes, true]]) {
      for (const ref of refs) {
        if (!ref.bytes) continue;
        const version = versions.get(ref.version);
        const {start, end} = slotRange(ref, version);
        accesses.get(ref.slot).push({index, write, version, start, end});
      }
    }
  }
  const tensors = new Map(plan.tensors.map(tensor => [tensor.id, tensor]));
  return {versions, tensors, completions, stride, checkpoints, accesses, dependencies, eventById};
}

function replayOwnership(index, time) {
  const {completions, stride, checkpoints, versions} = index;
  let low = 0, high = completions.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (completions[middle].endMs <= time) low = middle + 1;
    else high = middle;
  }
  const checkpoint = Math.floor(low / stride);
  const state = new Map(checkpoints[checkpoint]);
  for (let i = checkpoint * stride; i < low; i++) finish(state, completions[i], versions);
  return state;
}

/** Compile validated JSON into a deterministic resource-constrained schedule.
 * `hardware` is the compiled hardware document the plan runs on; it supplies
 * capacities, labels and unit kinds, so the execution JSON keeps only data
 * positions, byte ranges and program events. */
export function compileExecution(input,hardware) {
  const spec=copyJSON(input);
  object(spec,'$');
  if (spec.version!==3) fail('version','Expected execution DSL version 3.');
  if (spec.kind!=='execution') fail('kind','Expected execution.');
  string(spec.id,'id'); string(spec.title,'title'); string(spec.hardware,'hardware');
  if (!hardware) fail('hardware','A compiled hardware document is required.');
  if (hardware.id!==spec.hardware) fail('hardware',`Plan targets ${spec.hardware}, hardware is ${hardware.id}.`);
  for (const field of ['memories','resources','hardwareView']) {
    if (own(spec,field)) fail(field,'Hardware composition, capacities and layout live in the hardware document; remove this field.');
  }
  const units=hardware.unitById;
  const tensors=indexed(spec.tensors,'tensors',EXECUTION_LIMITS.tensors);
  const slots=indexed(spec.slots,'slots',EXECUTION_LIMITS.slots);
  const versions=indexed(spec.versions,'versions',EXECUTION_LIMITS.versions);
  const eventMap=indexed(spec.events,'events',EXECUTION_LIMITS.events);
  for (const [name,map] of [['slots',slots],['versions',versions]]) if (!map.size) fail(name,'At least one item is required.');
  for (const tensor of tensors.values()) {
    const path=`tensors[${tensor.index}]`;
    tensor.label=string(tensor.label??tensor.id,`${path}.label`);
    string(tensor.dtype,`${path}.dtype`);
    tensor.shape=shape(tensor.shape,`${path}.shape`);
    const expected=shapeBytes(tensor.shape,tensor.dtype,`${path}.shape`);
    tensor.bytes=integer(tensor.bytes??expected,`${path}.bytes`);
    if (expected!==undefined && tensor.bytes!==expected) fail(`${path}.bytes`,'Byte count does not match shape and dtype.');
    string(tensor.color,`${path}.color`,true);
  }
  const placed=new Map();
  for (const slot of slots.values()) {
    const path=`slots[${slot.index}]`,memory=units[slot.memory];
    if (!memory) fail(`${path}.memory`,`Unknown hardware unit ${slot.memory}.`);
    if (memory.kind!=='memory') fail(`${path}.memory`,'Expected a memory unit.');
    slot.label=string(slot.label??slot.id,`${path}.label`);
    integer(slot.offsetBytes,`${path}.offsetBytes`); integer(slot.bytes,`${path}.bytes`,true);
    const end=add(slot.offsetBytes,slot.bytes,`${path}.bytes`);
    if (memory.capacityBytes!==undefined && end>memory.capacityBytes) fail(`${path}.bytes`,'Reserved slot exceeds memory capacity.','capacity');
    slot.allocation=slot.allocation??'logical';
    if (!['logical','physical'].includes(slot.allocation)) fail(`${path}.allocation`,'Expected logical or physical.');
    const previous=placed.get(slot.memory)||[];
    if (previous.some(other=>overlaps({start:slot.offsetBytes,end},{start:other.offsetBytes,end:other.offsetBytes+other.bytes}))) fail(`${path}.offsetBytes`,'Reserved slots overlap; reuse one slot through distinct versions.','capacity');
    previous.push(slot); placed.set(slot.memory,previous);
  }
  for (const version of versions.values()) {
    const path=`versions[${version.index}]`,tensor=reference(tensors,version.tensor,`${path}.tensor`),slot=reference(slots,version.slot,`${path}.slot`);
    if (version.tile!==undefined && typeof version.tile!=='string' && !(Number.isSafeInteger(version.tile)&&version.tile>=0)) fail(`${path}.tile`,'Expected a tile label or nonnegative integer.');
    version.shape=shape(version.shape??tensor.shape,`${path}.shape`);
    const expected=shapeBytes(version.shape,tensor.dtype,`${path}.shape`);
    version.bytes=integer(version.bytes??expected??tensor.bytes,`${path}.bytes`);
    if (own(spec.versions[version.index],'shape') && expected!==undefined && version.bytes!==expected) fail(`${path}.bytes`,'Version bytes do not match its shape and dtype.');
    version.offsetBytes=integer(version.offsetBytes??0,`${path}.offsetBytes`);
    if (add(version.offsetBytes,version.bytes,`${path}.bytes`)>slot.bytes) fail(`${path}.bytes`,'Version exceeds its reserved slot.','capacity');
    if (version.initial!==undefined && typeof version.initial!=='boolean') fail(`${path}.initial`,'Expected a boolean.');
    version.initial=version.initial??false;
    version.dtype=tensor.dtype; version.memory=slot.memory; version.label=version.label??tensor.label; version.color=version.color??tensor.color;
  }
  let references=0;
  function refs(value,path) {
    return array(value,path,EXECUTION_LIMITS.references,true).map((item,index)=>{
      if (++references>EXECUTION_LIMITS.references) fail(path,'Too many event references.','limit');
      const itemPath=`${path}[${index}]`; object(item,itemPath);
      const version=reference(versions,item.version,`${itemPath}.version`),slot=slots.get(version.slot);
      const offsetBytes=integer(item.offsetBytes??0,`${itemPath}.offsetBytes`);
      const bytes=integer(item.bytes??version.bytes-offsetBytes,`${itemPath}.bytes`);
      if (add(offsetBytes,bytes,`${itemPath}.bytes`)>version.bytes) fail(`${itemPath}.bytes`,'Access exceeds its version range.','bounds');
      return {...item,version:version.id,offsetBytes,bytes,slot:slot.id,memory:slot.memory,absoluteOffsetBytes:slot.offsetBytes+version.offsetBytes+offsetBytes};
    });
  }
  for (const event of eventMap.values()) {
    const path=`events[${event.index}]`;
    event.label=string(event.label??event.id,`${path}.label`);
    if (!KINDS.has(event.kind)) fail(`${path}.kind`,'Expected transfer, compute, sync or release.');
    if (event.resource!==undefined) {
      const unit=units[event.resource];
      if (!unit) fail(`${path}.resource`,`Unknown hardware unit ${event.resource}.`);
      if (event.kind!=='release' && unit.kind!==event.kind) fail(`${path}.resource`,'Resource kind does not match the event kind.');
    }
    event.after=array(event.after,`${path}.after`,EXECUTION_LIMITS.references,true);
    const deps=new Set();
    event.after.forEach((id,index)=>{
      if (++references>EXECUTION_LIMITS.references) fail(`${path}.after`,'Too many event references.','limit');
      reference(eventMap,id,`${path}.after[${index}]`);
      if (id===event.id || deps.has(id)) fail(`${path}.after[${index}]`,'Self or repeated dependency.','dependency');
      deps.add(id);
    });
    event.reads=refs(event.reads,`${path}.reads`); event.writes=refs(event.writes,`${path}.writes`);
    event.releases=array(event.releases,`${path}.releases`,EXECUTION_LIMITS.references,true);
    const released=new Set();
    event.releases.forEach((id,index)=>{
      if (++references>EXECUTION_LIMITS.references) fail(`${path}.releases`,'Too many event references.','limit');
      reference(versions,id,`${path}.releases[${index}]`);
      if (released.has(id)) fail(`${path}.releases[${index}]`,'Repeated release.');
      released.add(id);
    });
    event.durationMs=duration(event.durationMs??0,`${path}.durationMs`);
    event.timeBasis=event.timeBasis??spec.timeBasis??'demo';
    if (!TIME_BASES.has(event.timeBasis)) fail(`${path}.timeBasis`,'Expected demo, estimate or measured.');
    event.evidence=array(event.evidence,`${path}.evidence`,64,true);
    event.evidence.forEach((evidence,index)=>{
      const p=`${path}.evidence[${index}]`;object(evidence,p);
      if (!EVIDENCE_KINDS.has(evidence.kind)) fail(`${p}.kind`,'Expected source, official, assumption or measured.');
      string(evidence.label,`${p}.label`);
      for (const key of ['path','url']) string(evidence[key],`${p}.${key}`,true);
      if (evidence.line!==undefined) integer(evidence.line,`${p}.line`,true);
    });
    if (event.route!==undefined) {
      object(event.route,`${path}.route`);
      for (const key of ['from','to','label']) string(event.route[key],`${path}.route.${key}`);
    }
    const readBytes=event.reads.reduce((sum,ref)=>add(sum,ref.bytes,`${path}.reads`),0);
    const writeBytes=event.writes.reduce((sum,ref)=>add(sum,ref.bytes,`${path}.writes`),0);
    if (event.kind==='transfer' && (!readBytes || readBytes!==writeBytes || readBytes>1024)) fail(path,'A transfer event must conserve 1–1024 bytes; describe each display packet explicitly.','conservation');
    for (let i=0;i<event.writes.length;i++) for (let j=0;j<i;j++) {
      const a=event.writes[i],b=event.writes[j];
      if (a.slot===b.slot && overlaps(slotRange(a,versions.get(a.version)),slotRange(b,versions.get(b.version)))) fail(`${path}.writes[${i}]`,'Writes in one event overlap.','ownership');
    }
  }
  // Stable topological scheduling; each resource is an exclusive serial lane.
  const children=new Map([...eventMap.keys()].map(id=>[id,[]])),indegree=new Map();
  for (const event of eventMap.values()) {
    indegree.set(event.id,event.after.length);
    for (const id of event.after) children.get(id).push(event.id);
  }
  const heap=[];
  function push(event) { let i=heap.length;heap.push(event);while(i){const parent=(i-1)>>1;if(heap[parent].index<=event.index)break;heap[i]=heap[parent];i=parent;}heap[i]=event; }
  function pop() { const first=heap[0],last=heap.pop();if(heap.length){let i=0;while(i*2+1<heap.length){let child=i*2+1;if(child+1<heap.length&&heap[child+1].index<heap[child].index)child++;if(heap[child].index>=last.index)break;heap[i]=heap[child];i=child;}heap[i]=last;}return first; }
  for (const event of eventMap.values()) if (!event.after.length) push(event);
  const resourceLast=new Map(),scheduled=[];
  while(heap.length) {
    const event=pop(),previous=resourceLast.get(event.resource);
    event.dependencyReadyMs=event.after.reduce((max,id)=>Math.max(max,eventMap.get(id).endMs),0);
    event.resourceReadyMs=previous?.endMs??0;
    if (previous) event.resourcePredecessor=previous.id;
    event.startMs=Math.max(event.dependencyReadyMs,event.resourceReadyMs);
    event.endMs=duration(event.startMs+event.durationMs,`events[${event.index}].durationMs`);
    event.order=scheduled.length;
    scheduled.push(event);
    if (event.resource!==undefined) resourceLast.set(event.resource,event);
    for (const id of children.get(event.id)) {indegree.set(id,indegree.get(id)-1);if(indegree.get(id)===0)push(eventMap.get(id));}
  }
  if (scheduled.length!==eventMap.size) {
    const event=[...eventMap.values()].find(event=>indegree.get(event.id)>0);
    fail(`events[${event.index}].after`,'Cyclic event dependency.','dependency');
  }
  // Only units this program touches are part of the plan, in hardware order.
  const usedMemories=new Set([...slots.values()].map(slot=>slot.memory));
  const usedResources=new Set([...eventMap.values()].map(event=>event.resource).filter(id=>id!==undefined));
  const memories=hardware.units.filter(unit=>unit.kind==='memory'&&usedMemories.has(unit.id));
  const resources=hardware.units.filter(unit=>unit.kind!=='memory'&&usedResources.has(unit.id));
  const memoryById=new Map(memories.map(memory=>[memory.id,memory]));
  const plan={version:3,kind:'execution-plan',id:spec.id,title:spec.title,hardware:spec.hardware,
    tensors:[...tensors.values()],resources,memories,slots:[...slots.values()],versions:[...versions.values()],events:[...eventMap.values()],
    durationMs:scheduled.reduce((max,event)=>Math.max(max,event.endMs),0)};
  const bases=new Set(plan.events.map(event=>event.timeBasis));plan.timeBasis=bases.size===1?[...bases][0]:bases.size?'mixed':spec.timeBasis??'demo';
  // Prove byte readiness and conflicting accesses against the resulting schedule.
  const initial=initialState(plan),state=new Map(initial),active=new Map(),releasedVersions=new Set();
  const peakLive=memoryLive(plan,state);
  function updatePeaks(){for(const [id,bytes]of memoryLive(plan,state))peakLive.set(id,Math.max(peakLive.get(id),bytes));}
  function complete(event) {
    active.delete(event.id);
    for (const id of event.releases) {
      const version=versions.get(id);
      for (const running of active.values()) if ([...running.reads,...running.writes].some(ref=>ref.version===id && ref.bytes)) fail(`events[${event.index}].releases`,`Release of ${id} races active accessor ${running.id}.`,'hazard');
      // Release removes only this version, never a newer alias in the same slot.
      if (!version) fail(`events[${event.index}].releases`,'Unknown version.');
      releasedVersions.add(id);
    }
    finish(state,event,versions);updatePeaks();
  }
  for (const action of milestones(scheduled)) {
    const event=action.event;
    if (action.phase===0) {complete(event);continue;}
    for (const [index,write] of event.writes.entries()) if (releasedVersions.has(write.version)) fail(`events[${event.index}].writes[${index}]`,`Version ${write.version} has been explicitly released; declare a new version for reuse.`,'lifetime');
    for (const [index,read] of event.reads.entries()) {
      const range=slotRange(read,versions.get(read.version));
      if (!ready(state.get(read.slot),range.start,range.end,read.version)) fail(`events[${event.index}].reads[${index}]`,`Version ${read.version} bytes ${read.offsetBytes}…${read.offsetBytes+read.bytes} are not ready or have been overwritten/released.`,'readiness');
    }
    for (const running of active.values()) {
      for (const a of event.writes) for (const b of [...running.reads,...running.writes]) if (a.slot===b.slot && overlaps(slotRange(a,versions.get(a.version)),slotRange(b,versions.get(b.version)))) fail(`events[${event.index}].writes`,`Write races ${running.id} on slot ${a.slot}.`,'hazard');
      for (const a of event.reads) for (const b of running.writes) if (a.slot===b.slot && overlaps(slotRange(a,versions.get(a.version)),slotRange(b,versions.get(b.version)))) fail(`events[${event.index}].reads`,`Read races writer ${running.id} on slot ${a.slot}.`,'hazard');
    }
    active.set(event.id,event);
    if (event.endMs===event.startMs) complete(event);
  }
  const allocated=new Map(plan.memories.map(memory=>[memory.id,0]));
  for(const slot of plan.slots)allocated.set(slot.memory,add(allocated.get(slot.memory),slot.bytes,'slots'));
  const contributions=plan.events.filter(isDataMovement).map(event=>({id:event.id,event:event.id,label:event.label,bytes:event.reads.reduce((sum,ref)=>sum+ref.bytes,0),readBytes:event.reads.reduce((sum,ref)=>sum+ref.bytes,0),writeBytes:event.writes.reduce((sum,ref)=>sum+ref.bytes,0),gmReadBytes:event.reads.filter(ref=>memoryById.get(ref.memory).offchip).reduce((sum,ref)=>sum+ref.bytes,0),gmWriteBytes:event.writes.filter(ref=>memoryById.get(ref.memory).offchip).reduce((sum,ref)=>sum+ref.bytes,0),durationMs:event.durationMs,timeBasis:event.timeBasis,evidence:event.evidence,...(event.route?{route:event.route}:{})}));
  const memoryMetrics=plan.memories.map(memory=>({id:memory.id,memory:memory.id,label:memory.label,capacityBytes:memory.capacityBytes??null,peakLiveBytes:peakLive.get(memory.id),peakAllocatedBytes:allocated.get(memory.id),allocatedBytes:allocated.get(memory.id),readBytes:plan.events.reduce((sum,event)=>event.reads.filter(ref=>ref.memory===memory.id).reduce((n,ref)=>add(n,ref.bytes,`${memory.id}.readBytes`),sum),0),writeBytes:plan.events.reduce((sum,event)=>event.writes.filter(ref=>ref.memory===memory.id).reduce((n,ref)=>add(n,ref.bytes,`${memory.id}.writeBytes`),sum),0)}));
  plan.metrics={durationMs:plan.durationMs,timeBasis:plan.timeBasis,gmReadBytes:contributions.reduce((sum,item)=>sum+item.gmReadBytes,0),gmWriteBytes:contributions.reduce((sum,item)=>sum+item.gmWriteBytes,0),transferBytes:contributions.reduce((sum,item)=>sum+item.bytes,0),transferEvents:plan.events.filter(event=>event.kind==='transfer').length,dataMovementEvents:contributions.length,transferContributions:contributions,transfers:contributions,memories:memoryMetrics,memoryPeaks:Object.fromEntries(memoryMetrics.map(item=>[item.id,item])),resources:plan.resources.map(resource=>({id:resource.id,busyMs:plan.events.filter(event=>event.resource===resource.id).reduce((sum,event)=>sum+event.durationMs,0)}))};
  replayIndexes.set(plan, buildReplayIndex(plan, versions, initial));
  return freeze(plan);
}

/** Byte ownership is committed at event completion; reservations never disappear. */
export function sampleExecution(plan,timeMs) {
  if (!plan || plan.kind!=='execution-plan') fail('plan','Expected a compiled execution plan.');
  if (!Number.isFinite(timeMs)) fail('timeMs','Expected a finite sample time.');
  const time=Math.max(0,Math.min(plan.durationMs,timeMs));
  const index = replayIndexes.get(plan) ?? buildReplayIndex(plan,
    new Map(plan.versions.map(version => [version.id, version])), initialState(plan));
  const {versions, tensors, accesses, dependencies, eventById} = index;
  const state = replayOwnership(index, time);
  const events=plan.events.map((event,eventIndex)=>{
    const status=time>=event.endMs?'complete':time>=event.startMs?'active':'pending';
    const waitReasons=[];
    if(status==='pending'){
      for (const {id, label, endMs} of dependencies[eventIndex]) {
        if (endMs > time) waitReasons.push({kind:'dependency', id, label});
      }
      const previous = eventById.get(event.resourcePredecessor);
      if (previous?.endMs > time) waitReasons.push({kind:'resource', id:previous.id, label:previous.label, resource:event.resource});
    }
    return {...event,state:status,progress:status==='complete'?1:status==='pending'?0:event.durationMs?(time-event.startMs)/event.durationMs:1,waitReasons};
  });
  const activeEvents=events.filter(event=>event.state==='active');
  const liveByMemory = new Map(plan.memories.map(memory => [memory.id, 0]));
  const slots=plan.slots.map(slot=>{
    const owned = state.get(slot.id);
    const segments=owned.map(segment=>{const version=versions.get(segment.version),tensor=tensors.get(version.tensor);return {...segment,tensor:version.tensor,tile:version.tile,shape:version.shape,dtype:tensor.dtype,label:tensor.label,color:tensor.color,versionOffsetBytes:segment.start-version.offsetBytes};});
    const pending=[],lockReasons=[];
    for (const access of accesses.get(slot.id)) {
      const event = events[access.index];
      if (event.state === 'complete') continue;
      const {start, end, version, write} = access;
      if (write) {
        pending.push({start,end,version:version.id,tensor:version.tensor,tile:version.tile,shape:version.shape,dtype:version.dtype,event:event.id,state:event.state,progress:event.progress,startMs:event.startMs,endMs:event.endMs});
        if (event.state === 'active') lockReasons.push({kind:'pending-write',event:event.id,version:version.id,start,end});
      } else if (owned.some(segment => segment.version === version.id && overlaps(segment, access))) {
        lockReasons.push({kind:event.state==='active'?'active-read':'future-read',event:event.id,version:version.id,start,end});
      }
    }
    pending.sort((a,b)=>a.startMs-b.startMs||a.start-b.start);
    const reading=lockReasons.some(reason=>reason.kind==='active-read');
    const writing=lockReasons.some(reason=>reason.kind==='pending-write');
    const validBytes=segmentBytes(segments),reusable=lockReasons.length===0;
    liveByMemory.set(slot.memory, liveByMemory.get(slot.memory) + validBytes);
    const status=writing?'writing':reading?'reading':!validBytes&&pending.length?'reserved':reusable?'reusable':validBytes===slot.bytes?'ready':validBytes?'partial':'reserved';
    return {...slot,allocatedBytes:slot.bytes,validBytes,segments,pending,reading,writing,reusable,state:status,protectedBy:[...new Set(lockReasons.map(reason=>reason.event))],lockReasons};
  });
  const memories=plan.memories.map(memory=>({...memory,allocatedBytes:plan.metrics.memoryPeaks[memory.id].peakAllocatedBytes,validBytes:liveByMemory.get(memory.id),peakLiveBytes:plan.metrics.memoryPeaks[memory.id].peakLiveBytes,peakAllocatedBytes:plan.metrics.memoryPeaks[memory.id].peakAllocatedBytes}));
  const transfers=activeEvents.filter(event=>event.kind==='transfer');
  return {timeMs:time,durationMs:plan.durationMs,complete:events.every(event=>event.state==='complete'),events,activeEvents,transfers,slots,memories,slotById:Object.fromEntries(slots.map(slot=>[slot.id,slot])),memoryById:Object.fromEntries(memories.map(memory=>[memory.id,memory])),metrics:plan.metrics};
}

export function executionMetrics(plan) {
  if(!plan||plan.kind!=='execution-plan')fail('plan','Expected a compiled execution plan.');
  return plan.metrics;
}
