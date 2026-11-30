import {compileExecution,sampleExecution} from './execution-model.js';
/** Validate stage handoffs without treating independent kernel layouts as one allocation. */
export function executionWorkflowManifest(stages,hardware) {
  if(!Array.isArray(stages)||!stages.length)throw new Error('Workflow needs at least one stage.');
  if(!hardware)throw new Error('Workflow needs a compiled hardware document.');
  const producers=new Map(),edges=[],ids=new Set();
  function descriptor(spec,port){
    const v=spec.versions.find(v=>v.id===port.version),t=v&&spec.tensors.find(t=>t.id===v.tensor);
    const slot=v&&spec.slots.find(s=>s.id===v.slot),memory=slot&&hardware.unitById[slot.memory];
    if(!v||!t||!memory?.offchip)throw new Error(`${spec.id}: ${port.key} must name a GM version.`);
    return {version:v.id,dtype:t.dtype,shape:v.shape??t.shape,bytes:v.bytes??t.bytes,initial:!!v.initial};
  }
  const summary=stages.map((spec,index)=>{
    if(ids.has(spec.id))throw new Error(`Duplicate workflow stage ${spec.id}`);ids.add(spec.id);
    const boundary=spec.metadata?.boundary;if(!boundary)throw new Error(`${spec.id}: missing stage boundary.`);
    if(!Array.isArray(boundary.inputs)||!Array.isArray(boundary.outputs))throw new Error(`${spec.id}: invalid stage boundary.`);
    const seen=new Map(),slices=new Map();
    for(const port of boundary.inputs){
      if(typeof port.key!=='string'||!port.key)throw new Error(`${spec.id}: invalid input key.`);
      if(seen.has(port.key)&&(!port.slice||seen.get(port.key)!=='slice'))throw new Error(`${spec.id}: duplicate input ${port.key}`);
      seen.set(port.key,port.slice?'slice':'whole');
      const current=descriptor(spec,port),producer=producers.get(port.key);
      if(!current.initial)throw new Error(`${spec.id}: stage input ${port.key} is not initially available.`);
      // Only the first stage and explicitly external initial states have no prior producer.
      if(!producer&&index>0&&!port.external)throw new Error(`${spec.id}: no producer for ${port.key}`);
      if(producer){
        if(current.dtype!==producer.dtype)throw new Error(`${spec.id}: incompatible dtype for ${port.key}`);
        if(port.slice){
          const {axis,start,length}=port.slice,shape=[...producer.shape];
          if(!Number.isInteger(axis)||axis<0||axis>=shape.length||!Number.isInteger(start)||start<0||!Number.isInteger(length)||length<=0||start+length>shape[axis])throw new Error(`${spec.id}: invalid slice for ${port.key}`);
          shape[axis]=length;
          if(JSON.stringify(shape)!==JSON.stringify(current.shape)||current.bytes!==producer.bytes*length/producer.shape[axis])throw new Error(`${spec.id}: incompatible slice shape/bytes for ${port.key}`);
          const group=slices.get(port.key)??{axis,total:producer.shape[axis],ranges:[]};
          if(group.axis!==axis)throw new Error(`${spec.id}: mixed slice axes for ${port.key}`);
          group.ranges.push([start,start+length]);slices.set(port.key,group);
        }else for(const field of ['shape','bytes'])if(JSON.stringify(current[field])!==JSON.stringify(producer[field]))throw new Error(`${spec.id}: incompatible ${field} for ${port.key}`);
        edges.push({key:port.key,from:producer.stage,to:spec.id,fromVersion:producer.version,toVersion:current.version,dtype:current.dtype,shape:current.shape,bytes:current.bytes,...(port.slice?{slice:port.slice}:{})});
      }
    }
    for(const [key,group]of slices){let end=0;for(const [start,next]of group.ranges.sort((a,b)=>a[0]-b[0])){if(start!==end)throw new Error(`${spec.id}: missing or overlapping slice for ${key}`);end=next;}if(end!==group.total)throw new Error(`${spec.id}: incomplete slices for ${key}`);}
    const plan=compileExecution(spec,hardware),final=sampleExecution(plan,plan.durationMs);
    const outputKeys=new Set();
    for(const port of boundary.outputs){
      if(typeof port.key!=='string'||!port.key||outputKeys.has(port.key))throw new Error(`${spec.id}: invalid or duplicate output ${port.key}`);
      outputKeys.add(port.key);
      const current=descriptor(spec,port);
      if(current.initial)throw new Error(`${spec.id}: output ${port.key} must be produced by events.`);
      if(!spec.events.some(e=>e.writes?.some(r=>r.version===current.version)))throw new Error(`${spec.id}: unwritten output ${port.key}`);
      const version=plan.versions.find(v=>v.id===current.version);
      const liveBytes=final.slotById[version.slot].segments.filter(r=>r.version===version.id).reduce((sum,r)=>sum+r.end-r.start,0);
      if(liveBytes!==version.bytes)throw new Error(`${spec.id}: output ${port.key} is not fully available at stage completion.`);
      producers.set(port.key,{...current,stage:spec.id});
    }
    return {id:spec.id,title:spec.title,stage:spec.metadata.stage,inputCount:boundary.inputs.length,outputCount:boundary.outputs.length};
  });
  return {stages:summary,edges};
}
