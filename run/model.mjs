import {HARDWARE} from './hardware.mjs';
import {validateCorrelation} from './correlation.mjs';
import {mlirOwnership} from './mlir-ownership.mjs';
export const format='operator-run/1';
function check(condition,message){if(!condition)throw Error(message)}
const text=x=>typeof x==='string' && x.length>0;
export function compatible(a,b){
  for(const key of ['build','target','launch']){
    check(text(a?.[key])&&a[key]===b?.[key],'identity mismatch: '+key);
  }
}
const stageKinds = {load:'transfer',store:'transfer',vadd:'compute',vbrc:'compute',
  set_flag:'sync',wait_flag:'sync',barrier:'sync'};
function nodeLocation(graph,node){
  return (graph.sourceFile || graph.name)+':'+node.line+':'+(node.column ?? 1)+' ('+node.id+')';
}
function validatePhysicalAccesses(node,kind,at){
  const {stage,reads,writes}=node;
  if(kind==='transfer'){
    check(reads.length>0 && writes.length>0,'missing '+stage+' transfer reads or writes at '+at);
  }
  if(stage==='load' || stage==='store'){
    const [read]=reads,[write]=writes;
    check(reads.length===1 && writes.length===1 && read.size===write.size &&
      (stage==='load' ? read.space==='gm' && write.space!=='gm' : read.space!=='gm' && write.space==='gm'),
      'invalid '+stage+' memory direction at '+at);
  }
  if(kind==='compute'){
    check(writes.length>0,'missing '+stage+' compute writes at '+at);
  }
  if(stage==='vadd' || stage==='vbrc'){
    check(reads.length===(stage==='vadd'?2:0) && writes.length===1 &&
      reads.every(read=>read.space===writes[0].space && read.size===writes[0].size),
      'invalid '+stage+' vector reads or writes at '+at);
  }
}
function validatePaths(graph,node,hardware){
  if(!Object.hasOwn(node,'paths'))return;
  const paths=node.paths, location=node.id+'.paths';
  check(paths && typeof paths==='object' && !Array.isArray(paths),'invalid '+location);
  check(graph.capabilities?.representativeRoutes!==false,'unexpected '+location);
  for(const [lane,segments] of Object.entries(paths)){
    const group=hardware.views.cv.groups.find(group=>group.id.toUpperCase()===lane);
    check(group && Array.isArray(segments),'invalid '+location+'.'+lane);
    const kinds=[];
    for(const [i,segment] of segments.entries()){
      const at=location+'.'+lane+'['+i+']';
      check(segment && [segment.from,segment.to,segment.resource].every(text),'invalid route at '+at);
      const links=hardware?.views?.cv?.links;
      const link=links.find(l=>l.from===segment.from && l.to===segment.to && l.resource===segment.resource
        && (segment.kind===undefined || segment.kind===l.kind));
      check(link,'unknown directed route at '+at);
      kinds.push(link.kind);
      check(i===0 || segments[i-1].to===segment.from,'disconnected route at '+at);
    }
    if(!segments.length){
      check(node.kind!=='transfer' && node.kind!=='compute','missing route at '+location+'.'+lane);
      continue;
    }
    const ub=group.memories.find(memory=>/^ub\d+$/.test(memory));
    const points=[segments[0].from,...segments.map(segment=>segment.to)];
    const kind=node.kind ?? (Object.hasOwn(stageKinds,node.stage) ? stageKinds[node.stage] : undefined);
    const spaces=(endpoint,accesses)=>accesses.length && accesses.every(access=>
      access.space===endpoint || access.space==='ub' && endpoint===ub);
    const logical=graph.capabilities?.physicalRanges===false || graph.adapter==='pto-stage' && !node.reads.length && !node.writes.length;
    const ends=logical ? {load:['gm',ub],store:[ub,'gm'],vadd:[ub,ub]}[node.stage] : null;
    const forward=ends ? points[0]===ends[0] && points.at(-1)===ends[1] :
      (kind==='compute' && !node.reads.length ?
        points[0]===group.id || node.kind===undefined && spaces(points[0],node.writes) :
        spaces(points[0],node.reads))
        && spaces(points.at(-1),node.writes);
    const computeAt=points.indexOf(group.id);
    const routedCompute=computeAt>=0 && kinds[computeAt]==='write' &&
      (computeAt===0 || kinds[computeAt-1]==='read') &&
      kinds.every((kind,index)=>kind===(index===computeAt ? 'write' : index===computeAt-1 ? 'read' : 'transfer'));
    check(forward && segments.every(segment=>group.resources.includes(segment.resource))
      && (kind==='compute' ? routedCompute : kind==='transfer' && kinds.every(kind=>kind==='transfer')),
      'route does not match '+node.stage+' at '+location+'.'+lane+' '+nodeLocation(graph,node));
  }
}

function memoryKey(node,access){
  // The IR projection orders operations within one logical block.
  return JSON.stringify([node.block ?? null,access.space,access.base]);
}
function intersection(slot,range){
  return slot.start < range.end && range.start < slot.end;
}
function replaceRange(slots,range,replace){
  const next=[];
  let cursor=range.start;
  for(const slot of slots){
    if(slot.end<=range.start){next.push(slot);continue}
    if(slot.start>=range.end)break;
    if(slot.start<range.start)next.push({...slot,end:range.start});
    const start=Math.max(slot.start,range.start),end=Math.min(slot.end,range.end);
    if(cursor<start)next.push(replace(null,cursor,start));
    next.push(replace(slot,start,end));
    cursor=end;
    if(slot.end>range.end)next.push({...slot,start:range.end});
  }
  if(cursor<range.end)next.push(replace(null,cursor,range.end));
  return [...next,...slots.filter(slot=>slot.start>=range.end)];
}
// A validated graph with only block-local edges can replay one block independently.
const replayBlocks=new WeakMap();
export function replayMemory(graph,selected){
  const allocations=new Map(), processed=new Map(), blocks=new Map();
  const fail=(node,message)=>check(false,message+' at '+nodeLocation(graph,node)+' block '+(node.block??'unspecified'));
  const sequence=selected && replayBlocks.get(graph)?.get(selected.block??null);
  for(const node of sequence || graph.nodes){
    const block=node.block ?? null;
    if(!blocks.has(block))blocks.set(block,{tails:new Map(),signals:new Map()});
    const {tails,signals}=blocks.get(block);
    const dependencies=new Set();
    const queue=[...node.after];
    while(queue.length){
      const id=queue.pop();
      if(dependencies.has(id))continue;
      dependencies.add(id);
      queue.push(...processed.get(id).node.after);
    }
    const ordered=(version)=>!version || dependencies.has(version.writer);
    const samePipe=(version)=>node.pipe && version.pipe===node.pipe && version.block===block;
    const ready=(version)=>samePipe(version) || version.completions.some(id=>dependencies.has(id));
    const requireAccess=(version,range,action)=>{
      if(!ordered(version))fail(node,'missing dependency on '+version.writer+' for '+action+' '+range);
      if(version && !ready(version))fail(node,'unsynchronized '+action+' '+range+' from '+version.writer);
    };
    const complete=(version)=>{
      version.completions.push(node.id);
      version.readyLine??=node.line;
    };
    const pipeTail=tails.get(node.pipe);
    const fence=blocks.get(block).fence;
    if(fence && !dependencies.has(fence))fail(node,'missing barrier dependency on '+fence);
    if(pipeTail && !dependencies.has(pipeTail))fail(node,'missing pipeline dependency on '+pipeTail);
    const accessRange=(access)=>({...access,end:access.start+access.size});
    const describe=(access)=>access.space+'/'+access.base+' ['+access.start+', '+access.end+')';
    for(const access of node.reads.filter(access=>access.size)){
      const range=accessRange(access),key=memoryKey(node,access);
      const slots=allocations.get(key) || [];
      const implicitInput=access.space==='gm';
      let cursor=range.start;
      for(const slot of slots.filter(slot=>intersection(slot,range))){
        if(slot.start>cursor && !implicitInput)fail(node,'uninitialized read '+describe(range));
        if(!slot.latest?.entry)requireAccess(slot.latest,describe({...range,
          start:Math.max(range.start,slot.start),end:Math.min(range.end,slot.end)}),'read');
        cursor=Math.max(cursor,slot.end);
      }
      if(cursor<range.end && !implicitInput)fail(node,'uninitialized read '+describe(range));
      allocations.set(key,replaceRange(slots,range,(slot,start,end)=>{
        const entry=slot || {latest:{entry:true,value:access.base,completions:[]},versions:[],previous:[]};
        return {...entry,space:access.space,base:access.base,block,start,end,
          readers:[...(slot?.readers || []),node.id]};
      }));
    }
    const writes=[];
    for(const access of node.writes.filter(access=>access.size)){
      const range=accessRange(access),key=memoryKey(node,access),slots=allocations.get(key) || [];
      const version={value:node.value||node.id,writer:node.id,pipe:node.pipe,block,line:node.line,completions:[]};
      if(!node.pipe)complete(version);
      allocations.set(key,replaceRange(slots,range,(slot,start,end)=>{
        const prior=slot?.latest;
        if(prior?.writer===node.id)fail(node,'overlapping writes '+describe(range));
        if(!prior?.entry)requireAccess(prior,describe(range),'overwrite');
        for(const reader of slot?.readers || []){
          if(reader!==node.id)requireAccess(processed.get(reader).execution,describe(range),'reuse after reader');
        }
        return {space:access.space,base:access.base,block,start,end,latest:version,
          versions:[...(prior?.entry ? [prior] : slot?.versions || []),version],readers:[],
          previous:prior ? [prior.entry ? prior.value : prior.value+'@'+prior.writer] : []};
      }));
      writes.push(version);
    }
    const execution={writer:node.id,pipe:node.pipe,block,line:node.line,completions:[]};
    if(!node.pipe)complete(execution);
    const completePrior=(at,pipe)=>{
      for(const id of at){
        const event=processed.get(id);
        if(event.execution.block===block && (pipe==='PIPE_ALL' || event.node.pipe===pipe)){
          complete(event.execution);
          event.writes.forEach(complete);
        }
      }
    };
    if(node.stage==='set_flag' || node.stage==='wait_flag'){
      const [from,to,event,...extra]=typeof node.flag==='string' ? node.flag.split('/') : [];
      if(!from || !to || !event || extra.length || node.pipe!==(node.stage==='set_flag'?from:to)){
        fail(node,'invalid synchronization flag');
      }
      if(node.stage==='set_flag'){
        if(signals.has(node.flag))fail(node,'flag set twice '+node.flag);
        signals.set(node.flag,{id:node.id,dependencies});
      }else{
        const signal=signals.get(node.flag);
        if(!signal || !dependencies.has(signal.id))fail(node,'missing set dependency for flag '+node.flag);
        completePrior(signal.dependencies,from);
        signals.delete(node.flag);
      }
    }
    if(node.stage==='barrier'){
      if(node.pipe==='PIPE_ALL'){
        for(const tail of tails.values()){
          if(!dependencies.has(tail))fail(node,'missing barrier dependency on '+tail);
        }
        blocks.get(block).fence=node.id;
      }
      completePrior(dependencies,node.pipe);
    }
    if(node.pipe && node.pipe!=='PIPE_ALL')tails.set(node.pipe,node.id);
    processed.set(node.id,{node,execution,writes});
    if(node.id===selected?.id)break;
  }
  if(!selected){
    for(const {signals} of blocks.values()){
      for(const signal of signals.values())fail(processed.get(signal.id).node,'unconsumed synchronization flag');
    }
    return [];
  }
  const result=[];
  for(const slots of allocations.values()){
    for(const {space,base,block,start,end,latest,versions,previous} of slots){
      if(!latest || block!==(selected.block ?? null))continue;
      const snapshot=version=>version && (version.entry ? {entry:true,value:version.value} :
        {value:version.value,writer:version.writer,line:version.line,readyLine:version.readyLine});
      result.push({space,base,start,end,...snapshot(latest),previous:[...previous],
        committed:snapshot(latest.entry ? latest : versions.findLast(version=>version.entry || version.completions.length)),
        pending:latest.entry || latest.completions.length ? undefined : snapshot(latest)});
    }
  }
  return result.sort((a,b)=>a.space.localeCompare(b.space)||a.base.localeCompare(b.base)||a.start-b.start);
}
export function validate(run){
  check(run?.format===format,'unknown document format');
  check(typeof run.hardware==='string' && Array.isArray(run.timelines)&&Array.isArray(run.links),'invalid run envelope');
  const graph=run.graph, nodes=new Map(), timelines=new Map();
  if(graph){
    check(text(graph.source)&&text(graph.name)&&Array.isArray(graph.nodes),'invalid graph');
    check(Object.hasOwn(HARDWARE,run.hardware),'unknown graph hardware: '+run.hardware);
    const hardware=HARDWARE[run.hardware];
    if(graph.capabilities!==undefined){
      check(typeof graph.capabilities?.physicalRanges==='boolean' &&
        typeof graph.capabilities?.representativeRoutes==='boolean','invalid graph capabilities');
      if(graph.adapter==='hivm' || graph.adapter==='pto-stage'){
        check(graph.capabilities.physicalRanges===(graph.adapter==='hivm'),
          'invalid physicalRanges for '+graph.adapter+' graph '+(graph.sourceFile || graph.name));
      }
    }
    compatible(graph.identity,graph.identity);
    const source=graph.source.split('\n'),lines=source.length;
    const owners=['hivm','pto-stage'].includes(graph.adapter) && mlirOwnership(graph.source);
    const blockNodes=new Map();
    let isolated=true;
    const capacity=space=>hardware.units.find(unit=>unit.id===(space==='ub'?'ub0':space))?.capacityBytes;
    if(graph.allocations!==undefined){
      check(Array.isArray(graph.allocations),'invalid allocations');
      for(const a of graph.allocations){
        check(a && text(a.base) && [a.start,a.size,a.start+a.size].every(Number.isSafeInteger) &&
          a.start>=0 && a.size>=0 && a.start+a.size<=(capacity(a.space)??Infinity),
          'invalid allocation '+JSON.stringify(a));
      }
    }
    replayBlocks.delete(graph);
    const logicalProducers=new Map();
    for(const n of graph.nodes){
      check(text(n.id)&&!nodes.has(n.id)&&text(n.stage)&&Number.isInteger(n.line)&&n.line>0&&n.line<=lines,'invalid node/source anchor');
      const at=nodeLocation(graph,n);
      if(owners)check(owners.owner(n.line,n.column??(source[n.line-1].search(/\S/)+1))===graph.name,
        'kernel mismatch: source anchor '+at+' block '+(n.block??'unspecified'));
      check(Array.isArray(n.after)&&n.after.every(id=>nodes.has(id)),'invalid dependency at '+at);
      const block=n.block??null;
      if(!blockNodes.has(block))blockNodes.set(block,[]);
      blockNodes.get(block).push(n);
      if(n.after.some(id=>(nodes.get(id).block??null)!==block))isolated=false;
      for(const key of ['coreType','pipe'])check(n[key]===undefined || text(n[key]),'invalid '+key+' at '+at);
      const kind=Object.hasOwn(stageKinds,n.stage) ? stageKinds[n.stage] : undefined;
      check(n.kind===undefined || ['transfer','compute','sync','control'].includes(n.kind)
        && (!kind || n.kind===kind),'invalid node kind at '+at);
      for(const list of [n.reads,n.writes]){
        check(Array.isArray(list),'missing memory accesses at '+at);
        for(const r of list){
          const where=at+' block '+(block??'unspecified')+' '+r?.space+'/'+r?.base+' ['+r?.start+', '+(r?.start+r?.size)+')';
          check(r && (r.space==='ub' ? Object.hasOwn(hardware.views.cv.memories,'ub0') :
          Object.hasOwn(hardware.views.cv.memories,r.space))&&text(r.base)&&
          [r.start,r.size,r.limit].every(Number.isSafeInteger)&&r.start>=0&&r.size>=0&&
          r.start+r.size<=r.limit && r.start+r.size<=(capacity(r.space)??Infinity),'invalid range at '+where);
          if(graph.allocations!==undefined || r.allocation!==undefined){
            const a=graph.allocations?.[r.allocation];
            check(Number.isSafeInteger(r.allocation) && a && a.space===r.space && a.base===r.base &&
              (a.block??null)===block && a.start<=r.start && r.start+r.size<=a.start+a.size,
              'outside allocation at '+where);
          }
        }
      }
      if((n.kind ?? kind)==='sync'){
        check(!n.reads.length && !n.writes.length,'unexpected sync memory accesses at '+at);
        if(kind==='sync')check(text(n.pipe),'missing '+n.stage+' pipeline at '+at);
      }
      if(graph.adapter==='pto-stage' || graph.capabilities?.physicalRanges===false){
        check(!n.reads.length && !n.writes.length,'physical memory in logical graph at '+at);
        if(graph.adapter==='pto-stage'){
          check(Array.isArray(n.inputs) && n.inputs.every(text) && text(n.output),'invalid PTO operands at '+at);
          for(const input of n.inputs){
            const writer=logicalProducers.get(input);
            check(writer ? n.after.includes(writer) : n.stage==='load','missing logical definition of '+input+' at '+at);
          }
          logicalProducers.set(n.output,n.id);
        }
      }else{
        validatePhysicalAccesses(n,n.kind ?? kind,at);
      }
      validatePaths(graph,n,hardware);
      nodes.set(n.id,n);
    }
    replayMemory(graph);
    if(isolated)replayBlocks.set(graph,blockNodes);
  }
  for(const t of run.timelines){
    check(text(t.id)&&!timelines.has(t.id)&&Array.isArray(t.records)&&['npusim','msprof','program'].includes(t.kind),'invalid timeline');
    check(t.unit===(t.kind==='program'?'step':'us'),'invalid time unit');
    const records=new Map();
    for(const r of t.records){
      check(Number.isSafeInteger(r.index)&&r.index>=0&&!records.has(r.index)&&text(r.name),'invalid record index/name');
      if(r.start!=null)check(Number.isFinite(Number(r.start))&&Number(r.duration??0)>=0&&Number.isFinite(Number(r.duration??0)),'invalid timestamp');
      records.set(r.index,r);
    }
    timelines.set(t.id,{t,records});
  }
  const linked=new Set();
  for(const l of run.links){
    const target=timelines.get(l.timeline),r=target?.records.get(l.index);
    check(graph && r,'missing link endpoint');
    const key=JSON.stringify([l.timeline,l.index]);
    check(!linked.has(key),'duplicate link '+key);
    linked.add(key);
    if(target.t.kind!=='program'){
      validateCorrelation(graph,target.t,r,l);
      continue;
    }
    compatible(graph.identity,target.t.identity);
    check(text(l.basis),'missing link evidence');
    if(l.level==='event')check(nodes.has(l.node),'unproven event mapping');
    else if(l.level==='stage') check([...nodes.values()].some(n=>n.stage===l.stage),'unknown linked stage');
    else check(l.level==='kernel','invalid evidence granularity');
  }
  return run;
}
export function empty(hardware=''){return {format,hardware,graph:null,timelines:[],links:[]}}
export function program(graph,hardware){
  const run=empty(hardware);run.graph=graph;
  run.timelines.push({id:'program',kind:'program',unit:'step',identity:graph.identity,records:graph.nodes.map((n,index)=>({index,name:n.stage,start:index,duration:1,core:null,block:n.block,level:'event'}))});
  run.links=graph.nodes.map((n,index)=>({timeline:'program',index,level:'event',node:n.id,basis:'IR line '+n.line}));
  return validate(run);
}
export function join(base,imported,links=[]){
  validate(base);validate(imported);
  check(!imported.graph,'expected independent capture');
  if(base.graph && links.length)for(const t of imported.timelines)compatible(base.graph.identity,t.identity);
  return validate({...base,timelines:[...base.timelines,...imported.timelines],links:[...base.links,...links]});
}

