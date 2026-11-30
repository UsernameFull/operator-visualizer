import {bindExecutionSources} from '../source-root.mjs';
/** Shared authoring helpers for source-derived KDA stage explanations. */
import {compileExecution} from '../../observable/src/components/execution-model.js';
import {loadHardware} from '../check.mjs';

export const KiB = 1024;
export const tileKeys = ['h0c0', 'h0c1', 'h1c0', 'h1c1'];
export const source = (path, line, label) => ({kind:'source', path, line, label});
const byteSize = {BF16:2, FP16:2, FP32:4, INT32:4, UINT8:1};
const demo = {kind:'assumption', label:'演示时长；来自源码偏序的可行排布，不是 profiler 时序或硬件周期'};
const palette = ['#197a65','#6b59b3','#c08723','#3f83c5','#aa6baf','#dd784d','#468e75','#7b69ce'];

export function createKdaStage(arch, stage, title, description) {
  if (!['a3','950'].includes(arch)) throw new Error(`Unknown KDA architecture ${arch}`);
  const spec = {
    version:3, kind:'execution', id:`kda-${arch}-${stage}`, title, description,
    timeBasis:'demo', comparisonGroup:`kda-full-${stage}-m64-d128-h2-c2-v1`,
    comparisonNote:'相同默认算法、两个 head 槽与两个 chunk 的源码推导流量；演示时长不用于比较硬件性能。',
    hardware:arch==='950'?'ascend-950':'ascend-a3',
    tensors:[], slots:[], versions:[], events:[],
    metadata:{architecture:arch, stage, tensorEvidence:'source-derived', measuredProfile:null,
      selection:{M:64,keyDim:128,valueDim:128,residentHeadSlots:[0,1],actualHeadIds:null,chunks:[0,1]},
      scope:'默认 M64 / D128 路径，两个 head 槽、两个完整 chunk；按阶段投影一个代表核组，不穷举其他分发或优化开关。',
      boundary:{inputs:[],outputs:[]}, sourceSnapshots:[],
      slotNote:'未采集动态分配地址的槽位使用逻辑展示偏移；不同 kernel 的计划独立，不累加其片上分配。',
      omitted:['其他 block / head / chunk 大小与可选优化分支','设备真实周期、带宽和寄存器分配']}
  };
  const tensors=new Map(),slots=new Map(),versions=new Map(),marks=[];
  let gmCursor=0;
  function tensor(id,label,dtype,shape,color=palette[tensors.size%palette.length]) {
    if(tensors.has(id))return id;
    const bytes=shape.reduce((n,d)=>n*d,byteSize[dtype]);
    if(!Number.isSafeInteger(bytes))throw new Error(`Invalid tensor ${id}`);
    const item={id,label,dtype,shape,bytes,color};tensors.set(id,item);spec.tensors.push(item);return id;
  }
  function slot(id,memory,offsetBytes,bytes,label,physical=false) {
    if(slots.has(id))return id;
    const item={id,memory,offsetBytes,bytes,label,allocation:physical?'physical':'logical'};
    slots.set(id,item);spec.slots.push(item);return id;
  }
  function version(id,tensorId,slotId,tile,options={}) {
    if(versions.has(id))throw new Error(`Duplicate version ${id}`);
    const t=tensors.get(tensorId),shape=options.shape??t.shape;
    const item={id,tensor:tensorId,slot:slotId,tile,shape,bytes:options.bytes??shape.reduce((n,d)=>n*d,byteSize[t.dtype]),
      ...(options.offsetBytes?{offsetBytes:options.offsetBytes}:{}),...(options.initial?{initial:true}:{}),layout:options.layout??'ND'};
    versions.set(id,item);spec.versions.push(item);return id;
  }
  function gm(id,tensorId,tile,options={}) {
    const t=tensors.get(tensorId),bytes=options.bytes??(options.shape??t.shape).reduce((n,d)=>n*d,byteSize[t.dtype]);
    const sid=slot(`${id}-slot`,'gm',gmCursor,bytes,options.label??`${tile} · ${t.label}`);gmCursor+=bytes;
    return version(id,tensorId,sid,tile,options);
  }
  function ref(id,offsetBytes=0,bytes=versions.get(id).bytes-offsetBytes){return {version:id,offsetBytes,bytes};}
  function event(id,label,kind,resource,after,reads,writes,evidence,durationMs=0,extra={}) {
    const item={id,label,kind,...(resource?{resource}:{}),after:[...new Set(after.filter(Boolean))],reads,writes,releases:[],
      durationMs,timeBasis:'demo',evidence:[...evidence,demo],metadata:{stage},...extra};
    spec.events.push(item);return id;
  }
  function compute(id,label,resource,after,reads,writes,evidence,durationMs=260,extra={}) {
    return event(id,label,'compute',resource,after,reads,writes,evidence,durationMs,extra);
  }
  function sync(id,label,after,evidence){return event(id,label,'sync','sync',after,[],[],evidence);}
  function release(id,label,after,ids,evidence){return event(id,label,'release',null,after,[],[],evidence,0,{releases:ids});}
  function transfer(id,label,resource,after,from,to,evidence,{fromOffset=0,toOffset=0,
    bytes=Math.min(versions.get(from).bytes-fromOffset,versions.get(to).bytes-toOffset),mapping}={}) {
    let previous;
    for(let offset=0;offset<bytes;offset+=KiB){
      const length=Math.min(KiB,bytes-offset),eid=`${id}-p${offset/KiB}`;
      event(eid,`${label} · ${offset/KiB+1}/${Math.ceil(bytes/KiB)} 包`,'transfer',resource,offset?[previous]:after,
        [ref(from,fromOffset+offset,length)],[ref(to,mapping?mapping(offset):toOffset+offset,length)],evidence,8,
        {route:{from:slots.get(versions.get(from).slot).memory,to:slots.get(versions.get(to).slot).memory,label},
          metadata:{stage,packetBytes:length,packetOffsetBytes:offset,group:id}});previous=eid;
    }
    if(!previous)throw new Error(`Empty transfer ${id}`);return previous;
  }
  function boundaryInput(key,id){spec.metadata.boundary.inputs.push({key,version:id});return id;}
  function boundaryOutput(key,id){spec.metadata.boundary.outputs.push({key,version:id});return id;}
  function checkpoint(label,eventId,point='start'){marks.push({label,eventId,point});}
  async function finish() {
    await bindExecutionSources(spec);
    const plan=compileExecution(spec,await loadHardware(spec.hardware)),byId=new Map(plan.events.map(e=>[e.id,e]));
    spec.checkpoints=[{label:'阶段输入',timeMs:0},...marks.map(({label,eventId,point})=>{
      const e=byId.get(eventId);if(!e)throw new Error(`Missing checkpoint ${eventId}`);
      return {label,timeMs:point==='end'?e.endMs:point==='middle'?(e.startMs+e.endMs)/2:e.startMs};
    }),{label:'阶段完成 · GM 交接',timeMs:plan.durationMs}].sort((a,b)=>a.timeMs-b.timeMs);
    spec.metadata.derivedSummary={events:plan.events.length,transferPackets:plan.metrics.transferEvents,
      gmReadBytes:plan.metrics.gmReadBytes,gmWriteBytes:plan.metrics.gmWriteBytes};
    return spec;
  }
  return {arch,stage,spec,KiB,tileKeys,tensors,slots,versions,tensor,slot,version,gm,ref,event,compute,sync,release,transfer,
    source,boundaryInput,boundaryOutput,checkpoint,finish};
}
