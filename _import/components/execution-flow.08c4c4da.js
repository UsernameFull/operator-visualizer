/** View-only packet projection. Read / write phases are animation cadence,
 * not hardware issue timing, intermediate storage, or earlier byte commits. */
import {topologyLinkId} from "./execution-topology.ccedb44b.js";

export const EXECUTION_FLOW_CADENCE = Object.freeze({
  packetBytes:1024, inFlightPerLink:4,
  read:Object.freeze([0,.45]), write:Object.freeze([.55,1]),
  basis:'presentation'
});

/** Compile compact ranges, not one object for every KiB of a large operand. */
export function compileFlowPackets(plan) {
  if(plan?.kind!=='execution-plan')throw new Error('Expected a compiled execution plan.');
  const versions=new Map(plan.versions.map(version=>[version.id,version]));
  const byEvent=Object.create(null);
  for(const event of plan.events){
    if(event.kind!=='compute'&&event.kind!=='transfer')continue;
    const groups=new Map();
    function append(ref,from,to,direction,extra={}){
      if(!ref.bytes)return;
      const linkId=topologyLinkId(event.resource,from,to,direction);
      if(!groups.has(linkId))groups.set(linkId,{linkId,kind:event.kind,direction,resource:event.resource,from,to,packetCount:0,ranges:[]});
      const group=groups.get(linkId),packetCount=Math.ceil(ref.bytes/EXECUTION_FLOW_CADENCE.packetBytes);
      group.ranges.push(Object.freeze({version:ref.version,tensor:versions.get(ref.version)?.tensor,
        offsetBytes:ref.offsetBytes??0,bytes:ref.bytes,packetStart:group.packetCount,packetCount,...extra}));
      group.packetCount+=packetCount;
    }
    if(event.kind==='compute'){
      for(const ref of event.reads)append(ref,ref.memory,event.resource,'read');
      for(const ref of event.writes)append(ref,event.resource,ref.memory,'write');
    }else{
      // A transfer conserves bytes, but can span several source/destination
      // refs. Pair stream intervals rather than inventing a Cartesian product.
      const reads=event.reads.filter(ref=>ref.bytes),writes=event.writes.filter(ref=>ref.bytes);
      let i=0,j=0,readOffset=0,writeOffset=0;
      while(i<reads.length&&j<writes.length){
        const read=reads[i],write=writes[j],bytes=Math.min(read.bytes-readOffset,write.bytes-writeOffset);
        append({...read,offsetBytes:read.offsetBytes+readOffset,bytes},read.memory,write.memory,'transfer',{
          targetVersion:write.version,targetOffsetBytes:write.offsetBytes+writeOffset
        });
        readOffset+=bytes;writeOffset+=bytes;
        if(readOffset===read.bytes){i++;readOffset=0;}
        if(writeOffset===write.bytes){j++;writeOffset=0;}
      }
    }
    byEvent[event.id]=Object.freeze([...groups.values()].map(group=>Object.freeze({...group,ranges:Object.freeze(group.ranges)})));
  }
  return Object.freeze({kind:'execution-flow-index',packetBytes:EXECUTION_FLOW_CADENCE.packetBytes,byEvent:Object.freeze(byEvent)});
}

function packetRange(group,index){
  let low=0,high=group.ranges.length-1;
  while(low<=high){
    const middle=(low+high)>>1,range=group.ranges[middle];
    if(index<range.packetStart)high=middle-1;
    else if(index>=range.packetStart+range.packetCount)low=middle+1;
    else return range;
  }
}

/** A bounded train traverses each link once per packet, with no wrapping or
 * accumulated state. Rewinding produces exactly the same positions/colors. */
/** `speedOf(linkId)` optionally scales each packet train: values above 1 make the
 * dot cross faster and arrive early, which is how the hardware bandwidth mode
 * shows a fast on-chip path next to a slow GM/L2 path. */
export function sampleExecutionFlow(index,sample,speedOf) {
  if(index?.kind!=='execution-flow-index')throw new Error('Expected a compiled execution flow index.');
  const packets=[];
  const active=[...(sample.transfers??[]),...(sample.activeEvents??[]).filter(event=>event.kind==='compute')];
  for(const event of active){
    if(!Number.isFinite(event.progress)||event.progress<0||event.progress>=1)continue;
    for(const group of index.byEvent[event.id]??[]){
      const boost=speedOf?Math.max(1,speedOf(group.linkId)??1):1;
      const phase=group.kind==='compute'?EXECUTION_FLOW_CADENCE[group.direction]:[0,1];
      if(event.progress<phase[0]||event.progress>=phase[1])continue;
      const progress=(event.progress-phase[0])/(phase[1]-phase[0]);
      const flight=Math.min(EXECUTION_FLOW_CADENCE.inFlightPerLink,group.packetCount);
      const units=progress*(group.packetCount-1+flight);
      const first=Math.max(0,Math.floor(units-flight)+1),last=Math.min(group.packetCount-1,Math.floor(units));
      for(let packetIndex=first;packetIndex<=last;packetIndex++){
        const range=packetRange(group,packetIndex),inset=(packetIndex-range.packetStart)*index.packetBytes;
        const boosted=boost===1?null:(units-packetIndex)/flight*boost;
        if(boosted!==null&&boosted>=1)continue;
        packets.push({event:event.id,eventId:event.id,label:event.label,kind:group.kind,direction:group.direction,
          linkId:group.linkId,resource:group.resource,from:group.from,to:group.to,
          version:range.version,tensor:range.tensor,offsetBytes:range.offsetBytes+inset,
          bytes:Math.min(index.packetBytes,range.bytes-inset),packetIndex,
          progress:boosted??(units-packetIndex)/flight,
          ...(range.targetVersion?{targetVersion:range.targetVersion,targetOffsetBytes:range.targetOffsetBytes+inset}:{})});
      }
    }
  }
  return packets;
}
