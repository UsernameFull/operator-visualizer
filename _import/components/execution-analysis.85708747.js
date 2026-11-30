/** Explainable counters over normalized events. No timing-derived speed claims. */
import {isDataMovement} from "./execution-model.89837921.js";
function overlapLength(ranges, start, end) {
  return ranges.reduce((sum, range) => sum + Math.max(0, Math.min(end, range.end) - Math.max(start, range.start)), 0);
}
function union(ranges, start, end) {
  const output = [];
  for (const range of [...ranges, {start, end}].sort((a,b) => a.start-b.start)) {
    const last = output.at(-1);
    if (last && range.start <= last.end) last.end = Math.max(last.end, range.end);
    else output.push({...range});
  }
  return output;
}

/** Repeat means the same source-version byte goes to the same memory domain again.
 * Distinct versions are not assumed equivalent, even if their values may match. */
export function analyzeExecution(plan) {
  const memories = new Map(plan.memories.map(memory => [memory.id, memory]));
  const seen = new Map();
  const events = plan.events.filter(isDataMovement)
    .sort((a,b) => a.startMs-b.startMs || a.order-b.order).map(event => {
      const destinations = [...new Set(event.writes.map(ref => ref.memory))].sort().join(',');
      let repeatedBytes = 0;
      for (const read of event.reads) {
        const key = JSON.stringify([read.version, destinations]);
        const previous = seen.get(key) ?? [];
        repeatedBytes += overlapLength(previous, read.offsetBytes, read.offsetBytes+read.bytes);
        seen.set(key, union(previous, read.offsetBytes, read.offsetBytes+read.bytes));
      }
      return {id:event.id, label:event.label, route:event.route, evidence:event.evidence,
        gmReadBytes:event.reads.filter(ref => memories.get(ref.memory).offchip).reduce((sum,ref)=>sum+ref.bytes,0),
        gmWriteBytes:event.writes.filter(ref => memories.get(ref.memory).offchip).reduce((sum,ref)=>sum+ref.bytes,0),
        bytes:event.reads.reduce((sum,ref)=>sum+ref.bytes,0),
        writeBytes:event.writes.reduce((sum,ref)=>sum+ref.bytes,0), repeatedBytes};
    });
  const local = plan.metrics.memories.filter(memory => !memories.get(memory.id).offchip);
  return {events, local,
    gmRead:events.reduce((sum,event)=>sum+event.gmReadBytes,0),
    gmWrite:events.reduce((sum,event)=>sum+event.gmWriteBytes,0),
    transferred:events.reduce((sum,event)=>sum+event.bytes,0),
    repeated:events.reduce((sum,event)=>sum+event.repeatedBytes,0),
    allocated:local.reduce((sum,memory)=>sum+memory.allocatedBytes,0)};
}

/** An accounting delta, not a claim that different programs are equivalent. */
export function compareContributions(current, other) {
  const currentMap = new Map(current.events.map(event => [event.id, event]));
  const otherMap = new Map(other.events.map(event => [event.id, event]));
  return [...new Set([...currentMap.keys(), ...otherMap.keys()])].map(id => {
    const a=currentMap.get(id), b=otherMap.get(id);
    return {id, label:a?.label??b.label, current:a??null, other:b??null,
      gmReadBytes:(a?.gmReadBytes??0)-(b?.gmReadBytes??0),
      gmWriteBytes:(a?.gmWriteBytes??0)-(b?.gmWriteBytes??0),
      bytes:(a?.bytes??0)-(b?.bytes??0),
      repeatedBytes:(a?.repeatedBytes??0)-(b?.repeatedBytes??0)};
  }).filter(event => event.gmReadBytes || event.gmWriteBytes || event.bytes || event.repeatedBytes);
}

/** Preserve committed ownership until completion; show an in-flight overwrite
 * as a translucent stripe on the old value. Future aliases only fill holes. */
export function displayRanges(slot) {
  let claimed=[];
  const result=[];
  function put(range, opacity, state) {
    let cursor=range.start;
    for (const block of claimed) {
      if (block.end<=cursor) continue;
      if (block.start>=range.end) break;
      if (block.start>cursor) result.push({...range,start:cursor,end:Math.min(block.start,range.end),opacity,displayState:state});
      cursor=Math.max(cursor,block.end);
      if (cursor>=range.end) break;
    }
    if (cursor<range.end) result.push({...range,start:cursor,end:range.end,opacity,displayState:state});
    claimed=union(claimed,range.start,range.end);
  }
  for (const range of slot.segments) put(range,1,'valid');
  for (const range of slot.pending.filter(range=>range.state==='active')) {
    for(const old of slot.segments){const start=Math.max(old.start,range.start),end=Math.min(old.end,range.end);if(end>start)result.push({...range,start,end,opacity:.4,overlay:true,displayState:'writing'});}
    put(range,.25,'writing');
  }
  for (const range of slot.pending.filter(range=>range.state!=='active')) put(range,.17,'reserved');
  return result.sort((a,b)=>Number(Boolean(a.overlay))-Number(Boolean(b.overlay))||a.start-b.start);
}
