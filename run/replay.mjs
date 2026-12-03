// A wait consumes one signal. Only writes ordered before that signal are complete.
export function bufferState(graph, selected) {
  const slots = [];
  const pending = new Map();
  const signals = new Map();
  function complete(ids, line) {
    for (const slot of slots) if (ids.has(slot.writer) && !slot.readyLine) slot.readyLine = line;
  }
  for (const n of graph.nodes) {
    if (n.block !== selected.block) continue;
    for (const w of n.writes) {
      if (!w.size) continue;
      const end = w.start + w.size, previous = [], keep = [];
      for (const s of slots) {
        if (s.base !== w.base || s.end <= w.start || s.start >= end) { keep.push(s); continue; }
        previous.push(s.value + '@' + s.writer);
        if (s.start < w.start) keep.push({...s,end:w.start});
        if (s.end > end) keep.push({...s,start:end});
      }
      slots.splice(0, slots.length, ...keep, {base:w.base,start:w.start,end,value:n.value||n.id,writer:n.id,line:n.line,previous});
      if (!pending.has(n.pipe)) pending.set(n.pipe,new Set());
      pending.get(n.pipe).add(n.id);
    }
    if (n.stage === 'set_flag') signals.set(n.flag,new Set(pending.get(n.pipe)));
    if (n.stage === 'wait_flag') { complete(signals.get(n.flag)||new Set(),n.line); signals.delete(n.flag); }
    if (n.stage === 'barrier') {
      for (const [pipe,ids] of pending) if (pipe===n.pipe || n.pipe==='PIPE_ALL') complete(ids,n.line);
    }
    if (n.id===selected.id) break;
  }
  return slots.sort((a,b)=>a.base.localeCompare(b.base)||a.start-b.start);
}

