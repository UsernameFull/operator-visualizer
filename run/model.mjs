export const format='operator-run/1';
function check(condition,message){if(!condition)throw Error(message)}
const text=x=>typeof x==='string' && x.length>0;
export function compatible(a,b){
  for(const key of ['build','target','launch']){
    check(text(a?.[key])&&a[key]===b?.[key],'identity mismatch: '+key);
  }
}
export function validate(run){
  check(run?.format===format,'unknown document format');
  check(typeof run.hardware==='string' && Array.isArray(run.timelines)&&Array.isArray(run.links),'invalid run envelope');
  const graph=run.graph, nodes=new Map(), timelines=new Map();
  if(graph){
    check(text(graph.source)&&text(graph.name)&&Array.isArray(graph.nodes),'invalid graph');
    compatible(graph.identity,graph.identity);
    const lines=graph.source.split('\n').length;
    for(const n of graph.nodes){
      check(text(n.id)&&!nodes.has(n.id)&&text(n.stage)&&Number.isInteger(n.line)&&n.line>0&&n.line<=lines,'invalid node/source anchor');
      check(Array.isArray(n.after)&&n.after.every(id=>nodes.has(id)),'invalid dependency: '+n.id);
      for(const list of [n.reads,n.writes]){
        check(Array.isArray(list),'missing memory accesses');
        for(const r of list)check(['gm','ub'].includes(r.space)&&text(r.base)&&[r.start,r.size,r.limit].every(Number.isSafeInteger)&&r.start>=0&&r.size>=0&&r.start+r.size<=r.limit,'invalid range');
      }
      nodes.set(n.id,n);
    }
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
  for(const l of run.links){
    const target=timelines.get(l.timeline),r=target?.records.get(l.index);
    check(graph && r,'missing link endpoint');
    compatible(graph.identity,target.t.identity);
    check(text(l.basis),'missing link evidence');
    if(l.level==='event')check(target.t.kind==='program' && nodes.has(l.node),'unproven event mapping');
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

