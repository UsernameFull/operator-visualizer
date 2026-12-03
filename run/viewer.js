const $=id=>document.getElementById(id);
const layout=globalThis.document?.querySelector('main').cloneNode(true);
let run, observer;

// The integration commit replaces this adapter with the shared capture classifier.
function captureRole(timeline,record){
  if(timeline.kind==='npusim' && record.raw?.ph==='M')return 'metadata';
  if(timeline.kind==='npusim' && record.name==='TICK_START_EVENT')return 'control';
  if(timeline.kind==='msprof' && record.name.startsWith('PROFILING_'))return 'control';
  return 'activity';
}

export function timelineView(timeline,axis,links,term=''){
  const linked=new Set(links.filter(l=>l.timeline===timeline.id).map(l=>l.index));
  const records=timeline.records.filter(r=>(term || captureRole(timeline,r)!=='metadata') &&
    [r.index,r.name,r.lane].join(' ').toLowerCase().includes(term.toLowerCase()));
  const activities=records.filter(r=>captureRole(timeline,r)==='activity' && axis.byIndex.get(r.index)?.duration>0);
  const associated=activities.filter(r=>linked.has(r.index));
  const focus=associated.length?associated:activities.length?activities:records;
  function bounds(rows){
    let lo=Infinity,hi=-Infinity;
    for(const r of rows){
      const interval=axis.byIndex.get(r.index);
      if(interval){lo=Math.min(lo,interval.start);hi=Math.max(hi,interval.end)}
    }
    return lo===Infinity?null:{lo,hi};
  }
  return {records,first:focus[0]?.index,focus:bounds(focus),all:bounds(timeline.records)};
}

function prepareView(run){
  const main=layout.cloneNode(true);
  const $=id=>main.querySelector('#'+id);
  let timeline,filtered=[],view,selected;
  const axes=new Map(run.timelines.map(t=>[t.id,relativeTimeAxis(t.records,t.unit)]));
  const labels={program:'逻辑块内程序顺序 · step',npusim:'NPUSim · µs',msprof:'实机采集 · µs'};
  function element(tag,text){const e=document.createElement(tag);e.textContent=text;return e}
  function svg(tag,attrs,text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;$('chip').append(e);return e}
  function chip(paths){
   const h=HARDWARE[run.hardware],v=h?.views?.cv;$('chip').replaceChildren();if(!v)return;
   const boxes={...v.memories,...v.resources},all=[...v.groups,...Object.values(boxes)];
   const w=Math.max(...all.map(b=>b.x+b.w))+30,height=Math.max(...all.map(b=>b.y+b.h))+25;
   $('chip').setAttribute('viewBox','0 0 '+w+' '+height);
   for(const b of v.groups){svg('rect',{x:b.x,y:b.y,width:b.w,height:b.h,fill:b.color,rx:9});svg('text',{x:b.x+12,y:b.y+32},b.label)}
   const active=paths.flatMap(p=>[p.from,p.to,p.resource]);
   for(const l of v.links){
     const on=paths.some(p=>p.from===l.from && p.to===l.to && p.resource===l.resource && (p.kind===undefined || p.kind===l.kind));
     svg('polyline',{points:l.points.map(p=>p.join(',')).join(' '),fill:'none',stroke:on?'#007255':'#839493','stroke-width':on?9:3,'stroke-dasharray':on?'':'8 5'});
     if(l.at)svg('text',{x:l.at[0],y:l.at[1]-4,'text-anchor':'middle',style:'font-size:16px'},l.label||'');
   }
   for(const [id,b] of Object.entries(boxes)){
     const on=active.includes(id);
     svg('rect',{x:b.x,y:b.y,width:b.w,height:b.h,rx:6,fill:on?'#c1eadc':'#fff',stroke:on?'#007255':'#9aa9a6','stroke-width':on?5:2});
     svg('text',{x:b.x+b.w/2,y:b.y+b.h/2+7,'text-anchor':'middle',style:'font-size:'+Math.min(25,b.w/4)+'px'},b.label||h.units.find(x=>x.id===id)?.label||id);
   }
  }
  function initialize(){
   $('title').textContent=run.graph?.name||'独立采集';const t=run.graph?.identity?.target||run.timelines[0]?.identity?.target;
   $('target').textContent=t||'';$('chipnote').textContent=layoutNote(HARDWARE[run.hardware],t);
   $('timeline').replaceChildren(...run.timelines.map(t=>new Option(labels[t.kind]+' · '+t.id,t.id)));
   selectTimeline();
  }
  function selectTimeline(){
   timeline=run.timelines.find(t=>t.id===$('timeline').value);
   const axis=axes.get(timeline?.id);
   $('chart').title=axis?.origin!=null?'时间原点 '+axis.origin+' '+axis.unit:'';
   selected=undefined;$('window').value='focus';$('filter').value='';filterRecords();
  }
  function filterRecords(){
   view=timeline?timelineView(timeline,axes.get(timeline.id),run.links,$('filter').value):{records:[]};
   filtered=view.records;
   if(!filtered.some(r=>r.index===selected))selected=view.first;
   show();
  }
  function plot(){
   const c=$('chart'),axis=axes.get(timeline?.id),bounds=view[$('window').value];
   $('extent').textContent=bounds?'相对区间 '+Number(bounds.lo.toFixed(6))+' – '+Number(bounds.hi.toFixed(6))+' '+axis.unit:'无时间区间';
   const rect=c.getBoundingClientRect();
   if(!rect.width||!rect.height)return;
   const dpr=window.devicePixelRatio||1;
   const w=c.width=Math.max(1,Math.round(rect.width*dpr));
   const h=c.height=Math.max(1,Math.round(rect.height*dpr));
   const ctx=c.getContext('2d');
   c.onclick=null;
   if(!bounds)return;
   const {lo,hi}=bounds,rows=filtered.filter(r=>{
     const span=axis.byIndex.get(r.index);
     return span && span.end>=lo && span.start<=hi;
   });
   const lanes=[...new Set(rows.map(r=>r.lane||r.name))];
   const scale=n=>(n-lo)/(hi-lo||1)*(w-3*dpr);
   const hits=[];
   for(const r of rows){
     const y=lanes.indexOf(r.lane||r.name)/lanes.length*h;
     ctx.fillStyle=r.index===selected?'#bf5521':'#397c74';
     const span=axis.byIndex.get(r.index),x=scale(Math.max(lo,span.start));
     const width=Math.max(3*dpr,scale(Math.min(hi,span.end))-x),height=Math.max(1,h/lanes.length-dpr);
     ctx.fillRect(x,y,width,height);
     hits.push({index:r.index,x,y,width,height});
   }
   hits.reverse();
   c.onclick=ev=>{
     const box=c.getBoundingClientRect();
     const x=(ev.clientX-box.left)*w/box.width,y=(ev.clientY-box.top)*h/box.height;
     const hit=hits.find(b=>x>=b.x && x<b.x+b.width && y>=b.y && y<b.y+b.height);
     if(hit){selected=hit.index;show()}
   };
  }
  function show(){
   const cursor=filtered.findIndex(r=>r.index===selected);
   const r=filtered[cursor],graph=run.graph,link=run.links.find(l=>l.timeline===timeline?.id&&l.index===r?.index);
   const candidates=link?.level==='stage'?graph.nodes.filter(n=>n.stage===link.stage):[];
   const n=link?.level==='event'?graph.nodes.find(n=>n.id===link.node):candidates.length===1?candidates[0]:null;
   $('rows').replaceChildren();const start=Math.max(0,cursor-8),end=Math.min(filtered.length,start+65);
   for(let j=start;j<end;j++){
     const item=filtered[j],tr=element('tr','');tr.setAttribute('aria-selected',j===cursor);tr.tabIndex=0;
     for(const v of [item.index,item.name,item.startExact??item.start??'·',item.durationExact??item.duration??'·'])tr.append(element('td',String(v)));
     tr.onclick=()=>{selected=item.index;show()};tr.onkeydown=e=>{if(e.key==='Enter')tr.click()};$('rows').append(tr);
   }
   $('seek').disabled=filtered.length<2;$('seek').max=Math.max(0,filtered.length-1);$('seek').value=cursor;$('count').textContent=filtered.length+' 条';
   $('back').disabled=cursor<=0;$('next').disabled=cursor+1>=filtered.length;
   $('record').textContent=r?'#'+r.index+' · '+r.name+' · '+(r.lane||'程序')+' · '+(r.core!=null?'核 '+r.core:(r.block??n?.block)!=null?'逻辑块 '+(r.block??n.block):'物理核未记录'):'无记录';
   $('basis').textContent=link?({event:'程序事件',stage:'阶段关联',kernel:'内核区间'}[link.level])+(link.basis?' · '+link.basis:''):'未映射';
   $('raw').textContent=JSON.stringify(r?.raw||n||r||{},null,2);
   $('location').textContent=n?graph.sourceFile+' · L'+n.line:link?.level==='kernel'?'内核 '+graph.name:'无源码关联';
   $('source').replaceChildren();if(n){const lines=graph.source.split(/\r?\n/);for(let i=Math.max(1,n.line-2);i<=Math.min(lines.length,n.line+2);i++)$('source').append(element(i===n.line?'mark':'span',i+'  '+lines[i-1]+'\n'))}
   $('jump').disabled=!n||timeline.kind==='program';$('jump').onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===n.id);if(l){$('timeline').value='program';selectTimeline();selected=l.index;show()}};
   const ranges=n?.writes?.map(w=>w.base+' ['+w.start+', '+(w.start+w.size)+') B')||[];
   $('summary').textContent=link?.level==='event'&&ranges.length?'程序写入 · '+ranges.join('，'):link?.level==='stage'?'阶段高亮 · 记录未证明缓冲区就绪':link?.level==='kernel'?'内核区间 · 无逐事件内存状态':'';
   if(candidates.length>1){
     $('location').textContent=graph.sourceFile+' · 阶段候选';
     for(const candidate of candidates){
       const b=element('button','L'+candidate.line+' · '+candidate.stage);
       b.onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===candidate.id);$('timeline').value='program';selectTimeline();selected=l.index;show()};
       $('source').append(b);
     }
   }
   chip(timeline?.kind==='program' ? representativePath(graph,n) : []);plot();
   const pane=$('buffers');pane.replaceChildren();
   if(timeline?.kind!=='program'||!n||!hasPhysicalRanges(graph)){
     pane.textContent='缓冲区状态不可确定：当前记录缺少物理字节范围或写入完成点。';
   }else{
     const state=bufferState(graph,n),table=element('table',''),head=element('tr','');
     for(const label of ['缓冲区 · 字节','最新写入','写入状态','覆盖前版本','已提交版本'])head.append(element('th',label));
     table.append(head);
     for(const s of state){
       const row=element('tr','');
       const committed=s.committed?s.committed.value+'@'+s.committed.writer:'·';
       for(const value of [s.base+' ['+s.start+', '+s.end+')',s.value+'@'+s.writer,s.pending?'写入中 · L'+s.line:'就绪 · L'+s.readyLine,s.previous.join(', ')||'·',committed])row.append(element('td',value));
       table.append(row);
     }
     pane.append(table);
   }
  }
  $('timeline').onchange=selectTimeline;$('filter').oninput=filterRecords;$('window').onchange=plot;
  function seek(position){if(filtered[position]){selected=filtered[position].index;show()}}
  $('seek').oninput=()=>seek(Number($('seek').value));
  $('back').onclick=()=>seek(Number($('seek').value)-1);
  $('next').onclick=()=>seek(Number($('seek').value)+1);
  initialize();
  return {main,plot};
}

function loadRun(data){
  validate(data);
  const next=prepareView(data);
  observer?.disconnect();
  document.querySelector('main').replaceWith(next.main);
  next.plot();
  observer=new ResizeObserver(next.plot);
  observer.observe(next.main.querySelector('#chart'));
  run=data;
}
if(layout){
let generation=0;
$('sample').onchange=()=>{generation++;$('open').value='';loadRun(SAMPLES[$('sample').value])};
$('open').onchange=async e=>{
  const file=e.target.files[0];
  if(!file)return;
  const request=++generation;
  try{
    const source=await file.text();
    if(request!==generation)return;
    loadRun(JSON.parse(source));
    $('sample').selectedIndex=-1;
  }catch(err){if(request===generation)$('error').textContent=runDiagnostic(err)}
  finally{if(request===generation)e.target.value=''}
};
$('save').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(run)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=(run.graph?.name||'capture')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)};
loadRun(SAMPLES.tilelang);
}

