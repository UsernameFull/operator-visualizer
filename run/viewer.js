const $=id=>document.getElementById(id);
const layout=document.querySelector('main').cloneNode(true);
let run;

function prepareView(run){
  const main=layout.cloneNode(true);
  const $=id=>main.querySelector('#'+id);
  let timeline,filtered=[],cursor=0;
  const labels={program:'程序顺序 · step',npusim:'NPUSim · µs',msprof:'910B3 实机 · µs'};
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
     const on=paths.some(p=>p.from===l.from && p.to===l.to && p.resource===l.resource);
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
   $('target').textContent=t||'';$('chipnote').textContent=run.hardware==='ascend-a3'?'Ascend A3 代表核图 · 910B3 仅作通路参考':HARDWARE[run.hardware]?.label||'未提供硬件参考';
   $('timeline').replaceChildren(...run.timelines.map(t=>new Option(labels[t.kind]+' · '+t.id,t.id)));
   selectTimeline();
  }
  function selectTimeline(){
   timeline=run.timelines.find(t=>t.id===$('timeline').value);
   $('filter').value='';filterRecords();
  }
  function filterRecords(){
   const term=$('filter').value.toLowerCase();
   filtered=timeline?.records.filter(r=>(r.name+' '+(r.lane||'')+' '+r.index).toLowerCase().includes(term))||[];
   cursor=0;show();
  }
  function plot(){
   const c=$('chart'),ctx=c.getContext('2d'),w=c.width,h=c.height;
   ctx.clearRect(0,0,w,h);const rows=filtered.filter(r=>r.start!=null);if(!rows.length)return;
   const lo=rows.reduce((v,r)=>Math.min(v,+r.start),Infinity),hi=rows.reduce((v,r)=>Math.max(v,+r.start+Number(r.duration||0)),-Infinity);
   const lanes=[...new Set(rows.map(r=>r.lane||r.name))];
   const scale=n=>(n-lo)/(hi-lo||1)*(w-3);
   for(const r of rows){
     const y=lanes.indexOf(r.lane||r.name)/lanes.length*h;
     ctx.fillStyle=r===filtered[cursor]?'#bf5521':'#397c74';
     ctx.fillRect(scale(+r.start),y,Math.max(1.4,Number(r.duration||0)/(hi-lo||1)*w),Math.max(2,h/lanes.length-1));
   }
   c.onclick=ev=>{const p=ev.offsetX/c.clientWidth;
   const target=lo+p*(hi-lo);const lane=lanes[Math.min(lanes.length-1,Math.floor(ev.offsetY/c.clientHeight*lanes.length))];
   const candidates=rows.filter(r=>(r.lane||r.name)===lane);
   const near=candidates.reduce((a,b)=>Math.abs(+a.start-target)<Math.abs(+b.start-target)?a:b);
   cursor=filtered.indexOf(near);show()};
  }
  function show(){
   const r=filtered[cursor],graph=run.graph,link=run.links.find(l=>l.timeline===timeline?.id&&l.index===r?.index);
   const candidates=link?.level==='stage'?graph.nodes.filter(n=>n.stage===link.stage):[];
   const n=link?.level==='event'?graph.nodes.find(n=>n.id===link.node):candidates.length===1?candidates[0]:null;
   $('rows').replaceChildren();const start=Math.max(0,cursor-8),end=Math.min(filtered.length,start+65);
   for(let j=start;j<end;j++){
     const item=filtered[j],tr=element('tr','');tr.setAttribute('aria-selected',j===cursor);tr.tabIndex=0;
     for(const v of [item.index,item.name,item.start??'·',item.duration??'·'])tr.append(element('td',String(v)));
     tr.onclick=()=>{cursor=j;show()};tr.onkeydown=e=>{if(e.key==='Enter')tr.click()};$('rows').append(tr);
   }
   $('seek').max=Math.max(0,filtered.length-1);$('seek').value=cursor;$('count').textContent=filtered.length+' 条';
   $('back').disabled=cursor===0;$('next').disabled=cursor+1>=filtered.length;
   $('record').textContent=r?'#'+r.index+' · '+r.name+' · '+(r.lane||'程序')+' · '+(r.core!=null?'核 '+r.core:r.block!=null?'逻辑块 '+r.block:'物理核未记录'):'无记录';
   $('basis').textContent=link?({event:'程序事件',stage:'阶段关联',kernel:'内核区间'}[link.level])+(link.basis?' · '+link.basis:''):'未映射';
   $('raw').textContent=JSON.stringify(r?.raw||n||r||{},null,2);
   $('location').textContent=n?graph.sourceFile+' · L'+n.line:link?.level==='kernel'?'内核 '+graph.name:'无源码关联';
   $('source').replaceChildren();if(n){const lines=graph.source.split(/\r?\n/);for(let i=Math.max(1,n.line-2);i<=Math.min(lines.length,n.line+2);i++)$('source').append(element(i===n.line?'mark':'span',i+'  '+lines[i-1]+'\n'))}
   $('jump').disabled=!n||timeline.kind==='program';$('jump').onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===n.id);if(l){$('timeline').value='program';selectTimeline();cursor=filtered.findIndex(r=>r.index===l.index);show()}};
   const ranges=n?.writes?.map(w=>w.base+' ['+w.start+', '+(w.start+w.size)+') B')||[];
   $('summary').textContent=link?.level==='event'&&ranges.length?'程序写入 · '+ranges.join('，'):link?.level==='stage'?'阶段高亮 · 记录未证明缓冲区就绪':link?.level==='kernel'?'内核区间 · 无逐事件内存状态':'';
   if(candidates.length>1){
     $('location').textContent=graph.sourceFile+' · 阶段候选';
     for(const candidate of candidates){
       const b=element('button','L'+candidate.line+' · '+candidate.stage);
       b.onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===candidate.id);$('timeline').value='program';selectTimeline();cursor=filtered.findIndex(r=>r.index===l.index);show()};
       $('source').append(b);
     }
   }
   const side=r?.lane?.startsWith('AIV1')?'AIV1':'AIV0';
   const sites=n?[n]:candidates;
   chip(sites.flatMap(site=>site.paths?.[side]||[]));plot();
   const pane=$('buffers');pane.replaceChildren();
   if(timeline?.kind!=='program'||!n||graph.adapter!=='hivm'){
     pane.textContent='缓冲区状态不可确定：当前记录缺少物理字节范围或写入完成点。';
   }else{
     const state=bufferState(graph,n),table=element('table',''),head=element('tr','');
     for(const label of ['缓冲区 · 字节','当前版本','写入状态','覆盖前版本'])head.append(element('th',label));
     table.append(head);
     for(const s of state){
       const row=element('tr','');
       for(const value of [s.base+' ['+s.start+', '+s.end+')',s.value+'@'+s.writer,s.readyLine?'就绪 · L'+s.readyLine:'写入中 · L'+s.line,s.previous.join(', ')||'·'])row.append(element('td',value));
       table.append(row);
     }
     pane.append(table);
   }
  }
  $('timeline').onchange=selectTimeline;$('filter').oninput=filterRecords;$('seek').oninput=()=>{cursor=Number($('seek').value);show()};
  $('back').onclick=()=>{if(cursor>0){cursor--;show()}};$('next').onclick=()=>{if(cursor+1<filtered.length){cursor++;show()}};
  initialize();
  return main;
}

function loadRun(data){
  validate(data);
  const next=prepareView(data);
  document.querySelector('main').replaceWith(next);
  run=data;
}
$('sample').onchange=()=>loadRun(SAMPLES[$('sample').value]);
$('open').onchange=async e=>{try{loadRun(JSON.parse(await e.target.files[0].text()));$('sample').selectedIndex=-1}catch(err){$('error').textContent=err.message}e.target.value=''};
$('save').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(run)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=(run.graph?.name||'capture')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)};
loadRun(SAMPLES.tilelang);

