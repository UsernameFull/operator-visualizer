import {captureRecordRole} from './time-axis.mjs';
import {projectPipeline} from './pipeline-data.mjs';
import {createPipelineState,updatePipelineState,pipelineGeometry,hitPipelineEvent} from './pipeline-viewport.mjs';
const $=id=>document.getElementById(id);
const layout=globalThis.document?.querySelector('main').cloneNode(true);
let run, observer;

export function timelineView(timeline,axis,links,term=''){
  const linked=new Set(links.filter(l=>l.timeline===timeline.id).map(l=>l.index));
  const records=timeline.records.filter(r=>(term || captureRecordRole(timeline,r)!=='metadata') &&
    [r.index,r.name,r.lane].join(' ').toLowerCase().includes(term.toLowerCase()));
  const activities=records.filter(r=>captureRecordRole(timeline,r)==='activity' && axis.byIndex.get(r.index)?.duration>0);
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
  const sessions=new Map();
  let session,geometry,brush;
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
   if(!timeline){filtered=[];view={records:[]};selected=undefined;show();return}
   if(!sessions.has(timeline.id)){
     const projection=projectPipeline(run,timeline.id);
     sessions.set(timeline.id,{projection,state:createPipelineState(projection),term:'',mode:'focus',collapsed:new Set()});
   }
   session=sessions.get(timeline.id);
   selected=session.state.selectedIndex;$('window').value=session.mode;$('filter').value=session.term;filterRecords();
  }
  function filterRecords(){
   view=timeline?timelineView(timeline,axes.get(timeline.id),run.links,$('filter').value):{records:[]};
   filtered=view.records;
   if(session)session.term=$('filter').value;
   if(!filtered.some(r=>r.index===selected))selected=view.first;
   show();
  }
  const palette=['#3477bd','#9a64b2','#248778','#ab6739','#5072ad','#866c38'];
  function paintEvent(key){
    if(key==null)return '#8493a6';
    let hash=0;
    for(const ch of String(key))hash=(hash*31+ch.charCodeAt(0))>>>0;
    return palette[hash%palette.length];
  }
  function canvas(id,height){
    const c=$(id),width=c.getBoundingClientRect().width;
    if(!width)return null;
    const dpr=window.devicePixelRatio||1;
    c.style.height=height+'px';c.width=Math.round(width*dpr);c.height=Math.round(height*dpr);
    const ctx=c.getContext('2d');ctx.scale(c.width/width,c.height/height);
    ctx.font='11px "Segoe UI",sans-serif';
    return {c,ctx,width};
  }
  function plot(){
    if(!session)return;
    const {projection,state}=session;
    const {viewport,range}=state;
    const fmt=n=>Number(n.toFixed(6));
    const unit=projection.unit;
    $('extent').textContent=view.focus?'相对区间 '+fmt(viewport.lo)+' – '+fmt(viewport.hi)+' '+unit:'无时间区间';
    $('rangeLabel').textContent=range?'选区 '+fmt(range.lo)+' – '+fmt(range.hi)+' '+unit:'';
    $('domain').textContent=fmt(projection.domain.end-projection.domain.start)+' '+unit;
    const mini=canvas('overview',35);
    if(mini){
      const {ctx,width}=mini;
      const lanes=new Map(projection.events.map(e=>[e.laneId,{y:12,height:14}]));
      const full=pipelineGeometry(projection,{...state,viewport:state.domain},{width,lanes});
      brush=pipelineGeometry({...projection,events:[]},state,{width,lanes}).overview;
      ctx.fillStyle='#edf2f9';ctx.fillRect(0,0,width,35);
      ctx.fillStyle='#759bc6';
      for(const b of full.bars)ctx.fillRect(b.x,b.y,b.width,b.height);
      const {x,width:w}=brush;
      ctx.fillStyle='#3475d633';ctx.fillRect(x,0,w,35);
      ctx.strokeStyle='#2964ad';ctx.strokeRect(x,.5,w,34);
      ctx.fillStyle='#2854a0';ctx.fillRect(Math.max(0,x-4),0,5,7);ctx.fillRect(Math.min(width-5,x+w),28,5,7);
    }
    const ids=new Set(filtered.map(r=>r.index));
    const events=projection.events.filter(e=>ids.has(e.index));
    const visibleLanes=new Set(events.filter(e=>e.end>=viewport.lo&&e.start<=viewport.hi).map(e=>e.laneId));
    const rows=[{label:unit}],lanes=new Map();
    for(const group of projection.groups){
      const active=group.lanes.filter(l=>visibleLanes.has(l.id));
      if(!active.length)continue;
      rows.push({label:group.label,group});
      if(session.collapsed.has(group.id))continue;
      for(const lane of active){
        lanes.set(lane.id,{y:rows.length*28+4,height:20});
        rows.push({label:lane.label,lane});
      }
    }
    $('lanes').replaceChildren(...rows.map(({label,group,lane})=>{
      const row=element('div',label);row.className='lane '+(lane?'track':'group');row.title=label;
      if(group){
        const open=!session.collapsed.has(group.id),button=element('button',(open?'▾ ':'▸ ')+label);
        button.setAttribute('aria-expanded',open);
        button.onclick=()=>{if(open)session.collapsed.add(group.id);else session.collapsed.delete(group.id);plot()};
        row.replaceChildren(button);
      }
      return row;
    }));
    const height=28*(rows.length===3?5:rows.length);
    const surface=canvas('chart',height);
    if(!surface)return;
    const {ctx,width}=surface;
    geometry=pipelineGeometry({...projection,events},state,{width,lanes});
    rows.forEach((row,i)=>{
      ctx.fillStyle=row.lane?(i%2?'#fff':'#f8fafc'):'#edf2f9';ctx.fillRect(0,i*28,width,28);
    });
    for(const {value,x} of geometry.ticks){
      ctx.fillStyle='#d9e1eb';ctx.fillRect(x,0,1,height);
      ctx.fillStyle='#47576d';ctx.fillText(fmt(value),Math.min(width-25,x+3),18);
    }
    for(const b of geometry.bars){
      const {x,y,width:w,height:h,event}=b;
      ctx.fillStyle=paintEvent(event[$('color').value]);ctx.fillRect(x,y,w,h);
      if(w>42){ctx.save();ctx.beginPath();ctx.rect(x,y,w,h);ctx.clip();ctx.fillStyle='#fff';ctx.fillText(event.label,x+4,y+14);ctx.restore()}
      if(b.index===selected){ctx.strokeStyle='#182f68';ctx.strokeRect(x+.5,y+.5,Math.max(0,w-1),h-1)}
    }
    const bars=new Map(geometry.bars.map(b=>[b.index,b]));
    const mode=$('syncMode').value;
    for(const edge of projection.edges){
      if(mode==='none'||(mode==='selected'&&edge.fromIndex!==selected&&edge.toIndex!==selected))continue;
      const a=bars.get(edge.fromIndex),b=bars.get(edge.toIndex);
      if(!a||!b)continue;
      ctx.beginPath();ctx.moveTo(a.x+a.width/2,a.y+10);ctx.lineTo(b.x+b.width/2,b.y+10);
      ctx.strokeStyle='#9a394f';ctx.stroke();ctx.fillStyle='#9a394f';ctx.fillRect(b.x+b.width/2-2,b.y+8,4,4);
    }
    if(geometry.range){ctx.fillStyle='#8454bc38';ctx.fillRect(geometry.range.x,0,Math.max(1,geometry.range.width),height)}
  }

  function action(change,width,base=session.state){
    session.state=updatePipelineState(base,change,width);
    if(['pan','zoom','overview'].includes(change.type))session.mode=$('window').value='custom';
    plot();
  }
  function bindPointer(id){
    const c=$(id),overview=id==='overview';
    let drag;
    const local=e=>{const box=c.getBoundingClientRect();return {x:e.clientX-box.left,y:e.clientY-box.top,width:box.width}};
    c.onpointerdown=e=>{
      if(e.button!==0||drag||!geometry)return;
      const {x,y}=local(e);
      let part='body';
      if(overview){
        const left=brush.x,right=brush.x+brush.width;
        if(brush.width<20&&x>=left-10&&x<=right+10){
          part=y<11?'lo':y>24?'hi':'body';
        }else if(Math.abs(x-left)<=8)part='lo';
        else if(Math.abs(x-right)<=8)part='hi';
        else if(x<left||x>right)return;
      }
      drag={id:e.pointerId,x,y,state:session.state,part,range:e.shiftKey||$('gesture').value==='range',moved:false};
      c.setPointerCapture(e.pointerId);
    };
    const move=e=>{
      if(!drag||e.pointerId!==drag.id)return;
      const {x,y,width}=local(e),dx=x-drag.x;
      if(!drag.moved&&Math.hypot(dx,y-drag.y)<3)return;
      drag.moved=true;
      const change=overview?{type:'overview',part:drag.part,dx}:drag.range?{type:'range',x0:drag.x,x1:x}:{type:'pan',dx};
      action(change,width,drag.state);
    };
    c.onpointermove=move;
    c.onpointerup=e=>{
      if(!drag||e.pointerId!==drag.id)return;
      move(e);
      if(!drag.moved&&!overview){
        const {x,y}=local(e),hit=hitPipelineEvent(geometry.bars,x,y);
        if(hit!=null){selected=hit;show()}
      }
      drag=null;
    };
    c.onlostpointercapture=()=>{drag=null};
    if(!overview)c.addEventListener('wheel',e=>{
      e.preventDefault();const {x,width}=local(e);
      action({type:'zoom',x,factor:Math.exp(Math.max(-3,Math.min(3,e.deltaY*.002)))},width);
    },{passive:false});
  }
  function show(){
   if(session)session.state=updatePipelineState(session.state,{type:'select',index:selected??null},0);
   const cursor=filtered.findIndex(r=>r.index===selected);
   const r=filtered[cursor],graph=run.graph,link=run.links.find(l=>l.timeline===timeline?.id&&l.index===r?.index);
   const candidates=link?.level==='stage'?graph.nodes.filter(n=>n.stage===link.stage):[];
   const n=link?.level==='event'?graph.nodes.find(n=>n.id===link.node):candidates.length===1?candidates[0]:null;
   const upstream=n?.after||[],downstream=n?graph.nodes.filter(other=>other.after?.includes(n.id)).map(other=>other.id):[];
   $('related').textContent=n?'程序依赖 · 上游 '+(upstream.join(', ')||'无')+' · 下游 '+(downstream.join(', ')||'无'):'无事件级依赖证据';
   const event=session?.projection.events.find(e=>e.index===selected);
   $('loop').textContent=event?.loop!=null?'Loop · '+event.loop:'当前记录无 Loop 迭代证据';
   const edges=session?.projection.edges.filter(e=>e.fromIndex===selected||e.toIndex===selected)||[];
   $('syncLinks').replaceChildren(...edges.map(edge=>{
     const other=edge.fromIndex===selected?edge.toIndex:edge.fromIndex;
     const button=element('button',edge.kind+' · #'+edge.fromIndex+' → #'+edge.toIndex);
     button.onclick=()=>{choose(other)};
     return button;
   }));
   if(!edges.length)$('syncLinks').textContent='当前记录无同步边证据';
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
   $('jump').disabled=!n||timeline.kind==='program';$('jump').onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===n.id);if(l){$('timeline').value='program';selectTimeline();choose(l.index)}};
   const ranges=n?.writes?.map(w=>w.base+' ['+w.start+', '+(w.start+w.size)+') B')||[];
   $('summary').textContent=link?.level==='event'&&ranges.length?'程序写入 · '+ranges.join('，'):link?.level==='stage'?'阶段高亮 · 记录未证明缓冲区就绪':link?.level==='kernel'?'内核区间 · 无逐事件内存状态':'';
   if(candidates.length>1){
     $('location').textContent=graph.sourceFile+' · 阶段候选';
     for(const candidate of candidates){
       const b=element('button','L'+candidate.line+' · '+candidate.stage);
       b.onclick=()=>{const l=run.links.find(l=>l.timeline==='program'&&l.node===candidate.id);$('timeline').value='program';selectTimeline();choose(l.index)};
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
     const versionLabel=v=>!v?'·':v.entry?v.value+'（入口值）':v.value+'@'+v.writer;
     for(const s of state){
       const row=element('tr','');
       const status=s.entry?'入口值':s.pending?'写入中 · L'+s.line:'就绪 · L'+s.readyLine;
       for(const value of [s.base+' ['+s.start+', '+s.end+')',versionLabel(s),status,s.previous.join(', ')||'·',versionLabel(s.committed)])row.append(element('td',value));
       table.append(row);
     }
     pane.append(table);
   }
  }
  $('timeline').onchange=selectTimeline;$('filter').oninput=filterRecords;$('window').onchange=()=>{
    session.mode=$('window').value;
    action({type:'reset',focus:session.mode==='focus'?session.projection.focus:undefined},0);
  };
  function choose(index){
    selected=index;
    if(!filtered.some(r=>r.index===index)){$('filter').value='';filterRecords()}
    else show();
  }
  $('reset').onclick=()=>{
    $('window').value=session.mode='focus';
    session.state=updatePipelineState(session.state,{type:'clearRange'},0);
    action({type:'reset',focus:session.projection.focus},0);
  };
  bindPointer('overview');bindPointer('chart');
  $('syncMode').onchange=plot;
  function seek(position){if(filtered[position]){selected=filtered[position].index;show()}}
  $('seek').oninput=()=>seek(Number($('seek').value));
  $('back').onclick=()=>seek(Number($('seek').value)-1);
  $('next').onclick=()=>seek(Number($('seek').value)+1);
  function toggleDetails(open){
    $('workspace').classList.toggle('closed',!open);
    $('details').setAttribute('aria-expanded',String(open));
    plot();
  }
  $('details').onclick=()=>toggleDetails($('workspace').classList.contains('closed'));
  $('close').onclick=()=>{toggleDetails(false);$('details').focus()};
  $('color').onchange=plot;
  initialize();
  toggleDetails(!matchMedia('(max-width:720px)').matches);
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

