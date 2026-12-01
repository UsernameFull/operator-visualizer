// Observable owns lifecycle; this component projects a pure execution plan.
import {compileExecution, sampleExecution, isDataMovement} from "./execution-model.89837921.js";
import {analyzeExecution, compareContributions, displayRanges} from "./execution-analysis.85708747.js";
import {routeExecutionTransfer, pointOnPolyline} from "./execution-routing.f6ef4e42.js";
import {deriveExecutionTopology, topologyLinkId} from "./execution-topology.ccedb44b.js";
import {capacityGrid, mapSlotToGrid} from "./execution-memory-grid.60f30c53.js";
import {compileFlowPackets, sampleExecutionFlow} from "./execution-flow.08c4c4da.js";
import {createPanelStack} from "./workspace-panels.31365a21.js";
import {fitExecutionHardwareView} from "./execution-layout.3ffd7669.js";
import {ensureHardware, linkSpeedMap, viewForPlan} from "./hardware-model.e6a38462.js";

const NS = 'http://www.w3.org/2000/svg';
const compactTextHeight = 52;
const compactStateBaseline = 45;
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = bytes => Math.abs(bytes) < 1024 ? `${bytes} B` : `${Number((bytes / 1024).toFixed(3))} KiB`;
const fmtDeviceCapacity = bytes => bytes >= 1e9 ? `${Number((bytes / 1e9).toFixed(3))} GB` : fmt(bytes);
const shape = value => Array.isArray(value) ? `[${value.join(', ')}]` : String(value ?? '');
const names = {reserved:'已预留',partial:'部分有效',ready:'全部就绪',reading:'正在读取',writing:'正在写入',reusable:'可复用',pending:'等待',active:'执行中',complete:'已完成'};
const basis = {demo:'演示节奏',estimate:'估算',measured:'实测'};
const evidenceNames = {source:'源码',official:'官方文档',assumption:'建模假设',measured:'测量'};
const colors = ['#3b82c4','#d99124','#27a285','#ad68ae','#d26560','#588b72','#6e7ac0','#9e7a42'];
function evidenceHtml(event){
  return event.evidence.map(item=>{
    return `<p>${escape(evidenceNames[item.kind]??item.kind)}：${escape(item.label)}${item.path?` · ${escape(item.path)}:${escape(item.line??'')}`:''}${item.url&&/^https?:\/\//.test(item.url)?` <a href="${escape(item.url)}" target="_blank" rel="noopener">来源</a>`:''}</p>`;
  }).join('')||'<p>未附具体依据</p>';
}
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function svgNode(tag, attributes = {}) {
  const node = document.createElementNS(NS, tag);
  for (const [key,value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}
function compactCardText(group, x, y, label) {
  const title = svgNode('text', {x:x+9,y:y+23,'font-size':18,'font-weight':700,fill:'#17232d'});
  const state = svgNode('text', {x:x+9,y:y+compactStateBaseline,'font-size':16,'font-weight':600,fill:'#4b606f'});
  title.textContent = label;
  group.append(title, state);
  return {title, state};
}
function icon(name) {
  const paths={play:'M7 4L18 11L7 18Z',pause:'M7 4V18M15 4V18',restart:'M5 7A8 8 0 1 1 4 14M5 2V7H10',previous:'M6 4V18M17 5L9 11L17 17',next:'M16 4V18M5 5L13 11L5 17'};
  const svg=svgNode('svg',{viewBox:'0 0 22 22',width:16,height:16,'aria-hidden':'true',fill:name==='play'?'currentColor':'none',stroke:'currentColor','stroke-width':1.6,'stroke-linecap':'round','stroke-linejoin':'round'});
  svg.append(svgNode('path',{d:paths[name]}));return svg;
}
function maps(plan) {
  return {versions:new Map(plan.versions.map(item=>[item.id,item])), slots:new Map(plan.slots.map(item=>[item.id,item])), memories:new Map(plan.memories.map(item=>[item.id,item]))};
}

/** Quantities remain traceable to transfer events; demo durations are excluded. */
export function transferContributions(plan) {
  const lookup = maps(plan);
  return plan.events.filter(isDataMovement).map(event=>{
    const input = event.reads.reduce((sum,read)=>sum+read.bytes,0);
    const output = event.writes.reduce((sum,write)=>sum+write.bytes,0);
    const offchip = ref => lookup.memories.get(ref.memory ?? lookup.slots.get(lookup.versions.get(ref.version)?.slot)?.memory)?.offchip;
    return {id:event.id,label:event.label,gmReadBytes:event.reads.filter(offchip).reduce((sum,ref)=>sum+ref.bytes,0),gmWriteBytes:event.writes.filter(offchip).reduce((sum,ref)=>sum+ref.bytes,0),bytes:input,writeBytes:output};
  });
}
function quantities(plan) {
  return analyzeExecution(plan);
}

function architecture(plan, colorFor, hardwareView={}, hardware) {
  hardwareView=fitExecutionHardwareView(hardwareView,hardware);
  // Draw the complete hardware structure: every unit the view places, whether or
  // not this particular execution touches it. Unused units stay idle.
  const unitById=hardware?.unitById??{};
  const usedMemory=new Map(plan.memories.map(memory=>[memory.id,memory]));
  const usedResource=new Map(plan.resources.map(resource=>[resource.id,resource]));
  const memoryUnits=Object.keys(hardwareView.memories??{}).map(id=>usedMemory.get(id)??unitById[id]).filter(Boolean);
  const computeUnits=Object.keys(hardwareView.resources??{}).map(id=>usedResource.get(id)??unitById[id]).filter(Boolean);
  const width=hardwareView.width??1600,height=hardwareView.height??900;
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':'执行时刻的存储槽位、数据版本及实际搬运'});
  svg.classList.add('ev-architecture');
  svg.style.aspectRatio=`${width} / ${height}`;
  const defs=svgNode('defs'); svg.append(defs);
  svg.append(svgNode('rect',{width,height,fill:'#fff','aria-hidden':'true'}));
  const marker=svgNode('marker',{id:`ev-arrow-${plan.id}`,viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:6,markerHeight:6,orient:'auto'});
  marker.append(svgNode('path',{d:'M0 0L8 4L0 8Z',fill:'#8ca0b1'})); defs.append(marker);
  const slotNodes=new Map(), anchors=new Map(), resourceNodes=new Map(), showSlot=new Map(), memoryRects=new Map(), linkNodes=new Map();
  const topology=deriveExecutionTopology(plan);
  for(const group of hardwareView.groups??[]){
    const g=svgNode('g',{'data-core':group.id});svg.append(g);
    g.append(svgNode('rect',{x:group.x,y:group.y,width:group.w,height:group.h,rx:3,fill:group.color??'#f5f8f5','fill-opacity':.55,stroke:group.stroke??(group.id==='aic'?'#b79cde':'#83b59d'),'stroke-width':1.2,class:'ev-core-frame'}));
    g.append(svgNode('rect',{x:group.x+16,y:group.y+17,width:4,height:16,rx:1,fill:group.id==='aic'?'#7356ad':'#0e805d'}));
    const title=svgNode('text',{x:group.x+30,y:group.y+30,'font-size':18,'font-weight':600,fill:'#25352f',class:'ev-core-title'});title.textContent=group.label;g.append(title);
  }
  const gmLayout=hardwareView.memories?.[memoryUnits.find(memory=>memory.offchip)?.id];
  if(gmLayout&&gmLayout.y>=90){
    const host=svgNode('g',{'aria-label':'Host CPU 提交 kernel、参数与工作区'});
    host.append(svgNode('rect',{x:gmLayout.x,y:14,width:gmLayout.w,height:68,fill:'#f0f1f2'}),svgNode('rect',{x:gmLayout.x,y:14,width:3,height:68,fill:'#969a9e'}));
    for(const [line,label] of ['Host / CPU','提交 kernel · 参数与工作区'].entries()){const text=svgNode('text',{x:gmLayout.x+10,y:38+line*24,'font-size':line?13:17,fill:'#27323b'});text.textContent=label;host.append(text);}svg.append(host);
    const core=hardwareView.groups?.[0];
    if(core&&core.y>=60){
      const title=svgNode('text',{x:core.x,y:20,'font-size':16,fill:'#27323b'});title.textContent=hardwareView.title??'当前实现的数据通路';svg.append(title);
      svg.append(svgNode('rect',{x:core.x,y:31,width:core.w,height:23,fill:'#fbf2e8'}),svgNode('rect',{x:core.x,y:31,width:3,height:23,fill:'#e6a151'}));
      const text=svgNode('text',{x:core.x+10,y:47,'font-size':13,fill:'#65513b'});text.textContent='NoC · 数据互连 · GM ↔ 片上存储';svg.append(text);
    }
  }
  const wires=svgNode('g',{'aria-label':'硬件数据通路，空闲时保留连接'});svg.append(wires);
  const local=memoryUnits.filter(memory=>!memory.offchip), global=memoryUnits.filter(memory=>memory.offchip);
  const columns=Math.min(3,Math.max(1,local.length)), rows=Math.ceil(local.length/columns);
  const card = (memory,x,y,w,h) => {
    memoryRects.set(memory.id,{x,y,w,h});
    const g=svgNode('g',{'data-memory':memory.id}); svg.append(g);
    const owner=(hardwareView.groups??[]).find(group=>group.memories?.includes(memory.id));
    const border=memory.offchip?'#83afd2':owner?.id==='aic'?'#ad95d2':'#84b39e';
    g.append(svgNode('rect',{x,y,width:w,height:h,rx:3,fill:'#fff',stroke:border,'stroke-width':1.1,class:'ev-memory-frame'}));
    const label=hardwareView.memories?.[memory.id]?.label??memory.label;
    const slots=plan.slots.filter(slot=>slot.memory===memory.id);
    const gridMode=hardwareView.memories?.[memory.id]?.display==='capacity-grid'&&memory.capacityBytes;
    const anchor={x:x+w/2,y:y+h/2,left:x,right:x+w,top:y,bottom:y+h};
    anchors.set(memory.id,anchor);
    if(!gridMode&&h<86){
      const top=y+(h-compactTextHeight)/2;
      const {state}=compactCardText(g,x,top,label);
      const amount=svgNode('text',{x:x+w-9,y:top+compactStateBaseline,'font-size':15,'text-anchor':'end',fill:'#4b606f'});
      const capacity=memory.capacityBytes===undefined?'':memory.offchip?fmtDeviceCapacity(memory.capacityBytes):fmt(memory.capacityBytes);
      const tip=svgNode('title');
      state.textContent=slots.length?'空闲':'未使用';
      amount.textContent=capacity;
      const description=[memory.label,memory.description,capacity&&`硬件容量 ${capacity}`].filter(Boolean).join('\n');
      tip.textContent=`${description}\n${state.textContent}`;
      g.append(amount,tip);
      anchor.summary={state,amount,capacity,description,tip};
      return;
    }
    if (memory.description) {
      const tip = svgNode('title');
      tip.textContent = memory.description;
      g.prepend(tip);
    }
    const title=svgNode('text',{x:x+14,y:y+28,'font-size':Math.min(19,w/14),'font-weight':700,fill:'#17232d'});
    const titleName=svgNode('tspan');titleName.textContent=`${label} · `;
    const used=svgNode('tspan',{fill:'#7c858d','font-weight':400});
    const capacity=svgNode('tspan');capacity.textContent=memory.offchip||memory.capacityBytes===undefined?' KiB':`/${Number((memory.capacityBytes/1024).toFixed(3))} KiB`;
    title.append(titleName,used,capacity);g.append(title);
    const usage=svgNode('text',{x:x+14,y:y+51,'font-size':w<230?11:13,fill:'#617383'}); g.append(usage);
    Object.assign(anchor,{usage,used});
    if(!slots.length){used.textContent='0';usage.textContent=memory.capacityBytes===undefined?'未参与本次执行':'0 B · 未参与本次执行';}
    if(gridMode){
      anchor.gridMode=true;
      anchor.physicalSlots=slots.every(slot=>slot.allocation==='physical');
      const layout=hardwareView.memories[memory.id];
      const unit=memory.cellBytes??1024;
      const grid=capacityGrid({x,y,w,h,capacityBytes:memory.capacityBytes,unit,layout:layout.gridLayout}),{size}=grid;
      g.setAttribute('data-grid-cols',grid.cols);g.setAttribute('data-grid-rows',grid.rows);
      for(const {x:cx,y:cy,index:i,start,end} of grid.cells){
        const clipId=`ev-grid-${plan.id}-${memory.id}-${i}`;
        const clip=svgNode('clipPath',{id:clipId});clip.append(svgNode('rect',{x:cx,y:cy,width:size,height:size,rx:.7}));defs.append(clip);
        const background=svgNode('rect',{x:cx,y:cy,width:size,height:size,rx:1,fill:'#eceeef',class:'ev-capacity-cell'});g.append(background);
        const tip=svgNode('title');tip.textContent=`${memory.label} · 容量格 [${start}, ${end}) B\n未绑定本任务的槽位。逻辑分区不声明实际物理地址。`;background.append(tip);
      }
      slots.forEach(slot=>{
        const sg=svgNode('g',{'data-slot':slot.id,tabindex:0,role:'button','aria-label':slot.label??slot.id});g.append(sg);
        const cells=[];
        for(const cell of mapSlotToGrid(grid,slot)){
          const {index:i,start,end,insetBytes}=cell;
          const cg=svgNode('g',{'data-cell':i});sg.append(cg);
          cg.append(svgNode('rect',{x:cell.x+insetBytes/unit*size,y:cell.y,width:(end-start)/unit*size,height:size,rx:.5,fill:'transparent'}));
          const fill=svgNode('g',{'clip-path':`url(#ev-grid-${plan.id}-${memory.id}-${i})`}),tip=svgNode('title');cg.append(fill,tip);
          cells.push({...cell,fill,tip});
        }
        const tip=svgNode('title');sg.append(tip);slotNodes.set(slot.id,{node:sg,tip,cells});showSlot.set(slot.id,()=>{});
      });
      return;
    }
    const perPage=Math.max(1,Math.floor((h-86)/76)),pages=Math.ceil(slots.length/perPage)||1;
    const rowHeight=Math.min(102,(h-86)/Math.max(1,Math.min(slots.length,perPage)));
    let page=0;
    const pager=svgNode('text',{x:x+14,y:y+70,'font-size':11,fill:'#617383'});g.append(pager);
    if(!slots.length){pager.textContent='未使用';}
    const buttons=[];
    if(pages>1)for(const [delta,label,dx]of[[-1,'‹',w-66],[1,'›',w-36]]){
      const button=svgNode('g',{tabindex:0,role:'button','aria-label':`${memory.label} 槽位${delta>0?'下一页':'上一页'}`});
      button.append(svgNode('rect',{x:x+dx,y:y+55,width:24,height:20,rx:3,fill:'#fff',stroke:'#a9bdc9'}));
      const text=svgNode('text',{x:x+dx+8,y:y+70,'font-size':16});text.textContent=label;button.append(text);g.append(button);buttons.push({button,delta});
    }
    const slotGroups=[];
    function changePage(value){
      if(!slots.length){pager.textContent='未使用';return;}
      page=Math.max(0,Math.min(pages-1,value));
      pager.textContent=`槽位 ${page*perPage+1}–${Math.min(slots.length,(page+1)*perPage)} / ${slots.length}${pages>1?` · ${page+1}/${pages} 页`:''}`;
      for(const {group,index,anchor}of slotGroups){const visible=Math.floor(index/perPage)===page;group.setAttribute('display',visible?'inline':'none');anchor.hidden=!visible;}
      svg.dispatchEvent(new Event('slotpagechange'));
    }
    for(const {button,delta}of buttons){button.addEventListener('click',()=>changePage(page+delta));button.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();changePage(page+delta);}});}
    slots.forEach((slot,index)=>{
      const sy=y+80+index%perPage*rowHeight, sx=x+12, sw=w-24;
      const sg=svgNode('g',{'data-slot':slot.id,tabindex:0,role:'button','aria-label':slot.label??slot.id}); g.append(sg);
      sg.append(svgNode('rect',{x:sx,y:sy,width:sw,height:rowHeight-6,rx:5,fill:'transparent',class:'ev-slot-panel'}));
      sg.append(svgNode('path',{d:`M${sx+6} ${sy+rowHeight-4}H${sx+sw-6}`,stroke:'#e1e7e2','stroke-width':.8,'pointer-events':'none'}));
      const textClipId=`ev-slot-text-${plan.id}-${slotNodes.size}`,textClip=svgNode('clipPath',{id:textClipId});textClip.append(svgNode('rect',{x:sx+6,y:sy+2,width:sw-12,height:36}));defs.append(textClip);
      const label=svgNode('text',{x:sx+8,y:sy+17,'font-size':13,'font-weight':700,'clip-path':`url(#${textClipId})`});label.textContent=slot.label??slot.id;sg.append(label);
      const status=svgNode('text',{x:sx+8,y:sy+32,'font-size':11,fill:'#627483','clip-path':`url(#${textClipId})`});sg.append(status);
      const unit=memory.cellBytes??(memory.offchip?8192:1024), count=Math.max(1,Math.ceil(slot.bytes/unit));
      const cols=Math.min(count,Math.max(1,Math.floor((sw-16)/14))), gridRows=Math.ceil(count/cols);
      const cell=Math.min(18,Math.max(3,Math.min((sw-16)/cols-2,(rowHeight-43)/gridRows-2)));
      const cells=[];
      for(let i=0;i<count;i++){
        const cx=sx+8+i%cols*(cell+2),cy=sy+39+Math.floor(i/cols)*(cell+2), id=`ev-${plan.id}-${slotNodes.size}-${i}`;
        const clip=svgNode('clipPath',{id});
        const geometry=memory.offchip?{cx:cx+cell/2,cy:cy+cell/2,r:cell/2}:{x:cx,y:cy,width:cell,height:cell,rx:.7};
        clip.append(svgNode(memory.offchip?'circle':'rect',geometry));defs.append(clip);
        const cg=svgNode('g',{'data-cell':i});sg.append(cg);
        cg.append(svgNode(memory.offchip?'circle':'rect',{...geometry,fill:'#eceeef'}));
        const fill=svgNode('g',{'clip-path':`url(#${id})`}), tip=svgNode('title');cg.append(fill,tip);
        cells.push({fill,tip,x:cx,y:cy,size:cell,unit,start:i*unit,end:Math.min(slot.bytes,(i+1)*unit)});
      }
      const tip=svgNode('title');sg.append(tip);
      slotNodes.set(slot.id,{node:sg,status,tip,cells});
      const anchor={x:sx+sw/2,y:sy+rowHeight/2,left:sx,right:sx+sw,top:sy,bottom:sy+rowHeight,memory:memory.id,hidden:false};
      anchors.set(slot.id,anchor);slotGroups.push({group:sg,index,anchor});showSlot.set(slot.id,()=>changePage(Math.floor(index/perPage)));
    });
    changePage(0);
  };
  const rowGap=32, localHeight=(790-(rows-1)*rowGap)/rows;
  const globalHeight=(790-(global.length-1)*rowGap)/Math.max(1,global.length);
  const placeMemory=(memory,fallback)=>{const r=hardwareView.memories?.[memory.id]??fallback;card(memory,r.x,r.y,r.w,r.h);};
  global.forEach((memory,i)=>placeMemory(memory,{x:18,y:32+i*(globalHeight+rowGap),w:282,h:globalHeight}));
  local.forEach((memory,i)=>placeMemory(memory,{x:365+i%columns*(910/columns),y:32+Math.floor(i/columns)*(localHeight+rowGap),w:910/columns-30,h:localHeight}));
  const computeResources=computeUnits,resourceRects=new Map();
  computeResources.forEach((resource,index)=>{
    const stride=Math.min(180,790/Math.max(1,computeResources.length));
    const {x,y,w,h:height}=hardwareView.resources?.[resource.id]??{x:1325,y:48+index*stride,w:250,h:Math.min(144,stride-8)};
    resourceRects.set(resource.id,{x,y,w,h:height});
    const group=svgNode('g',{'data-compute':resource.id});svg.append(group);
    const activeColor=hardwareView.resources?.[resource.id]?.color??'#0e805d';
    const box=svgNode('rect',{x,y,width:w,height,rx:3,fill:'#f3f6f3',stroke:'#a7bab0'});group.append(box);
    const resourceLabel=hardwareView.resources?.[resource.id]?.label??resource.label;
    const compact=height<=80, textTop=y+(height-compactTextHeight)/2;
    let title,state,work;
    if(compact){
      ({title,state}=compactCardText(group,x,textTop,resourceLabel));
    }else{
      title=svgNode('text',{x:x+12,y:y+Math.min(26,height*.25),'font-size':Math.min(23,w/6,height*.2,(w-40)/Math.max(1,resourceLabel.length*.6)),'font-weight':700});
      title.textContent=resourceLabel;
      state=svgNode('text',{x:x+12,y:y+height*.52,'font-size':Math.min(17,w/8,height*.18),'font-weight':700,fill:'#627483'});
      work=svgNode('text',{x:x+12,y:y+height*.77,'font-size':Math.min(10,height*.12)});
      group.append(title,state,work);
    }
    const unused=!usedResource.has(resource.id);
    state.textContent=unused?'未使用':'空闲';
    if(work&&unused)work.textContent='本执行未涉及该单元';
    const indicator=svgNode('circle',{cx:x+w-16,cy:compact?textTop+17:y+18,r:4,fill:'#a7bab0'});group.append(indicator);
    if(height>180){
      const glyph=svgNode('g',{transform:`translate(${x+w/2-23} ${y+63})`,fill:'none',stroke:'currentColor','stroke-width':1.5,class:'ev-compute-glyph'});
      glyph.append(svgNode('rect',{x:8,y:8,width:30,height:30,rx:5}));
      for(const p of [14,23,32])glyph.append(svgNode('path',{d:`M${p} 2V8M${p} 38V44M2 ${p}H8M38 ${p}H44`}));
      group.append(glyph);
    }
    const trackY=y+height-(compact?3:16);
    if(!compact)group.append(svgNode('rect',{x:x+12,y:trackY,width:w-24,height:3,rx:1.5,fill:'#cad8d0','fill-opacity':.5}));
    const progress=svgNode('rect',{x:x+12,y:trackY,width:0,height:compact?1.5:3,rx:1.5,fill:'#b6f0cb'});group.append(progress);
    if(work){
      const clipId=`ev-resource-${plan.id}-${resourceNodes.size}`,clip=svgNode('clipPath',{id:clipId});
      clip.append(svgNode('rect',{x:x+6,y:y+4,width:w-12,height:height-8}));
      defs.append(clip);
      title.setAttribute('clip-path',`url(#${clipId})`);
      work.setAttribute('clip-path',`url(#${clipId})`);
    }
    const tip=svgNode('title');group.append(tip);
    if(unused)tip.textContent=`${resource.label} · 本执行未涉及该单元`;
    resourceNodes.set(resource.id,{box,state,work,tip,title,indicator,activeColor,progress,progressWidth:w-24,group});anchors.set(resource.id,{x:x+w/2,y:y+height/2,left:x,right:x+w,top:y,bottom:y+height});
  });
  const wireLabels=svgNode('g');svg.append(wireLabels);
  const topologyLinks=new Map([...topology.transfers,...topology.computes].map(link=>[link.id,link]));
  const obstacles=[...memoryRects.values(),...resourceRects.values()];
  // Every registered path belongs to the hardware structure and is always drawn.
  // Paths this execution does not use stay visible but muted; only used ones
  // animate and light up.
  for(const config of hardwareView.links??[]){
    const id=topologyLinkId(config.resource,config.from,config.to,config.kind??'transfer');
    const known=topologyLinks.get(id),used=Boolean(known);
    const direction=known?.direction??(config.kind==='transfer'?undefined:config.kind);
    const link={id,resource:config.resource,from:config.from,to:config.to,...(direction?{direction}:{}),eventIds:known?.eventIds??[]};
    const from=memoryRects.get(link.from)??resourceRects.get(link.from),to=memoryRects.get(link.to)??resourceRects.get(link.to);
    if(!from||!to)continue;
    const points=config.points??routeExecutionTransfer({from,to,channel:linkNodes.size%3},obstacles);
    const color=config.color??(direction?'#458b70':'#4f7fa5');
    const path=svgNode('path',{d:points.map(([x,y],i)=>`${i?'L':'M'}${x},${y}`).join(''),fill:'none',stroke:color,'stroke-opacity':used?.45:.42,'stroke-width':used?2:1.2,'stroke-dasharray':used?null:'6 4','stroke-linejoin':'round','marker-end':`url(#ev-arrow-${plan.id})`,'data-resource':link.resource,'data-from':link.from,'data-to':link.to,'data-kind':direction??'transfer','data-idle':String(!used),class:'ev-wire'});wires.append(path);
    const resource=usedResource.get(link.resource)??unitById[link.resource],isTransfer=!direction;
    const label=config.label??(isTransfer?resource?.label:direction==='read'?'读取':'写回');
    let status,box;
    if(label){
      const [x,y]=config.at??pointOnPolyline(points,.5),width=config.labelWidth??(isTransfer?170:64),height=isTransfer?32:22;
      const group=svgNode('g',{'data-link-label':link.id,'data-idle':String(!used)});wireLabels.append(group);
      if(used){
        box=svgNode('rect',{x:x-width/2,y:y-height/2,width,height,rx:6,fill:'#fff',stroke:color,'stroke-opacity':.35,class:'ev-route-tag'});group.append(box);
      }
      // An idle path is structure, not a tag: halo text keeps the dashed wire visible.
      const text=svgNode('text',{x,y:y+(used?(isTransfer?-2:4):0),'text-anchor':'middle','font-size':used?(isTransfer?14:11):(isTransfer?12:10),'font-weight':used?(isTransfer?700:500):500,fill:used?'#30413a':'#7f8c96','paint-order':'stroke',stroke:used?'none':'#fff','stroke-width':used?0:3,'stroke-linejoin':'round'});text.textContent=label;group.append(text);
      if(isTransfer&&used){status=svgNode('text',{x,y:y+12,'text-anchor':'middle','font-size':9,fill:'#6d7d74'});group.append(status);}
    }
    const rate=hardware.bandwidths[config.bandwidth];
    const tip=svgNode('title');tip.textContent=[
      `${resource?.label??link.resource}：${link.from} → ${link.to} · ${used?'本执行方案使用的数据通路':'本执行未使用该通路'}`,
      rate&&`${rate.bytesPerCycle} B/cycle · ${rate.basis==='official'?'官方':'演示假设'} · ${rate.source}`
    ].filter(Boolean).join('\n');path.append(tip);
    linkNodes.set(link.id,{...link,points,path,color,status,box,eventIds:new Set(link.eventIds),idle:!used});
  }
  if(!gmLayout||gmLayout.y<90){const title=svgNode('text',{x:28,y:34,'font-size':18,'font-weight':600,fill:'#243b4b'});title.textContent=hardwareView.title??'存储与执行单元的数据关系';svg.append(title);}
  if(topology.controls.length){const control=svgNode('text',{x:hardwareView.width-28,y:gmLayout?.y>=90?47:34,'text-anchor':'end','font-size':12,fill:'#667c8a'});control.textContent='同步控制依赖见事件检查器';svg.append(control);}
  const flow=svgNode('g',{'aria-label':'搬运与计算输入输出：每个移动点代表最多 1 KiB，颜色对应 tensor','data-flow-layer':'packets'});svg.append(flow);
  return {svg,slotNodes,anchors,resourceNodes,flow,colorFor,showSlot,memoryRects,linkNodes,flowIndex:compileFlowPackets(plan),speedById:linkSpeedMap(hardware,hardwareView)};
}

function projectArchitecture(view,plan,sample,lookup) {
  for(const slot of sample.slots){
    const node=view.slotNodes.get(slot.id);if(!node)continue;
    if(node.status)node.status.textContent=`${names[slot.state]??slot.state??''} · 有效 ${fmt(slot.validBytes)} / 保留 ${fmt(slot.allocatedBytes)} · ${lookup.slots.get(slot.id)?.allocation==='physical'?'物理分配':'逻辑分区'}`;
    const versionLabels=slot.segments.map(segment=>`${segment.version} ${shape(segment.shape)} [${segment.start},${segment.end}) B`);
    node.tip.textContent=`${lookup.slots.get(slot.id)?.label??slot.id}\n${versionLabels.join('\n')}\n有效 ${fmt(slot.validBytes)}，保留 ${fmt(slot.allocatedBytes)}\n保护事件：${(slot.protectedBy??[]).join(', ')||'无；可覆盖当前值'}`;
    const visible=displayRanges(slot);
    for(const cell of node.cells){
      const ranges=[];
        for(const range of visible){
          const start=Math.max(cell.start,range.start),end=Math.min(cell.end,range.end);if(end<=start)continue;
          const version=lookup.versions.get(range.version),tensor=range.tensor??version?.tensor;
          ranges.push(`<rect x="${cell.x+(start-cell.start+(cell.insetBytes??0))/cell.unit*cell.size}" y="${cell.y+(range.overlay?cell.size*.6:0)}" width="${(end-start)/cell.unit*cell.size}" height="${cell.size*(range.overlay ? .4 : 1)}" fill="${view.colorFor(tensor)}" opacity="${range.opacity}"/>`);
        }
      const html=ranges.join('');if(cell.fill.innerHTML!==html)cell.fill.innerHTML=html;
      cell.tip.textContent=`${slot.id} · 每格 ${fmt(cell.unit)}，此槽范围 [${cell.start}, ${cell.end}) B\n${visible.filter(range=>range.start<cell.end&&range.end>cell.start).map(range=>{const v=lookup.versions.get(range.version);return `${range.displayState==='valid'?'已提交':range.displayState==='writing'?'正在写入':'已预留'}：${range.version} · tile ${v?.tile??'—'} · ${v?.dtype??''} ${shape(v?.shape)} · [${Math.max(cell.start,range.start)}, ${Math.min(cell.end,range.end)}) B${range.event?` · ${range.event}`:''}`;}).join('\n')||'空闲预留空间'}`;
    }
  }
  for(const memory of sample.memories){
    const node=view.anchors.get(memory.id);
    if(node?.summary){
      const {state,amount,capacity,description,tip}=node.summary;
      const hasData=memory.validBytes>0;
      state.textContent=hasData?'有数据':'空闲';
      amount.textContent=capacity||fmt(memory.validBytes);
      tip.textContent=`${description}\n${state.textContent} · 有效 ${fmt(memory.validBytes)} · 预留 ${fmt(memory.allocatedBytes)}`;
    }
    if(node?.usage){
      node.used.textContent=Number((memory.validBytes/1024).toFixed(3));
      const allocation=memory.capacityBytes===undefined?' · 硬件容量未标定':memory.offchip?` · 容量 ${fmtDeviceCapacity(memory.capacityBytes)}`:'';
      node.usage.textContent=`预留 ${fmt(memory.allocatedBytes)}${node.gridMode?node.physicalSlots?' · 源码偏移分区':' · 逻辑槽位排布':allocation}`;
    }
  }
  for(const resource of plan.resources){
    const node=view.resourceNodes.get(resource.id),event=sample.activeEvents.find(item=>item.resource===resource.id);
    if(!node)continue;
    node.box.setAttribute('fill',event?node.activeColor:'#f3f6f3');
    node.box.setAttribute('stroke',event?node.activeColor:'#a7bab0');
    node.box.setAttribute('stroke-width',event?2.5:1);
    node.box.dataset.active=String(Boolean(event));
    node.group.dataset.active=String(Boolean(event));node.group.style.color=event?'#dff5e9':'#8caaa0';
    node.progress.setAttribute('width',event?node.progressWidth*event.progress:0);
    node.title.setAttribute('fill',event?'#fff':'#233c30');node.state.setAttribute('fill',event?'#fff':node.work?'#74867c':'#4b606f');node.indicator.setAttribute('fill',event?'#9ff2b1':'#a7bab0');
    node.state.textContent=event?'执行中':'空闲';
    if(node.work){
      node.work.setAttribute('fill',event?'#dff5e9':'#74867c');
      node.work.textContent=(event?.label??'等待可执行事件').slice(0,30);
    }
    node.tip.textContent=event?`${resource.label}\n${event.label}\n读取：${event.reads.map(ref=>`${ref.memory} / ${ref.version}`).join('、')}\n写入：${event.writes.map(ref=>`${ref.memory} / ${ref.version}`).join('、')}`:`${resource.label} · 空闲；数据保存在所连存储中`;
  }
  const realSpeed=view.flowMode==='real',speedOf=realSpeed?id=>(view.speedById?.get(id)??1):null;
  const packets=sampleExecutionFlow(view.flowIndex,sample,speedOf),flowingLinks=new Set(packets.map(packet=>packet.linkId));
  for(const node of view.linkNodes.values()){
    if(node.idle)continue;
    const event=sample.activeEvents.find(item=>node.eventIds.has(item.id));
    const carrying=node.direction?flowingLinks.has(node.id):Boolean(event);
    node.path.setAttribute('stroke-opacity',carrying?1:.45);node.path.setAttribute('stroke-width',carrying?3:2);
    node.path.dataset.active=String(carrying);
    if(node.box){node.box.setAttribute('fill',carrying?'#f0f8f6':'#fff');node.box.setAttribute('stroke-opacity',carrying?1:.5);}
    if(node.status)node.status.textContent=event?`执行中 · ${fmt(event.reads.reduce((n,ref)=>n+ref.bytes,0))}`:'空闲';
  }
  const shapes=[];
  for(const packet of packets){
    const link=view.linkNodes.get(packet.linkId);
    if(!link)continue;
    const [x,y]=pointOnPolyline(link.points,packet.progress);
    const version=lookup.versions.get(packet.version),color=view.colorFor(packet.tensor);
    const direction=packet.kind==='transfer'?'搬运':packet.direction==='read'?'计算输入':'计算输出';
    shapes.push(`<circle cx="${x}" cy="${y}" r="5.5" fill="${color}" stroke="#fff" stroke-width="1.4" data-flow-kind="${escape(packet.kind)}" data-direction="${escape(packet.direction)}" data-resource="${escape(packet.resource)}" data-event="${escape(packet.eventId)}" data-version="${escape(packet.version)}" data-bytes="${packet.bytes}"><title>${escape(direction)} · ${escape(packet.label)}\n${escape(packet.version)} · ${escape(version?.dtype)} ${escape(shape(version?.shape))}\n[${packet.offsetBytes}, ${packet.offsetBytes+packet.bytes}) B · ${fmt(packet.bytes)}</title></circle>`);
  }
  view.flow.innerHTML=shapes.join('');
}

/** Shared, operator-agnostic replay UI. No simulated kernel execution occurs. */
export function executionViewer(spec,{invalidation,comparisons=[],loadSource,loadExecution,hardware,autoPlay=false,initialSpeed=1,onComplete,onSpeedChange}={}) {
  const root=element('section','execution-viewer');
  let plan,hardwareView;
  try {
    hardware=ensureHardware(hardware);
    plan=compileExecution(spec,hardware);
    hardwareView=viewForPlan(hardware,plan);
    if (!hardwareView) throw new Error(`hardware ${hardware.id}: no view covers this execution`);
  } catch(error) {
    const message=element('pre','ev-error',`${spec.id} · ${error.message}`);
    message.setAttribute('role','alert');root.append(message);return root;
  }
  const lookup=maps(plan);
  root.setAttribute('aria-label',plan.title);
  const colorMap=new Map(plan.tensors.map((tensor,index)=>[tensor.id,/^#[0-9a-f]{6}$/i.test(tensor.color??'')?tensor.color:colors[index%colors.length]]));
  const colorFor=id=>colorMap.get(id)??'#7d8f9e';
  const transport=element('div','ev-transport'),controls=element('div','ev-controls'),play=element('button','ev-play'),restart=element('button','ev-icon-button'),previous=element('button','ev-step-button'),next=element('button','ev-step-button');
  const playLabel=element('span',null,'播放');play.append(icon('play'),playLabel);play.setAttribute('aria-label','播放');
  restart.append(icon('restart'));restart.setAttribute('aria-label','重新开始');restart.title='重新开始';
  previous.append(icon('previous'),document.createTextNode('上个事件'));next.append(document.createTextNode('下个事件'),icon('next'));
  play.type=restart.type=previous.type=next.type='button';
  const slider=element('input');slider.type='range';slider.min=0;slider.max=plan.durationMs;slider.step=1;slider.value=0;slider.setAttribute('aria-label','执行时间');
  const speed=element('select');speed.setAttribute('aria-label','播放速度');for(const value of [.25,.5,1,2,4]){const option=element('option',null,`${value}×`);option.value=value;option.selected=value===1;speed.append(option);}
  if([.25,.5,1,2,4].includes(initialSpeed))speed.value=String(initialSpeed);
  const wireSpeed=element('select');wireSpeed.className='ev-wire-mode';wireSpeed.setAttribute('aria-label','线上传输速度');
  for(const [value,text] of [['demo','示意速度'],['real','按带宽比例']]){const option=element('option',null,text);option.value=value;wireSpeed.append(option);}
  wireSpeed.title='按带宽比例播放时，移动点速度使用硬件文档中的官方值或演示假设。悬停通路可查看依据。';
  wireSpeed.addEventListener('change',()=>{view.flowMode=wireSpeed.value;render();});
  const timeLabel=element('output','ev-time'),confidence=element('span','ev-confidence',`${basis[plan.timeBasis]??'逐事件标注'} · 时间不代表硬件性能`);
  controls.append(play,restart,previous,next,slider,timeLabel,speed,wireSpeed);transport.append(controls);root.append(transport);
  const checkpoints=element('div','ev-checkpoints');
  const checkpointNodes=[];
  for(const point of spec.checkpoints??[]){if(!Number.isFinite(point.timeMs))continue;const button=element('button',null,point.label??`${point.timeMs} ms`);button.type='button';button.addEventListener('click',()=>pauseAndSeek(point.timeMs));checkpoints.append(button);checkpointNodes.push({button,timeMs:point.timeMs});}
  if(checkpoints.childNodes.length)transport.append(checkpoints);
  const panelStack=createPanelStack({storageKey:'ascend-operator-panels-v1',invalidation});
  root.append(panelStack.root);
  const activity=element('div','ev-activity');activity.setAttribute('aria-label','当前硬件单元状态');activity.setAttribute('aria-live','off');
  const statusResources=plan.resources.filter(item=>item.kind!=='sync');
  activity.style.setProperty('--ev-resource-columns',Math.min(5,statusResources.length)||1);
  const activityNodes=new Map();
  for(const resource of statusResources){
    const node=element('div','ev-resource-status'),name=element('span','ev-resource-name',resource.label),state=element('span','ev-resource-state','空闲');
    node.dataset.kind=resource.kind;node.dataset.tone=resource.tone??(resource.id==='aic'?'cube':'vector');node.dataset.active='false';
    node.style.setProperty('--ev-resource-accent',hardwareView?.resources?.[resource.id]?.color??hardwareView?.links?.find(link=>link.resource===resource.id)?.color??'#137660');
    node.append(name,state);activity.append(node);activityNodes.set(resource.id,{node,state});
  }
  const legend=element('div','ev-legend');for(const tensor of plan.tensors){const item=element('span');const dot=element('i');dot.style.background=colorFor(tensor.id);item.append(dot,document.createTextNode(`${tensor.label??tensor.id} · ${tensor.dtype??''} ${shape(tensor.shape)}`));legend.append(item);}
  const timeline=svgNode('svg',{viewBox:`0 0 1400 ${plan.resources.length*36+58}`,role:'img','aria-label':'事件依赖推导的并行执行泳道'});timeline.classList.add('ev-timeline');
  const eventRects=new Map();
  plan.resources.forEach((resource,index)=>{
    const y=20+index*36,label=svgNode('text',{x:8,y:y+15,'font-size':13,'font-weight':600,fill:'#48574e'});label.textContent=resource.label;timeline.append(label);
    timeline.append(svgNode('rect',{x:150,y:y-1,width:1235,height:26,rx:4,fill:index%2?'#f7f9f6':'#f0f4f1'}));
    for(const event of plan.events.filter(item=>item.resource===resource.id)){
      const rect=svgNode('rect',{x:150+event.startMs/(plan.durationMs||1)*1235,y,width:Math.max(1,(event.endMs-event.startMs)/(plan.durationMs||1)*1235),height:23,rx:2,fill:colorFor(lookup.versions.get(event.writes[0]?.version??event.reads[0]?.version)?.tensor),opacity:.35,tabindex:0,role:'button','aria-label':`${event.label}；${basis[event.timeBasis]??event.timeBasis}`});
      const title=svgNode('title');title.textContent=`${event.label}\n${event.id}\n${event.startMs}–${event.endMs} ms（${basis[event.timeBasis]}）`;rect.append(title);timeline.append(rect);eventRects.set(event.id,rect);
      rect.addEventListener('click',()=>pauseAndSeek(event.startMs,event.id));
      rect.addEventListener('keydown',e=>{if(e.key==='Enter')pauseAndSeek(event.startMs,event.id);});
    }
  });
  for(let i=0;i<=4;i++){
    const x=150+i/4*1235;
    timeline.append(svgNode('path',{d:`M${x} 12V${plan.resources.length*36+14}`,stroke:'#dce4de','stroke-width':1,'stroke-dasharray':'3 5','pointer-events':'none'}));
    const text=svgNode('text',{x,y:plan.resources.length*36+42,'font-size':11,'text-anchor':i===4?'end':'start',fill:'#7b887e'});text.textContent=`${(i/4*plan.durationMs/1000).toFixed(2)} s`;timeline.append(text);
  }
  const cursor=svgNode('path',{stroke:'#173f33','stroke-width':2,'pointer-events':'none'});timeline.append(cursor);
  const view=architecture(plan,colorFor,hardwareView,hardware);
  view.flowMode='demo';
  const stage=element('section','ev-stage');
  const stageFooter=element('footer','ev-stage-footer'),gridKey=element('div','ev-grid-key');
  const gridSizes = new Map(hardware.units.filter(unit => hardwareView.memories[unit.id]?.display === 'capacity-grid')
    .map(unit => [unit.cellBytes, '■ ' + fmt(unit.cellBytes) + ' / 格']));
  for (const text of [...gridSizes.values(), '实色：有效 · 浅色：待写 · 底部色带：覆盖写入',
    '移动点 ≤ 1 KiB · 含计算读写', '虚线：本执行未使用的硬件通路']) {
    gridKey.append(element('span', null, text));
  }
  gridKey.title='浅灰格未绑定本任务槽位；逻辑网格不声明真实物理地址。核边框表示归属，连线表示当前实现的数据通路。计算读写分段为事件内的展示节奏；字节范围来自事件，数据有效性仍在事件完成时提交。';
  stageFooter.append(legend,gridKey);stage.append(view.svg,stageFooter);
  panelStack.add({id:'hardware',title:'硬件与数据流',note:'悬停查看形状 · 点击检查槽位',content:stage,open:true});
  const schedule=element('section','ev-schedule');
  schedule.append(activity,timeline,confidence);
  panelStack.add({id:'timeline',title:'并行执行时间线',note:`${plan.events.length} 个事件 · ${basis[plan.timeBasis]??plan.timeBasis}`,content:schedule});
  const slotPanel=element('section','ev-inspector'),eventPanel=element('section','ev-inspector');
  const slotChoice=element('select');slotChoice.setAttribute('aria-label','检查缓冲槽位');for(const slot of plan.slots){const option=element('option',null,`${lookup.memories.get(slot.memory)?.label} / ${slot.label??slot.id}`);option.value=slot.id;slotChoice.append(option);}
  const firstLocal=plan.slots.find(slot=>!lookup.memories.get(slot.memory)?.offchip);if(firstLocal)slotChoice.value=firstLocal.id;
  const slotDetails=element('div','ev-details');slotPanel.append(slotChoice,slotDetails);
  const eventChoice=element('select');eventChoice.setAttribute('aria-label','检查执行事件');for(const event of plan.events){const option=element('option',null,event.label??event.id);option.value=event.id;eventChoice.append(option);}
  const eventDetails=element('div','ev-details');eventPanel.append(eventChoice,eventDetails);
  panelStack.add({id:'slots',title:'槽位与数据版本',note:'形状 · 范围 · 覆盖保护',content:slotPanel});
  panelStack.add({id:'events',title:'事件、依赖与源码',note:'源码位置 · SHA-256 核对',content:eventPanel});
  const metricsPanel=element('section','ev-metrics');
  const compare=element('select');compare.setAttribute('aria-label','对比方案');const none=element('option',null,'选择对比方案');none.value='';compare.append(none);
  comparisons.filter(item=>item.id!==spec.id).forEach(item=>{const option=element('option',null,item.title);option.value=item.id;compare.append(option);});
  const comparisonStatus=element('div'),metrics=element('div'),contribution=element('div','ev-contributions');
  comparisonStatus.setAttribute('aria-live','polite');metricsPanel.append(compare,comparisonStatus,metrics,contribution);
  if(plan.events.some(event=>event.kind==='compute'&&event.metadata?.dataMovement))metricsPanel.append(element('p',null,'全部搬运按输入字节计；格式转换的 GM 写入按实际输出字节计。'));
  panelStack.add({id:'comparison',title:'方案对比与指标来源',note:'流量 · 分配 · 逐事件追溯',content:metricsPanel});
  let selectedEvent=plan.events[0]?.id,selectedComparison=null,time=0,playing=false,raf=0,last=0,lastRender=0,destroyed=false;
  const otherOption=element('option');otherOption.value='__comparison__';
  const producers=new Map(),consumers=new Map(),eventById=new Map(plan.events.map(event=>[event.id,event]));
  for(const event of plan.events){for(const [refs,map]of[[event.writes,producers],[event.reads,consumers]])for(const ref of refs){if(!map.has(ref.version))map.set(ref.version,[]);const ids=map.get(ref.version);if(ids.at(-1)!==event.id)ids.push(event.id);}}
  const briefIds=ids=>`${(ids??[]).slice(0,16).map(escape).join(', ')}${ids?.length>16?` … 共 ${ids.length} 个，全部可在事件选择器中检查`:''}`;
  const current=quantities(plan);
  let comparisonRequest,sourceRequest,sourceEventKey;
  const sourceDetails=element('div');
  eventDetails.after(sourceDetails);
  function showMetrics(otherSpec,otherPlan){
    selectedComparison=null;otherOption.remove();
    const other=otherPlan?quantities(otherPlan):null;
    const same=otherSpec&&spec.comparisonGroup&&otherSpec.comparisonGroup===spec.comparisonGroup;
    metrics.innerHTML=`${otherSpec&&!same?'<p>两个示例的语义或形状不同，以下只并列展示数量，不解释为优化收益。</p>':''}<table><thead><tr><th>指标</th><th>${escape(plan.title)}</th>${other?`<th>${escape(otherSpec.title)}</th><th>当前 − 对比</th>`:''}</tr></thead><tbody>${[['GM 读取','gmRead'],['GM 写入','gmWrite'],['全部搬运','transferred'],['重复搬运','repeated'],['片上固定分配','allocated']].map(([label,key])=>`<tr><th>${label}</th><td>${fmt(current[key])}</td>${other?`<td>${fmt(other[key])}</td><td>${fmt(current[key]-other[key])}</td>`:''}</tr>`).join('')}</tbody></table><p>重复搬运按“相同源数据版本的同一字节，再次进入同一目标存储域”计数；不同版本不推断值相同。缓冲增加可能提高重叠机会；演示节奏不用于推断加速比。${escape(spec.comparisonNote??'')}</p><table><thead><tr><th>存储域</th><th>当前有效量峰值 / 固定分配</th>${other?'<th>对比有效量峰值 / 固定分配</th>':''}</tr></thead><tbody>${[...new Set([...current.local.map(m=>m.id),...(other?.local??[]).map(m=>m.id)])].map(id=>{const a=current.local.find(m=>m.id===id),b=other?.local.find(m=>m.id===id);return `<tr><th>${escape(a?.label??b?.label)}</th><td>${a?`${fmt(a.peakLiveBytes)} / ${fmt(a.allocatedBytes)}`:'—'}</td>${other?`<td>${b?`${fmt(b.peakLiveBytes)} / ${fmt(b.allocatedBytes)}`:'—'}</td>`:''}</tr>`;}).join('')}</tbody></table><p>各域峰值发生时刻可能不同。逻辑占用不等于编译器物理地址。分配差异来自上图的固定槽位；有效量峰值来自事件提交后的有效范围。</p>`;
    contribution.innerHTML='';
    if(other){const delta=compareContributions(current,other);contribution.append(element('p',null,delta.length?'流量差额对应以下事件（当前 − 对比；相同 ID 按同一事件项对账）：':'两方案的流量一致；差别在槽位数量和依赖关系，可查看泳道与各域占用。'));for(const item of delta){const line=element('button','ev-event-link',`${item.id} · ΔGM读 ${fmt(item.gmReadBytes)} / 写 ${fmt(item.gmWriteBytes)} · Δ搬运 ${fmt(item.bytes)}${item.current?' · 定位当前事件':' · 查看对比事件'}`);line.type='button';line.addEventListener('click',()=>{if(item.current)pauseAndSeek(eventById.get(item.id).startMs,item.id);else{pause();selectedComparison={plan:otherPlan,event:otherPlan.events.find(event=>event.id===item.id)};otherOption.textContent=`对比：${selectedComparison.event.label}`;eventChoice.append(otherOption);panelStack.open('events');render();}});contribution.append(line);}}
    contribution.append(element('p',null,`当前 ${current.events.length} 个搬运事件的数量来源（点击定位并检查源码/假设）：`));
    for(const event of current.events){
      const button=element('button','ev-event-link',`${event.id} · 搬运 ${fmt(event.bytes)} · GM读 ${fmt(event.gmReadBytes)} / 写 ${fmt(event.gmWriteBytes)}${event.repeatedBytes?` · 重复 ${fmt(event.repeatedBytes)}`:''}`);button.type='button';button.addEventListener('click',()=>pauseAndSeek(eventById.get(event.id).startMs,event.id));contribution.append(button);
    }
  }
  showMetrics();
  compare.addEventListener('change',async()=>{
    pause();comparisonRequest?.abort();showMetrics();render();
    const entry=comparisons.find(item=>item.id===compare.value);
    comparisonStatus.textContent=entry?'正在加载对比方案…':'';
    if(!entry)return;
    comparisonRequest=new AbortController();
    const {signal}=comparisonRequest;
    try{
      const loaded=loadExecution?await loadExecution(entry,signal):{spec:entry,hardware};
      if(signal.aborted)return;
      showMetrics(loaded.spec,compileExecution(loaded.spec,loaded.hardware));
      comparisonStatus.textContent='';render();
    }catch(error){
      if(!signal.aborted)comparisonStatus.textContent=`${entry.id} · ${error.message}`;
    }
  });
  function showSourceButtons(event,planId){
    const key=JSON.stringify([planId,event.id]);
    if(sourceEventKey===key)return;
    sourceEventKey=key;sourceRequest?.abort();
    sourceRequest=new AbortController();
    const {signal}=sourceRequest;
    sourceDetails.replaceChildren();
    if(!loadSource)return;
    for(const item of event.evidence.filter(item=>item.kind==='source')){
      const details=element('details','ev-source');
      const summary=element('summary',null,`查看源码 · ${item.path}:${item.line}`);
      const content=element('div');content.setAttribute('aria-live','polite');
      details.append(summary,content);sourceDetails.append(details);
      let loading=false,loaded=false;
      details.addEventListener('toggle',async()=>{
        if(!details.open||signal.aborted)return;
        pause();render();
        if(loading||loaded)return;
        loading=true;content.textContent='正在加载源码…';
        try{
          const source=await loadSource(planId,item.path,item.line,signal);
          if(signal.aborted)return;
          const lines=source.text.split('\n').map((line,index)=>{
            const number=source.startLine+index;
            return `${number===item.line?'→':' '} ${number}  ${line}`;
          }).join('\n');
          content.replaceChildren(element('pre',null,lines),element('small',null,`SHA-256 ${source.sha256}`));
          summary.textContent=`查看源码 · SHA-256 已核对 · ${item.path}:${item.line}`;
          loaded=true;
        }catch(error){
          if(!signal.aborted)content.replaceChildren(element('p','ev-source-warning',error.message));
        }finally{loading=false;}
      });
    }
  }
  function inspect(sample){
    for(const [id,node]of view.slotNodes)node.node.dataset.selected=String(id===slotChoice.value);
    const slot=sample.slotById?.[slotChoice.value]??sample.slots.find(item=>item.id===slotChoice.value),definition=lookup.slots.get(slotChoice.value);
    if(slot){
      const versions=[...new Set(slot.segments.map(item=>item.version))];
      const reasonNames={'active-read':'当前读取','future-read':'后续消费者仍需此版本','pending-write':'写入尚未完成'};
      const details=`<p><strong>${escape(names[slot.state]??slot.state)}</strong> · 有效 ${fmt(slot.validBytes)} / 分配 ${fmt(slot.allocatedBytes)}</p><p>${definition?.allocation==='physical'?'源码显式地址分区（已按所示实现配置）':'逻辑占用；地址是显示分区，不声明真实物理分配'}</p>${slot.segments.map(segment=>`<p><i class="ev-swatch" style="background:${colorFor(segment.tensor??lookup.versions.get(segment.version)?.tensor)}"></i><strong>${escape(segment.version)}</strong> · tile ${escape(segment.tile)} · ${escape(segment.dtype)} ${escape(shape(segment.shape))}<br>[${segment.start}, ${segment.end}) B 有效${slot.writing?'；正在写入的范围受锁保护，暂不可读取':''}</p>`).join('')||'<p>当前没有已提交的有效数据。</p>'}<p>待写版本：${[...new Set(slot.pending.map(item=>item.version))].slice(0,6).map(escape).join('、')||'无'}</p><p>不能覆盖的原因：${(slot.lockReasons??[]).slice(0,16).map(reason=>`${escape(reasonNames[reason.kind]??reason.kind)} → ${escape(reason.event)} [${reason.start}, ${reason.end}) B`).join('；')||'没有未完成的消费者，可复用当前数据。'}${slot.lockReasons?.length>16?`；共 ${slot.lockReasons.length} 个保护访问`:''}</p>${versions.map(id=>`<p>版本 ${escape(id)} 的生产者：${briefIds(producers.get(id))||'初始输入'}<br>消费者：${briefIds(consumers.get(id))||'暂无'}</p>`).join('')}`;
      if(slotDetails.innerHTML!==details)slotDetails.innerHTML=details;
    }
    const event=selectedComparison?.event??sample.events[eventById.get(selectedEvent)?.index]??sample.activeEvents[0]??sample.events[0];if(!event)return;
    eventChoice.value=selectedComparison?'__comparison__':event.id;
    const details=`${selectedComparison?`<p><strong>对比方案：${escape(selectedComparison.plan.title)}</strong> · 静态事件检查；未映射到当前回放时刻。</p>`:''}<p><strong>${escape(event.label)}</strong> · ${escape(selectedComparison?'对比事件':names[event.state])} · ${escape(basis[event.timeBasis])}</p><p>${escape(event.id)} · ${event.startMs}–${event.endMs} ms</p><p>等待：${selectedComparison?'未映射当前时刻，请查看前置关系':event.waitReasons.map(reason=>`${escape(reason.label??reason.id)}（${escape(reason.kind)}）`).join('；')||'当前无阻塞依赖'}</p><p>前置：${event.after.map(escape).join(', ')||'无'}</p><p>读取：${event.reads.map(ref=>`${escape(ref.version)} [${ref.offsetBytes}, ${ref.offsetBytes+ref.bytes}) B`).join('；')||'无'}<br>写入：${event.writes.map(ref=>`${escape(ref.version)} [${ref.offsetBytes}, ${ref.offsetBytes+ref.bytes}) B`).join('；')||'无'}</p>${evidenceHtml(event)}`;
    if(eventDetails.dataset.content!==details){eventDetails.innerHTML=details;eventDetails.dataset.content=details;}
    showSourceButtons(event,selectedComparison?.plan.id??plan.id);
  }
  function render(sample=sampleExecution(plan,time)){
    root.dataset.timeMs=time;root.dataset.complete=sample.complete;
    timeLabel.textContent=`${(time/1000).toFixed(2)} / ${(plan.durationMs/1000).toFixed(2)} s`;slider.value=time;playLabel.textContent=playing?'暂停':'播放';play.setAttribute('aria-label',playing?'暂停':'播放');
    if(play.dataset.playing!==String(playing)){play.replaceChild(icon(playing?'pause':'play'),play.firstChild);play.dataset.playing=String(playing);}
    root.dataset.playing=String(playing);
    cursor.setAttribute('d',`M${150+time/(plan.durationMs||1)*1235} 10V${plan.resources.length*36+18}`);
    for(const [id,{node,state}]of activityNodes){
      const event=sample.activeEvents.find(item=>item.resource===id&&item.kind!=='release');node.dataset.active=String(Boolean(event));
      state.textContent=event?event.label:(sample.complete?'已完成':'空闲');node.title=event?`${event.label} · ${event.startMs}–${event.endMs} ms`:'当前无活动事件';
    }
    for(const checkpoint of checkpointNodes)checkpoint.button.setAttribute('aria-pressed',String(Math.abs(time-checkpoint.timeMs)<1));
    for(const event of sample.events){
      const rect=eventRects.get(event.id);if(!rect)continue;
      const opacity=event.state==='pending'?'.25':event.state==='active'?'1':'.65';
      const stroke=event.id===selectedEvent?'#122f43':'none';
      if(rect.getAttribute('opacity')!==opacity)rect.setAttribute('opacity',opacity);
      if(rect.getAttribute('stroke')!==stroke)rect.setAttribute('stroke',stroke);
    }
    projectArchitecture(view,plan,sample,lookup);inspect(sample);
  }
  function pause(){playing=false;cancelAnimationFrame(raf);}
  function pauseAndSeek(value,id){
    pause();selectedComparison=null;otherOption.remove();
    const sample=sampleExecution(plan,value),active=sample.activeEvents;
    selectedEvent=id??active.find(event=>event.kind==='compute')?.id??active[0]?.id??selectedEvent;
    if(id)panelStack.open('events');
    time=sample.timeMs;last=0;render(sample);
  }
  function tick(now){if(destroyed||!playing)return;if(last)time=Math.min(plan.durationMs,time+(now-last)*Number(speed.value));last=now;if(time>=plan.durationMs)playing=false;if(now-lastRender>=33||!playing){render();lastRender=now;}if(playing)raf=requestAnimationFrame(tick);else if(time>=plan.durationMs)onComplete?.();}
  function start(){if(destroyed)return;if(time>=plan.durationMs)time=0;playing=true;last=0;cancelAnimationFrame(raf);render();raf=requestAnimationFrame(tick);}
  play.addEventListener('click',()=>{if(playing){pause();render();}else start();});
  speed.addEventListener('change',()=>onSpeedChange?.(Number(speed.value)));
  restart.addEventListener('click',()=>pauseAndSeek(0));
  slider.addEventListener('input',()=>pauseAndSeek(Number(slider.value)));
  const boundaries=[...new Set(plan.events.flatMap(event=>[event.startMs,event.endMs]))].sort((a,b)=>a-b);
  previous.addEventListener('click',()=>pauseAndSeek(boundaries.filter(value=>value<time).at(-1)??0));
  next.addEventListener('click',()=>pauseAndSeek(boundaries.find(value=>value>time)??plan.durationMs));
  eventChoice.addEventListener('change',()=>{pause();if(eventChoice.value!=='__comparison__'){selectedComparison=null;selectedEvent=eventChoice.value;}render();});
  slotChoice.addEventListener('change',()=>{pause();view.showSlot.get(slotChoice.value)?.();render();});
  view.svg.addEventListener('slotpagechange',()=>{pause();render();});
  for(const [id,node] of view.slotNodes){node.node.addEventListener('click',()=>{pause();slotChoice.value=id;panelStack.open('slots');render();});node.node.addEventListener('keydown',event=>{if(event.key==='Enter'){pause();slotChoice.value=id;panelStack.open('slots');render();}});}
  root.playback={play:start,pause:()=>{pause();render();},seek:value=>pauseAndSeek(value)};
  invalidation?.then(()=>{destroyed=true;pause();comparisonRequest?.abort();sourceRequest?.abort();});render();if(autoPlay)start();return root;
}
