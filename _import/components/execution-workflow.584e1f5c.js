import {executionViewer} from "./execution-viewer.81a9fbfc.js";

const labels={pregram:'Pre-Gram',solve:'Solve / WU',recurrence:'K2 · 状态递推',prepare:'Kernel1 · Prepare'};
const summaries={
  pregram:'Q / K / V、gate、β → 归一化与门控 → Gram → L、Rk / Rv、Qg / Kg、Aqk、decay',
  solve:'L → 两个 32×32 对角块求逆 → 交叉块组装 → W（BF16）、U（FP32）',
  recurrence:'初始 FP32 state → chunk 0 → D1–D4、输出与状态更新 → chunk 1 → 最终 FP32 state'
};
const node=(tag,className,text)=>{const n=document.createElement(tag);if(className)n.className=className;if(text)n.textContent=text;return n;};

/** One page, separate allocation plans, verified GM boundaries, optional stage-to-stage playback. */
export function executionWorkflow({stages,incoming,projectWorkflow},{invalidation,loadExecution,loadSource,comparisonStages=[]}={}) {
  const root=node('section','execution-workflow');
  root.setAttribute('aria-label',projectWorkflow ?? 'KDA 完整计算流程');
  const header=node('div','ew-header'),nav=node('div','ew-stages'),continuous=node('button','ew-play-all','从头连播'),status=node('span','ew-status');
  nav.setAttribute('role','group');nav.setAttribute('aria-label','计算阶段');continuous.type='button';
  header.append(nav,continuous,status);root.append(header);
  const summary=node('p','ew-summary'),handoff=node('p','ew-handoff'),method=node('details','ew-method'),content=node('div','ew-content');root.append(summary,handoff,method,content);
  const buttons=stages.map((spec,i)=>{const b=node('button',null,`${i+1} · ${projectWorkflow ? spec.label : (labels[spec.stage]??spec.title)}`);b.type='button';b.addEventListener('click',()=>{running=false;mount(i);});nav.append(b);return b;});
  let current=0,running=false,destroyed=false,dispose,request,speed=1;
  async function mount(index,autoPlay=false){
    if(destroyed)return;
    request?.abort();dispose?.();current=index;
    const entry=stages[index];
    const controller=new AbortController();request=controller;
    const {signal}=controller;
    root.dataset.stage=entry.stage;
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    status.textContent='正在加载阶段…';
    summary.textContent=handoff.textContent='';
    method.replaceChildren();
    content.replaceChildren();
    try {
      const {spec,hardware}=await loadExecution(entry,signal);
      if (signal.aborted) return;
      renderStage(spec,hardware,entry,autoPlay);
    } catch (error) {
      if (signal.aborted) return;
      controller.abort();
      running=false;
      status.textContent='阶段加载失败';
      const message=node('pre','ev-error',`${entry.id} · ${error.message}`);
      message.setAttribute('role','alert');
      content.replaceChildren(message);
    }
  }
  function renderStage(spec,hardware,phase,autoPlay){
    const index=current;
    summary.textContent=projectWorkflow ? (phase.scope ?? spec.description ?? '') : hardware.id==='cuda-sm90' ? spec.description : (summaries[spec.metadata.stage]??spec.description);
    const inputs=incoming[spec.id];
    handoff.textContent=inputs.length?`GM 交接：${inputs.join('、')} 来自前序阶段；片上缓冲按当前 kernel 单独展示。`:(spec.metadata.handoffNote ?? (projectWorkflow ? '' : 'M64 / D128 · 两个 head 槽 × 两个 chunk · 默认分支 · 演示时间'));
    const calculation=spec.metadata.formulas??spec.metadata.computation;
    const formulas=calculation&&typeof calculation==='object'?Object.entries(calculation).map(([name,value])=>`${name}：${value}`):[calculation].filter(Boolean);
    const notes=[...(spec.notes??[spec.metadata.scope,spec.metadata.slotNote]),spec.metadata.selection?.aivOwnership];
    const process=Array.isArray(spec.metadata.process)?spec.metadata.process:[];
    const parts=[node('summary',null,'计算公式与布局说明')];
    if(formulas.length)parts.push(node('p','ew-subhead','计算公式'));
    for(const text of formulas)parts.push(node('p','ew-formula',text));
    const formulaNotes=Array.isArray(spec.metadata.formulaNotes)?spec.metadata.formulaNotes:[];
    if(formulaNotes.length)parts.push(node('p','ew-subhead','公式说明'));
    for(const text of formulaNotes)parts.push(node('p',null,text));
    if(process.length){
      parts.push(node('p','ew-subhead','执行过程（按源码顺序）'));
      process.forEach((step,index)=>{
        const row=node('div','ew-step');
        row.append(node('b',null,`${index+1}.`),node('span',null,typeof step==='string'?step:`${step.title}：${step.detail}`));
        parts.push(row);
      });
    }
    if(notes.filter(Boolean).length)parts.push(node('p','ew-subhead','建模说明与取舍'));
    for(const text of notes.filter(Boolean))parts.push(node('p',null,text));
    method.replaceChildren(...parts);
    status.textContent=running?`连播 ${index+1} / ${stages.length}`:`${index+1} / ${stages.length} · ${phase.outputCount} 项 GM 结果`;
    let resolve;const lifetime=new Promise(r=>{resolve=r;});dispose=resolve;
    const viewer=executionViewer(spec,{loadExecution,loadSource,hardware,invalidation:lifetime,autoPlay,initialSpeed:speed,
      comparisons:comparisonStages.filter(s=>s.stage===spec.metadata.stage&&s.comparisonGroup===spec.comparisonGroup),
      onSpeedChange:value=>{speed=value;},onComplete:()=>{
        if(!running||destroyed)return;
        if(current+1<stages.length)mount(current+1,true);
        else{running=false;status.textContent=projectWorkflow ? '完整流程已结束' : '完整流程已结束 · 输出与最终状态已写回';}
      }});
    if (!viewer.playback) throw new Error(viewer.textContent);
    content.replaceChildren(viewer);
  }
  continuous.addEventListener('click',()=>{running=true;mount(0,true);});
  invalidation?.then(()=>{destroyed=true;running=false;request?.abort();dispose?.();});
  mount(0);return root;
}
