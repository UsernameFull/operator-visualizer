/* Measured kernel intervals only. This viewer does not project tensor traffic. */
import {MAX_EVENTS, MAX_INPUT_BYTES} from "./profiler-import.2165f8ba.js";
import {createPanelStack} from "./workspace-panels.31365a21.js";

const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const ms = value => Number(value || 0).toFixed(6).replace(/0+$/, '').replace(/\.$/, '') || '0';

function arrange(profile) {
  const groups = new Map();
  for (const [index,event] of profile.events.entries()) {
    if (!Number.isFinite(event.startMs) || !Number.isFinite(event.endMs) || event.endMs < event.startMs) throw new Error(`Invalid interval ${event.id ?? index}`);
    const lane = event.tid === undefined || event.tid === '' ? event.name : `Stream ${event.tid}`;
    if (!groups.has(lane)) groups.set(lane,{label:lane,events:[],ends:[]});
    groups.get(lane).events.push({...event,index});
  }
  const names=new Map([...new Set(profile.events.map(event=>event.name))].map((name,index)=>[name,index]));
  for (const group of groups.values()) {
    group.events.sort((a,b)=>a.startMs-b.startMs || a.index-b.index);
    for (const event of group.events) {
      let track=group.ends.findIndex(end=>end<=event.startMs);
      if (track<0) track=group.ends.length;
      group.ends[track]=event.endMs;
      event.track=track;
      event.colorIndex=names.get(event.name)%6;
    }
  }
  return [...groups.values()];
}

/** Observable-owned component; imported files are read locally, never uploaded. */
export function profilerViewer(initialProfile,{invalidation}={}) {
  const root=document.createElement('section');
  root.className='ov-profiler';
  const abort=new AbortController();
  let importWorker, profile=initialProfile, selected=0, groups;
  const q=selector=>root.querySelector(selector);
  root.innerHTML=`
  <div class="opv-controls"><label class="opv-file-label">导入本地文件<input type="file" accept=".csv,.json,text/csv,application/json" data-file aria-label="导入 Profiler 文件"></label><label>格式<select data-format aria-label="Profiler 格式"><option value="auto">自动识别</option><option value="csv">CANN CSV</option><option value="chrome">Chrome trace JSON</option></select></label><button type="button" data-reset>恢复内置样本</button><span class="opv-local-note">本地解析 · CANN CSV / Chrome trace</span></div>
  <details class="opv-paste"><summary>粘贴 CSV / JSON</summary><div class="opv-paste-body"><textarea data-paste aria-label="Profiler 文本" spellcheck="false" placeholder="粘贴 CANN kernel_details.csv 或 Chrome trace JSON"></textarea><button type="button" data-parse-text>解析文本</button></div></details>
  <div class="opv-status opv-muted" data-status role="status" aria-live="polite">支持本地 CANN kernel_details.csv 与 Chrome 完整 X 区间。</div>
  <div class="opv-scope"><strong data-attribution></strong><div class="opv-small" data-boundary></div></div>
  <div class="opv-summary" data-summary></div>`;

  const panels=createPanelStack({storageKey:'ascend-profile-panels-v1',invalidation});
  root.append(panels.root);
  const timeline=document.createElement('div');
  timeline.className='opv-timeline';timeline.dataset.timeline='';
  panels.add({id:'timeline',title:'Kernel 时间线',note:'相对首条记录 · ms',content:timeline,open:true,onToggle:()=>drawTimeline()});
  const records=document.createElement('div');
  records.innerHTML='<div class="opv-table-note opv-muted" data-table-count></div><div class="opv-table-wrap"><table><thead><tr><th>#</th><th>名称</th><th>开始 ms</th><th>耗时 ms</th><th>结束 ms</th><th>Stream / Block</th></tr></thead><tbody data-rows></tbody></table></div>';
  panels.add({id:'records',title:'Kernel / trace 区间',note:'点击记录查看详情',content:records,open:true});
  const detail=document.createElement('div');
  detail.className='opv-detail';detail.dataset.detail='';detail.setAttribute('role','status');detail.setAttribute('aria-live','polite');
  panels.add({id:'detail',title:'选中区间详情',note:'开始 · 耗时 · 来源位置',content:detail});
  const metadata=document.createElement('div');
  metadata.className='opv-metadata';metadata.dataset.metadata='';
  panels.add({id:'source',title:'来源与测量边界',note:'设备 · 配置 · 文件与源码',content:metadata});

  function choose(index) {
    const event=profile.events[index];selected=index;
    for(const element of root.querySelectorAll('[data-event]')) {
      const match=Number(element.dataset.event)===index;
      if(element.matches('button.opv-interval'))element.setAttribute('aria-pressed',String(match));
      if(element.matches('tr'))element.dataset.selected=String(match);
    }
    q('[data-detail]').innerHTML=event?`<strong>${esc(event.name)}</strong><div>${ms(event.startMs)} → ${ms(event.endMs)} ms · 耗时 ${ms(event.durationMs)} ms · ${esc(event.scope??'区间')} · ${esc(event.timeBasis??'measured')}</div><div class="opv-muted">${event.sourceRow?`CSV 第 ${event.sourceRow} 行`:event.sourceIndex!==undefined?`traceEvents[${event.sourceIndex}]`:'来源位置未提供'}${event.step!==undefined?` · Step ${event.step===''?'空白':esc(event.step)}`:''}${event.tid!==undefined?` · Stream ${esc(event.tid)}`:''}${event.blockNum!==undefined?` · Block ${event.blockNum}`:''} · tensor 地址、搬运字节及核内并行：未观测</div>`:'当前文件没有可显示区间。';
  }
  function drawTimeline() {
    if (!groups) return;
    const span=profile.summary.spanMs||1;
    const width=root.getBoundingClientRect().width,count=width<600?3:6;
    const ticks=Array.from({length:count},(_,i)=>`<span class="opv-tick" style="left:${i/(count-1)*100}%">${ms(span*i/(count-1))}</span>`).join('');
    q('[data-timeline]').innerHTML=`<div class="opv-axis"><span class="opv-muted">${groups.some(group=>group.label.startsWith('Stream '))?'记录中的 Stream':'按 kernel 名称分组'}</span><div class="opv-ticks">${ticks}</div></div>${groups.map(group=>`<div class="opv-lane"><div class="opv-lane-label">${esc(group.label)}</div><div class="opv-track" style="height:${Math.max(1,group.ends.length)*29+8}px">${group.events.map(event=>`<button type="button" class="opv-interval" data-event="${event.index}" aria-pressed="${event.index===selected}" aria-label="${esc(event.name)}，开始 ${ms(event.startMs)} 毫秒，耗时 ${ms(event.durationMs)} 毫秒" style="left:${event.startMs/span*100}%;width:${Math.max(0,event.durationMs/span*100)}%;top:${event.track*29+4}px;--kernel-color:var(${['--opv-blue','--opv-green','--opv-orange','--opv-purple','--opv-red','--opv-yellow'][event.colorIndex]})">${event.index+1}</button>`).join('')}</div></div>`).join('')}${!groups.length?'<div class="opv-empty">没有区间</div>':''}`;
  }
  function render(next) {
    if (!next || next.kind!=='kernel-profile' || !Array.isArray(next.events) || !next.summary) throw new Error('Expected a normalized kernel-profile.');
    if (next.events.length>MAX_EVENTS)throw new Error(`最多显示 ${MAX_EVENTS} 条区间，请先选择较小的 profiler 范围。`);
    groups=arrange(next);
    profile=next;selected=0;
    const source=profile.source??{},historical=source.id==='kda-h96-20261016';
    q('[data-attribution]').textContent=historical?'历史 A3 · 2026-10-16 · H96 fixed · 第 1 次调用窗口':'导入记录 · 仅显示文件中的计时区间';
    q('[data-boundary]').textContent=historical?`${profile.events.length} 条 kernel 实测记录；设备 Ascend910_9382。不是当前工作区或 Ascend 950 的测量。tensor 未观测，未与当前执行模型关联。`:'文件未自动绑定当前模型，设备与源码归属以文件元数据为准。tensor 位置、搬运字节和核内流水未观测。';
    const values=[['记录数',profile.summary.count],['首尾跨度',`${ms(profile.summary.spanMs)} ms`],['区间并集',`${ms(profile.summary.busyMs)} ms`],['耗时总和',`${ms(profile.summary.sumDurationMs)} ms`]];
    q('[data-summary]').innerHTML=values.map(([label,value])=>`<div class="opv-stat"><span class="opv-small opv-muted">${label}</span><span class="opv-value">${esc(value)}</span></div>`).join('');
    q('[data-table-count]').textContent=`${profile.events.length} 条记录 · 单击查看详情`;
    q('[data-rows]').innerHTML=profile.events.map((event,index)=>`<tr data-event="${index}" data-selected="${index===0}"><td>${index+1}</td><td><button type="button" class="opv-name" data-event="${index}">${esc(event.name)}</button></td><td>${ms(event.startMs)}</td><td>${ms(event.durationMs)}</td><td>${ms(event.endMs)}</td><td>${event.tid===undefined?'—':esc(event.tid)} / ${event.blockNum===undefined?'—':esc(event.blockNum)}</td></tr>`).join('');
    const config=source.config??{},device=source.device??{};
    const dimensions=Object.keys(config).length?`B${config.batch??'?'} · T${config.tokens??'?'} · H${config.heads??'?'} · Dk${config.keyDim??'?'} · Dv${config.valueDim??'?'} · chunk ${config.chunk??'?'} · ${config.inputDtype??'dtype 未声明'}`:'未声明';
    const selection=profile.selection??{},range=selection.stepWindow!=null?`Step ${selection.stepWindow} 调用窗口（保留随后 StepId 空白记录，止于下一个非空 Step）`:`Step ${selection.step??'全部'}`;
    const fields=[['来源',source.fileName??source.repositoryRelativePath??source.title??'未声明'],['设备',typeof device==='object'?`${device.soc??'未声明'}${device.deviceId===undefined?'':` · Device ${device.deviceId}`}`:String(device)],['配置',dimensions],['采集时间',source.captureDate??'文件未声明'],['源码提交',source.measuredCommit??'未声明 / 未关联当前工作区'],['选择范围',`${range} · ${selection.namePattern??'全部名称'}`],['总和与并集',`总和 ${ms(profile.summary.sumDurationMs)} ms；并集 ${ms(profile.summary.busyMs)} ms；重叠贡献 ${ms(profile.summary.overlapMs)} ms`],['tensor 证据','未观测；不生成 tensor 占用、传输字节或 C/V 核内轨迹']];
    q('[data-metadata]').innerHTML=`<dl>${fields.map(([label,value])=>`<dt>${esc(label)}</dt><dd>${esc(value)}</dd>`).join('')}</dl><details><summary>完整来源元数据${source.sourceHashes?'与历史源码哈希':''}</summary><pre>${esc(JSON.stringify(source,null,2))}</pre></details>${profile.warnings?.length?`<details><summary>导入提示（${profile.warnings.length}）</summary><ul>${profile.warnings.map(warning=>`<li>${esc(warning)}</li>`).join('')}</ul></details>`:''}`;
    drawTimeline();choose(0);
  }
  root.addEventListener('click',event=>{
    const target=event.target.closest('[data-event]');if(target){choose(Number(target.dataset.event));panels.open('detail');}
  },{signal:abort.signal});
  root.addEventListener('focusin',event=>{
    const target=event.target.closest('button[data-event]');if(target)choose(Number(target.dataset.event));
  },{signal:abort.signal});
  root.addEventListener('pointerover',event=>{
    const target=event.target.closest('button.opv-interval');if(target)choose(Number(target.dataset.event));
  },{signal:abort.signal});
  function stopImport() {
    importWorker?.terminate();
    importWorker = undefined;
  }

  function startImport({file, text}) {
    stopImport();
    const status = q('[data-status]');
    const failure = message => { status.textContent = `导入失败：${message}。保留上一份可用记录。`; };
    status.textContent = file ? `正在本地解析 ${file.name}…` : '正在本地解析粘贴文本…';
    try {
      if (file?.size > MAX_INPUT_BYTES || text?.length > MAX_INPUT_BYTES) {
        throw new Error(`${file ? '文件' : '文本'}超过 20 MiB，请先裁剪目标 step 或时间范围`);
      }
      const worker = new Worker(import.meta.resolve("./profiler-worker.30f6b6f7.js"), {type: 'module'});
      importWorker = worker;
      worker.addEventListener('message', ({data: {profile: next, error}}) => {
        if (worker !== importWorker) return;
        stopImport();
        if (error) {
          failure(error);
          return;
        }
        try {
          render(next);
          const imported = file ? `已导入 ${file.name}` : '已解析粘贴文本';
          const notes = next.warnings.length ? ` · ${next.warnings.length} 条提示` : '';
          status.textContent = `${imported} · ${next.events.length} 条区间${notes}。仅保留计时证据。`;
        } catch (error) {
          failure(error.message);
        }
      });
      const workerFailed = () => {
        if (worker !== importWorker) return;
        stopImport();
        failure('浏览器无法运行本地解析线程');
      };
      worker.addEventListener('error', workerFailed);
      worker.addEventListener('messageerror', workerFailed);
      worker.postMessage({file, text, format: q('[data-format]').value});
    } catch (error) {
      stopImport();
      failure(error.message);
    }
  }

  q('[data-file]').addEventListener('change', event => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) startImport({file});
  }, {signal: abort.signal});
  q('[data-parse-text]').addEventListener('click', () => {
    startImport({text: q('[data-paste]').value});
  }, {signal: abort.signal});
  q('[data-reset]').addEventListener('click', () => {
    stopImport();
    q('[data-file]').value = '';
    render(initialProfile);
    q('[data-status]').textContent = '已恢复内置历史样本；设备和源码归属见下方元数据。';
  }, {signal: abort.signal});
  render(initialProfile);
  let lastWidth=0;
  const resize=new ResizeObserver(entries=>{const width=entries[0]?.contentRect.width;if(width&&width!==lastWidth){lastWidth=width;drawTimeline();}});
  resize.observe(root);
  invalidation?.then(()=>{stopImport();abort.abort();resize.disconnect();});
  return root;
}
