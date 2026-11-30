/** Build pure event JSON for the generic execution player; no runtime branches. */
import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {loadHardware} from './check.mjs';

const hardware = await loadHardware('ascend-a3');

const officialCommit = 'db86c75495b5d041b217977e24030960f4f2178e';
const officialBase = `https://gitcode.com/cann/asc-devkit/blob/${officialCommit}/docs/zh/`;
const a3Architecture = officialBase+'guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md';
const addReference = officialBase+'api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Add.md';
const evidence = {
  architecture: {kind:'official',label:'A3：UB 192 KiB；Vector 从 UB 取数，MTE2/Vector/MTE3 异步流水',url:a3Architecture},
  add: {kind:'official',label:'Add：每 repeat 每操作数最多 256 B；满掩码 FP32 为 64 元素',url:addReference},
  schedule: {kind:'assumption',label:'演示时长与调度：非 profiler、硬件周期或带宽实测'},
  algorithm: name => ({kind:'assumption',label:`教学算法：${name}；事件范围和依赖由开发时生成器显式展开`,path:'scripts/build-execution-examples.mjs'})
};

const range=(version,offsetBytes,bytes)=>({version,offsetBytes,bytes});

/** Shared builder: same buffer, packet, dependency and release rules for all ops. */
export function buildExecutionExample({id,operator='add',buffers=2,tileBytes=4096,tileCount=3,inPlace=false}) {
  if(!['add','exp','reduce'].includes(operator))throw new Error('Unknown teaching algorithm.');
  if(![1,2].includes(buffers)||!Number.isInteger(tileBytes)||tileBytes<=0||tileBytes%256||!Number.isInteger(tileCount)||tileCount<=0)throw new Error('Expected one/two buffers, positive 256-byte-aligned tiles and positive tile count.');
  if(inPlace&&operator!=='add')throw new Error('The in-place teaching example is defined for Add only.');
  const inputs=operator==='add'?['A','B']:['X'];
  const output=operator==='add'?'C':operator==='exp'?'Y':'S';
  const outputBytes=operator==='reduce'?4:tileBytes;
  const name={add:'Vector Add',exp:'Exp',reduce:'Reduce Sum'}[operator];
  const strategy=inPlace?'A/C 原位复用':buffers===2?'独立输出双缓冲':'独立输出单缓冲';
  const spec={
    kind:'execution',version:3,id,hardware:'ascend-a3',title:`${name} · ${strategy}${tileCount!==3||tileBytes!==4096?` · ${tileCount}×${tileBytes/1024} KiB`:''}`,
    subtitle:`A3 · 代表核组 1 AIC + 2 AIV（仅 AIV 0 工作）· ${tileCount} 个连续 tile × ${tileBytes/1024} KiB · FP32`,
    description:`${tileCount} 个连续 tile；${strategy}。在固定槽位中观察输入、输出和复用依赖；计算单元不另设虚构的输入缓存。`,
    comparisonGroup:operator==='reduce'?`${operator}-fp32-${tileCount}x${tileBytes/4}`:`${operator}-fp32-${tileCount*tileBytes/4}`,
    timeBasis:'demo',
    notes:[
      '这是可重放的教学事件计划，演示时长不代表硬件周期、吞吐或 profiler 测量。',
      `每输入每 tile ${tileBytes/1024} KiB；每条搬运事件最多 1 KiB，尾包按实际字节填色。`,
      inPlace?'C 逐段覆盖已经读取的 A；输入复用需等待该槽 C 写回结束。此方案不声称三 tile 的加载、计算、写回同时进行。':`输入队列和输出队列各 ${buffers} 套。输入生命周期在末次计算读后结束，输出生命周期在末次写回读后结束。`,
      operator==='reduce'?'归约按语义级事件表示：读取完整输入范围，生成一个 FP32 标量；没有把它伪装为等字节一进一出或完整硬件指令树。':operator==='exp'?'Exp 使用单输入逐片事件；256 B 是本教学计划的分片选择，不把 Add 的 repeat 文档作为 Exp 的完整指令实现证据。':'Add 每次教学计算片读取 A、B 各 256 B，并产生 C 256 B；输出包等待对应四片计算完成。'
    ],
    tensors:[...inputs,output].map(tensor=>({id:tensor,label:tensor,dtype:'FP32',shape:operator==='reduce'?(tensor===output?[tileCount]:[tileCount,tileBytes/4]):[tileCount*tileBytes/4]})),
    slots:[],versions:[],events:[]
  };
  let gmOffset=0,ubOffset=0;
  const addSlot=(id,memory,bytes,label)=>{
    const offsetBytes=memory==='gm'?gmOffset:ubOffset;
    spec.slots.push({id,memory,offsetBytes,bytes,label,allocation:'logical'});
    if(memory==='gm')gmOffset+=bytes;else ubOffset+=bytes;
    return id;
  };
  const gmSlots=new Map();
  for(let tile=0;tile<tileCount;tile++)for(const tensor of [...inputs,output]){
    const bytes=tensor===output?outputBytes:tileBytes;
    gmSlots.set(`${tensor}:${tile}`,addSlot(`gm-${tensor}-t${tile}`,'gm',bytes,`${tensor} · tile ${tile}`));
  }
  const ubSlots=new Map();
  for(let queue=0;queue<buffers;queue++){
    for(const tensor of inputs)ubSlots.set(`${tensor}:${queue}`,addSlot(`ub-${tensor}-q${queue}` ,'ub0',tileBytes,`${tensor}${inPlace&&tensor==='A'?'/C':''} · 槽 ${queue}`));
    if(inPlace)ubSlots.set(`${output}:${queue}`,ubSlots.get(`A:${queue}`));
    else ubSlots.set(`${output}:${queue}`,addSlot(`ub-${output}-q${queue}` ,'ub0',Math.ceil(outputBytes/32)*32,`${output} · 槽 ${queue}`));
  }
  spec.notes.splice(2,0,`UB 固定预留 ${ubSlots.size-(inPlace?buffers:0)} 个独立槽，共 ${ubOffset/1024} KiB；版本释放后槽位仍保留。槽位是演示分配，不对应采集的物理地址。`);
  if(operator==='reduce')spec.notes.push('每个 4 B 归约结果版本使用一个 32 B 对齐预留槽；有效数据仍为 4 B，不能把预留量当作结果字节数。');
  const version=(tensor,tile,location)=>{
    const bytes=tensor===output?outputBytes:tileBytes;
    const entry={id:`${tensor}-${location}-t${tile}`,tensor,tile,shape:operator==='reduce'&&tensor===output?[1]:[tileBytes/4],bytes,slot:location==='gm'?gmSlots.get(`${tensor}:${tile}`):ubSlots.get(`${tensor}:${tile%buffers}`),offsetBytes:0};
    if(location==='gm'&&inputs.includes(tensor))entry.initial=true;
    spec.versions.push(entry);return entry.id;
  };
  const ids=[];
  for(let tile=0;tile<tileCount;tile++){
    const gm=Object.fromEntries([...inputs,output].map(tensor=>[tensor,version(tensor,tile,'gm')]));
    const ub=Object.fromEntries([...inputs,output].map(tensor=>[tensor,version(tensor,tile,'ub')]));
    ids.push({gm,ub});
  }
  let previousLoad,previousCompute,previousStore;
  const inputReleases=[],outputReleases=[];
  const push=event=>{spec.events.push({...event,timeBasis:'demo',evidence:event.evidence||[evidence.architecture,evidence.schedule]});return event.id;};
  for(let tile=0;tile<tileCount;tile++){
    const {gm,ub}=ids[tile];
    const recycled=tile>=buffers?tile-buffers:null;
    const inputBarrier=recycled===null?undefined:inPlace?outputReleases[recycled]:inputReleases[recycled];
    const outputBarrier=recycled===null?undefined:outputReleases[recycled];
    const loads=new Map();
    for(let offset=0;offset<tileBytes;offset+=1024)for(const tensor of inputs){
      const bytes=Math.min(1024,tileBytes-offset);
      const id=push({id:`t${tile}-load-${tensor}-${offset}`,label:`tile ${tile} · ${tensor} 读入 ${offset/1024} KiB`,kind:'transfer',resource:'aiv0-mte2',durationMs:180,after:[previousLoad,inputBarrier].filter(Boolean),reads:[range(gm[tensor],offset,bytes)],writes:[range(ub[tensor],offset,bytes)],route:{from:'gm',to:'ub',label:'MTE2'}});
      loads.set(`${tensor}:${offset}`,id);previousLoad=id;
    }
    const computes=[];
    if(operator==='reduce'){
      const id=push({id:`t${tile}-reduce`,label:`tile ${tile} · ${tileBytes} B 归约成 4 B`,kind:'compute',resource:'aiv0',durationMs:1800,after:[...loads.values(),previousCompute,outputBarrier].filter(Boolean),reads:inputs.map(tensor=>range(ub[tensor],0,tileBytes)),writes:[range(ub[output],0,4)],evidence:[evidence.architecture,evidence.algorithm(`ReduceSum(${tileBytes/4} FP32) → FP32`),evidence.schedule]});
      previousCompute=id;computes.push(id);
    }else for(let offset=0;offset<tileBytes;offset+=256){
      const bytes=Math.min(256,tileBytes-offset);
      const ready=inputs.map(tensor=>loads.get(`${tensor}:${Math.floor(offset/1024)*1024}`));
      const id=push({id:`t${tile}-compute-${offset}`,label:`tile ${tile} · 数据片 ${offset/256}`,kind:'compute',resource:'aiv0',durationMs:180,after:[...ready,previousCompute,outputBarrier].filter(Boolean),reads:inputs.map(tensor=>range(ub[tensor],offset,bytes)),writes:[range(ub[output],offset,bytes)],evidence:[evidence.architecture,...(operator==='add'?[evidence.add]:[]),evidence.algorithm(name),evidence.schedule]});
      previousCompute=id;computes.push(id);
    }
    inputReleases.push(push({id:`t${tile}-release-inputs`,label:`tile ${tile} · 输入末次读取完成`,kind:'release',durationMs:0,after:[computes.at(-1)],releases:inputs.map(tensor=>ub[tensor]),evidence:[evidence.algorithm('输入生命周期结束；不回收固定槽位')]}));
    const stores=[];
    for(let offset=0;offset<outputBytes;offset+=1024){
      const bytes=Math.min(1024,outputBytes-offset);
      const ready=operator==='reduce'?computes:computes.slice(offset/256,Math.ceil((offset+bytes)/256));
      const id=push({id:`t${tile}-store-${offset}`,label:`tile ${tile} · ${output} 写回 ${bytes} B`,kind:'transfer',resource:'aiv0-mte3',durationMs:650,after:[...ready,previousStore].filter(Boolean),reads:[range(ub[output],offset,bytes)],writes:[range(gm[output],offset,bytes)],route:{from:'ub',to:'gm',label:'MTE3'}});
      previousStore=id;stores.push(id);
    }
    outputReleases.push(push({id:`t${tile}-release-output`,label:`tile ${tile} · 输出末次写回完成`,kind:'release',durationMs:0,after:[stores.at(-1)],releases:[ub[output]],evidence:[evidence.algorithm('输出生命周期结束；允许下个版本复用槽位')]}));
  }
  if(operator==='add'&&buffers===2&&!inPlace&&tileCount>=3){
    const plan=compileExecution(spec,hardware);
    const overlap=[
      plan.events.find(event=>event.id==='t2-load-A-0'),
      plan.events.find(event=>event.id==='t1-compute-0'),
      plan.events.find(event=>event.id===`t0-store-${Math.floor((outputBytes-1)/1024)*1024}`)
    ];
    const begin=Math.max(...overlap.map(event=>event.startMs));
    const end=Math.min(...overlap.map(event=>event.endMs));
    const lastStore=plan.events.filter(event=>event.resource==='aiv0-mte3').at(-1);
    spec.checkpoints=[{label:'启动 · 首个 tile',timeMs:Math.min(500,plan.durationMs/4)}];
    if(begin<end)spec.checkpoints.push({label:'稳定运行 · 三路并行',timeMs:begin+Math.min(60,(end-begin)/2)});
    spec.checkpoints.push({label:'收尾 · 最后写回',timeMs:(lastStore.startMs+lastStore.endMs)/2});
  }
  return spec;
}

export const exampleDefinitions=[
  {filename:'vector-add-double.json',options:{id:'vector-add-double',operator:'add',buffers:2}},
  {filename:'vector-add-small-tiles.json',options:{id:'vector-add-small-tiles',operator:'add',buffers:2,tileBytes:2048,tileCount:6}},
  {filename:'vector-add-single.json',options:{id:'vector-add-single',operator:'add',buffers:1}},
  {filename:'vector-add-inplace.json',options:{id:'vector-add-inplace',operator:'add',buffers:1,inPlace:true}},
  {filename:'exp-double.json',options:{id:'exp-double',operator:'exp',buffers:2}},
  {filename:'reduce-sum.json',options:{id:'reduce-sum',operator:'reduce',buffers:2}}
];

export async function writeExecutionExamples(directory=new URL('../examples/executions/',import.meta.url)){
  await fs.mkdir(directory,{recursive:true});
  for(const {filename,options} of exampleDefinitions){
    const target=new URL(filename,directory);
    const temporary=new URL(`.${filename}.tmp`,directory);
    await fs.writeFile(temporary,JSON.stringify(buildExecutionExample(options),null,2)+'\n');
    await fs.rename(temporary,target);
    console.log(`Prepared ${filename}`);
  }
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))await writeExecutionExamples();
