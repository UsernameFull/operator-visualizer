import {mkdirSync,readFileSync,writeFileSync,readdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join as path} from 'node:path';
import {lower,associate} from './cli.mjs';
import {capture} from './capture.mjs';
import {sha} from './hivm.mjs';
const root=fileURLToPath(new URL('.',import.meta.url)),results=path(root,'results'),evidence=path(root,'evidence');
mkdirSync(results,{recursive:true});
const save=(p,data)=>writeFileSync(p,JSON.stringify(data));
const samples={};
for(const name of ['tilelang','triton','pto950']){
  const sim=name==='pto950',folder=path(evidence,name),file=path(folder,sim?'tadd.pto':'graph-sync.mlir');
  const identity={build:sim?'cb4f04a6303737fb8a94fd21ad8755e459bf3bee63860b6c68163cfd2e65dca2':name==='triton'?'4c5b3a0deed0cadf334682c15925e340b713a33640b3c1e7ff40fe4de2a8ad69':'e99cc432fb30b8d78837a48dbb21a77ed8acf15a4dc131b2ee4aa884e5948801',target:sim?'Ascend950':'Ascend910B3',launch:sim?'TADD_f32_16x64/block1/core0':name==='triton'?'vector_add/16x256/f32':'add/stream47/task0/16x256/f32'};
  const options={identity,...(sim&&{entry:'TADD_f32_16x64'}),hardware:sim?'ascend-950':'ascend-a3',sourceDigest:sha(readFileSync(file)),...(!sim&&{elements:4096,grid:[16,1,1],blocks:16})};
  let run=lower(sim?'pto-stage':'hivm',file,options);
  if(name!=='triton'){
    const dir=sim?folder:path(evidence,'profiler');
    const raw=readFileSync(path(dir,sim?'trace_core0.json':readdirSync(dir).find(n=>n.startsWith('task_time'))));
    const meta={id:sim?'npusim-0':'msprof-6',kind:sim?'npusim':'msprof',identity,hardware:options.hardware,sha256:sha(raw),...(sim&&{core:0})};
    if(sim)meta.database={file:'0000_TADD_f32_16x64.db',sha256:'64fab467487892d7e12c7704e33e9ed1a8523149813491ad6b09a8cc02e9ff55'};
    const config=path(results,name+'-capture-config.json');
    const evidencePath='../evidence/'+(sim?'pto950':'profiler')+'/';
    if(meta.database)meta.database.file=evidencePath+meta.database.file;
    meta.binding={
      session:sim?'npusim_20261203120519_tadd':'20261203114125',
      captureDigest:meta.sha256,target:identity.target,entry:run.graph.name,
      build:{file:evidencePath+'kernel.o',sha256:identity.build},
      launches:sim?[{launchId:0,core:0}]:[{index:4,device:6,stream:47,task:0,summaryIndex:0}]
    };
    if(!sim)meta.binding.summary={file:evidencePath+'op_summary_20261203114125.csv',sha256:'fd16de8ebf0097bae49fb8b16dae35f0b0d4035611aa31c172059f376659674d'};
    save(config,meta);
    const imported=capture(raw,meta,config);
    save(path(results,name+'-capture.json'),imported);
    const rules=sim?[{where:{name:'RV_VADD'},level:'stage',stage:'vadd',basis:'PTO tadd and recorded RV_VADD in the same kernel launch; stage evidence.'},
      ...['AIV0','AIV1'].flatMap(core=>['MTE2','MTE3'].map(pipe=>({where:{name:'MOV_SRC_TO_DST_ALIGNv2',lane:core+'_'+pipe+' ('+pipe.toLowerCase()+'_instr)'},stage:pipe==='MTE2'?'load':'store',level:'stage',basis:'Copy opcode and '+pipe+' lane; matching device section and directional transfer.'})))]:[{where:{index:4,name:'add',level:'kernel'},level:'kernel',basis:'Same compiled object and collection, device 6 stream 47 task 0, 16 blocks, op_summary row 0.'}];
    const manifest={captureDigest:meta.sha256,graphDigest:options.sourceDigest,rules};
    run=associate(run,imported,manifest);
  }
  samples[name]=run;save(path(results,name+'.json'),run);
}
import {HARDWARE as hardware} from './hardware.mjs';
const inline=x=>JSON.stringify(x).replaceAll('<','\\u003c');
let html=readFileSync(path(root,'viewer.html'),'utf8').replace('/*__DATA__*/',()=> 'const SAMPLES='+inline(samples)+', HARDWARE='+inline(hardware)+';');
// Strip only imports supplied earlier in the same classic script.
function inlineModule(file,dependencies=[]){
  return readFileSync(path(root,file),'utf8').replace(/^import\s*\{[^}]+\}\s*from\s*['"]\.\/([^'"]+)['"];?\s*$/gm,(statement,dependency)=>{
    if(!dependencies.includes(dependency))throw Error(file+' requires missing inline dependency '+dependency);
    return '';
  }).replace(/^export /gm,'');
}
html=html.replace('/*__MODEL__*/',()=>[
  inlineModule('time-axis.mjs'),
  inlineModule('correlation.mjs',['time-axis.mjs']),
  inlineModule('mlir-ownership.mjs'),
  inlineModule('model.mjs',['mlir-ownership.mjs','hardware.mjs','correlation.mjs','time-axis.mjs'])
].join('\n'));
html=html.replace('/*__VIEW__*/',()=>[
  inlineModule('routes.mjs'),
  inlineModule('replay.mjs',['model.mjs']),
  inlineModule('pipeline-data.mjs',['time-axis.mjs','mlir-ownership.mjs']),
  inlineModule('pipeline-viewport.mjs'),
  inlineModule('viewer.js',['time-axis.mjs','pipeline-data.mjs','pipeline-viewport.mjs'])
].join('\n'));
writeFileSync(process.env.OPV_HTML_OUTPUT || path(root,'index.html'),html);

