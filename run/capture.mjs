import {empty,validate} from './model.mjs';
import {sha} from './hivm.mjs';
function csvRows(input){
  const rows=[];let row=[],value='',quoted=false;
  for(let i=0;i<input.length;i++){
    const c=input[i];
    if(c==='"'){
      if(quoted && input[i+1]==='"'){value+='"';i++}else quoted=!quoted;
    }else if(!quoted && (c===','||c==='\n')){
      row.push(value.replace(/\r$/,''));value='';if(c==='\n'){rows.push(row);row=[]}
    }else value+=c;
  }
  if(quoted)throw Error('unterminated quoted CSV field');
  if(value||row.length)rows.push([...row,value.trimEnd()]);
  return rows;
}
import {spawnSync} from 'node:child_process';
import {resolve,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
export function capture(bytes,meta,configPath){
  const {kind,identity,hardware,id,core}=meta;
  if(sha(bytes)!==meta.sha256)throw Error('capture SHA-256 mismatch');
  const run=empty(hardware),t={id,kind,identity,unit:'us',sourceDigest:meta.sha256,records:[]};
  if(kind==='npusim'){
    const raw=JSON.parse(bytes);const names=new Map();
    for(const r of raw.traceEvents)if(r.ph==='M' && r.name==='process_name')names.set(r.pid,r.args.name);
    if(meta.database && configPath){
      const path=resolve(dirname(configPath),meta.database.file);
      const proc=spawnSync(process.env.PYTHON || (process.platform==='win32'?'python':'python3'),[fileURLToPath(new URL('./kernel-info.py',import.meta.url)),path,meta.database.sha256],{encoding:'utf8'});
      if(proc.status!==0)throw Error(proc.error?.message||proc.stderr);
      t.kernelEvidence={...JSON.parse(proc.stdout),traceDigest:t.sourceDigest};
    }
    t.displayTimeUnit=raw.displayTimeUnit;
    t.records=raw.traceEvents.map((r,index)=>({index,name:r.name,start:r.ts??null,duration:r.dur??null,lane:names.get(r.pid)??String(r.pid),core:core??null,level:r.ph==='X'?'instruction':'record',raw:r}));
  }else if(kind==='msprof'){
    const [header,...rows]=csvRows(bytes.toString('utf8').replace(/^\uFEFF/,''));
    for(const field of ['Device_id','kernel_name','task_time(us)','task_start(us)','task_stop(us)','kernel_type','task_id','stream_id'])if(!header.includes(field))throw Error('missing profiler column '+field);
    t.records=rows.map((row,index)=>{
      if(row.length!==header.length)throw Error('invalid CSV row '+(index+2));
      const raw=Object.fromEntries(header.map((h,i)=>[h,row[i]]));
      return {index,name:raw.kernel_name==='N/A'?raw.kernel_type:raw.kernel_name,start:raw['task_start(us)'].trim(),duration:raw['task_time(us)'].trim(),lane:raw.kernel_type,core:null,device:raw.Device_id,level:raw.kernel_name==='N/A'?'record':'kernel',raw};
    });
  }else throw Error('unknown capture adapter '+kind);
  run.timelines.push(t);return validate(run);
}

