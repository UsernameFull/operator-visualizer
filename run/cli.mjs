import {readFileSync,writeFileSync} from 'node:fs';
import {basename} from 'node:path';
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {hivm,sha} from './hivm.mjs';
import {capture} from './capture.mjs';
import {correlateRecord} from './correlation.mjs';
import {relativeTimeAxis} from './time-axis.mjs';
import {program,join,validate} from './model.mjs';

import {pto} from './pto.mjs';
import {projectPaths,runDiagnostic} from './routes.mjs';
import {HARDWARE} from './hardware.mjs';
export const frontends=new Map([['hivm',hivm],['pto-stage',pto]]);
export function lower(adapter,path,options){
  const impl=frontends.get(adapter);if(!impl)throw Error('unknown frontend '+adapter);
  const bytes=readFileSync(path);
  if(options.sourceDigest && options.sourceDigest!==sha(bytes))throw Error('graph source SHA-256 mismatch');
  const graph={...impl({bytes,path,options}),adapter,sourceFile:basename(path),sourceDigest:sha(bytes),identity:options.identity};
  const hw=HARDWARE[options.hardware];
  if(!hw)throw Error('unknown hardware '+options.hardware);
  if(graph.capabilities?.representativeRoutes){
    for(const node of graph.nodes){
      const paths=projectPaths(node,hw);
      if(paths)node.paths=paths;
    }
  }
  return program(graph,options.hardware);
}
export function associate(base,imported,manifest){
  if(!manifest)return join(base,imported);
  const t=imported.timelines[0];
  if(t.sourceDigest!==manifest.captureDigest || base.graph?.sourceDigest!==manifest.graphDigest)throw Error('mapping evidence digest mismatch');
  const links=[];
  let matched=false;
  for(const rule of manifest.rules){
    for(const r of t.records){
      if(!Object.entries(rule.where).every(([key,value])=>r[key]===value))continue;
      matched=true;
      const link=correlateRecord(base.graph,t,r,{level:rule.level,stage:rule.stage,basis:rule.basis});
      if(link)links.push(link);
    }
  }
  if(!matched)throw Error('mapping matched no records');
  return join(base,imported,links);
}
const json=p=>JSON.parse(readFileSync(p,'utf8'));
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href){
  try{
    const [cmd,...args]=process.argv.slice(2);
    const {values:v}=parseArgs({args,options:Object.fromEntries(['in','out','config','opt','adapter','base','map'].map(k=>[k,{type:'string'}]))});
    let result;
    if(cmd==='graph')result=lower(v.adapter,v.in,{...json(v.config),opt:v.opt});
    else if(cmd==='capture')result=capture(readFileSync(v.in),json(v.config),v.config);
    else if(cmd==='join')result=associate(validate(json(v.base)),validate(json(v.in)),v.map?json(v.map):null);
    else if(cmd==='check')result=validate(json(v.in));
    else throw Error('graph --adapter NAME --in IR --config JSON [--opt PATH] | capture --in FILE --config JSON | join --base RUN --in CAPTURE [--map JSON] | check --in RUN');
    for(const timeline of result.timelines)relativeTimeAxis(timeline.records,timeline.unit);
    if(v.out)writeFileSync(v.out,JSON.stringify(result));
    else if(cmd==='check')console.log('OK');
    else process.stdout.write(JSON.stringify(result)+'\n');
  }catch(error){console.error(runDiagnostic(error));process.exitCode=1}
}

