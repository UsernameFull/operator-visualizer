import {spawnSync,execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {fileURLToPath} from 'node:url';

try {
  const skill=fileURLToPath(new URL('.',import.meta.url));
  const engine=resolve(process.env.OPV_ENGINE || join(skill,'../..'));
  const git=(...args)=>execFileSync('git',['-C',engine,...args]);
  const revision=git('rev-parse','HEAD').toString().trim();
  for(const name of ['SKILL.md','engine.mjs','references/local-project.md']){
    const expected=git('show','HEAD:skills/operator-visualizer/'+name).toString().replaceAll('\r\n','\n');
    if(readFileSync(join(skill,name),'utf8').replaceAll('\r\n','\n')!==expected)throw Error('installed Skill differs from engine '+revision);
  }
  const changes=git('status','--porcelain','--untracked-files=no','--','run','hardware').toString();
  if(changes.trim())console.error('Engine has local changes:',changes.trim());
  const [cmd,...args]=process.argv.slice(2);
  if(cmd==='version'){console.log(revision,join(engine,'run/index.html'))}
  else {
    const p=spawnSync(process.execPath,[join(engine,'run/cli.mjs'),cmd,...args],{stdio:'inherit'});
    if(p.error)throw p.error;
    process.exitCode=p.status??1;
  }
}catch(error){console.error(error.message);process.exitCode=1}

