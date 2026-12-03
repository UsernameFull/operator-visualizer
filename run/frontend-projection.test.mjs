import test from 'node:test';
import assert from 'node:assert/strict';
import {copyFileSync,readFileSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {associate, frontends, lower} from './cli.mjs';
import {capture} from './capture.mjs';
import {sha} from './hivm.mjs';
import {HARDWARE} from './hardware.mjs';
import {validate} from './model.mjs';
import {hasPhysicalRanges, layoutNote, projectPaths, representativePath} from './routes.mjs';

const fixture = file => new URL('./evidence/' + file, import.meta.url);
const config = file => JSON.parse(readFileSync(fixture(file)));
const chip = HARDWARE['ascend-a3'];
const transfer = {kind:'transfer', coreType:'cube', reads:[{space:'gm'}], writes:[{space:'l1'}]};

test('Cube GM to L1 projection resolves the directed catalog tuple', () => {
  assert.deepEqual(projectPaths(transfer, chip), {
    AIC:[{from:'gm', to:'l1', resource:'aic-mte2', kind:'transfer'}]
  });
  assert.equal(projectPaths({...transfer, coreType:'unknown'}, chip), undefined);
  assert.equal(projectPaths({...transfer, writes:[{space:'unknown'}]}, chip), undefined);
});

test('incomplete, wrong-kind or ambiguous catalog segments leave the path unmapped', () => {
  const src = {kind:'compute', coreType:'cube', reads:[{space:'l0a'}], writes:[{space:'l0c'}]};
  const links = chip.views.cv.links.filter(link => link.resource === 'aic');
  const resolve = links => projectPaths(src, {id:chip.id, views:{cv:{links}}});
  assert.deepEqual(resolve(links).AIC.map(segment => segment.kind), ['read','write']);
  assert.equal(resolve(links.filter(link => link.kind !== 'write')), undefined);
  assert.equal(resolve(links.map(link => ({...link, kind:'transfer'}))), undefined);
  assert.equal(resolve([...links,...links]), undefined);
});

test('independent registered frontend uses its own stage and the common lowering entry', t => {
  const name = 'sample-copy';
  const identity = config('tilelang/graph.json').identity;
  const dir = mkdtempSync(join(tmpdir(),'sample-copy-'));
  t.after(() => rmSync(dir,{recursive:true,force:true}));
  const path = join(dir,'copy.ir');
  writeFileSync(path,'fetch gm l1');
  frontends.set(name, ({bytes}) => {
    const source=bytes.toString('utf8');
    const [stage, from, to]=source.split(' ');
    const range = space => ({space, base:space, start:0, size:4, limit:4});
    return {name, source,
      capabilities:{representativeRoutes:true, physicalRanges:true},
      nodes:[{id:'copy', stage, kind:'transfer', coreType:'cube',
        line:1, pipe:'input', after:[], reads:[range(from)], writes:[range(to)]}]};
  });
  t.after(() => frontends.delete(name));
  const run = lower(name, path, {identity, hardware:chip.id});
  const {graph}=run;
  assert.equal(graph.nodes[0].stage,'fetch');
  assert.deepEqual(representativePath(graph,graph.nodes[0]),
    [{from:'gm',to:'l1',resource:'aic-mte2',kind:'transfer'}]);
  graph.nodes[0].paths.AIC=[{from:'l0c',to:'gm',resource:'fixpipe',kind:'transfer'}];
  assert.throws(()=>validate(run),/route does not match fetch/);
});

test('same NPUSim kernel in a different native launch remains independent', t => {
  const dir=mkdtempSync(join(tmpdir(),'native-launch-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const meta=config('pto950/capture.json');
  const db=join(dir,meta.database.file);
  copyFileSync(fixture('pto950/'+meta.database.file),db);
  copyFileSync(fixture('pto950/kernel.o'),join(dir,'kernel.o'));
  execFileSync(process.env.PYTHON || (process.platform==='win32'?'python':'python3'),['-c',
    "import sqlite3,sys; db=sqlite3.connect(sys.argv[1]); db.execute('UPDATE KernelInfo SET KernelInfoVal=1 WHERE KernelInfoAttr=?', ('launch_id',)); db.commit(); db.close()",db]);
  meta.database.sha256=sha(readFileSync(db));
  meta.binding={session:'npusim_20261203120519_tadd',entry:'TADD_f32_16x64',target:meta.identity.target,
    captureDigest:meta.sha256,build:{file:'kernel.o',sha256:meta.identity.build},launches:[{launchId:0,core:0}]};
  const imported=capture(readFileSync(fixture('pto950/trace_core0.json')),meta,join(dir,'capture.json'));
  const graph=lower('pto-stage',fileURLToPath(fixture('pto950/tadd.pto')),config('pto950/graph.json'));
  const run=associate(graph,imported,config('pto950/links.json'));
  const timeline=run.timelines[1];
  assert.equal(timeline.kernelEvidence.kernel,graph.graph.name);
  assert.equal(timeline.kernelEvidence.launchId,1);
  assert.equal(timeline.records.length,257);
  assert.equal(timeline.records.some(record=>record.launch),false);
  assert.equal(run.links.some(link=>link.timeline===timeline.id),false);
});

test('PTO retains logical sites and dependencies with no physical projection', () => {
  const path = fixture('pto950/tadd.pto');
  const {graph} = lower('pto-stage',fileURLToPath(path),config('pto950/graph.json'));
  assert.deepEqual(graph.capabilities,{physicalRanges:false,representativeRoutes:false});
  assert.ok(graph.nodes.every(node => !Object.hasOwn(node,'paths')));
  assert.deepEqual(graph.nodes.map(node => node.kind),['transfer','transfer','compute','transfer']);
  assert.equal(graph.nodes[2].after.length,2);
  assert.equal(hasPhysicalRanges(graph),false);
  const legacy = {...graph,capabilities:undefined};
  const site = {...legacy.nodes[0],paths:{AIV0:[{from:'gm',to:'ub0',resource:'aiv0-mte2'}]}};
  assert.deepEqual(representativePath(legacy,site),[]);
});

test('950 vector register paths follow catalog kinds and 910B3 labels its representative layout', () => {
  const node = {kind:'compute',coreType:'vector',reads:[{space:'ub'}],writes:[{space:'ub'}]};
  const {AIV0} = projectPaths(node,HARDWARE['ascend-950']);
  assert.deepEqual(AIV0.map(s => s.to),['simd-rf0','aiv0','simd-rf0','ub0']);
  assert.deepEqual(AIV0.map(s => s.kind),['transfer','read','write','transfer']);
  assert.match(layoutNote(chip,'Ascend910B3'),/910B3.*参考/);
  assert.equal(layoutNote(chip,'other'),chip.label);
});
