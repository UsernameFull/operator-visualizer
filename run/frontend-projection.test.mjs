import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {frontends, lower} from './cli.mjs';
import {HARDWARE} from './hardware.mjs';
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
  writeFileSync(path,'fetch gm ub');
  frontends.set(name, ({bytes}) => {
    const source=bytes.toString('utf8');
    const [stage, from, to]=source.split(' ');
    const range = space => ({space, base:space, start:0, size:4, limit:4});
    return {name, source,
      capabilities:{representativeRoutes:true, physicalRanges:true},
      nodes:[{id:'copy', stage, kind:'transfer', coreType:'vector',
        line:1, pipe:'input', after:[], reads:[range(from)], writes:[range(to)]}]};
  });
  t.after(() => frontends.delete(name));
  const {graph} = lower(name, path, {identity, hardware:chip.id});
  assert.equal(graph.nodes[0].stage,'fetch');
  assert.deepEqual(representativePath(graph,graph.nodes[0]),
    [{from:'gm',to:'ub0',resource:'aiv0-mte2',kind:'transfer'}]);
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
