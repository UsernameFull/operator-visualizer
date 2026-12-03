import test from 'node:test';
import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {program} from './model.mjs';
import {bufferState} from './replay.mjs';

test('deterministic random seeking across 64 independent logical blocks', t => {
  const graph={name:'load',source:'fill',identity:{build:'b',target:'t',launch:'l'},nodes:[]};
  const width=50;
  for(let block=0;block<64;block++){
    for(let step=0;step<width;step++){
      const id=String(graph.nodes.length);
      graph.nodes.push({id,line:1,stage:'fill',block,pipe:'P',reads:[],
        writes:[{space:'ub',base:'buf',start:0,size:4,limit:4}],
        after:step ? [String(graph.nodes.length-1)] : []});
    }
  }
  const start=performance.now();
  program(graph,'ascend-a3');
  const validated=performance.now();
  let seed=12345;
  for(let i=0;i<100;i++){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    const selected=graph.nodes[seed%graph.nodes.length];
    const state=bufferState(graph,selected);
    assert.equal(state.length,1);
    assert.equal(state[0].pending.writer,selected.id);
  }
  t.diagnostic(JSON.stringify({nodes:graph.nodes.length,seeks:100,
    validateMs:Math.round(validated-start),seekMs:Math.round(performance.now()-validated),
    peakRssKiB:process.resourceUsage().maxRSS}));
});
