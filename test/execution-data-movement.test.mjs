import test from 'node:test';
import assert from 'node:assert/strict';
import {compileExecution, sampleExecution} from '../observable/src/components/execution-model.js';
import {analyzeExecution} from '../observable/src/components/execution-analysis.js';
import {compileFlowPackets} from '../observable/src/components/execution-flow.js';
import {transferContributions} from '../observable/src/components/execution-viewer.js';
import {fixtureHardware} from './helpers.mjs';

const HW=fixtureHardware('test-conversion',[
  {id:'l0c',kind:'memory',label:'L0C',capacityBytes:2048,cellBytes:1024},
  {id:'gm',kind:'memory',label:'GM',offchip:true,cellBytes:1024},
  {id:'fixpipe-cast',kind:'compute',label:'FIXPIPE'}
]);

test('Fixpipe conversion accounts for actual FP32 input and BF16 output without a fictitious cache', () => {
  const plan=compileExecution({version:3,kind:'execution',id:'fixpipe-conversion',hardware:'test-conversion',title:'Fixpipe conversion',
    tensors:[{id:'fp32',dtype:'FP32',shape:[512]},{id:'bf16',dtype:'BF16',shape:[512]}],
    slots:[{id:'src',memory:'l0c',offsetBytes:0,bytes:2048},{id:'dst',memory:'gm',offsetBytes:0,bytes:1024}],
    versions:[{id:'acc',tensor:'fp32',slot:'src',initial:true},{id:'out',tensor:'bf16',slot:'dst'}],
    events:[{id:'convert',kind:'compute',resource:'fixpipe-cast',reads:[{version:'acc'}],writes:[{version:'out'}],
      durationMs:10,timeBasis:'demo',metadata:{dataMovement:true}}]},HW);
  assert.equal(plan.metrics.transferEvents,0);
  assert.equal(plan.metrics.dataMovementEvents,1);
  assert.equal(plan.metrics.gmWriteBytes,1024);
  assert.equal(plan.metrics.transferBytes,2048);
  const analysis=analyzeExecution(plan);
  assert.equal(analysis.gmRead,0);assert.equal(analysis.gmWrite,1024);
  assert.equal(analysis.events[0].bytes,2048);assert.equal(analysis.events[0].writeBytes,1024);
  assert.equal(transferContributions(plan)[0].gmWriteBytes,1024);
  const groups=compileFlowPackets(plan).byEvent.convert;
  assert.equal(groups.find(g=>g.direction==='read').packetCount,2);
  assert.equal(groups.find(g=>g.direction==='write').packetCount,1);
  assert.equal(sampleExecution(plan,9).slotById.dst.validBytes,0);
  assert.equal(sampleExecution(plan,10).slotById.dst.validBytes,1024);
  assert.deepEqual(plan.versions.filter(v=>v.memory==='l0c').map(v=>v.dtype),['FP32']);
});
