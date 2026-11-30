#!/usr/bin/env node
/** Rebuild the six source-derived default-path KDA stage explanations. */
import fs from 'node:fs/promises';
import {buildKdaPregram} from './kda-full/pregram.mjs';
import {buildKdaSolve} from './kda-full/solve.mjs';
import {buildKdaRecurrence} from './kda-full/recurrence.mjs';
import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';
import {loadHardware} from './check.mjs';

const output = new URL('../examples/executions/', import.meta.url);
for (const arch of ['a3', '950']) {
  const stages = [];
  for (const build of [buildKdaPregram, buildKdaSolve, buildKdaRecurrence]) stages.push(await build(arch));
  const manifest = executionWorkflowManifest(stages, await loadHardware(arch === '950' ? 'ascend-950' : 'ascend-a3'));
  for (const spec of stages) {
    await fs.writeFile(new URL(`${spec.id}.json`, output), `${JSON.stringify(spec, null, 2)}\n`);
    console.log(`${spec.id}: ${spec.events.length} events, ${spec.metadata.boundary.outputs.length} GM outputs`);
  }
  console.log(`${arch}: ${manifest.edges.length} verified stage handoffs`);
}
