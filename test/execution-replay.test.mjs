import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {compileExecution, sampleExecution} from '../observable/src/components/execution-model.js';
import {hardware} from './helpers.mjs';

for (const [id, expected] of [
  ['kda-a3-recurrence', '063eefd23c7aac7798480d98617ec29e8d7ca73e27bbd75bd2708d63d8d2e0bc'],
  ['vector-add-double', '4e5b7863072e556c4a15d6c1955ab184fe3214bf9131befcdad1261ef09de7ae']
]) {
  test(`${id} reproduces the pre-index samples in nonmonotonic order`, async () => {
    const spec = JSON.parse(await readFile(new URL(`../examples/executions/${id}.json`, import.meta.url)));
    const plan = compileExecution(spec, await hardware(spec.hardware));
    const points = [...new Set(plan.events.flatMap(event => [event.startMs, event.endMs]))].sort((a, b) => a - b);
    const stride = Math.max(1, Math.floor(points.length / 48));
    const times = [plan.durationMs + 1, -1, 0];
    for (let i = 0; i < points.length; i += stride) {
      times.push(points[i], points.at(-1-i));
      if (i + 1 < points.length) times.push((points[i] + points[i+1]) / 2);
    }
    const digest = createHash('sha256');
    for (const time of times) {
      const {events, activeEvents, slots, memories, complete, timeMs} = sampleExecution(plan, time);
      digest.update(JSON.stringify([timeMs, complete,
        events.map(event => [event.id, event.state, event.progress, event.waitReasons]),
        activeEvents.map(event => event.id), slots, memories]));
    }
    // Captured with the original sampler, before compiling the replay index.
    assert.equal(digest.digest('hex'), expected);
    const sample = sampleExecution(plan, 0);
    const pristine = JSON.stringify(sample);
    sample.events[0].waitReasons.push({kind:'modified'});
    sample.slots[0].segments.splice(0);
    assert.equal(JSON.stringify(sampleExecution(plan, 0)), pristine);
    assert.equal(JSON.stringify(sampleExecution(structuredClone(plan), 0)), pristine);
  });
}
