import {replayMemory} from './model.mjs';

export function bufferState(graph,selected) {
  return replayMemory(graph,selected);
}
