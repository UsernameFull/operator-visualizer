import {relativeTimeAxis, captureRecordRole} from './time-axis.mjs';
import {mlirOwnership} from './mlir-ownership.mjs';

function pipelineValue(value) {
  return Number.isSafeInteger(value) || (typeof value === 'string' && value.trim() !== '');
}

// HIVM's tile is the induction value inside scf.for, but can be a block index
// outside it. Recognize the adapter's structured, single-line loop header.
function pipelineLoopLines(graph) {
  const loops = new Map();
  if (graph?.adapter !== 'hivm') return loops;
  const ownership = mlirOwnership(graph.source);
  const scopes = [];
  for (let line = 1, last = graph.source.split('\n').length; line <= last; line++) {
    const body = ownership.bodyLine(graph.name, line).replace(/"(?:\\.|[^"\\])*"/g, '""');
    const enclosing = scopes.at(-1);
    if (enclosing && !/[{}]/.test(body)) loops.set(line, enclosing);
    for (const brace of body.matchAll(/[{}]/g)) {
      if (brace[0] === '}') scopes.pop();
      else {
        const loop = /^\s*scf\.for\s+%[^=]+\s*=.+\bto\b.+\bstep\b.+$/.test(body.slice(0, brace.index));
        scopes.push(loop ? line : scopes.at(-1));
      }
    }
  }
  return loops;
}

function pipelineBounds(intervals) {
  let start = Infinity, end = -Infinity;
  for (const interval of intervals) {
    start = Math.min(start, interval.start);
    end = Math.max(end, interval.end);
  }
  return start === Infinity ? {start: 0, end: 0} : {start, end};
}

function pipelineProgramEdges(nodes, endpoints) {
  const edges = [];
  for (const [id, toIndex] of endpoints) {
    if (toIndex == null) continue;
    const to = nodes.get(id);
    for (const parent of new Set(to.after)) {
      const fromIndex = endpoints.get(parent);
      if (fromIndex == null) continue;
      const from = nodes.get(parent);
      if (from.block !== to.block) continue;
      if (from.stage === 'barrier' || to.stage === 'barrier') {
        edges.push({fromIndex, toIndex, kind: 'barrier'});
      } else if (from.stage === 'set_flag' && to.stage === 'wait_flag' &&
        typeof from.flag === 'string' && from.flag.length && from.flag === to.flag) {
        edges.push({fromIndex, toIndex, kind: 'flag'});
      }
    }
  }
  return edges;
}

function pipelineFlowEdges(flows) {
  const edges = [];
  for (const ends of flows.values()) {
    if (ends.length !== 2) continue;
    const from = ends.find(e => e.phase === 's'), to = ends.find(e => e.phase === 'f');
    if (from && to && from.start <= to.start) {
      edges.push({fromIndex: from.index, toIndex: to.index, kind: 'flag-flow'});
    }
  }
  return edges;
}

/** Project a validated run. Event identity is (timelineId, index), including
 * when a capture's storage order differs from its timestamps or record IDs. */
export function projectPipeline(run, timelineId) {
  const timeline = run.timelines.find(t => t.id === timelineId);
  if (!timeline) throw Error('Unknown timeline: ' + timelineId);
  const {kind, unit, records} = timeline;
  const axis = relativeTimeAxis(records, unit);
  const links = new Map(run.links.filter(l => l.timeline === timelineId).map(l => [l.index, l]));
  const nodes = new Map(run.graph?.nodes.map(n => [n.id, n]));
  const loopLines = pipelineLoopLines(kind === 'program' && run.graph);
  const groups = new Map(), lanes = new Map(), endpoints = new Map(), flows = new Map();
  const events = [], activities = [], associated = [];
  for (const record of records) {
    const {index, raw} = record;
    const role = captureRecordRole(timeline, record);
    const interval = axis.byIndex.get(index);
    if (role === 'metadata' || !interval) continue;
    const link = links.get(index);
    const node = link?.level === 'event' && nodes.get(link.node);
    let groupKey, groupLabel, laneKey, laneLabel, pipe;
    if (kind === 'program') {
      groupKey = node?.block ?? record.block ?? null;
      groupLabel = groupKey == null ? 'Program' : 'Block ' + groupKey;
      if (node?.pipe && node.pipe !== 'PIPE_ALL') pipe = node.pipe;
      laneKey = pipe ?? null;
      laneLabel = pipe ?? 'Unspecified pipe';
      if (node?.stage === 'barrier' && node.pipe === 'PIPE_ALL') {
        laneKey = ['barrier', 'PIPE_ALL'];
        laneLabel = 'Barrier (PIPE_ALL)';
      }
    } else {
      const device = kind === 'msprof';
      groupKey = (device ? record.device : record.core) ?? null;
      groupLabel = groupKey == null ? 'Capture' : (device ? 'Device ' : 'Core ') + groupKey;
      laneKey = record.lane ?? null;
      laneLabel = record.lane || 'Capture records';
      // The simulator names execution units and counter streams alike.
      const unitName = /^(\w+) \(\w+_instr\)$/.exec(record.lane);
      if (!device && unitName && role === 'activity') pipe = unitName[1];
    }
    const groupId = JSON.stringify([timelineId, kind, groupKey]);
    const laneId = JSON.stringify([timelineId, kind, groupKey, laneKey]);
    if (!groups.has(groupId)) groups.set(groupId, {id: groupId, label: groupLabel, lanes: []});
    if (!lanes.has(laneId)) {
      const lane = {id: laneId, label: laneLabel};
      lanes.set(laneId, lane);
      groups.get(groupId).lanes.push(lane);
    }
    const event = {index, laneId, start: interval.start, end: interval.end, label: record.name, role};
    if (link) event.link = link;
    if (pipe) event.pipe = pipe;
    if (node) {
      event.nodeId = node.id;
      event.source = {line: node.line};
      if (run.graph.sourceFile) event.source.file = run.graph.sourceFile;
      if (node.column != null) event.source.column = node.column;
      endpoints.set(node.id, endpoints.has(node.id) ? null : index);
    }
    const explicit = [raw?.args?.['Loop ID'], raw?.args?.loop_id, raw?.args?.iteration,
      record.loopId, record.iteration, node?.loopId, node?.iteration].find(pipelineValue);
    if (explicit !== undefined) event.loop = explicit;
    else if (node && loopLines.has(node.line) && Number.isSafeInteger(node.tile)) {
      event.loop = 'scf.for L' + loopLines.get(node.line) + ' / ' + node.tile;
    }
    if (kind === 'npusim' && raw?.cat === 'Pipe dependency (flags)' &&
      ['s', 't', 'f'].includes(raw.ph) && pipelineValue(raw.id)) {
      const key = JSON.stringify([record.core, raw.scope, raw.cat, raw.id]);
      if (!flows.has(key)) flows.set(key, []);
      flows.get(key).push({index, start: event.start, phase: raw.ph});
    }
    events.push(event);
    if (role === 'activity' && interval.duration > 0) {
      activities.push(event);
      if (link) associated.push(event);
    }
  }
  const domain = pipelineBounds(axis.byIndex.values());
  const focus = pipelineBounds(associated.length ? associated : activities.length ? activities : events);
  const edges = kind === 'program' ? pipelineProgramEdges(nodes, endpoints) : pipelineFlowEdges(flows);
  return {unit, domain, focus, groups: [...groups.values()], events, edges};
}
