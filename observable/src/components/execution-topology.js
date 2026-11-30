/** Actual data relationships projected from one compiled execution plan.
 * This graph describes the selected implementation, not every hardware path. */
export const topologyLinkId = (resource, from, to, kind = 'transfer') => JSON.stringify([resource, from, to, kind]);

/** Transfer engines label memory-to-memory paths; compute units have separate
 * input and output paths. Control and release events never carry tensor flow. */
export function deriveExecutionTopology(plan) {
  const transfers = new Map(), computes = new Map(), controls = new Set();
  const memories = references => [...new Set(references.filter(ref => ref.bytes > 0).map(ref => ref.memory))];
  function append(map, event, from, to, direction) {
    const id = topologyLinkId(event.resource, from, to, direction ?? 'transfer');
    if (!map.has(id)) map.set(id, {id, resource:event.resource, from, to, ...(direction ? {direction} : {}), eventIds:[]});
    const events = map.get(id).eventIds;
    if (events.at(-1) !== event.id) events.push(event.id);
  }
  for (const event of plan.events) {
    if (event.kind === 'sync') {
      if (event.resource !== undefined) controls.add(event.resource);
    } else if (event.kind === 'transfer') {
      for (const from of memories(event.reads)) for (const to of memories(event.writes)) append(transfers, event, from, to);
    } else if (event.kind === 'compute') {
      for (const from of memories(event.reads)) append(computes, event, from, event.resource, 'read');
      for (const to of memories(event.writes)) append(computes, event, event.resource, to, 'write');
    }
  }
  return {transfers:[...transfers.values()], computes:[...computes.values()], controls:[...controls]};
}
