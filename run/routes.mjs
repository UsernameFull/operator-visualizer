// Logical address spaces and representative compute units for the catalog views.
function ascendLanes(registers) {
  const lanes = [0, 1].map(side => ({
    name: 'AIV' + side, coreType: 'vector', compute: 'aiv' + side,
    spaces: {gm: 'gm', ub: 'ub' + side}, register: registers ? 'simd-rf' + side : null
  }));
  lanes.push({name: 'AIC', coreType: 'cube', compute: 'aic',
    spaces: {gm: 'gm', l1: 'l1', l0a: 'l0a', l0b: 'l0b', l0c: 'l0c'}});
  return lanes;
}

const projectionLanes = new Map([
  ['ascend-a3', ascendLanes(false)], ['ascend-950', ascendLanes(true)]
]);

function endpoints(accesses, lane) {
  const spaces = new Set(accesses.map(access => access.space));
  if (spaces.size !== 1) return;
  const [space] = spaces;
  if (Object.hasOwn(lane.spaces, space)) return lane.spaces[space];
}

function stepsFor(node, lane) {
  const from = endpoints(node.reads, lane), to = endpoints(node.writes, lane);
  if (node.kind === 'transfer' && from && to) return [[from, to, 'transfer']];
  if (node.kind !== 'compute' || !to || (node.reads.length && !from)) return [];
  const steps = [];
  if (from) {
    if (lane.register) steps.push([from, lane.register, 'transfer']);
    steps.push([lane.register || from, lane.compute, 'read']);
  }
  steps.push([lane.compute, lane.register || to, 'write']);
  if (lane.register) steps.push([lane.register, to, 'transfer']);
  return steps;
}

export function projectPaths(node, hardware) {
  const paths = {};
  for (const lane of projectionLanes.get(hardware.id) || []) {
    if (lane.coreType !== node.coreType) continue;
    const steps = stepsFor(node, lane);
    if (!steps.length) continue;
    const segments = [];
    for (const [from, to, kind] of steps) {
      const matches = hardware.views.cv.links.filter(link =>
        link.from === from && link.to === to && link.kind === kind);
      if (matches.length !== 1) break;
      segments.push({from, to, resource: matches[0].resource, kind});
    }
    if (segments.length === steps.length) paths[lane.name] = segments;
  }
  if (Object.keys(paths).length) return paths;
}

export function hasPhysicalRanges(graph) {
  return graph?.capabilities?.physicalRanges ??
    Boolean(graph?.nodes.some(node => node.reads.length || node.writes.length));
}

export function representativePath(graph, node) {
  if (!node || graph.capabilities?.representativeRoutes === false) return [];
  // Legacy logical-only graphs may carry illustrative paths with no byte evidence.
  if (!graph.capabilities && !hasPhysicalRanges(graph)) return [];
  return Object.values(node.paths || {})[0] || [];
}

export function layoutNote(hardware, target) {
  if (hardware?.id === 'ascend-a3' && target === 'Ascend910B3')
    return 'Ascend A3 代表核图 · 910B3 仅作通路参考';
  return hardware?.label || '未提供硬件参考';
}

export function runDiagnostic(error) {
  if (error.message === 'missing record-bound launch evidence')
    return error.message+' · 请使用带 binding 的采集配置重新 capture 并 join，或打开独立采集文件。';
  return error.message;
}
