/* Geometry for the architecture SVG; independent of DOM measurements. */
const ports = new Set(['left', 'right', 'top', 'bottom']);

function port(rect, side, at = 0.5) {
  if (!ports.has(side)) side = 'right';
  return side === 'left' ? [rect.x, rect.y + rect.h * at] : side === 'right' ? [rect.right, rect.y + rect.h * at] : side === 'top' ? [rect.x + rect.w * at, rect.y] : [rect.x + rect.w * at, rect.bottom];
}

function cleanPath(points) {
  const result = [];
  for (const point of points) {
    if (result.length && point[0] === result.at(-1)[0] && point[1] === result.at(-1)[1]) continue;
    while (result.length > 1) {
      const a = result.at(-2), b = result.at(-1);
      const horizontal = a[1] === b[1] && b[1] === point[1] && b[0] >= Math.min(a[0], point[0]) && b[0] <= Math.max(a[0], point[0]);
      const vertical = a[0] === b[0] && b[0] === point[0] && b[1] >= Math.min(a[1], point[1]) && b[1] <= Math.max(a[1], point[1]);
      if (!horizontal && !vertical) break;
      result.pop();
    }
    result.push(point);
  }
  return result;
}

// Rectangles are open obstacles: touching a node boundary at a port is legal.
function crossesRect(a, b, rect) {
  const epsilon = 1e-6;
  if (a[0] === b[0]) return a[0] > rect.x + epsilon && a[0] < rect.right - epsilon && Math.max(a[1], b[1]) > rect.y + epsilon && Math.min(a[1], b[1]) < rect.bottom - epsilon;
  if (a[1] === b[1]) return a[1] > rect.y + epsilon && a[1] < rect.bottom - epsilon && Math.max(a[0], b[0]) > rect.x + epsilon && Math.min(a[0], b[0]) < rect.right - epsilon;
  return true;
}

function avoidsBlocks(points, obstacles) {
  return points.every(point => point.every(Number.isFinite) && point[0] >= 0 && point[1] >= 0) && points.slice(1).every((point, index) => !obstacles.some(rect => crossesRect(points[index], point, rect)));
}

function detour(edge, from, to, via, original, obstacles) {
  const blocks = [...obstacles, from, to].filter(rect => rect && rect.w > 0 && rect.h > 0);
  if (avoidsBlocks(original, blocks)) return original;
  const margin = 10 + (edge.channel || 0) * 6;
  const shifted = (point, side, anchor) => {
    let distance = margin;
    for (const rect of blocks) {
      if (rect === anchor) continue;
      const horizontal = side === 'left' || side === 'right';
      const across = horizontal ? point[1] > rect.y && point[1] < rect.bottom : point[0] > rect.x && point[0] < rect.right;
      if (!across) continue;
      const gap = side === 'left' ? point[0] - rect.right : side === 'right' ? rect.x - point[0] : side === 'top' ? point[1] - rect.bottom : rect.y - point[1];
      if (gap >= 0) distance = Math.min(distance, gap / 2);
    }
    return [point[0] + (side === 'left' ? -distance : side === 'right' ? distance : 0), point[1] + (side === 'top' ? -distance : side === 'bottom' ? distance : 0)];
  };
  const fromSides = edge.fromPort ? [edge.fromPort] : ['left', 'right', 'bottom', 'top'];
  const toSides = edge.toPort ? [edge.toPort] : ['left', 'right', 'top', 'bottom'];
  const xs = [...new Set([...(via ? [via.x + 2, via.right - 2] : []), ...blocks.flatMap(rect => [Math.max(2, rect.x - margin), rect.right + margin])])];
  const ys = [...new Set([...(via ? [via.bottom - 14, via.bottom + margin] : []), ...blocks.flatMap(rect => [rect.y - margin, rect.bottom + margin])])];
  const sceneRight = Math.max(...blocks.map(rect => rect.right), via?.right || 0);
  let best = null, bestScore = Infinity;
  function consider(points, sourceSide, targetSide) {
    const candidate = cleanPath(points);
    if (!avoidsBlocks(candidate, blocks)) return;
    const distance = candidate.slice(1).reduce((sum, point, index) => sum + Math.abs(point[0] - candidate[index][0]) + Math.abs(point[1] - candidate[index][1]), 0);
    // Prefer an existing interior gutter or the reserved left gutter to spilling
    // beyond the right edge when a responsive row becomes a full-width column.
    const outsideRight = Math.max(0, ...candidate.map(point => point[0] - sceneRight));
    const score = distance + outsideRight * 20 + (sourceSide === 'right' ? 0 : 2) + (targetSide === 'left' ? 0 : 2);
    if (score < bestScore) { bestScore = score; best = candidate; }
  }
  for (const sourceSide of fromSides) for (const targetSide of toSides) {
    const a = port(from, sourceSide, edge.fromAt), b = port(to, targetSide, edge.toAt);
    const start = shifted(a, sourceSide, from), end = shifted(b, targetSide, to);
    consider([a, start, [end[0], start[1]], end, b], sourceSide, targetSide);
    consider([a, start, [start[0], end[1]], end, b], sourceSide, targetSide);
    for (const x of xs) consider([a, start, [x, start[1]], [x, end[1]], end, b], sourceSide, targetSide);
    for (const y of ys) consider([a, start, [start[0], y], [end[0], y], end, b], sourceSide, targetSide);
  }
  // Overlapping node boxes may have no legal route. Preserve the supplied path
  // in that case rather than throwing during an intermediate resize frame.
  return best || original;
}

function routeEdge(edge, from, to, via = null, obstacles = []) {
  const a = port(from, edge.fromPort || 'right', edge.fromAt), b = port(to, edge.toPort || 'left', edge.toAt);
  const channel = edge.channel || 0;
  if (edge.routing === 'channel' && via) {
    const y = via.y + 24 * (channel + 1);
    const align = (rect, side, point) => ['left', 'right'].includes(side) && y > rect.y && y < rect.bottom ? [point[0], y] : point;
    const start = align(from, edge.fromPort || 'right', a), end = align(to, edge.toPort || 'left', b);
    return detour(edge, from, to, via, cleanPath([start, [start[0], y], [end[0], y], end]), obstacles);
  }
  if (edge.routing === 'direct' && from.x < to.right && from.right > to.x) {
    // Full-width responsive columns need ports facing the vertical gap. Keep
    // the configured fractions so bidirectional links remain separate.
    if (from.bottom <= to.y) return detour({...edge, fromPort:'bottom', toPort:'top'}, from, to, via, [port(from, 'bottom', edge.fromAt), port(to, 'top', edge.toAt)], obstacles);
    if (to.bottom <= from.y) return detour({...edge, fromPort:'top', toPort:'bottom'}, from, to, via, [port(from, 'top', edge.fromAt), port(to, 'bottom', edge.toAt)], obstacles);
  }
  if (edge.routing === 'input-bus') {
    const busY = via ? via.y - 14 - channel * 6 : b[1];
    if (from.bottom < to.y && from.right > to.x) {
      const busX = via ? via.x - 18 - channel * 6 : to.x - 18;
      return [port(from, 'bottom', .6), [from.x + from.w * .6, from.bottom + 12], [busX, from.bottom + 12], [busX, busY], [b[0], busY], b];
    }
    const busX = from.right + 12 + channel * 6;
    const startY = Math.max(from.y + 35, Math.min(from.bottom - 12, busY));
    return [[from.right, startY], [busX, startY], [busX, busY], [b[0], busY], b];
  }
  if (edge.routing === 'output-bus') {
    const stacked = to.bottom < from.y && to.right > from.x && to.x < from.right;
    const busY = via ? via.bottom + (edge.fromPort === 'bottom' ? -14 : 14) + channel * 6 : a[1];
    const sourceX = edge.fromPort === 'left' && via ? via.x - 5 : a[0];
    const busX = stacked ? (via ? via.x - 24 : from.x - 18) : to.right + 6;
    const endY = Math.max(to.y + 45, Math.min(to.bottom - 12, busY));
    if (stacked) return [a, [sourceX, a[1]], [sourceX, busY], [busX, busY], [busX, to.bottom + 18], [to.x + to.w * .8, to.bottom + 18], port(to, 'bottom', .8)];
    return [a, [sourceX, a[1]], [sourceX, busY], [busX, busY], [busX, endY], [to.right, endY]];
  }
  if (edge.routing === 'return') {
    const y = (via?.bottom ?? Math.max(from.bottom, to.bottom)) - 14 - channel * 6;
    const x = (via?.x ?? Math.min(from.x, to.x)) + 2;
    const original = to.y > from.bottom || from.y > to.bottom ? [a, [a[0], y], [x, y], [x, b[1]], b] : [a, [a[0], y], [b[0], y], b];
    return detour(edge, from, to, via, original, obstacles);
  }
  if (edge.routing === 'elbow') {
    if (edge.fromPort === 'top' && edge.toPort === 'bottom' && to.bottom <= from.y) {
      const y = (to.bottom + from.y) / 2 - channel * 6;
      return detour(edge, from, to, via, [a, [a[0], y], [b[0], y], b], obstacles);
    }
    if (from.right <= to.x) { const x = (a[0] + b[0]) / 2; return detour(edge, from, to, via, [a, [x, a[1]], [x, b[1]], b], obstacles); }
    if (from.bottom <= to.y) { const y = (from.bottom + to.y) / 2; return detour(edge, from, to, via, [port(from, 'bottom', edge.fromAt), [from.x + from.w * (edge.fromAt ?? .5), y], [to.x + to.w * (edge.toAt ?? .5), y], port(to, 'top', edge.toAt)], obstacles); }
    return detour(edge, from, to, via, [a, b], obstacles);
  }
  return [a, b];
}
export {routeEdge};
