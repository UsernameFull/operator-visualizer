/** Display-only fitting; neither memory capacity nor execution state is changed. */
import {capacityGrid} from "./execution-memory-grid.60f30c53.js";

const EPSILON = 1e-7;
const close = (a, b) => Math.abs(a - b) <= EPSILON;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const same = (a, b) => close(a[0], b[0]) && close(a[1], b[1]);
const rectangle = value => value && ['x', 'y', 'w', 'h'].every(key => Number.isFinite(value[key])) && value.w > 0 && value.h > 0;

function cleanPoints(points) {
  const result = [];
  for (const point of points) {
    if (result.length && same(result.at(-1), point)) continue;
    result.push([...point]);
    while (result.length >= 3) {
      const [a, b, c] = result.slice(-3);
      const vertical = close(a[0], b[0]) && close(b[0], c[0]) && (b[1] - a[1]) * (c[1] - b[1]) >= 0;
      const horizontal = close(a[1], b[1]) && close(b[1], c[1]) && (b[0] - a[0]) * (c[0] - b[0]) >= 0;
      if (!vertical && !horizontal) break;
      result.splice(-2, 1);
    }
  }
  return result;
}

function sideOf(point, neighbor, box) {
  if (!rectangle(box)) return null;
  const sides = [];
  const inX = point[0] >= box.x - EPSILON && point[0] <= box.x + box.w + EPSILON;
  const inY = point[1] >= box.y - EPSILON && point[1] <= box.y + box.h + EPSILON;
  if (inY && close(point[0], box.x)) sides.push('left');
  if (inY && close(point[0], box.x + box.w)) sides.push('right');
  if (inX && close(point[1], box.y)) sides.push('top');
  if (inX && close(point[1], box.y + box.h)) sides.push('bottom');
  // At a corner, retain the side normal to the existing first/last segment.
  const horizontal = close(point[1], neighbor[1]);
  return sides.find(side => horizontal ? side === 'left' || side === 'right' : side === 'top' || side === 'bottom') ?? sides[0] ?? null;
}

function fitPort(point, neighbor, previous, fitted) {
  if (!rectangle(previous) || !rectangle(fitted) || (previous.w === fitted.w && previous.h === fitted.h)) return [...point];
  const side = sideOf(point, neighbor, previous);
  if (!side) return [...point];
  const verticalSide = side === 'left' || side === 'right';
  const axis = verticalSide ? 1 : 0;
  const key = verticalSide ? 'y' : 'x';
  const extent = verticalSide ? 'h' : 'w';
  const low = fitted[key], high = low + fitted[extent];
  // Most ports need only their normal coordinate changed. Keeping a valid
  // tangent preserves straight compute paths and existing label clearances.
  const tangent = point[axis] >= low && point[axis] <= high
    ? point[axis]
    : low + clamp((point[axis] - previous[key]) / previous[extent], 0, 1) * fitted[extent];
  if (verticalSide) return [side === 'left' ? fitted.x : fitted.x + fitted.w, tangent];
  return [tangent, side === 'top' ? fitted.y : fitted.y + fitted.h];
}

function fitRoute(points, previousFrom, fittedFrom, previousTo, fittedTo) {
  const original = cleanPoints(points);
  if (original.length < 2) return original;
  const first = fitPort(original[0], original[1], previousFrom, fittedFrom);
  const last = fitPort(original.at(-1), original.at(-2), previousTo, fittedTo);
  if (original.length === 2) {
    if (close(first[0], last[0]) || close(first[1], last[1])) return [first, last];
    // A shortened endpoint may no longer share the original tangent. Insert
    // an orthogonal dogleg between the cards rather than a diagonal shortcut.
    if (close(original[0][1], original[1][1])) {
      const x = (first[0] + last[0]) / 2;
      return cleanPoints([first, [x, first[1]], [x, last[1]], last]);
    }
    const y = (first[1] + last[1]) / 2;
    return cleanPoints([first, [first[0], y], [last[0], y], last]);
  }
  const result = original.map(point => [...point]);
  result[0] = first;
  result[result.length - 1] = last;
  if (close(original[0][1], original[1][1])) result[1][1] = first[1];
  else result[1][0] = first[0];
  if (close(original.at(-1)[1], original.at(-2)[1])) result[result.length - 2][1] = last[1];
  else result[result.length - 2][0] = last[0];
  return cleanPoints(result);
}

/** Return a private hardware view with tight square-grid memory frames. */
export function fitExecutionHardwareView(hardwareView, hardware) {
  const view = structuredClone(hardwareView);
  const previous = new Map(Object.entries(view.memories ?? {}).map(([id, box]) => [id, {...box}]));
  // Unused cards stay in the view too: fit them from the hardware units so every
  // copy of a unit keeps the same frame on screen.
  const memoryById = new Map(hardware.units.filter(unit => unit.kind === 'memory').map(unit => [unit.id, unit]));
  for (const [id, card] of Object.entries(view.memories ?? {})) {
    const memory = memoryById.get(id);
    if (card.display !== 'capacity-grid' || !memory?.capacityBytes || !rectangle(card)) continue;
    const grid = capacityGrid({
      x: card.x, y: card.y, w: card.w, h: card.h,
      capacityBytes: memory.capacityBytes, unit: memory.cellBytes ?? 1024,
      ...(card.gridLayout ? {layout: card.gridLayout} : {})
    });
    const gridWidth = (grid.cols - 1) * grid.pitch + grid.size;
    const gridHeight = (grid.rows - 1) * grid.pitch + grid.size;
    card.w = Math.min(card.w, Math.ceil(Math.max(Math.min(card.w, 200), gridWidth + 28)));
    card.h = Math.min(card.h, Math.ceil(70 + gridHeight + 12));
    card.gridLayout = {cols: grid.cols, pitch: grid.pitch};
  }
  for (const route of view.links ?? []) {
    if (!Array.isArray(route.points) || route.points.length < 2) continue;
    const previousFrom = previous.get(route.from) ?? view.resources?.[route.from];
    const previousTo = previous.get(route.to) ?? view.resources?.[route.to];
    const fittedFrom = view.memories?.[route.from] ?? view.resources?.[route.from];
    const fittedTo = view.memories?.[route.to] ?? view.resources?.[route.to];
    route.points = fitRoute(route.points, previousFrom, fittedFrom, previousTo, fittedTo);
  }
  return view;
}
