/* Hardware DSL v1. One JSON describes the chip: units, capacities, data paths
 * and display geometry. Execution plans reference unit ids only. */
import {deriveExecutionTopology, topologyLinkId} from "./execution-topology.ccedb44b.js";

export const HARDWARE_LIMITS = Object.freeze({units:512, views:64, links:4096, points:64, groups:64});
const KINDS = new Set(['memory','transfer','compute','sync']);

const own = (value,key) => Object.prototype.hasOwnProperty.call(value,key);
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);

function fail(path,message) {
  const error = new Error(`${path}: ${message}`);
  error.path = path; error.code = 'invalid';
  throw error;
}
function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const item of Object.values(value)) freeze(item);
    Object.freeze(value);
  }
  return value;
}
function object(value,path) { if (!record(value)) fail(path,'Expected an object.'); return value; }
function string(value,path,optional=false) {
  if (value === undefined && optional) return undefined;
  if (typeof value !== 'string' || !value.trim()) fail(path,'Expected a non-empty string.');
  return value;
}
function integer(value,path,positive=false) {
  if (!Number.isSafeInteger(value) || value < (positive?1:0)) fail(path,`Expected a ${positive?'positive':'nonnegative'} safe integer.`);
  return value;
}
function number(value,path) {
  if (!Number.isFinite(value)) fail(path,'Expected a finite number.');
  return value;
}
function array(value,path,limit) {
  if (!Array.isArray(value)) fail(path,'Expected an array.');
  if (value.length > limit) fail(path,`Array exceeds the ${limit} item limit.`);
  return value;
}

function unit(entry,index) {
  const path = `units[${index}]`;
  object(entry,path);
  string(entry.id,`${path}.id`);
  if (!KINDS.has(entry.kind)) fail(`${path}.kind`,'Expected memory, transfer, compute or sync.');
  string(entry.label,`${path}.label`);
  if (entry.kind === 'memory') {
    integer(entry.cellBytes,`${path}.cellBytes`,true);
    if (entry.capacityBytes !== undefined) integer(entry.capacityBytes,`${path}.capacityBytes`,true);
  }
  if (entry.offchip !== undefined && typeof entry.offchip !== 'boolean') fail(`${path}.offchip`,'Expected a boolean.');
  return {
    id:entry.id, kind:entry.kind, label:entry.label,
    ...(entry.tone ? {tone:string(entry.tone,`${path}.tone`)} : {}),
    ...(entry.offchip ? {offchip:true} : {}),
    ...(entry.capacityBytes !== undefined ? {capacityBytes:entry.capacityBytes} : {}),
    ...(entry.cellBytes !== undefined ? {cellBytes:entry.cellBytes} : {}),
    ...(entry.description ? {description:string(entry.description,`${path}.description`)} : {})
  };
}

function rectangle(value,path) {
  object(value,path);
  const box = {x:number(value.x,`${path}.x`), y:number(value.y,`${path}.y`),
    w:number(value.w,`${path}.w`), h:number(value.h,`${path}.h`)};
  if (box.w <= 0 || box.h <= 0) fail(path,'Expected a positive width and height.');
  if (value.label !== undefined) box.label = string(value.label,`${path}.label`);
  if (value.display !== undefined) {
    if (value.display !== 'capacity-grid') fail(`${path}.display`,'Expected capacity-grid.');
    box.display = value.display;
  }
  if (value.color !== undefined) box.color = string(value.color,`${path}.color`);
  return box;
}

function point(value,path) {
  if (!Array.isArray(value) || value.length !== 2) fail(path,'Expected an [x, y] pair.');
  return [number(value[0],`${path}[0]`), number(value[1],`${path}[1]`)];
}

function link(entry,index,units,bandwidths) {
  const path = `links[${index}]`;
  object(entry,path);
  const resource = string(entry.resource,`${path}.resource`);
  if (!units.has(resource)) fail(`${path}.resource`,`Unknown hardware unit ${resource}.`);
  const from = string(entry.from,`${path}.from`), to = string(entry.to,`${path}.to`);
  if (!units.has(from) || !units.has(to)) fail(path,'Route endpoint is not a hardware unit.');
  const kind = entry.kind ?? 'transfer';
  let bandwidth;
  if (entry.bandwidth !== undefined) {
    bandwidth = string(entry.bandwidth,`${path}.bandwidth`);
    if (!bandwidths[bandwidth]) fail(`${path}.bandwidth`,`Unknown bandwidth class ${bandwidth}.`);
  }
  if (!['transfer','read','write'].includes(kind)) fail(`${path}.kind`,'Expected transfer, read or write.');
  const points = array(entry.points,`${path}.points`,HARDWARE_LIMITS.points).map((item,index)=>point(item,`${path}.points[${index}]`));
  if (points.length < 2) fail(`${path}.points`,'A route needs at least two points.');
  return {
    resource, from, to, kind,
    points,
    at:point(entry.at,`${path}.at`),
    labelWidth:integer(entry.labelWidth,`${path}.labelWidth`,true),
    ...(entry.label ? {label:string(entry.label,`${path}.label`)} : {}),
    ...(entry.color ? {color:string(entry.color,`${path}.color`)} : {}),
    ...(bandwidth ? {bandwidth} : {})
  };
}

function view(raw,path,units,bandwidths) {
  object(raw,path);
  const groups = array(raw.groups ?? [],`${path}.groups`,HARDWARE_LIMITS.groups).map((group,index)=>{
    const groupPath = `${path}.groups[${index}]`;
    object(group,groupPath);
    string(group.id,`${groupPath}.id`); string(group.label,`${groupPath}.label`);
    const members = array(group.memories ?? [],`${groupPath}.memories`,HARDWARE_LIMITS.units).map((id,index)=>string(id,`${groupPath}.memories[${index}]`));
    const owned = array(group.resources ?? [],`${groupPath}.resources`,HARDWARE_LIMITS.units).map((id,index)=>string(id,`${groupPath}.resources[${index}]`));
    for (const id of [...members,...owned]) if (!units.has(id)) fail(groupPath,`Unknown hardware unit ${id}.`);
    return {id:group.id, label:group.label, ...rectangle(group,groupPath),
      ...(group.color ? {color:string(group.color,`${groupPath}.color`)} : {}),
      ...(group.stroke ? {stroke:string(group.stroke,`${groupPath}.stroke`)} : {}),
      memories:members, resources:owned};
  });
  const memories = {};
  for (const [id,box] of Object.entries(object(raw.memories ?? {},`${path}.memories`))) {
    if (!units.has(id)) fail(`${path}.memories.${id}`,'Unknown hardware unit.');
    if (units.get(id).kind !== 'memory') fail(`${path}.memories.${id}`,'Expected a memory unit.');
    memories[id] = rectangle(box,`${path}.memories.${id}`);
  }
  const resources = {};
  for (const [id,box] of Object.entries(object(raw.resources ?? {},`${path}.resources`))) {
    if (!units.has(id)) fail(`${path}.resources.${id}`,'Unknown hardware unit.');
    const unit = units.get(id);
    if (!['compute','transfer'].includes(unit.kind)) fail(`${path}.resources.${id}`,'Expected a compute or transfer unit.');
    resources[id] = rectangle(box,`${path}.resources.${id}`);
  }
  const links = array(raw.links ?? [],`${path}.links`,HARDWARE_LIMITS.links).map((item,index)=>link(item,index,units,bandwidths));
  for (const route of links) {
    if (!memories[route.from] && !resources[route.from]) fail(`${path}.links`,`Route ${route.resource} starts at ${route.from}, which the view does not place.`);
    if (!memories[route.to] && !resources[route.to]) fail(`${path}.links`,`Route ${route.resource} ends at ${route.to}, which the view does not place.`);
  }
  // Canvas size follows the content: a view may omit width/height and grows to
  // whatever the layout needs, so different chips and stages can differ in size.
  const boxes = [...groups, ...Object.values(memories), ...Object.values(resources),
    ...links.flatMap(route => route.points.map(([x, y]) => ({x, y, w:0, h:0})))];
  const extent = (key, size) => boxes.length ? Math.ceil(Math.max(...boxes.map(box => box[key] + size(box)))) + 24 : (key === 'x' ? 1600 : 900);
  return {
    label:string(raw.label,`${path}.label`),
    width:raw.width === undefined ? extent('x', box => box.w) : integer(raw.width,`${path}.width`,true),
    height:raw.height === undefined ? extent('y', box => box.h) : integer(raw.height,`${path}.height`,true),
    groups, memories, resources, links
  };
}

/** Validate one hardware document. Each view is self-contained and complete. */
export function compileHardware(input) {
  object(input,'$');
  if (input.version !== 1) fail('version','Expected hardware DSL version 1.');
  if (input.kind !== 'hardware') fail('kind','Expected hardware.');
  string(input.id,'id'); string(input.label,'label');
  const units = new Map();
  array(input.units,'units',HARDWARE_LIMITS.units).forEach((entry,index)=>{
    const parsed = unit(entry,index);
    if (units.has(parsed.id)) fail(`units[${index}].id`,`Duplicate id ${parsed.id}.`);
    units.set(parsed.id,parsed);
  });
  if (!units.size) fail('units','At least one unit is required.');
  const bandwidths = {};
  for (const [key,entry] of Object.entries(object(input.bandwidths ?? {},'bandwidths'))) {
    object(entry,`bandwidths.${key}`);
    if (!['official','assumption'].includes(entry.basis)) fail(`bandwidths.${key}.basis`,'Expected official or assumption.');
    bandwidths[key] = {bytesPerCycle:integer(entry.bytesPerCycle,`bandwidths.${key}.bytesPerCycle`,true),
      basis:entry.basis,source:string(entry.source,`bandwidths.${key}.source`)};
  }
  const views = {};
  for (const [name,raw] of Object.entries(object(input.views ?? {},'views'))) {
    string(name,'views key');
    views[name] = view(raw,`views.${name}`,units,bandwidths);
  }
  if (!Object.keys(views).length) fail('views','At least one view is required.');
  for (const name of Object.keys(views)) views[name].name = name;
  return freeze({version:1,kind:'hardware',id:input.id,label:input.label,units:[...units.values()],bandwidths,
    unitById:Object.fromEntries(units),views});
}

const compiled = new WeakMap();

/** Accept a raw attachment or an already compiled document; compile once. */
export function ensureHardware(value) {
  if (!value) return undefined;
  if (value.kind === 'hardware' && value.unitById) return value;
  if (!compiled.has(value)) compiled.set(value, compileHardware(value));
  return compiled.get(value);
}

/** Views whose placed cards and route registry cover this execution. */
export function selectView(hardware, plan) {
  const topology = deriveExecutionTopology(plan);
  const required = new Set([...topology.transfers,...topology.computes].map(item=>item.id));
  const memories = new Set(plan.memories.map(item=>item.id));
  const cards = new Set(plan.resources.filter(item=>item.kind==='compute').map(item=>item.id));
  let best;
  for (const view of Object.values(hardware.views)) {
    const routed = new Set(view.links.map(item=>topologyLinkId(item.resource,item.from,item.to,item.kind)));
    if ([...required].some(id=>!routed.has(id))) continue;
    if ([...memories].some(id=>!view.memories[id])) continue;
    if ([...cards].some(id=>!view.resources[id])) continue;
    const weight = Object.keys(view.memories).length + Object.keys(view.resources).length;
    if (!best || weight < best.weight) best = {view, weight};
  }
  return best?.view;
}

/** Resolve the view for a plan; undefined means the generic fallback layout. */
export function viewForPlan(hardware, plan) {
  if (!hardware || !plan) return undefined;
  const view = selectView(hardware, plan);
  return view ? {...view, title:`${hardware.label} · ${view.label}`} : undefined;
}
/** Relative wire speed per route, normalised to the slowest route in the view.
 * Used only by the display; it never changes scheduling or byte accounting. */
export function linkSpeedMap(hardware, view) {
  const table = hardware?.bandwidths ?? {};
  const links = view?.links ?? [];
  const rates = links.map(link => table[link.bandwidth]?.bytesPerCycle).filter(Number.isFinite);
  const slowest = rates.length ? Math.min(...rates) : 1;
  const speeds = new Map();
  for (const link of links) {
    const rate = table[link.bandwidth]?.bytesPerCycle;
    speeds.set(topologyLinkId(link.resource, link.from, link.to, link.kind ?? 'transfer'), Number.isFinite(rate) ? rate / slowest : 1);
  }
  return speeds;
}
