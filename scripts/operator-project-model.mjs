import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {compileHardware, viewForPlan} from '../observable/src/components/hardware-model.js';
import {fitExecutionHardwareView} from '../observable/src/components/execution-layout.js';
import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';

const builtin = new Set(['ascend-a3', 'ascend-950', 'cuda-sm90']);
const hardwareDir = fileURLToPath(new URL('../hardware/', import.meta.url));
const idPattern = /^[a-z0-9][a-z0-9-]{0,79}$/;
const hashPattern = /^[0-9a-f]{64}$/;
const MiB = 1024 * 1024;

function fail(field, message) {
  throw new Error(field + ': ' + message);
}

function record(value, field, keys) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(field, 'Expected an object.');
  for (const key of Object.keys(value)) if (!keys.includes(key)) fail(field + '.' + key, 'Unknown field.');
  return value;
}

function list(value, field, minimum = 0, maximum = 128) {
  if (!Array.isArray(value) || value.length < minimum || value.length > maximum) {
    fail(field, 'Expected an array with ' + minimum + '–' + maximum + ' entries.');
  }
  return value;
}

function label(value, field) {
  if (typeof value !== 'string' || !value.trim() || value.length > 500) fail(field, 'Expected 1–500 characters of text.');
  return value;
}

function uniqueId(value, used, field) {
  if (typeof value !== 'string' || !idPattern.test(value)) fail(field, 'Expected a lowercase, hyphenated id.');
  if (used.has(value)) fail(field, 'Duplicate id ' + value + '.');
  used.add(value);
  return value;
}

export function isInside(root, target) {
  const relative = path.relative(root, target);
  return relative !== '' && !path.isAbsolute(relative) && relative !== '..' && !relative.startsWith('..' + path.sep);
}

function localPath(root, value, field) {
  if (typeof value !== 'string' || /[\\:\x00-\x1f*?"<>|]/.test(value) || value.split('/').some(part =>
    !part || part === '.' || part === '..' || /[. ]$/.test(part))) {
    fail(field, 'Expected a relative path with forward slashes inside the project.');
  }
  const resolved = path.resolve(root, value);
  if (!isInside(root, resolved)) fail(field, 'Path escapes the project.');
  return resolved;
}

async function resolveInside(root, value, field) {
  const lexical = localPath(root, value, field);
  const actual = await fs.realpath(lexical).catch(error => fail(field, value + ' (' + error.code + ')'));
  if (!isInside(root, actual)) fail(field, 'Path resolves outside the project.');
  return actual;
}

async function readBounded(file, field, limit) {
  const stat = await fs.stat(file);
  if (!stat.isFile() || stat.size > limit) fail(field, 'Expected a regular file of at most ' + limit + ' bytes.');
  const bytes = await fs.readFile(file);
  if (bytes.length > limit) fail(field, 'File exceeds the size limit.');
  return bytes;
}

async function readJson(file, limit) {
  try { return JSON.parse((await readBounded(file, 'JSON', limit)).toString('utf8').replace(/^\uFEFF/, '')); }
  catch (error) { fail(file, error.message); }
}

async function verifyEvidence(spec, sourceRoot, cache, field) {
  const anchors = spec.events.flatMap(event => (event.evidence ?? []).filter(item => item.kind === 'source')
    .map(item => ({item, field: field + '/' + event.id + ' evidence'})));
  const snapshots = new Map();
  for (const entry of list(spec.metadata?.sourceSnapshots ?? [], field + '.metadata.sourceSnapshots')) {
    const snapshotField = field + '.metadata.sourceSnapshots';
    record(entry, snapshotField, ['path', 'sha256']);
    if (!sourceRoot) fail(snapshotField, 'Set project sourceRoot before citing local files.');
    localPath(sourceRoot, entry.path, snapshotField);
    if (!hashPattern.test(entry.sha256) || snapshots.has(entry.path)) fail(snapshotField, 'Expected one SHA-256 per path.');
    snapshots.set(entry.path, entry.sha256);
  }
  for (const {item, field: anchor} of anchors) {
    if (!sourceRoot) fail(anchor, 'Set project sourceRoot before citing local files.');
    if (!Number.isSafeInteger(item.line) || item.line < 1) fail(anchor, 'Expected a positive source line number.');
    if (!snapshots.has(item.path)) fail(anchor, 'Missing metadata.sourceSnapshots SHA-256 for ' + item.path);
    let source = cache.get(item.path);
    if (!source) {
      if (cache.size >= 128) fail(anchor, 'The project exceeds 128 referenced source files.');
      const real = await resolveInside(sourceRoot, item.path, anchor);
      const bytes = await readBounded(real, anchor, 2 * MiB);
      const lines = bytes.toString('utf8').split(/\r\n|\n|\r/);
      if (lines.at(-1) === '') lines.pop();
      source = {sha256: createHash('sha256').update(bytes).digest('hex'), lines};
      cache.set(item.path, source);
    }
    if (source.sha256 !== snapshots.get(item.path)) fail(anchor, 'Source SHA-256 mismatch for ' + item.path);
    if (item.line > source.lines.length) fail(anchor, 'Source line exceeds the file length.');
    if (item.lineSha256 !== undefined) {
      const actual = createHash('sha256').update(item.line + '\n' + source.lines[item.line - 1]).digest('hex');
      if (item.lineSha256 !== actual) fail(anchor, 'Source line hash mismatch for ' + item.path + ':' + item.line);
    }
  }
}

function checkHardwareViews(hardware) {
  for (const [name, view] of Object.entries(hardware.views)) {
    const location = hardware.id + '.views.' + name;
    for (const unit of hardware.units) {
      const boxes = unit.kind === 'memory' ? view.memories : unit.kind === 'compute' ? view.resources : null;
      if (boxes && !Object.hasOwn(boxes, unit.id)) fail(location, 'Missing card for ' + unit.id);
    }
    const boxes = {...view.memories, ...view.resources};
    let cells = 0;
    const placed = [];
    for (const [id, box] of Object.entries(boxes)) {
      if (box.x < 0 || box.y < 0 || box.x + box.w > view.width || box.y + box.h > view.height) {
        fail(location + '.' + id, 'Card is outside the view.');
      }
      for (const [otherId, other] of placed) {
        if (box.x < other.x + other.w && other.x < box.x + box.w &&
            box.y < other.y + other.h && other.y < box.y + box.h) {
          fail(location + '.' + id, 'Card overlaps ' + otherId + '.');
        }
      }
      placed.push([id, box]);
      if (box.display === 'capacity-grid') {
        const unit = hardware.unitById[id];
        cells += Math.ceil(unit.capacityBytes / unit.cellBytes);
      }
    }
    if (!Number.isFinite(cells) || cells > 65536) fail(location, 'Use known capacities and at most 65,536 cells per view.');
    for (const link of view.links) {
      const onEdge = ([x, y], box) =>
        ((x === box.x || x === box.x + box.w) && y >= box.y && y <= box.y + box.h) ||
        ((y === box.y || y === box.y + box.h) && x >= box.x && x <= box.x + box.w);
      if (link.points.some(([x, y], index) => x < 0 || y < 0 || x > view.width || y > view.height ||
        (index > 0 && x !== link.points[index - 1][0] && y !== link.points[index - 1][1])) ||
        !onEdge(link.points[0], boxes[link.from]) || !onEdge(link.points.at(-1), boxes[link.to])) {
        fail(location + '.links', link.resource + ' requires an in-bounds orthogonal route.');
      }
      for (let i = 1; i < link.points.length; i++) {
        const [ax, ay] = link.points[i - 1], [bx, by] = link.points[i];
        for (const [id, box] of placed) {
          const crosses = ax === bx
            ? ax > box.x && ax < box.x + box.w && Math.min(ay, by) < box.y + box.h && Math.max(ay, by) > box.y
            : ay > box.y && ay < box.y + box.h && Math.min(ax, bx) < box.x + box.w && Math.max(ax, bx) > box.x;
          if (crosses) fail(location + '.links', link.resource + ' crosses card ' + id + '.');
        }
      }
    }
    try { fitExecutionHardwareView(view, hardware); }
    catch (error) { fail(location, error.message); }
  }
}

export async function loadOperatorProject(filename, log = console.log) {
  const configFile = await fs.realpath(path.resolve(filename));
  const root = path.dirname(configFile);
  const project = record(await readJson(configFile, MiB), 'project', ['version', 'title', 'sourceRoot', 'hardware', 'plans', 'workflows']);
  if (project.version !== 1) fail('project.version', 'Expected 1.');
  const title = label(project.title, 'project.title');
  const sourceRoot = project.sourceRoot === '.' ? root : project.sourceRoot === undefined
    ? undefined : await resolveInside(root, project.sourceRoot, 'project.sourceRoot');
  if (sourceRoot && !(await fs.stat(sourceRoot)).isDirectory()) fail('project.sourceRoot', 'Expected a directory.');

  const hardware = new Map();
  const knownHardware = new Set(builtin);
  const customHardware = new Map();
  for (const [index, entry] of list(project.hardware ?? [], 'project.hardware', 0, 32).entries()) {
    const field = 'project.hardware[' + index + ']';
    record(entry, field, ['id', 'path']);
    const id = uniqueId(entry.id, knownHardware, field + '.id');
    customHardware.set(id, await resolveInside(root, entry.path, field + '.path'));
  }
  async function getHardware(id, field) {
    if (!knownHardware.has(id)) fail(field, 'Unknown hardware ' + id + '.');
    if (!hardware.has(id)) {
      const file = customHardware.get(id) ?? path.join(hardwareDir, id + '.json');
      const raw = await readJson(file, 2 * MiB);
      if (raw?.id !== id) fail(file, 'Expected hardware id ' + id + '.');
      const compiled = compileHardware(raw);
      if (customHardware.has(id)) checkHardwareViews(compiled);
      hardware.set(id, {raw, compiled});
      log(id + ': hardware valid (' + compiled.units.length + ' units)');
    }
    return hardware.get(id).compiled;
  }
  for (const id of customHardware.keys()) await getHardware(id, 'project.hardware');

  const plans = new Map();
  const ids = new Set();
  const sourceCache = new Map();
  for (const [index, entry] of list(project.plans, 'project.plans', 1).entries()) {
    const field = 'project.plans[' + index + ']';
    record(entry, field, ['id', 'path', 'label', 'scope']);
    const id = uniqueId(entry.id, ids, field + '.id');
    const file = await resolveInside(root, entry.path, field + '.path');
    const spec = await readJson(file, 16 * MiB);
    if (spec?.id !== id) fail(file, 'Expected execution id ' + id + '.');
    const chip = await getHardware(spec.hardware, file + '.hardware');
    let plan;
    try { plan = compileExecution(spec, chip); }
    catch (error) { fail(file, error.message); }
    if (!viewForPlan(chip, plan)) fail(file, 'No view on ' + chip.id + ' covers the referenced units and routes.');
    await verifyEvidence(spec, sourceRoot, sourceCache, entry.path);
    plans.set(id, {spec, entry: {
      id, title: spec.title, hardware: chip.id, hardwareLabel: chip.label,
      label: label(entry.label ?? spec.title, field + '.label'),
      scope: label(entry.scope ?? plan.timeBasis, field + '.scope'),
      comparisonGroup: spec.comparisonGroup,
      stage: spec.metadata?.stage
    }});
    log(id + ': valid (' + plan.events.length + ' events; ' + plan.timeBasis + '; ' + chip.id + ')');
  }

  const workflows = [];
  const stageIds = new Set();
  for (const [index, workflow] of list(project.workflows ?? [], 'project.workflows').entries()) {
    const field = 'project.workflows[' + index + ']';
    record(workflow, field, ['id', 'label', 'stages', 'scope']);
    const id = uniqueId(workflow.id, ids, field + '.id');
    const title = label(workflow.label, field + '.label');
    const stages = list(workflow.stages, field + '.stages', 2).map((stage, index) => {
      const location = field + '.stages[' + index + ']';
      const match = plans.get(stage);
      if (!match) fail(location, 'Unknown plan id ' + stage + '.');
      label(match.entry.stage, match.entry.id + '.metadata.stage');
      stageIds.add(stage);
      return match;
    });
    const first = stages[0].entry;
    if (stages.some(item => item.entry.hardware !== first.hardware)) fail(field, 'All stages must use the same hardware.');
    let manifest;
    try { manifest = executionWorkflowManifest(stages.map(item => item.spec), hardware.get(first.hardware).compiled); }
    catch (error) { fail(field, error.message); }
    const variant = {
      id, label: title, projectWorkflow: title, hardwareLabel: first.hardwareLabel,
      scope: workflow.scope === undefined ? undefined : label(workflow.scope, field + '.scope'),
      stages: stages.map(({entry}, index) => ({...entry, outputCount: manifest.stages[index].outputCount})),
      incoming: Object.fromEntries(stages.map(({entry}) => [entry.id,
        [...new Set(manifest.edges.filter(edge => edge.to === entry.id).map(edge => edge.key))]
      ]))
    };
    workflows.push({id, label: title, variants: [variant]});
    log(id + ': ' + manifest.edges.length + ' verified stage handoffs');
  }
  const operatorGroups = [...plans.values()].filter(({entry}) => !stageIds.has(entry.id))
    .map(({entry}) => ({id: entry.id, label: entry.label, variants: [entry]})).concat(workflows);

  return {root, title, hardware, plans, operatorGroups};
}
