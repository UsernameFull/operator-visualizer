import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {compileExecution} from '../observable/src/components/execution-model.js';
import {viewForPlan} from '../observable/src/components/hardware-model.js';
import {executionWorkflowManifest} from '../observable/src/components/execution-workflow-model.js';
import {listHardwareIds, loadHardwareDocument} from './check.mjs';

const idPattern = /^[a-z0-9][a-z0-9-]{0,79}$/;
const hashPattern = /^[0-9a-f]{64}$/;
const MiB = 1024 * 1024;

export function isInside(root, target) {
  const relative = path.relative(root, target);
  return relative !== '' && !path.isAbsolute(relative) && relative !== '..' && !relative.startsWith('..' + path.sep);
}

async function readBounded(file, limit) {
  const stat = await fs.stat(file);
  if (!stat.isFile() || stat.size > limit) throw new Error('Expected a regular file of at most ' + limit + ' bytes.');
  const bytes = await fs.readFile(file);
  if (bytes.length > limit) throw new Error('File exceeds the size limit.');
  return bytes;
}

function localSourcePath(root, value) {
  if (typeof value !== 'string' || /[\\:\x00-\x1f*?"<>|]/.test(value) || value.split('/').some(part =>
    !part || part === '.' || part === '..' || /[. ]$/.test(part))) {
    throw new Error('Expected an evidence path relative to the source directory with forward slashes.');
  }
  return path.resolve(root, value);
}

async function verifyEvidence(spec, sourceRoot, cache) {
  const snapshots = spec.metadata?.sourceSnapshots ?? [];
  if (!Array.isArray(snapshots) || snapshots.length > 128) {
    throw new Error('metadata.sourceSnapshots: Expected up to 128 file snapshots.');
  }
  const shaByPath = new Map();
  for (const entry of snapshots) {
    const resolved = localSourcePath(sourceRoot, entry?.path);
    if (typeof entry.sha256 !== 'string' || !hashPattern.test(entry.sha256) || shaByPath.has(resolved)) {
      throw new Error('metadata.sourceSnapshots: Expected one lowercase SHA-256 per path.');
    }
    shaByPath.set(resolved, entry.sha256);
  }
  for (const event of spec.events) {
    for (const item of event.evidence ?? []) {
      if (item.kind !== 'source') continue;
      try {
        if (!Number.isSafeInteger(item.line) || item.line < 1) throw new Error('Expected a positive source line number.');
        const resolved = localSourcePath(sourceRoot, item.path);
        if (!shaByPath.has(resolved)) throw new Error('Missing metadata.sourceSnapshots SHA-256 for ' + item.path);
        let source = cache.get(resolved);
        if (!source) {
          if (cache.size >= 128) throw new Error('The input exceeds 128 referenced source files.');
          const real = await fs.realpath(resolved);
          if (!isInside(sourceRoot, real)) throw new Error('Source path resolves outside the source directory.');
          const bytes = await readBounded(real, 2 * MiB);
          const lines = bytes.toString('utf8').split(/\r\n|\n|\r/);
          if (lines.at(-1) === '') lines.pop();
          source = {sha256: createHash('sha256').update(bytes).digest('hex'), lines};
          cache.set(resolved, source);
        }
        if (source.sha256 !== shaByPath.get(resolved)) throw new Error('Source SHA-256 mismatch for ' + item.path);
        if (item.line > source.lines.length) throw new Error('Source line exceeds the file length.');
        if (item.lineSha256 !== undefined) {
          const actual = createHash('sha256').update(item.line + '\n' + source.lines[item.line - 1]).digest('hex');
          if (item.lineSha256 !== actual) throw new Error('Source line hash mismatch for ' + item.path + ':' + item.line);
        }
      } catch (error) {
        throw new Error(event.id + ' evidence: ' + error.message, {cause: error});
      }
    }
  }
}

export async function loadOperatorProject(filenames, {sourceRoot, log = console.log} = {}) {
  if (!Array.isArray(filenames) || !filenames.length || filenames.length > 128) {
    throw new Error('Pass 1–128 execution JSON files in stage order.');
  }
  if (sourceRoot !== undefined) {
    sourceRoot = await fs.realpath(sourceRoot);
    if (!(await fs.stat(sourceRoot)).isDirectory()) throw new Error('--source-root: Expected a directory.');
  }

  const supported = await listHardwareIds();
  const hardware = new Map();
  const plans = new Map();
  const sourceCaches = new Map();
  let root;
  for (const filename of filenames) {
    try {
      const file = await fs.realpath(filename);
      root ??= path.dirname(file);
      const spec = JSON.parse((await readBounded(file, 16 * MiB)).toString('utf8').replace(/^\uFEFF/, ''));
      if (spec?.kind !== 'execution' || spec.version !== 3) throw new Error('Expected Execution DSL v3 JSON.');
      if (typeof spec.id !== 'string' || !idPattern.test(spec.id)) throw new Error('id: Expected a lowercase, hyphenated id.');
      if (plans.has(spec.id)) throw new Error('id: Duplicate execution id ' + spec.id + '.');
      if (!supported.includes(spec.hardware)) {
        throw new Error('hardware: Unknown hardware id ' + JSON.stringify(spec.hardware) +
          '. Choose a chip available in this engine: ' + supported.join(', ') + '.');
      }
      if (!hardware.has(spec.hardware)) {
        const document = await loadHardwareDocument(spec.hardware);
        hardware.set(spec.hardware, document);
        log(spec.hardware + ': hardware valid (' + document.compiled.units.length + ' units)');
      }
      const chip = hardware.get(spec.hardware).compiled;
      const plan = compileExecution(spec, chip);
      if (!viewForPlan(chip, plan)) {
        throw new Error('No view on ' + chip.id + ' covers the referenced units and routes.');
      }
      const evidenceRoot = sourceRoot ?? path.dirname(file);
      if (!sourceCaches.has(evidenceRoot)) sourceCaches.set(evidenceRoot, new Map());
      await verifyEvidence(spec, evidenceRoot, sourceCaches.get(evidenceRoot));
      plans.set(spec.id, {spec, entry: {
        id: spec.id, title: spec.title, label: spec.title, hardware: chip.id, hardwareLabel: chip.label,
        scope: typeof spec.metadata?.scope === 'string' && spec.metadata.scope.trim() ? spec.metadata.scope : plan.timeBasis,
        stage: spec.metadata?.stage
      }});
      log(spec.id + ': valid (' + plan.events.length + ' events; ' + plan.timeBasis + '; ' + chip.id + ')');
    } catch (error) {
      throw new Error(filename + ': ' + error.message, {cause: error});
    }
  }

  const stages = [...plans.values()];
  const {entry: first} = stages[0];
  let title = first.title;
  let variant = first;
  if (stages.length > 1) {
    if (hardware.size !== 1) throw new Error('Workflow: All ordered stages must use the same hardware.');
    for (const {entry} of stages) {
      if (typeof entry.stage !== 'string' || !entry.stage.trim()) {
        throw new Error(entry.id + ': metadata.stage must be a nonempty string for an ordered workflow.');
      }
    }
    const manifest = executionWorkflowManifest(stages.map(item => item.spec), hardware.get(first.hardware).compiled);
    title = stages.map(({entry}) => entry.title).join(' → ');
    variant = {
      id: first.id, label: title, projectWorkflow: title, hardwareLabel: first.hardwareLabel,
      stages: stages.map(({entry}, index) => ({...entry, outputCount: manifest.stages[index].outputCount})),
      incoming: Object.fromEntries(stages.map(({entry}) => [entry.id,
        [...new Set(manifest.edges.filter(edge => edge.to === entry.id).map(edge => edge.key))]
      ]))
    };
    log('Workflow: ' + manifest.edges.length + ' verified stage handoffs');
  }
  const operatorGroups = [{id: first.id, label: title, variants: [variant]}];
  return {root, title, hardware, plans, operatorGroups};
}
