/** Validate and prepare JSON attachments; components and CSS stay in src/. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {collectExampleFiles, executionPickerGroups, readExample, verifyWorkflows} from '../scripts/check.mjs';
import {publicProfile} from '../scripts/public-profile.mjs';
import {checkSourceEvidence} from '../scripts/check-source-evidence.mjs';
import {sourceRoot} from '../scripts/source-root.mjs';

const directory = fileURLToPath(new URL('.', import.meta.url));
const examples = path.resolve(directory, '../examples');
const hardwareDirectory = path.resolve(directory, '../hardware');
const generated = path.join(directory, 'src/_generated');
const inputs = await Promise.all((await collectExampleFiles(examples)).map(async filename =>
  ({filename, ...await readExample(filename)})));
const executions = inputs.map(result => result.spec).filter(spec => spec.kind === 'execution');
const excerpts = await checkSourceEvidence(executions);
const operatorGroups = executionPickerGroups(executions, await verifyWorkflows(executions));
const written = new Set();
const attachments = {};

async function writeAttachment(target, bytes) {
  const temporary = path.join(path.dirname(target), `.${path.basename(target)}.tmp`);
  await fs.mkdir(path.dirname(target), {recursive: true});
  await fs.writeFile(temporary, bytes);
  await fs.rename(temporary, target);
  written.add(path.resolve(target));
}

function writeJsonAttachment(target, spec) {
  return writeAttachment(target, JSON.stringify(spec) + '\n');
}

// Remove attachments whose source disappeared. Only files are deleted: dropping a
// watched directory would break the running preview's file watcher on Windows.
async function pruneStale(dir) {
  for (const entry of await fs.readdir(dir, {withFileTypes: true})) {
    const target = path.join(dir, entry.name);
    if (entry.isDirectory()) await pruneStale(target);
    else if (!written.has(path.resolve(target))) {
      await fs.rm(target, {force: true});
      console.log(`Removed stale attachment ${path.relative(generated, target)}`);
    }
  }
}

// The hardware document is its own attachment; examples only reference its id.
for (const entry of (await fs.readdir(hardwareDirectory)).filter(name => name.endsWith('.json')).sort()) {
  const source = path.join(hardwareDirectory, entry);
  const spec = JSON.parse(await fs.readFile(source, 'utf8'));
  await writeJsonAttachment(path.join(generated, 'hardware', entry), spec);
  attachments['hardware/' + spec.id] = './hardware/' + entry;
  console.log(`Prepared hardware ${spec.id}`);
}

for (const {filename, spec, label, warnings} of inputs) {
  const attachment = spec.kind === 'kernel-profile' ? publicProfile(spec) : spec;
  const relative = path.relative(examples, filename);
  await writeJsonAttachment(path.join(generated, relative), attachment);
  if (spec.kind === 'execution') {
    const {id} = spec;
    attachments['executions/' + id] = './' + relative.split(path.sep).join('/');

    const entries = Object.fromEntries(Object.entries(excerpts.entries).filter(([, item]) => item.specIds.includes(id)));
    if (Object.keys(entries).length) {
      const sourcePath = 'sources/' + id + '.json';
      await writeJsonAttachment(path.join(generated, sourcePath), {version: excerpts.version, entries});
      attachments['sources/' + id] = './' + sourcePath;
    }
  }
  for (const warning of warnings) console.warn(`${filename}: ${warning}`);
  console.log(`Prepared ${label}`);
}

// Literal calls let Observable include and fingerprint each static attachment.
// The arrow functions defer even attachment resolution until a plan is opened.
const registry = Object.entries(attachments).map(([id, attachment]) =>
  '  ' + JSON.stringify(id) + ': () => FileAttachment(' + JSON.stringify(attachment) + ')').join(',\n');
await writeAttachment(path.join(generated, 'execution-catalog.js'),
  'import {FileAttachment} from "observablehq:stdlib";\n' +
  'export const operatorGroups = ' + JSON.stringify(operatorGroups) + ';\n' +
  'export const attachments = {\n' + registry + '\n};\n');
const license = await fs.readFile(new URL('LICENSE', sourceRoot));
await writeAttachment(path.join(generated, 'flashkda-license.txt'), license);
console.log(`Prepared ${Object.keys(excerpts.entries).length} source excerpts`);

try { await pruneStale(generated); }
catch (error) { if (error.code !== 'ENOENT') throw error; }
