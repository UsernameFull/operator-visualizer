/** Byte-verified subset of the pinned official FlashKDA source tree. */
import {createHash} from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

export const sourceRoot = new URL('../sources/FlashKDA/', import.meta.url);
export const sourceRevision = '212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2';
const upstream = 'https://github.com/Ascend/FlashKDA';
const ref = 'refs/heads/dev_npu';
const sha256Pattern = /^[0-9a-f]{64}$/;

export async function verifySourceSnapshot(root = sourceRoot) {
  const manifest = JSON.parse(await fs.readFile(new URL('SNAPSHOT.json', root), 'utf8'));
  if (manifest.upstream !== upstream || manifest.ref !== ref || manifest.head !== sourceRevision) {
    throw new Error('FlashKDA snapshot revision must be ' + upstream + ' ' + ref + '@' + sourceRevision);
  }
  if (!manifest.files?.LICENSE) throw new Error('FlashKDA snapshot manifest is missing LICENSE');
  const directory = await fs.realpath(fileURLToPath(root));
  await Promise.all(Object.entries(manifest.files).map(async ([name, expected]) => {
    if (!name.split('/').every(part => /^[\w.-]+$/.test(part) && part !== '.' && part !== '..') ||
        !sha256Pattern.test(expected)) throw new Error('Invalid FlashKDA snapshot manifest entry: ' + name);
    let bytes;
    try {
      const filename = await fs.realpath(path.resolve(directory, ...name.split('/')));
      const relative = path.relative(directory, filename);
      if (!relative || path.isAbsolute(relative) || relative === '..' || relative.startsWith('..' + path.sep)) {
        throw new Error('path leaves source snapshot');
      }
      bytes = await fs.readFile(filename);
    } catch (error) {
      throw new Error('FlashKDA snapshot file unavailable: ' + name + ' (' + (error.code ?? error.message) + ')');
    }
    const actual = createHash('sha256').update(bytes).digest('hex');
    if (actual !== expected) {
      throw new Error('FlashKDA snapshot SHA-256 for ' + name + ': expected ' + expected + ', actual ' + actual);
    }
  }));
  return manifest;
}

let verifiedSnapshot;
export async function pinnedSourceSnapshots(paths) {
  verifiedSnapshot ??= verifySourceSnapshot();
  const {files} = await verifiedSnapshot;
  return [...new Set(paths)].map(path => {
    const sha256 = files[path];
    if (!Object.hasOwn(files, path)) throw new Error('Source is absent from the pinned FlashKDA manifest: ' + path);
    return {path, sha256};
  });
}

// Bind a reviewed path and line to the exact text from the pinned source.
export function sourceLineHash(line, text) {
  return createHash('sha256').update(line + '\n' + text).digest('hex');
}

const lineCache = new Map();
export async function bindExecutionSources(spec) {
  const evidence = spec.events.flatMap(event => event.evidence.filter(item => item.kind === 'source'));
  spec.metadata.sourceRevision = sourceRevision;
  spec.metadata.sourceSnapshots = await pinnedSourceSnapshots(evidence.map(item => item.path));
  for (const item of new Set(evidence)) {
    if (!lineCache.has(item.path)) {
      lineCache.set(item.path, (await fs.readFile(new URL(item.path, sourceRoot), 'utf8')).split(/\r\n|\n|\r/));
    }
    const lines = lineCache.get(item.path);
    const text = lines[item.line - 1];
    if (!Number.isSafeInteger(item.line) || item.line < 1 || text === undefined ||
        (item.line === lines.length && text === '')) throw new Error(spec.id + ': invalid source line ' + item.path + ':' + item.line);
    item.lineSha256 = sourceLineHash(item.line, text);
  }
}
