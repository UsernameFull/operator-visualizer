import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';

const SOURCE_ROOTS = ['flash_kda_npu/csrc', 'csrc'];
const SOURCE_FILE = /\.(cpp|h|cuh|cu)$/i;
const safeRelativePath = value => {
  if (typeof value !== 'string' || !value || path.posix.isAbsolute(value) || path.win32.isAbsolute(value)) return null;
  const normalized = value.replaceAll('\\', '/');
  if (/[\x00-\x1f:*?"<>|]/.test(normalized)) return null;
  const parts = normalized.split('/');
  if (parts.some(part => !part || part === '.' || part === '..')) return null;
  if (!SOURCE_ROOTS.some(root => normalized.startsWith(`${root}/`)) || !SOURCE_FILE.test(normalized)) return null;
  return normalized;
};
const within = (root, target) => {
  const relative = path.relative(root, target);
  return relative !== '' && !path.isAbsolute(relative) && relative !== '..' && !relative.startsWith(`..${path.sep}`);
};
const digest = bytes => createHash('sha256').update(bytes).digest('hex');

/**
 * Build source evidence attachments without writing files or executing source.
 *
 * Only events.evidence[kind=source] for .cpp/.h/.cuh/.cu files under flash_kda_npu/csrc
 * or csrc may be read. Both lexical paths and real paths are checked, including symlinks.
 * Expected file hashes come from each spec.metadata.sourceSnapshots [{path,sha256}].
 *
 * Returns {version, entries: {'path:line': {path,line,startLine,endLine,text,sha256,
 * status,expectedSha256,specIds,warning?}}, warnings:[{code,path,line,message,specIds}]}.
 * The attachment contains source text only when every requesting spec records
 * the same SHA-256 and it matches the current file bytes.
 */
export async function sourceExcerpts(specs, repoRoot, {before = 5, after = 8} = {}) {
  if (![before, after].every(value => Number.isInteger(value) && value >= 0 && value <= 20)) {
    throw new RangeError('Excerpt context before/after must be integers between 0 and 20');
  }
  const input = Array.isArray(specs) ? specs : [specs];
  const repository = await fs.realpath(path.resolve(repoRoot));
  const sourceDirectories = SOURCE_ROOTS.map(root => path.resolve(repository, ...root.split('/')));
  const result = {version: 1, entries: {}, warnings: []};
  const requests = new Map(), cache = new Map();
  const warning = (code, sourcePath, line, message, specIds) => {
    const item = {code, path: sourcePath, line, message, specIds: [...specIds]};
    result.warnings.push(item); return message;
  };
  for (const [index, spec] of input.entries()) {
    if (!spec || typeof spec !== 'object') continue;
    const specId = typeof spec.id === 'string' ? spec.id : `spec-${index}`;
    const expected = new Map();
    for (const snapshot of spec.metadata?.sourceSnapshots ?? []) {
      const file = safeRelativePath(snapshot?.path);
      if (file && typeof snapshot.sha256 === 'string' && /^[a-f0-9]{64}$/i.test(snapshot.sha256)) {
        const hashes = expected.get(file) ?? new Set(); hashes.add(snapshot.sha256.toLowerCase()); expected.set(file, hashes);
      }
    }
    for (const event of spec.events ?? []) for (const evidence of event.evidence ?? []) {
      if (evidence?.kind !== 'source') continue;
      const file = safeRelativePath(evidence.path), line = evidence.line;
      if (!file) {
        warning('path-not-allowed', null, Number.isInteger(line) ? line : null,
          'Source path must be a repository-relative .cpp/.h/.cuh/.cu under flash_kda_npu/csrc or csrc; traversal and absolute paths are refused.', [specId]);
        continue;
      }
      if (!Number.isSafeInteger(line) || line < 1) {
        warning('invalid-line', file, null, 'Source line must be a positive safe integer.', [specId]); continue;
      }
      const key = `${file}:${line}`, request = requests.get(key) ?? {path: file, line, specIds: new Set(), expected: new Set(), missingExpected: new Set()};
      request.specIds.add(specId);
      if (expected.has(file)) for (const hash of expected.get(file)) request.expected.add(hash);
      else request.missingExpected.add(specId);
      requests.set(key, request);
    }
  }
  let realSourceDirectories;
  try {
    const resolved = await Promise.all(sourceDirectories.map(async candidate => {
      try { return await fs.realpath(candidate); } catch { return null; }
    }));
    realSourceDirectories = resolved.filter(Boolean);
    if (!realSourceDirectories.length) throw new Error('No source directory is available');
    if (realSourceDirectories.some(candidate => !within(repository, candidate))) throw new Error('Source directory resolves outside repository');
  } catch (error) {
    for (const request of requests.values()) {
      warning('source-root-unavailable', request.path, request.line, `Source directory unavailable; no excerpt generated.`, request.specIds);
      result.entries[`${request.path}:${request.line}`] = {path: request.path, line: request.line, startLine: null, endLine: null,
        text: '', sha256: null, status: 'unavailable', expectedSha256: [...request.expected], specIds: [...request.specIds],
        warning: 'Source directory unavailable; no excerpt generated.'};
    }
    return result;
  }
  async function readSource(file) {
    if (!cache.has(file)) cache.set(file, (async () => {
      const lexical = path.resolve(repository, ...file.split('/'));
      if (!sourceDirectories.some(candidate => within(candidate, lexical))) return {error: 'Resolved source path leaves the source directory', code: 'path-outside-source'};
      try {
        const real = await fs.realpath(lexical);
        if (!realSourceDirectories.some(candidate => within(candidate, real)) || !within(repository, real)) {
          return {error: 'Source symlink resolves outside csrc roots or repository', code: 'path-outside-source'};
        }
        const stat = await fs.stat(real);
        if (!stat.isFile()) return {error: 'Source path is not a regular file', code: 'not-a-file'};
        if (stat.size > 8 * 1024 * 1024) return {error: 'Source exceeds the 8 MiB attachment size limit', code: 'file-too-large'};
        const bytes = await fs.readFile(real);
        const lines = bytes.toString('utf8').split(/\r\n|\n|\r/);
        if (lines.at(-1) === '') lines.pop();
        return {sha256: digest(bytes), lines};
      } catch (error) { return error.code === 'ENOENT'
          ? {error: 'Source file is missing', code: 'missing-file'}
          : {error: 'Source file could not be read', code: 'read-failed'}; }
    })());
    return cache.get(file);
  }
  for (const request of requests.values()) {
    const {path: sourcePath, line, specIds} = request, read = await readSource(sourcePath);
    const item = {path: sourcePath, line, startLine: null, endLine: null, text: '', sha256: read.sha256 ?? null,
      status: 'unavailable', expectedSha256: [...request.expected], specIds: [...specIds]};
    const messages = [];
    if (read.error) messages.push(warning(read.code, sourcePath, line, `No source excerpt: ${read.error}`, specIds));
    else if (line > read.lines.length) messages.push(warning('line-out-of-range', sourcePath, line,
      `Requested line ${line} exceeds the actual ${read.lines.length} source lines; no excerpt generated.`, specIds));
    else {
      if (request.missingExpected.size) {
        item.status = 'unverified';
        messages.push(warning('missing-expected-hash', sourcePath, line,
          `No valid metadata.sourceSnapshots SHA-256 for ${[...request.missingExpected].join(', ')}; excerpt withheld.`, specIds));
      }
      if ([...request.expected].some(hash => hash !== read.sha256)) {
        item.status = 'hash-mismatch';
        messages.push(warning('hash-mismatch', sourcePath, line,
          'Current source SHA-256 differs from the expected metadata snapshot; excerpt withheld.', specIds));
      }
      if (!messages.length) {
        item.startLine = Math.max(1, line - before);
        item.endLine = Math.min(read.lines.length, line + after);
        item.text = read.lines.slice(item.startLine - 1, item.endLine).join('\n');
        item.status = 'verified';
      }
    }
    if (messages.length) item.warning = messages.join(' ');
    result.entries[`${sourcePath}:${line}`] = item;
  }
  return result;
}
