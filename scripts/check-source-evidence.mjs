import {sourceExcerpts} from './source-excerpts.mjs';
import {sourceRoot, sourceLineHash, sourceRevision, verifySourceSnapshot} from './source-root.mjs';
import {fileURLToPath} from 'node:url';

export const isKda = spec => spec.kind === 'execution' && spec.id.startsWith('kda-');

export async function checkSourceEvidence(executions) {
  const kda = executions.filter(isKda);
  if (!kda.length) return {version: 1, entries: {}, warnings: []};
  const {files} = await verifySourceSnapshot();
  for (const spec of kda) {
    if (spec.metadata?.sourceRevision !== sourceRevision) {
      throw new Error(spec.id + ': sourceRevision must be ' + sourceRevision);
    }
    const snapshots = new Map();
    for (const {path, sha256} of spec.metadata.sourceSnapshots ?? []) {
      if (!Object.hasOwn(files, path) || sha256 !== files[path] || snapshots.has(path)) {
        throw new Error(spec.id + ': invalid source snapshot ' + path + ', expected ' + (files[path] ?? 'pinned path') + ', got ' + sha256);
      }
      snapshots.set(path, sha256);
    }
    for (const event of spec.events) {
      const sources = event.evidence.filter(evidence => evidence.kind === 'source');
      if (!sources.length) throw new Error(spec.id + '/' + event.id + ': missing official source evidence');
      for (const evidence of sources) {
        if (!snapshots.has(evidence.path)) {
          throw new Error(spec.id + '/' + event.id + ': missing source snapshot for ' + evidence.path + ':' + evidence.line);
        }
      }
    }
  }
  const excerpts = await sourceExcerpts(executions, fileURLToPath(sourceRoot));
  if (excerpts.warnings.length) {
    throw new Error(excerpts.warnings.map(item =>
      item.specIds.join(', ') + ' ' + (item.path ?? '<invalid path>') + ':' + (item.line ?? '?') + ' ' + item.message
    ).join('\n'));
  }
  for (const spec of kda) {
    for (const event of spec.events) {
      for (const evidence of event.evidence.filter(item => item.kind === 'source')) {
        const {path, line, lineSha256} = evidence;
        const entry = excerpts.entries[path + ':' + line];
        const text = entry.text.split('\n')[line - entry.startLine];
        if (lineSha256 !== sourceLineHash(line, text)) {
          throw new Error(spec.id + '/' + event.id + ': source line does not match its anchor at ' + path + ':' + line);
        }
      }
    }
  }
  return excerpts;
}
