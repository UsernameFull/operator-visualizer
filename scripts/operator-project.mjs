#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import {createServer} from 'node:http';
import {parseArgs} from 'node:util';
import {isInside, loadOperatorProject} from './operator-project-model.mjs';

const usage = [
  'Usage:',
  '  node scripts/operator-project.mjs check <execution.json> [next-stage.json ...] [--source-root <directory>]',
  '  node scripts/operator-project.mjs build <execution.json> [next-stage.json ...] [--source-root <directory>] [--out <new-directory>]',
  '  node scripts/operator-project.mjs preview <execution.json> [next-stage.json ...] [--source-root <directory>] [--out <new-directory>] [--port <port>]'
].join('\n');
const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain; charset=utf-8'
};

async function preview(directory, port) {
  const root = await fs.realpath(directory);
  await fs.access(path.join(root, 'index.html'));
  const server = createServer(async (request, response) => {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      response.writeHead(405, {Allow: 'GET, HEAD'}).end();
      return;
    }
    try {
      let relative = decodeURIComponent(request.url.split('?')[0]).slice(1);
      if (!relative || relative.endsWith('/')) relative += 'index.html';
      const candidate = path.resolve(root, relative);
      const contentType = types[path.extname(candidate)];
      if (!contentType || !isInside(root, candidate)) throw new Error('Path is outside the build.');
      const real = await fs.realpath(candidate);
      if (!isInside(root, real)) throw new Error('Path is outside the build.');
      const data = await fs.readFile(real);
      response.writeHead(200, {'Content-Type': contentType, 'Content-Length': data.length, 'X-Content-Type-Options': 'nosniff'});
      response.end(request.method === 'HEAD' ? undefined : data);
    } catch {
      response.writeHead(404).end('Not found');
    }
  });
  server.on('error', error => {
    console.error(error.message);
    process.exitCode = 1;
  });
  server.listen(port, '127.0.0.1', () => {
    console.log('http://127.0.0.1:' + server.address().port + '/');
  });
}

async function main() {
  const [command, ...args] = process.argv.slice(2);
  if (command === '--help' || command === '-h') {
    console.log(usage);
    return;
  }
  if (!['check', 'build', 'preview'].includes(command)) throw new Error(usage);
  const options = {'source-root': {type: 'string'}};
  if (command !== 'check') options.out = {type: 'string'};
  if (command === 'preview') options.port = {type: 'string'};
  const {positionals, values} = parseArgs({args, options, allowPositionals: true});
  if (!positionals.length) throw new Error(usage);
  const port = values.port ?? '0';
  if (!/^\d+$/.test(port) || Number(port) > 65535) {
    throw new Error('--port: expected an integer between 0 and 65535.');
  }
  const project = await loadOperatorProject(positionals, {sourceRoot: values['source-root']});
  if (command === 'check') return;

  const requested = path.resolve(project.root, values.out ?? 'operator-view');
  const parent = await fs.realpath(path.dirname(requested));
  const output = path.join(parent, path.basename(requested));
  if (!isInside(project.root, output)) throw new Error('--out: choose a new directory inside the project.');
  const exists = await fs.lstat(output).then(() => true, error => {
    if (error.code !== 'ENOENT') throw error;
    return false;
  });
  if (exists) throw new Error('--out: ' + output + ' already exists. Choose a new output directory.');
  const {buildOperatorProject} = await import('../observable/operator-project-build.mjs');
  await buildOperatorProject(project, output);
  console.log('Built ' + path.join(output, 'index.html'));
  if (command === 'preview') await preview(output, Number(port));
}

try { await main(); }
catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
