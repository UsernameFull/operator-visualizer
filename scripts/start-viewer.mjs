import { fileURLToPath } from 'node:url';
import { createReadStream } from 'node:fs';
import { readFile, readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

const { values } = parseArgs({ options: {
  capture: { type: 'string' }, port: { type: 'string' }, help: { type: 'boolean' },
} });
if (values.help) {
  console.log('start-viewer.mjs [--capture PROFILE.json|STAGE_DIR|BATCH_DIR] [--port PORT]');
  process.exit(0);
}
const port = Number(values.port ?? 3000);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid --port');

async function captureFiles(input) {
  const target = path.resolve(input);
  if ((await stat(target)).isFile()) return [[path.parse(target).name, target]];
  const ownProfile = path.join(target, 'profile.json');
  if ((await stat(ownProfile).catch(() => null))?.isFile()) return [[path.basename(target), ownProfile]];
  const nested = path.join(target, 'capture');
  const stages = (await stat(nested).catch(() => null))?.isDirectory() ? nested : target;
  if (stages === nested && (await stat(path.join(nested, 'profile.json')).catch(() => null))?.isFile()) {
    return [[path.basename(target), path.join(nested, 'profile.json')]];
  }
  const entries = [];
  for (const dir of await readdir(stages, { withFileTypes: true })) {
    if (!dir.isDirectory()) continue;
    const profile = path.join(stages, dir.name, 'profile.json');
    if ((await stat(profile).catch(() => null))?.isFile()) entries.push([dir.name, profile]);
  }
  if (!entries.length) throw new Error(`No profile.json in ${stages} or its stage directories`);
  const manifest = path.join(target, 'stages.json');
  if ((await stat(manifest).catch(() => null))?.isFile()) {
    const order = new Map(JSON.parse(await readFile(manifest, 'utf8')).stages.map((s, i) => [s.id, i]));
    return entries.sort(([a], [b]) => (order.get(a) ?? Infinity) - (order.get(b) ?? Infinity));
  }
  return entries.sort(([a], [b]) => a.localeCompare(b));
}

const captures = values.capture ? await captureFiles(values.capture) : [];
const capturePlugin = {
  name: 'local-capture-preview',
  transformIndexHtml() {
    return [{ tag: 'meta', attrs: { name: 'capture-package', content: '/__captures/profile.json' } }];
  },
  configureServer(server) {
    server.middlewares.use('/__captures/profile.json', async (_req, res, next) => {
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      try {
        if (captures.length === 1) {
          const stream = createReadStream(captures[0][1]);
          stream.on('error', next);
          res.on('close', () => stream.destroy());
          stream.pipe(res);
          return;
        }
        // Older batch directories may only contain per-function profiles.
        const stages = await Promise.all(captures.map(async ([id, file]) => ({
          id, profile: JSON.parse((await readFile(file, 'utf8')).replace(/^\uFEFF/, '')),
        })));
        res.end(JSON.stringify({ label: path.basename(path.resolve(values.capture)), stages }));
      } catch (error) {
        next(error);
      }
    });
  },
};

const root = fileURLToPath(new URL('../', import.meta.url));
process.chdir(root);

try {
  import.meta.resolve('vite');
} catch (error) {
  if (error.code !== 'ERR_MODULE_NOT_FOUND') throw error;
  console.error(`Viewer dependencies are missing. Run "bun install --frozen-lockfile" or "npm install" in ${root}, then start the viewer again.`);
  process.exit(1);
}

const { createServer } = await import('vite');
const server = await createServer({
  root,
  plugins: captures.length ? [capturePlugin] : [],
  server: { host: '127.0.0.1', port, strictPort: !!values.port },
});

await server.listen();
server.printUrls();
