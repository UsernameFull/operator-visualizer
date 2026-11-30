import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {catalogModule, workspaceModule} from './catalog.mjs';
import config from './observablehq.config.js';

const source = fileURLToPath(new URL('./src/', import.meta.url));

export async function buildOperatorProject(project, output) {
  const directory = await fs.mkdtemp(path.join(project.root, '.operator-build-'));
  try {
    const root = path.join(directory, 'src');
    const staging = path.join(directory, 'dist');
    const generated = path.join(root, '_generated');
    await fs.mkdir(generated, {recursive: true});
    const pages = ['index.md', 'third-party-notices.md', 'components'];
    const styles = (await fs.readdir(source)).filter(file => file.endsWith('.css'));
    for (const file of [...pages, ...styles]) await fs.cp(path.join(source, file), path.join(root, file), {recursive: true});

    const attachments = {};
    async function register(kind, id, bytes) {
      const name = kind + '/' + id + '.json';
      await fs.mkdir(path.join(generated, kind), {recursive: true});
      await fs.writeFile(path.join(generated, name), bytes);
      attachments[kind + '/' + id] = './' + name;
    }
    for (const [id, {bytes}] of project.hardware) await register('hardware', id, bytes);
    for (const [id, {spec}] of project.plans) await register('executions', id, JSON.stringify(spec) + '\n');
    await fs.writeFile(path.join(generated, 'execution-catalog.js'),
      catalogModule(project.operatorGroups, attachments));
    await fs.writeFile(path.join(generated, 'workspace-settings.js'), workspaceModule({title: project.title}));

    // The framework version is locked by observable/package-lock.json.
    process.env.OBSERVABLE_TELEMETRY_DISABLE = 'true';
    const [{build}, {normalizeConfig}] = await Promise.all([
      import('@observablehq/framework/dist/build.js'),
      import('@observablehq/framework/dist/config.js')
    ]).catch(error => {
      if (error.code === 'ERR_MODULE_NOT_FOUND') throw new Error('Install dependencies with npm --prefix observable ci in the engine checkout.', {cause: error});
      throw error;
    });
    await build({config: normalizeConfig({
      ...config,
      root: root.split(path.sep).join('/'),
      output: staging,
      globalStylesheets: [],
      head: '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'; script-src \'self\' \'unsafe-inline\'; style-src \'self\' \'unsafe-inline\'; img-src \'self\' data:; connect-src \'self\'; object-src \'none\'; base-uri \'none\'">',
      pages: []
    })});
    await fs.writeFile(path.join(staging, '.nojekyll'), '');
    await fs.rename(staging, output);
  } finally {
    await fs.rm(directory, {recursive: true, force: true});
  }
}
