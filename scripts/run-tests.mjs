import {spawnSync} from 'node:child_process';
import {readdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

const directory = new URL('../test/', import.meta.url);
const tests = readdirSync(directory)
  .filter(name => name.endsWith('.test.mjs'))
  .sort()
  .map(name => fileURLToPath(new URL(encodeURIComponent(name), directory)));
const result = spawnSync(process.execPath, ['--test', ...tests], {stdio: 'inherit'});
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
