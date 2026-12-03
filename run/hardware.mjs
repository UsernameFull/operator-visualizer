import {readFileSync,readdirSync} from 'node:fs';

const directory=new URL('../hardware/',import.meta.url);
export const HARDWARE=Object.create(null);
for(const file of readdirSync(directory).filter(name=>name.endsWith('.json'))){
  const chip=JSON.parse(readFileSync(new URL(file,directory),'utf8'));
  HARDWARE[chip.id]=chip;
}
