import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const output=resolve(process.env.OPV_QA_DIR || 'run/verification');
mkdirSync(output,{recursive:true});
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL || 'msedge'});
try {
 for(const width of [375,1440])for(const dpr of [1,2]){
   const context=await browser.newContext({viewport:{width,height:840},deviceScaleFactor:dpr,offline:true});
   const page=await context.newPage(),errors=[],network=[];
   page.on('pageerror',error=>errors.push(error.message));
   page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
   const get=id=>page.locator('#'+id).innerText();
   await page.goto(new URL('./index.html',import.meta.url).href);
   assert.match(await get('record'),/逻辑块 0/);
   assert.match(await page.locator('#timeline option:checked').innerText(),/逻辑块内/);
   assert.match(await get('source'),/memref<.*<gm>>/);
   assert.equal(await page.locator('#source gm').count(),0);
   const initial=await get('buffers');
   assert.match(initial,/入口值/);
   const seek=page.locator('#seek');
   for(const index of [57,103,6,0]){
     await seek.fill(String(index));
     assert.match(await get('record'),new RegExp('^#'+index+' '));
     assert.doesNotMatch(await get('buffers'),/undefined/);
   }
   assert.equal(await get('buffers'),initial);
   await page.selectOption('#timeline','msprof-6');
   assert.match(await get('record'),/^#4 · add/);
   const focus=await get('extent');
   await page.selectOption('#window','all');
   assert.notEqual(await get('extent'),focus);
   assert.match(await get('record'),/^#4 · add/);
   await page.click('#next');
   assert.match(await get('record'),/^#5 · PROFILING_DISABLE/);
   await page.selectOption('#window','focus');
   assert.equal(await get('extent'),focus);
   assert.match(await get('record'),/^#5 /);
   const chart=page.locator('#chart');
   await chart.scrollIntoViewIfNeeded();
   const box=await chart.boundingBox();
   await page.mouse.click(box.x+box.width/2,box.y+box.height/2);
   assert.match(await get('record'),/^#4 · add/);
   await page.selectOption('#sample','pto950');
   await page.selectOption('#timeline','npusim-0');
   assert.match(await get('record'),/^#61 .*核 0/);
   assert.match(await get('basis'),/阶段关联/);
   await page.fill('#filter','thread_name');
   assert.match(await get('record'),/^#1 · thread_name/);
   assert.match(await get('extent'),/无时间区间/);
   await page.fill('#filter','RV_VADD');
   await page.selectOption('#window','all');
   await page.click('#next');
   const snapshot=()=>page.evaluate(()=>({
     filter:document.querySelector('#filter').value,mode:document.querySelector('#window').value,
     record:document.querySelector('#record').textContent,chart:document.querySelector('#chart').toDataURL()
   }));
   const before=await snapshot();
   const filename=join(output,'picker-'+width+'-'+dpr+'.json');
   async function open(){
     const chooser=page.waitForEvent('filechooser');
     await page.locator('label.file').click();
     await (await chooser).setFiles(filename);
     await page.waitForFunction(()=>!document.querySelector('#open').value);
   }
   writeFileSync(filename,'{"broken"');
   await open();
   assert.ok(await get('error'));
   assert.deepEqual(await snapshot(),before);
   for(const name of ['triton','tilelang']){
     const source=fileURLToPath(new URL('./results/'+name+'.json',import.meta.url));
     writeFileSync(filename,readFileSync(source));
     await open();
     assert.equal(await get('error'),'');
     assert.equal(await get('title'),name==='triton'?'vector_add':'add');
     await page.click('#next');
     assert.match(await get('record'),/^#1 /);
   }
   await page.screenshot({path:join(output,'picker-'+width+'-'+dpr+'.png'),fullPage:true});
   assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
   console.log('PASS',width,'CSS px DPR',dpr,'focus/overview, mouse #4, metadata, source, atomic import and repeated native picker; zero HTTP and page errors');
   await context.close();
 }
} finally {await browser.close()}
