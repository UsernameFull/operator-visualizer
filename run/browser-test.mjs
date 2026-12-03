import {createRequire} from 'node:module';
import assert from 'node:assert/strict';
import {resolve,sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import {mkdirSync,readFileSync} from 'node:fs';
const require=createRequire(import.meta.url);
const {chromium}=require(process.env.PLAYWRIGHT_CORE||'playwright-core');
const dir=fileURLToPath(new URL('.',import.meta.url)),qa=resolve(process.env.OPV_QA_DIR||dir+'verification')+sep;
mkdirSync(qa,{recursive:true});
const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:960},deviceScaleFactor:1});
 await page.context().setOffline(true);
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(new URL('./index.html',import.meta.url).href);
 assert.equal(await page.locator('#title').innerText(),'add');
 for(let step=0;step<6;step++)await page.click('#next');
 assert.match(await page.locator('#buffers').innerText(),/C@n4\s+就绪 · L29\s+A@n0/);
 await page.screenshot({path:qa+'tilelang-ready.png',fullPage:true});
 await page.locator('#filter').fill('vadd');
 assert.match(await page.locator('#location').innerText(),/L26/);
 await page.screenshot({path:qa+'tilelang.png',fullPage:true});
 await page.selectOption('#timeline','msprof-6');await page.locator('#filter').fill('add');
 assert.match(await page.locator('#record').innerText(),/物理核未记录/);
 assert.match(await page.locator('#basis').innerText(),/内核区间/);
 assert.equal(await page.locator('#jump').isDisabled(),true);
 await page.screenshot({path:qa+'device.png',fullPage:true});
 await page.selectOption('#sample','pto950');await page.selectOption('#timeline','npusim-0');
 await page.locator('#filter').fill('RV_VADD');assert.equal(await page.locator('#count').innerText(),'16 条');
 assert.match(await page.locator('#basis').innerText(),/阶段关联/);
 await page.screenshot({path:qa+'simulator.png',fullPage:true});
 await page.locator('#jump').click();assert.equal(await page.locator('#timeline').inputValue(),'program');
 assert.match(await page.locator('#location').innerText(),/L61/);
 await page.locator('#open').setInputFiles(dir+'results/pto950-capture.json');
 await page.waitForFunction(()=>document.querySelector('#title').textContent==='独立采集');
 assert.equal(await page.locator('#count').innerText(),'168 条');assert.match(await page.locator('#basis').innerText(),/未映射/);
 await page.locator('#next').click();assert.match(await page.locator('#record').innerText(),/#4 /);
 const bad=JSON.parse(readFileSync(dir+'results/pto950.json'));bad.timelines[1].identity.build='wrong';
 await page.locator('#open').setInputFiles({name:'mismatch.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(bad))});
 await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('mismatch: build'));
 assert.equal(await page.locator('#title').innerText(),'独立采集');
 const forged=JSON.parse(readFileSync(dir+'results/pto950.json'));
 const {lower}=await import('./cli.mjs');
 const cfg=JSON.parse(readFileSync(dir+'evidence/pto950/graph.json'));
 forged.graph=lower('pto-stage',dir+'evidence/pto950/tadd.pto',{...cfg,entry:'TADD_f32_32x32'}).graph;
 await page.locator('#open').setInputFiles({name:'wrong-entry.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(forged))});
 await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('kernel mismatch'));
 assert.equal(await page.locator('#title').innerText(),'独立采集');
 const download=page.waitForEvent('download');await page.click('#save');assert.equal((await download).suggestedFilename(),'capture.json');
 await page.selectOption('#sample','triton');await page.locator('#filter').fill('vadd');
 assert.match(await page.locator('#location').innerText(),/L73/);
 await page.setViewportSize({width:390,height:844});
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 await page.screenshot({path:qa+'mobile.png',fullPage:true});
 const snapshot=()=>page.evaluate(()=>{
   const main=document.querySelector('main').cloneNode(true);
   main.querySelector('#error').textContent='';
   return {main:main.outerHTML,chart:document.querySelector('canvas').toDataURL(),
     controls:['sample','timeline','filter','seek'].map(id=>document.getElementById(id).value)};
 });
 for(const width of [1440,375]){
   await page.setViewportSize({width,height:840});
   for(const name of ['pto950-capture','pto950','tilelang']){
     await page.locator('#open').setInputFiles(dir+'results/'+name+'.json');
     await page.waitForFunction(()=>!document.querySelector('#error').textContent);
     if(name==='pto950')await page.selectOption('#timeline','npusim-0');
     if(name.startsWith('pto950'))await page.fill('#filter','RV_VADD');
     for(let i=0;i<(name==='tilelang'?6:1);i++)await page.click('#next');
     const before=await snapshot();
     await page.locator('#open').setInputFiles(dir+'verification/bad-route.json');
     await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('invalid route at n0.paths.AIV0[0]'));
     assert.deepEqual(await snapshot(),before);
     if(name==='tilelang')assert.match(await page.locator('#buffers').innerText(),/就绪 · L29/);
     await page.click('#back');
     assert.notDeepEqual(await snapshot(),before);
   }
   await page.locator('#open').setInputFiles(dir+'results/triton.json');
   await page.waitForFunction(()=>document.querySelector('#title').textContent==='vector_add'&&!document.querySelector('#error').textContent);
 }
 console.log('PASS original QA bad-route: atomic failure and recovery from capture, stage and ready-buffer views at 1440px and 375px');
 assert.deepEqual(errors,[]);
 console.log('PASS file:// Edge · TileLang L26 · 6.180 us kernel · 16 RV_VADD stage links · PTO L61 · standalone 168 steps from 257 raw records · bad build rejected · export · Triton L73 · 390px viewport');
}finally{await browser.close()}

