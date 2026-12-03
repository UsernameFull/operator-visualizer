import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_CORE||'playwright-core');
const out=resolve(process.env.OPV_QA_DIR||'run/verification');
mkdirSync(out,{recursive:true});
const url=pathToFileURL(resolve(process.env.OPV_HTML_OUTPUT||'run/index.html')).href;
const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge'});
const observations=[];
try{
  for(const width of [1440,375])for(const dpr of [1,2]){
    const context=await browser.newContext({viewport:{width,height:840},deviceScaleFactor:dpr,colorScheme:'light',offline:true});
    const page=await context.newPage(),network=[],errors=[];
    page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url);
    const text=id=>page.locator('#'+id).textContent();
    await page.selectOption('#timeline','msprof-6');
    assert.match(await text('record'),/^#4 · add/);
    assert.match(await text('raw'),/6\.180/);
    assert.match(await text('raw'),/1796298079625889\.790/);
    assert.match(await text('domain'),/36044701/);
    const chart=page.locator('#chart');
    const box=await chart.boundingBox();
    assert.ok(box.width>200);
    await page.click('#next');
    await chart.click({position:{x:box.width/2,y:box.height/2}});
    assert.match(await text('record'),/^#4 · add/);
    const inspector=page.locator('#inspector');
    if(await inspector.isHidden())await page.click('#details');
    assert.ok(await inspector.isVisible());
    await page.click('#close');
    assert.match(await text('record'),/^#4 · add/);
    await page.selectOption('#sample','triton');
    await page.fill('#filter','vadd');
    assert.match(await text('location'),/L73/);
    assert.match(await text('buffers'),/UB/i);
    await page.selectOption('#sample','pto950');
    await page.selectOption('#timeline','npusim-0');
    assert.match(await text('record'),/^#61 .*核 0/);
    await page.screenshot({path:join(out,'candidate-'+width+'-dpr'+dpr+'.png')});
    const size=await chart.evaluate(e=>({css:e.clientWidth,pixels:e.width,overflow:document.documentElement.scrollWidth>innerWidth}));
    assert.ok(Math.abs(size.css*dpr-size.pixels)<=1);
    assert.equal(size.overflow,false);
    await page.fill('#filter','RV_VADD');
    assert.equal(await text('count'),'16 条');
    if(await inspector.isHidden())await page.click('#details');
    const before=await text('record');
    const bad=await page.evaluate(()=>{
      const copy=structuredClone(SAMPLES.pto950);
      copy.timelines.find(t=>t.kind==='npusim').records[61].raw.args.pc=Number.MAX_SAFE_INTEGER+1;
      return JSON.stringify(copy);
    });
    await page.locator('#open').setInputFiles({name:'unsafe.json',mimeType:'application/json',buffer:Buffer.from(bad)});
    await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('unsafe numeric PC'));
    assert.equal(await text('record'),before);
    assert.equal(await page.locator('#filter').inputValue(),'RV_VADD');
    await page.click('#jump');
    assert.match(await text('location'),/L61/);
    assert.deepEqual(network,[]);assert.deepEqual(errors,[]);
    observations.push({width,dpr,size,network,errors});
    console.log('PASS',width,'DPR',dpr,JSON.stringify(size),'offline; #4 hit, drawer, UB, PTO L61');
    await context.close();
  }
}finally{await browser.close();writeFileSync(join(out,'pipeline-browser.json'),JSON.stringify(observations,null,2))}

