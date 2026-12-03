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
async function gestures(page){
  const view=async()=>((await page.locator('#extent').textContent()).match(/[\d.]+/g)||[]).map(Number);
  const chart=await page.locator('#chart').boundingBox();
  const mini=await page.locator('#overview').boundingBox();
  const drag=async(box,from,to,y)=>{
    await page.mouse.move(box.x+from*box.width,box.y+y);
    await page.mouse.down();await page.mouse.move(box.x+to*box.width,box.y+y,{steps:5});await page.mouse.up();
  };
  const record=await page.locator('#record').textContent();
  const [lo,hi]=await view(),fraction=.4;
  await page.mouse.move(chart.x+chart.width*fraction,chart.y+15);
  await page.mouse.wheel(0,-260);
  await page.waitForFunction(()=>document.querySelector('#window').value==='custom');
  const [zl,zh]=await view();
  assert.ok(zh-zl<hi-lo);
  assert.ok(Math.abs((lo+(hi-lo)*fraction)-(zl+(zh-zl)*fraction))<(hi-lo)/chart.width);
  await drag(chart,.5,.6,15);
  const [pl,ph]=await view();assert.ok(pl<zl&&ph<zh);
  const before=[pl,ph];
  const full=Number((await page.locator('#domain').innerText()).split(' ')[0]);
  await drag(mini,pl/full,pl/full+.025,3);
  const [ll,lh]=await view();assert.ok(ll>pl&&lh===ph);
  await drag(mini,lh/full,lh/full-.025,31);
  const [hl,hh]=await view();assert.ok(hl===ll&&hh<lh);
  const mid=(hl+hh)/2/full;
  await drag(mini,mid,mid+.025,17);
  const [ml,mh]=await view();assert.ok(ml>hl&&mh>hh);
  await page.selectOption('#gesture','range');
  await drag(chart,.25,.75,14);
  const range=await page.locator('#rangeLabel').textContent();assert.match(range,/选区/);
  await drag(chart,.75,.25,14);assert.equal(await page.locator('#rangeLabel').textContent(),range);
  assert.equal(await page.locator('#record').textContent(),record);
  return {initial:[lo,hi],zoom:[zl,zh],pan:before,left:[ll,lh],right:[hl,hh],body:[ml,mh],range};
}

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
    const group=page.locator('#lanes .group button').first();
    assert.match(await text('lanes'),/Barrier \(PIPE_ALL\)/);
    const rows=await page.locator('#lanes .track').count();
    await group.click();assert.ok(await page.locator('#lanes .track').count()<rows);
    await group.click();assert.equal(await page.locator('#lanes .track').count(),rows);
    await page.locator('#seek').fill('4');
    assert.match(await text('loop'),/scf.for L21/);
    const canvasImage=()=>chart.evaluate(c=>c.toDataURL());
    const pipeImage=await canvasImage();
    await page.selectOption('#color','loop');assert.notEqual(await canvasImage(),pipeImage);
    const interaction=await gestures(page);
    const stateBefore=await canvasImage();
    const broken=await page.evaluate(()=>{
      const copy=structuredClone(SAMPLES.tilelang);
      copy.timelines.find(t=>t.kind==='msprof').records.find(r=>r.index===4).raw['task_stop(us)']='1796298079625895.971';
      return JSON.stringify(copy);
    });
    await page.locator('#open').setInputFiles({name:'clock.json',mimeType:'application/json',buffer:Buffer.from(broken)});
    await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('raw stop disagrees'));
    assert.equal(await canvasImage(),stateBefore);
    assert.equal(await text('rangeLabel'),interaction.range);
    await page.click('#reset');assert.equal(await text('rangeLabel'),'');
    assert.match(await text('record'),/^#4 /);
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
    await page.selectOption('#window','all');
    await page.selectOption('#syncMode','none');const noLines=await canvasImage();
    await page.selectOption('#syncMode','all');assert.notEqual(await canvasImage(),noLines);
    for(const [from,to] of [[63,225],[69,229]]){
      const input=page.locator('#filter');
      await input.fill('awaiting');
      // The archive supplies the instant and lane. Derive the click independently of viewer geometry.
      const event=await page.evaluate(index=>{
        const t=SAMPLES.pto950.timelines.find(t=>t.kind==='npusim');
        const r=t.records.find(r=>r.index===index);
        return {lane:r.lane,time:r.start};
      },from);
      const label=page.locator('#lanes .track').filter({hasText:event.lane});
      await label.scrollIntoViewIfNeeded();
      const laneBox=await label.boundingBox(),plotBox=await chart.boundingBox();
      const full=parseFloat(await text('domain'));
      const x=plotBox.x+event.time/full*plotBox.width;
      await page.mouse.click(Math.round(x),laneBox.y+laneBox.height/2);
      assert.match(await text('record'),new RegExp('^#'+from+' '));
      if(await inspector.isHidden())await page.click('#details');
      await page.getByRole('button',{name:'flag-flow · #'+from+' → #'+to,exact:true}).click();
      assert.match(await text('record'),new RegExp('^#'+to+' '));
      await page.click('#close');
    }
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
    if(await inspector.isVisible())await page.click('#close');
    await page.selectOption('#timeline','npusim-0');
    assert.equal(await page.locator('#filter').inputValue(),'RV_VADD');
    assert.equal(await page.locator('#window').inputValue(),'all');
    assert.equal(await text('record'),before);
    observations.push({width,dpr,size,interaction,edges:[[63,225],[69,229]],network,errors});
    console.log('PASS',width,'DPR',dpr,JSON.stringify(size),'offline; #4 hit, drawer, UB, PTO L61');
    await context.close();
  }
}finally{await browser.close();writeFileSync(join(out,'pipeline-browser.json'),JSON.stringify(observations,null,2))}

