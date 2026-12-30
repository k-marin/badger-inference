#!/usr/bin/env node
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createHash } = require('node:crypto');
const assert = require('node:assert/strict');

const plans = ['Starter', 'Professional', 'Enterprise'];
const monthly = [10, 25, 50], yearly = [8, 20, 40];
const root = process.cwd();
const url = pathToFileURL(path.join(root, 'index.html')).href;
const hash = data => createHash('sha256').update(data).digest('hex');
const version = hash(fs.readFileSync(__filename));
const card = (p, i) => p.locator('article').filter({has: p.getByRole('heading', {name: plans[i], exact: true})});
const cta = (p, i) => card(p, i).getByRole('button');
const billing = (p, yearly) => p.locator('button:visible').filter({hasText: yearly ? /yearly/i : /monthly/i});
const theme = p => p.getByRole('button', {name: /theme|dark|light/i});
const modal = p => p.getByRole('dialog');
const amount = n => new RegExp('\\$\\s*' + n + '(?:\\.00)?(?![\\d.])');
const colors = p => p.evaluate(() => ['html','body','article'].map(s => {
  const style = getComputedStyle(document.querySelector(s));
  return [style.backgroundColor, style.color, style.backgroundImage];
}));
async function settle(p) {
  await p.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const finite = document.getAnimations().filter(a => a.effect?.getComputedTiming().endTime < Infinity);
    await Promise.race([Promise.allSettled(finite.map(a => a.finished)), new Promise(r => setTimeout(r, 1500))]);
  });
}
async function prices(p, annual) {
  await settle(p);
  for (const [i, n] of (annual ? yearly : monthly).entries()) {
    const text = await card(p,i).innerText();
    assert.match(text, amount(n), plans[i] + ' expected $' + n + ' monthly');
    if (annual) assert.match(text, amount(n*12), plans[i] + ' incorrect yearly total');
  }
  if (annual) assert.match(await p.locator('body').innerText(), /save\s*20\s*%/i);
}
async function selectPeriod(p, annual) {
  await billing(p,annual).click();
  await prices(p,annual);
}
async function layout(p, mobile) {
  const width = p.viewportSize().width;
  assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'horizontal overflow');
  const boxes = [];
  for (const i of plans.keys()) {
    const item = card(p,i);
    // Trial clicks may scroll. Compare document coordinates across all three cards.
    const box = await item.evaluate(e => {
      const {x,y,width,height} = e.getBoundingClientRect();
      return {x:x+scrollX,y:y+scrollY,width,height};
    });
    assert(box && box.x >= -1 && box.x+box.width <= width+1 && box.height > 0, plans[i]+' clipped');
    assert(await item.locator('li:visible').count() >= 5, plans[i]+' needs five features');
    assert(await item.evaluate(e => [...e.querySelectorAll('li,h1,h2,h3,h4,button')].every(t =>
      t.clientWidth > 0 && t.scrollWidth <= t.clientWidth+1 && parseFloat(getComputedStyle(t).fontSize)>=11)), plans[i]+' unreadable or clipped text');
    await cta(p,i).click({trial:true});
    if (mobile) assert(box.width >= width*0.65, plans[i]+' too narrow');
    boxes.push(box);
  }
  if (!mobile) {
    // Compare the overlapping vertical span, allowing a raised or enlarged featured card.
    const overlap = Math.min(...boxes.map(b=>b.y+b.height))-Math.max(...boxes.map(b=>b.y));
    assert(overlap >= Math.min(...boxes.map(b=>b.height))*0.5, 'desktop cards must share a row');
    boxes.sort((a,b)=>a.x-b.x);
    assert(boxes.slice(1).every((b,i)=>boxes[i].x+boxes[i].width <= b.x+1), 'desktop cards overlap');
    assert.match(await card(p,1).innerText(), /most\s+popular/i);
  }
}
async function openPlan(p,i,annual,keyboard=true) {
  const button = cta(p,i);
  if (keyboard) {
    await button.focus();
    await p.keyboard.press('Enter');
  } else await button.click();
  const dialog = modal(p);
  await dialog.waitFor({state:'visible'});
  await settle(p);
  const text = await dialog.innerText();
  assert.match(text, new RegExp(plans[i],'i'));
  assert.match(text, annual ? /yearly|annual/i : /monthly/i);
  assert.match(text, amount((annual ? yearly : monthly)[i]));
  assert(await dialog.evaluate(e=>e.contains(document.activeElement)), 'focus must enter the dialog');
}
async function closed(p,i) {
  await modal(p).waitFor({state:'hidden'});
  await settle(p);
  assert(await cta(p,i).evaluate(e=>document.activeElement===e), 'focus must return to the plan button');
}
const checks = [
  async function files(p) {
    assert.deepEqual(fs.readdirSync(root).sort(), ['index.html','script.js','styles.css']);
    for (const name of ['index.html','styles.css','script.js']) assert(fs.lstatSync(name).isFile(), name+' must be a file');
    const html = fs.readFileSync('index.html','utf8');
    const valid = await p.evaluate(source=>{
      const doc = new DOMParser().parseFromString(source,'text/html');
      return !!doc.querySelector('link[rel~="stylesheet"]:is([href="styles.css"],[href="./styles.css"])') &&
        !!doc.querySelector('script:is([src="script.js"],[src="./script.js"])') &&
        !doc.querySelector('style,[style],script:not([src]),base') &&
        ![...doc.querySelectorAll('*')].some(e=>[...e.attributes].some(a=>/^on/i.test(a.name)||/^javascript:/i.test(a.value.trim())));
    },html);
    assert(valid, 'use relative links, external CSS and external JS only');
  },
  async function desktop(p) { await layout(p,false); },
  async function billingPrices(p) { await selectPeriod(p,false); await selectPeriod(p,true); },
  async function persistence(p) {
    const stored = () => p.evaluate(() => JSON.stringify(localStorage));
    await selectPeriod(p,false);
    const initialState = await stored();
    await selectPeriod(p,true);
    const billingState = await stored();
    assert.notEqual(billingState,initialState,'billing did not update localStorage');
    assert.notEqual(billingState,'{}','save billing in localStorage');
    const before = await colors(p);
    await theme(p).click(); await settle(p);
    const after = await colors(p);
    assert.notEqual(await stored(),billingState,'save theme in localStorage');
    assert.notDeepEqual(before,after,'theme did not change');
    await p.reload(); await prices(p,true);
    assert.deepEqual(await colors(p),after,'theme failed to persist');
    await theme(p).click(); await settle(p);
    assert.deepEqual(await colors(p),before,'theme did not switch back');
  },
  async function dialogs(p) {
    for (const annual of [false,true]) {
      await billing(p,annual).click(); await settle(p);
      for (const i of plans.keys()) {
        await openPlan(p,i,annual);
        await p.keyboard.press('Escape');
        await closed(p,i);
      }
    }
    for (const name of [/^close/i,/^(cancel|go back)/i,/^confirm/i]) {
      await openPlan(p,1,true,false);
      const button = modal(p).getByRole('button',{name});
      if (!name.test('Confirm')) {
        await button.click();
        await closed(p,1);
      } else {
        const before = await modal(p).innerText();
        await button.click(); await settle(p);
        if (await modal(p).isVisible()) {
          assert.notEqual(await modal(p).innerText(),before,'confirmation had no effect');
          await p.keyboard.press('Escape');
          await modal(p).waitFor({state:'hidden'});
        }
      }
    }
  },
  async function mobile(p) {
    await layout(p,true);
    await theme(p).click({trial:true});
    await selectPeriod(p,false); await selectPeriod(p,true);
    await openPlan(p,1,true,false);
    await modal(p).getByRole('button',{name:/close/i}).click();
    await closed(p,1);
  }
];

async function run(browser,id) {
  const context = await browser.newContext({viewport:id===6?{width:390,height:844}:{width:1440,height:900},
    offline:true,serviceWorkers:'block',colorScheme:'light',locale:'en-US',timezoneId:'UTC'});
  try {
    const errors = [];
    await context.route('**/*',route=>route.request().url().startsWith('file:') ? route.continue() : route.abort());
    const page = await context.newPage();
    page.setDefaultTimeout(3500);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('requestfailed',r=>errors.push('failed load '+r.url().slice(0,120)));
    await page.goto(url);
    await settle(page);
    await checks[id-1](page);
    assert(!errors.length,errors.join(', '));
  } finally { await context.close(); }
}

async function main() {
  const arg = process.argv[2];
  const {chromium} = require('playwright');
  const browser = await chromium.launch({headless:true});
  try {
    const versions = {verifier:version,playwright:require('playwright/package.json').version,chromium:browser.version()};
    console.log(JSON.stringify(versions));
    if (arg==='--preflight') return;
    assert(path.basename(root)==='pricing-page','Run from a fresh pricing-page folder');
    const stat = fs.statSync(root);
    const key = hash(JSON.stringify([root,stat.ino,stat.birthtimeMs]));
    const dir = path.join(require('node:os').homedir(),'.badger','benchmarks','pricing',key);
    fs.mkdirSync(dir,{recursive:true,mode:0o700});
    const history = fs.readdirSync(dir).filter(f=>/^round-\d+\.json$/.test(f));
    const round = history.length;
    let ids = [1,2,3,4,5,6];
    if (round) {
      const prev = JSON.parse(fs.readFileSync(path.join(dir,'round-'+(round-1)+'.json')));
      assert.deepEqual(prev.versions,versions,'verifier or browser changed');
      assert(prev.failed.length && round<=2,'benchmark complete, use a new workspace');
      assert(arg==='--retry','use --retry for failed checks');
      ids=prev.failed;
    } else assert(!arg,'start the suite without flags');
    const report = {versions,root,round,started:new Date(),failed:[],results:[]};
    for (const id of ids) {
      let error;
      try { await run(browser,id); }
      catch(e) { error=e.message.slice(0,500); report.failed.push(id); }
      report.results.push({id,name:checks[id-1].name,error});
      console.log(id,checks[id-1].name,error?'FAIL '+error:'PASS');
    }
    report.finished=new Date();
    report.result=report.failed.length?'FAIL':'PASS';
    fs.writeFileSync(path.join(dir,'round-'+round+'.json'),JSON.stringify(report,null,2),{flag:'wx'});
    console.log(report.result,'retries',round,'report',dir);
    if(report.failed.length) process.exitCode=1;
  } finally { await browser.close(); }
}
main().catch(e=>{ console.error('BLOCKED',e.message); process.exitCode=2; });
