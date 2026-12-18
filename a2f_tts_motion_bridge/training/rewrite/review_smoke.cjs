// Run from the repository root on the machine serving the loopback review page.
// Usage: NODE_PATH=/path/to/node_modules node .../review_smoke.cjs http://127.0.0.1:18772/
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');
const url = process.argv[2] || 'http://127.0.0.1:18772/';
const results = [];
(async () => {
  const browser = await chromium.launch({headless:true});
  try {
    for (const [width,height] of [[1366,900],[390,844]]) {
      const page = await browser.newPage({viewport:{width,height}});
      const errors = [];
      page.on('pageerror',e=>errors.push(e.message));
      page.on('console',msg=>{if(msg.type()==='error' && !msg.text().includes('422'))errors.push(msg.text())});
      await page.goto(url);
      const id = name => page.locator('#'+name);
      const ready = async () => {
        await page.waitForFunction(()=>!document.getElementById('go').disabled && document.getElementById('status').textContent!=='正在生成…');
        console.log(width,await id('text').inputValue(),await id('route').textContent(),
                    await id('standard').textContent(),await id('status').textContent(),errors);
      };
      await ready();
      assert.equal(await id('play').isEnabled(),true);
      assert.equal(await page.locator('.channel').count(),13);
      assert.equal(await page.locator('.action').count(),2);
      assert.match(await id('frames').textContent(),/549 帧/);
      await id('play').click();
      const n = async ()=>Number((await id('frame').textContent()).match(/\d+/)[0]);
      const old = await n();
      await id('next').click();
      assert.equal(await n(),old+1);
      await id('prev').click();
      assert.equal(await n(),old);
      await id('speed').selectOption('.5');
      await id('neutral').check();
      await id('loop').uncheck();
      const span = await page.evaluate(()=>document.documentElement.scrollWidth);
      assert.ok(span<=width,'Horizontal overflow '+span);
      assert.equal(await id('approx').isChecked(),false);
      for(const [i,expected] of ['眨一下左眼','最大闭眼','鬼脸','生气脸','闭上左眼；同时睁大右眼；然后撇嘴','缓慢眨眼','眨眼；然后微笑',null,'皱眉'].entries()){
        await page.locator('#field button').nth(i).click();
        await ready();
        if(expected){
          assert.ok((await id('standard').textContent()).includes(expected));
          assert.equal(await id('play').isEnabled(),true);
          assert.ok(!(await page.locator('.action').first().textContent()).includes('undefined'));
        } else {
          assert.equal(await id('play').isEnabled(),false);
          assert.match(await id('status').textContent(),/鼓腮/);
        }
      }
      await id('approx').check();
      await page.locator('#field button').nth(7).click();
      await ready();
      assert.match(await id('route').textContent(),/近似/);
      assert.match(await id('status').textContent(),/省略/);
      assert.match(await id('standard').textContent(),/委屈/);
      await id('approx').uncheck();
      assert.equal(await id('play').isEnabled(),false);
      assert.equal(await page.locator('.action').count(),0);
      await page.locator('details summary').click();
      for(const [i,expected] of ['改写','改写','改写','改写','改写','直接','未生成','未生成'].entries()){
        await page.locator('#examples button').nth(i).click();
        await ready();
        assert.ok((await id('route').textContent()).includes(expected));
        assert.equal(await id('play').isEnabled(),i<6);
        if (i>=6) {
          assert.equal(await id('frame').textContent(),'无动作');
          assert.equal(await page.locator('.action').count(),0);
        }
      }
      await id('text').fill('先把眼睛闭起来两秒，然后笑一下');
      await id('text').press('Enter');
      await ready();
      assert.match(await id('frames').textContent(),/369 帧/);
      await page.waitForFunction(()=>document.querySelector('#frame').textContent.match(/\d+/)[0]>2);
      assert.equal(await id('play').textContent(),'暂停');
      assert.deepEqual(errors,[]);
      results.push({width,height,field:9,approximate:1,examples:8,channels:13,play:true,step:true,rejection:true,custom:true});
      await page.close();
    }
    console.log(JSON.stringify(results));
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
