import assert from 'node:assert/strict'
import {readFileSync, readdirSync, statSync} from 'node:fs'
import {chromium} from 'playwright-core'
import {preview} from 'vite'

import { base, dist, homeFile, pages, shared, remoteOrigin } from '../deploy/site.mjs'
const files = readdirSync(dist, {recursive:true}).filter(f=>f.endsWith('.html') && f!=='404.html')
const articles = readdirSync('chapters',{recursive:true}).filter(f=>f.endsWith('.md')).map(f=>'chapters/'+f.slice(0,-3)+'.html')
assert.deepEqual(files.sort(),[homeFile,'guide.html','lab.html',...articles].sort(),'Build the site first')
const direct = (pages || shared) && process.argv.includes('--remote')
const target = direct ? remoteOrigin : process.env.SITE_ORIGIN && new URL(process.env.SITE_ORIGIN).origin
const server = target ? null : await preview({base,configFile:false, build:{outDir:dist},preview:{host:'127.0.0.1',port:0,open:false}})
const origin = target || 'http://127.0.0.1:' + server.httpServer.address().port
const root = origin + base
const home = root + (shared ? homeFile : '')
let browser
try {
  browser = await chromium.launch(process.env.CHROME_PATH
    ? {executablePath:process.env.CHROME_PATH} : {channel:'chrome'})
  const page = await browser.newPage({viewport:{width:1360,height:900}})
  page.setDefaultTimeout(target ? 30000 : 5000)
  // An SSR range input can be visible before its async Vue component loads.
  // Observe real event registration, so slow connections need no fixed sleeps.
  await page.addInitScript(() => {
    const listen = EventTarget.prototype.addEventListener
    const ready = new WeakSet()
    window.isLabReady = () => ready.has(document.querySelector('section.lab input[type="range"]'))
    EventTarget.prototype.addEventListener = function(type, ...args) {
      const result = listen.call(this, type, ...args)
      if (type === 'input' && this instanceof HTMLInputElement) ready.add(this)
      return result
    }
  })
  if (direct) {
    const assets = readdirSync(dist,{recursive:true}).filter(p =>
      !p.split('/').some(part=>part.startsWith('.')) && statSync(dist+'/'+p).isFile())
    // A fresh request with no local cache or redirects must return the published bytes.
    const queue = assets.slice()
    await Promise.all(Array.from({length:4}, async () => {
      while (queue.length) {
        const file = queue.pop()
        const res = await page.request.get(root+file,{maxRedirects:0,timeout:20000})
        try {
          assert.equal(res.status(),200,file)
          assert.ok((await res.body()).equals(readFileSync(dist+'/'+file)), 'Remote content differs: '+file)
        } finally {
          await res.dispose()
        }
      }
    }))
    console.log('✓', assets.length, 'files match the published site')
  }
  const errors = []
  page.on('pageerror', e=>errors.push(String(e)))
  page.on('console', m=>{if(['error','warning'].includes(m.type()))errors.push(m.text().slice(0,250))})
  page.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())})
  page.on('request',r=>{if(/^https?:/.test(r.url()) && !r.url().startsWith(root))errors.push('external '+r.url())})
  const diagrams=[], links=new Set(), anchors=new Map()
  let formulas=0, snippets=0, widgets=0
  for(const file of files) {
    const url=file===homeFile ? home : root+file
    const html = readFileSync(dist+'/'+file,'utf8')
    const source = readFileSync(file===homeFile ? 'index.md' : file.replace(/\.html$/,'.md'),'utf8')
    const graphs = [...source.matchAll(/```mermaid\n([\s\S]*?)```/g)].map(m=>m[1])
    diagrams.push(...graphs)
    const expected = (source.match(/^\$\$$/gm)||[]).length/2 + source.split('\n')
      .filter(l=>!l.startsWith('$$')).reduce((n,l)=>n+(l.match(/\$/g)||[]).length/2,0)
    const count = (html.match(/<mjx-container /g)||[]).length
    assert.equal(count,expected,'formula count: '+file)
    assert.doesNotMatch(html, /data-mjx-error|<merror|data-mml-node="merror"|<mtext[^>]*mathcolor="red"/)
    assert.equal((html.match(/<figure class="flowchart/g)||[]).length,graphs.length)
    const examples = (html.match(/class="language-py /g)||[]).length
    assert.equal(examples,(source.match(/^<<< @\/examples\//gm)||[]).length)
    assert.equal((html.match(/<section class="lab"/g)||[]).length,(source.match(/<\w+Lab \/>/g)||[]).length)
    formulas+=count
    snippets+=examples
    await page.goto(url,{waitUntil:'load'})
    await page.locator('main h1').first().waitFor()
    await page.waitForFunction(()=>document.querySelector('#app')?.__vue_app__ != null)
    if (html.includes('<section class="lab"')) await page.waitForFunction(()=>window.isLabReady())
    await page.evaluate(()=>document.fonts.ready)
    assert.equal(page.url(),url,'Address must be usable after refresh')
    const data=await page.evaluate(()=>({
      ids:[...document.querySelectorAll('[id]')].map(n=>n.id),
      refs:[...document.links].map(a=>a.href),
      code:[...document.querySelectorAll('main .language-py code')].map(n=>n.textContent.trim()),
      figures:document.querySelectorAll('figure.flowchart svg').length,
      broken:[...document.querySelectorAll('main mjx-container svg')].filter(n=>n.getBoundingClientRect().width===0).length,
      raw:document.querySelector('main').innerText.includes('$')
    }))
    anchors.set(new URL(url).pathname,new Set(data.ids))
    for(const l of data.refs) if(l.startsWith(origin))links.add(l)
    assert.equal(data.figures, graphs.length)
    assert.equal(data.broken,0,file)
    assert(!data.raw,file)
    for(const [i,m] of [...source.matchAll(/^<<< @\/(examples\/.+\.py)$/gm)].entries())
      assert.equal(data.code[i],readFileSync(m[1],'utf8').trim(),file+' snippet '+m[1])
    for(const width of [1360,390,320]){
      await page.setViewportSize({width,height:844})
      const issue=await page.evaluate(()=>{
        const doc = document.documentElement
        const clips = [...document.querySelectorAll('main p mjx-container:not([display]) svg,main li mjx-container:not([display]) svg')]
          .filter(s=>s.getBoundingClientRect().right>innerWidth+1)
          .map(s=>s.parentElement.textContent.slice(0,70))
        return {overflow:doc.scrollWidth-innerWidth, clips}
      })
      if(issue.overflow>1 || issue.clips.length)errors.push([file,width,issue])
    }
    await page.setViewportSize({width:1360,height:900})
    const lab=page.locator('section.lab')
    if(await lab.count()){
      widgets++
      const before=await lab.innerText()
      const slider=lab.locator('input[type="range"]').first()
      await slider.press('End')
      assert.notEqual(await lab.innerText(),before,file)
      const read=()=>lab.locator('.readings').innerText()
      const value=async (n,v)=>lab.locator('input[type=range]').nth(n).evaluate((el,v)=>{
        el.value=v
        el.dispatchEvent(new Event('input',{bubbles:true}))
      },String(v))
      const readings=async()=>lab.locator('.readings strong').allTextContents()
      if(file.endsWith('mixture.html')){
        assert.deepEqual(await readings(),['0.000','0.000','0.000'])
        await lab.getByText('偏向 A').click()
        assert.deepEqual((await readings()).slice(0,2),['0.850','-0.350'])
        await lab.getByText('同时改善').click()
        assert.deepEqual(await readings(),['0.250','0.250','0.500'])
      }
      if(file.endsWith('edge.html')){
        await lab.getByText('第 11 步',{exact:true}).click()
        assert.deepEqual(await readings(),['4.195','3.597'])
        assert.match(await read(),/4.105e-1/)
        await value(1,20)
        assert.match(await read(),/1.647e-8/)
        await lab.getByText('小步长对照').click()
        assert.match(await read(),/6.250e-5/)
      }
      if(file.endsWith('dpo.html')){
        await lab.getByText('参考策略',{exact:true}).click()
        assert.deepEqual(await readings(),['0.6931','-0.2500'])
        await lab.getByText('文中例子').click()
        assert.deepEqual(await readings(),['0.5108','-0.2000'])
        await lab.getByText('偏好排反').click()
        assert.deepEqual(await readings(),['1.3133','-0.3655'])
      }
      if(file.endsWith('scaling.html')){
        assert.match(await lab.locator('svg text').first().textContent(),/最优 0\.318/)
        for(const [a,b,k,s] of [[.34,.28,10,.5],[.1,.6,100,.1],[.6,.1,2,.9],[.2,.2,5,.5]]){
          for(const [i,v] of [a,b,k,s].entries())await value(i,v)
          const loss=x=>b*k**(-a*x)+a*k**(-b*(1-x))
          const grid=Array.from({length:10001},(_,i)=>loss(i/10000))
          const min=Math.min(...grid)
          assert.equal(await lab.locator('svg text').first().textContent(),'最优 '+(grid.indexOf(min)/10000).toFixed(3))
          const gap=parseFloat(await lab.locator('.readings strong').innerText())
          assert(gap>=0 && Math.abs(gap-100*(loss(s)/min-1))<.001)
          await lab.getByText('采用最优分配').click()
          assert.equal(await lab.locator('.readings strong').innerText(),'0.000%')
        }
      }
      if(file.endsWith('attention.html')){
        assert.match(await read(),/1\.02 \/ 5/)
        await slider.press('Home')
        assert.match(await read(),/1\.609 nat/)
        assert.match(await read(),/5\.00 \/ 5/)
        assert.equal(await lab.locator('svg rect').count(),15)
        for(const scale of [0,.1,1,5,12]){
          await value(0,scale)
          const cells=await lab.locator('svg rect').evaluateAll(rs=>rs.map(r=>[
            Number(r.getAttribute('opacity')), parseFloat(r.nextElementSibling.textContent)/100]))
          for(const [opacity,p] of cells)assert(Math.abs(opacity-(.07+.93*p))<.0005)
        }
      }
      if(file.endsWith('signal.html')){
        assert.match(await read(),new RegExp((1.1**48).toPrecision(4)))
        await lab.getByText('回到临界值').click()
        assert.equal(await lab.locator('strong').first().innerText(),'1.000')
      }
      if(file.endsWith('descent.html')){
        await value(0,.25);await value(1,0);await value(2,60)
        assert.match(await read(),/临界振荡/)
        assert.equal(await lab.locator('.readings strong').innerText(),(1.55**2*4).toExponential(3))
        await lab.getByText('震荡发散',{exact:true}).click()
        assert.match(await lab.locator('.readings').innerText(),/发散/)
        await lab.getByText('加入动量').click()
        assert.match(await lab.locator('.readings').innerText(),/收敛/)
        await lab.getByText('回到起点').click()
        await lab.getByText('单步 +1').click()
        await lab.getByText('播放').click()
        await page.waitForFunction(()=>+document.querySelectorAll('.lab input')[2].value>=3)
        await lab.getByText('暂停').click()
      }
      if(file.endsWith('grokking.html')){
        await lab.getByText('种子 123').click()
        assert.match(await lab.innerText(),/99.6%/)
        await lab.getByText('交叉熵').click()
        assert.match(await lab.innerText(),/0.1437/)
      }
    }
  }
  for(const ref of links) {
    const url=new URL(ref)
    const ids=anchors.get(url.pathname)
    if(!ids || (url.hash && !ids.has(decodeURIComponent(url.hash.slice(1))))) errors.push('broken link '+ref)
  }
  await page.goto(home)
  await page.waitForFunction(()=>document.querySelector('#app')?.__vue_app__ != null)
  assert.deepEqual((await page.locator('.chapter li a').evaluateAll((aa,base)=>aa.map(a=>new URL(a.href).pathname.slice(base.length)),base)).sort(),articles.sort())
  assert.equal(await page.locator('.chapter').count(),8)
  assert.match(await page.locator('.contents').innerText(),/25 篇/)
  await page.locator('.VPSwitchAppearance:visible').first().click()
  await page.waitForSelector('html.dark')
  await page.locator('.DocSearch-Button:visible').first().click()
  const input=page.locator('#localsearch-input')
  for(const [term,slug] of [['梯度下降','descent'],['AdamW','adam'],['熵坍缩','attention'],['Grokking','grokking'],['混合精度','precision'],['梯度累积','tokens'],['稳定性边缘','edge'],['神经切线核','kernel'],['LoRA','lora'],['DPO','dpo']]){
    await input.fill(term)
    await page.locator('.results .result[href*="/'+slug+'.html"]').first().waitFor({state:'attached'})
  }
  if (shared || pages) {
    await page.locator('.results .result[href*="/dpo.html"]').first().click()
    await page.waitForURL(url=>url.pathname===base+'chapters/posttraining/dpo.html')
    await page.waitForFunction(()=>window.isLabReady())
    await page.locator('.VPNavBarTitle a.title').click()
    await page.waitForURL(home)
  } else {
    await page.keyboard.press('Escape')
  }
  await page.locator('a.try').click()
  await page.locator('#experiment').waitFor()
  await page.waitForFunction(()=>window.isLabReady())
  await page.locator('section.lab input').first().press('Home')
  await page.locator('section.lab').getByText('0.01',{exact:true}).first().waitFor()
  // Deep links and homepage reloads must preserve the deployment prefix.
  if (shared || pages) {
    assert.equal(page.url(),root+'chapters/optimization/descent.html#experiment')
    await page.reload()
    await page.waitForFunction(()=>window.isLabReady())
    await page.locator('.VPNavBarTitle a.title').click()
    await page.waitForURL(home)
    await page.locator('.chapter').first().waitFor()
    await page.reload()
    await page.waitForFunction(()=>document.querySelector('#app')?.__vue_app__ != null)
    assert.equal(page.url(),home)
  }
  assert.equal(widgets,8)
  assert.equal(snippets,readdirSync('examples').filter(f=>f.endsWith('.py')).length)
  assert.equal(diagrams.length,10)
  // Independently validate the source fences using the official Mermaid parser.
  const parser=await browser.newPage()
  await parser.addScriptTag({path:'node_modules/mermaid/dist/mermaid.min.js'})
  await parser.evaluate(async sources=>{
    window.mermaid.initialize({startOnLoad:false,securityLevel:'strict'})
    for(const src of sources) await window.mermaid.parse(src)
  },diagrams)
  console.log({pages:files.length,formulas,diagrams:diagrams.length,widgets,snippets,links:links.size})
  assert.deepEqual(errors,[])
  console.log('✓ SSR, formula output, Mermaid, snippets, links, offline assets, responsive layout, search and interactions')
} finally {
  await browser?.close()
  if (server) await new Promise(resolve=>server.httpServer.close(resolve))
}
