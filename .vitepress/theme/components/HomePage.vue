<script setup lang="ts">
import { chapters } from '../../catalog'
import { withBase } from 'vitepress'
const articleCount=chapters.reduce((sum,ch)=>sum+ch.pages.length,0)
function project(x:number, y:number) {
  const h = 0.44*x*x + 0.95*y*y
  return [270 + 63*x - 56*y, 248 + 25*x + 26*y - 25*h]
}
const axis = Array.from({length: 25}, (_,i) => i / 6 - 2)
const stripes = axis.map(y => axis.map(x => project(x,y)).join(' '))
const cross = axis.map(x => axis.map(y => project(x,y)).join(' '))
let x=-1.95, y=1.9, a=0, b=0
const path = Array.from({length: 24}, () => {
  const p = project(x,y)
  a=.58*a + .88*x
  b=.58*b + 1.9*y
  x-=.39*a
  y-=.39*b
  return p
})
</script>
<template>
  <main class="book">
    <div class="splash">
      <div class="intro">
        <div class="mono">LLM TRAINING DYNAMICS</div>
        <h1>大模型<br><em>训练动力学</em></h1>
        <p>从一次梯度更新出发，理解数十亿个参数如何一起学习。用数学推导、交互图和 PyTorch 实验读懂训练曲线。</p>
        <div class="actions">
          <a class="start" :href="withBase('/chapters/start/roadmap.html')">从第 0 章开始 <span>→</span></a>
          <a class="try" :href="withBase('/chapters/optimization/descent.html#experiment')">试试梯度下降</a>
        </div>
      </div>
      <figure class="terrain">
        <svg viewBox="0 0 540 350" role="img" aria-label="在一个二次损失曲面上，橙色的动量轨迹逐渐趋近谷底">
          <defs>
            <pattern id="dots" width="16" height="16" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="0.85" fill="currentColor" opacity=".24"/></pattern>
            <linearGradient id="tint" x2="0" y2="1"><stop stop-color="#8678ef" stop-opacity=".27"/><stop offset="1" stop-color="#9181ff" stop-opacity=".03"/></linearGradient>
          </defs>
          <rect x="6" y="6" width="528" height="338" fill="url(#dots)"/>
          <g stroke="currentColor" stroke-width="1.1" fill="none">
            <polygon :points="[stripes[0],cross[24],axis.slice().reverse().map(x=>project(x,2)).join(' '),axis.slice().reverse().map(y=>project(-2,y)).join(' ')].join(' ')" fill="url(#tint)" />
            <polyline v-for="(s,i) in [...stripes,...cross]" :key="i" :points="s" :opacity="i%5===0?.9:.53"/>
          </g>
          <polyline :points="path.join(' ')" fill="none" stroke="var(--warm)" stroke-width="3.4" stroke-linejoin="round" />
          <circle v-for="([u,v],i) in path.slice(0,10)" :key="i" :cx="u" :cy="v" :r="i===0?6:4" stroke="var(--vp-c-bg)" stroke-width="1.5" fill="var(--warm)"/>
          <circle cx="270" cy="248" r="5" fill="var(--vp-c-text-1)"/>
          <g fill="currentColor" font-size="15" font-family="monospace">
            <text x="21" :y="path[0][1]-14">θ₀</text>
            <text x="286" y="302">θ*</text>
            <text x="434" y="40">L(θ)</text>
          </g>
        </svg>
        <figcaption><i></i>带动量的梯度下降 · 二次损失曲面</figcaption>
      </figure>
    </div>
    <div class="contents">
      <h2>阅读路线</h2>
      <span class="mono">{{ chapters.length }} 章 &nbsp; / &nbsp; {{ articleCount }} 篇 &nbsp; / &nbsp; 1 个综合实验</span>
    </div>
    <section v-for="({title,dir,pages,desc}, i) in chapters" :key="dir" class="chapter">
      <div class="number">{{ String(i).padStart(2,'0') }}</div>
      <div><h3>{{ title }}</h3><p>{{ desc }}</p></div>
      <ul><li v-for="[slug,label] in pages" :key="slug"><a :href="withBase('/chapters/'+dir+'/'+slug+'.html')">{{ label }} <span>↗</span></a></li></ul>
    </section>
    <a class="last" :href="withBase('/lab.html')"><b>综合实验</b> 在 CPU 上训练一个微型语言模型 <span>→</span></a>
  </main>
</template>
