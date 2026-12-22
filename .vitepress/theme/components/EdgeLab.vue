<script setup lang="ts">
import {computed, ref} from 'vue'
const eta=ref(.5), step=ref(11)
const states=computed(()=>{
  let x=.01,y=2
  return Array.from({length:21},()=>{
    const a=1+y*y, d=x*x
    const result={axis:a,top:(a+d+Math.hypot(a-d,4*x*y))/2,loss:a*d/2}
    const nextX=x*(1-eta.value*a)
    y*=1-eta.value*d
    x=nextX
    return result
  })
})
const current=computed(()=>states.value[step.value])
const limit=computed(()=>2/eta.value)
const x=(i:number)=>41+23*i
const y=(v:number)=>206-16*v
const points=(key:'axis'|'top')=>states.value.map((s,i)=>[x(i),y(s[key])].join(',')).join(' ')
const peak=computed(()=>Math.max(...states.value.map(s=>s.loss)))
const ly=(v:number)=>344-v/peak.value*80
</script>
<template>
  <section class="lab" aria-label="随训练轨迹变化的曲率与损失">
    <span class="labtag">06 / 同一步的方向曲率、最大特征值和损失</span>
    <div class="knobs">
      <label>学习率 η <b>{{eta.toFixed(2)}}</b><input type="range" min=".2" max=".6" step=".01" v-model.number="eta"></label>
      <label>读取第 {{step}} 步<input type="range" min="0" max="20" v-model.number="step"></label>
    </div>
    <svg viewBox="0 0 530 380" class="plot" role="img" aria-label="上图比较两种曲率与临界线，下图为同一步的损失">
      <g v-for="v in [0,2,4,6,8,10]" :key="v">
        <path :d="'M41 '+y(v)+'H501'" stroke="currentColor" opacity=".17"/>
        <text x="30" :y="y(v)+5" text-anchor="end">{{v}}</text>
      </g>
      <text x="41" y="20" fill="var(--vp-c-brand-1)">最大特征值</text>
      <text x="205" y="20" fill="var(--warm)">x 方向曲率</text>
      <text x="501" y="20" text-anchor="end">虚线 2/η</text>
      <path :d="'M41 '+y(limit)+'H501'" stroke="currentColor" stroke-width="1.6" stroke-dasharray="6 5"/>
      <polyline :points="points('top')" stroke="var(--vp-c-brand-1)" stroke-width="3.5" fill="none"/>
      <polyline :points="points('axis')" stroke="var(--warm)" stroke-width="2" fill="none"/>
      <text x="41" y="243">损失 · 峰值 {{peak.toPrecision(3)}}</text>
      <path d="M41 264V344H501" stroke="currentColor" fill="none" opacity=".4"/>
      <polyline :points="states.map((s,i)=>[x(i),ly(s.loss)].join(',')).join(' ')" stroke="currentColor" stroke-width="2.5" fill="none"/>
      <path :d="'M'+x(step)+' 38V206M'+x(step)+' 260V344'" stroke="currentColor" opacity=".6"/>
      <circle :cx="x(step)" :cy="y(current.axis)" r="4" fill="var(--warm)"/>
      <circle :cx="x(step)" :cy="y(current.top)" r="4" fill="var(--vp-c-brand-1)"/>
      <circle :cx="x(step)" :cy="ly(current.loss)" r="4" fill="currentColor"/>
      <text v-for="t in [0,5,10,15,20]" :key="t" :x="x(t)" y="369" text-anchor="middle">{{t}}</text>
    </svg>
    <div class="readings">
      <span>最大值 <strong>{{current.top.toFixed(3)}}</strong></span>
      <span>横轴 <strong>{{current.axis.toFixed(3)}}</strong></span>
      <span>阈值 {{limit.toFixed(3)}}</span>
      <span>损失 {{current.loss.toExponential(3)}}</span>
    </div>
    <div class="buttons"><button @click="eta=.50;step=11">第 11 步</button><button @click="eta=.30;step=1">小步长对照</button></div>
    <small>上图纵轴固定。下图按各次运行的峰值缩放，比较不同学习率的损失时请看数值。曲线重合时橙线覆盖紫线。</small>
  </section>
</template>
