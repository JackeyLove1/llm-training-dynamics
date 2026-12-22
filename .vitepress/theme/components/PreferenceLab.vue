<script setup lang="ts">
import {ref,computed} from 'vue'
const margin=ref(0), beta=ref(.5)
const loss=(m:number)=>Math.log1p(Math.exp(-beta.value*m))
const slope=computed(()=>-beta.value/(1+Math.exp(beta.value*margin.value)))
const x=(m:number)=>278+55*m
const y=(l:number)=>225-188*l/loss(-4)
const path=computed(()=>Array.from({length:161},(_,i)=>{
  const m=i/20-4
  return [x(m),y(loss(m))].join(',')
}).join(' '))
const odds=computed(()=>Math.exp(margin.value))
function setExample(){beta.value=.5; margin.value=Math.log(2.25)}
</script>
<template>
  <section class="lab" aria-label="偏好损失与间隔的导数">
    <span class="labtag">07 / DPO · 单个偏好对</span>
    <div class="knobs">
      <label>对数比差 m <b>{{margin.toFixed(3)}}</b><input type="range" min="-4" max="4" step=".001" v-model.number="margin"></label>
      <label>系数 β <b>{{beta.toFixed(2)}}</b><input type="range" min=".1" max="3" step=".1" v-model.number="beta"></label>
    </div>
    <svg viewBox="0 0 530 266" role="img" aria-label="单个偏好对的损失随间隔增加而下降，橙点标记当前策略" class="plot">
      <path d="M58 24V225H498M278 25V225" stroke="currentColor" opacity=".5" fill="none"/>
      <text x="58" y="18">损失</text>
      <text x="48" y="41" text-anchor="end">{{loss(-4).toFixed(1)}}</text>
      <text x="48" y="230" text-anchor="end">0</text>
      <text x="291" y="39">m = 0</text>
      <path :d="'M58 '+y(Math.LN2)+'H498'" stroke="currentColor" opacity=".42" stroke-dasharray="5 4"/>
      <polyline :points="path" fill="none" stroke-width="3" stroke="var(--vp-c-brand-1)"/>
      <circle :cx="x(margin)" :cy="y(loss(margin))" r="6" fill="var(--warm)"/>
      <text v-for="m in [-4,-2,0,2,4]" :key="m" :x="x(m)" y="247" text-anchor="middle">{{m}}</text>
    </svg>
    <div class="readings">
      <span>损失 <strong>{{loss(margin).toFixed(4)}}</strong></span>
      <span>斜率 <strong>{{slope.toFixed(4)}}</strong></span>
      <span>相对赔率 × {{odds.toFixed(3)}}</span>
    </div>
    <div class="buttons"><button @click="beta=.5; margin=0">参考策略</button><button @click="setExample">文中例子</button><button @click="beta=.5; margin=-2">偏好排反</button></div>
    <small>横轴为 m。虚线是参考水平 log 2。相对赔率是优选与落选的概率比除以参考策略中的同一比值。调整 β 时纵轴自动缩放。</small>
  </section>
</template>
