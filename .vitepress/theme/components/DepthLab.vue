<script setup lang="ts">
import {ref, computed} from 'vue'
const gain=ref(1.03),depth=ref(48)
const value=computed(()=>gain.value**depth.value)
const curve=computed(()=>[0,depth.value].map(i=>[55+i*4.5,126-23*i*Math.log10(gain.value)]).join(' '))
</script>
<template>
  <section class="lab" aria-label="每层增益对信号传播的影响">
    <span class="labtag">02 / 深度与信号 · 对数纵轴</span>
    <div class="knobs">
      <label>每层二阶矩倍率 χ <b>{{gain.toFixed(2)}}</b><input type="range" v-model.number="gain" min=".9" max="1.1" step=".01"></label>
      <label>层数 L <b>{{depth}}</b><input type="range" v-model.number="depth" min="1" max="96"></label>
    </div>
    <svg viewBox="-18 0 558 266" class="plot" role="img" aria-label="纵轴是信号二阶矩相对输入的倍数，横轴是层数">
      <g v-for="t in [-4,-2,0,2,4]" :key="t">
        <path :d="'M55 '+(126-23*t)+'h432'" stroke="currentColor" :opacity="t===0?.7:.2"/>
        <text x="47" :y="131-23*t" text-anchor="end">{{10**t}}</text>
      </g>
      <text v-for="t in [0,24,48,72,96]" :key="t" :x="55+t*4.5" y="252" text-anchor="middle">{{t}}</text>
      <text x="510" y="252">层</text>
      <polyline :points="curve" stroke="var(--vp-c-brand-1)" stroke-width="3"/>
      <circle :cx="55+depth*4.5" :cy="126-23*Math.log10(value)" r="5" fill="var(--warm)"/>
    </svg>
    <div class="readings"><span>二阶矩 × <strong>{{value.toPrecision(4)}}</strong></span><span>均方根幅度 × <strong>{{Math.sqrt(value).toPrecision(4)}}</strong></span><button @click="gain=1">回到临界值</button></div>
  </section>
</template>
