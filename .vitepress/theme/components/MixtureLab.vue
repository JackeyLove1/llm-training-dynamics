<script setup lang="ts">
import {computed,ref} from 'vue'
const angle=ref(120), weight=ref(.5)
const state=computed(()=>{
  const c=Math.cos(angle.value*Math.PI/180), s=Math.sin(angle.value*Math.PI/180)
  const a=weight.value
  return {x:a+(1-a)*c,y:(1-a)*s,c,s,ga:a+(1-a)*c,gb:a*c+(1-a)}
})
const show=(v:number)=>Math.abs(v)<1e-8?'0.000':v.toFixed(3)
const x=(u:number)=>260+158*u, y=(v:number)=>204-158*v
</script>
<template>
  <section class="lab" aria-label="两个领域的梯度混合">
    <span class="labtag">05 / 单位梯度 · 一阶近似</span>
    <div class="knobs">
      <label>夹角 φ <b>{{angle}}°</b><input type="range" min="0" max="180" v-model.number="angle"></label>
      <label>A 占比 α <b>{{weight.toFixed(2)}}</b><input type="range" min="0" max="1" step=".01" v-model.number="weight"></label>
    </div>
    <svg viewBox="0 0 520 253" role="img" aria-label="两支单位梯度连接成一条线段，橙点沿线段移动表示混合梯度" class="plot">
      <path d="M102 204a158 158 0 0 1 316 0M42 204H486M260 25V226" fill="none" stroke="currentColor" opacity=".32"/>
      <path :d="'M418 204L'+x(state.c)+' '+y(state.s)" stroke="currentColor" stroke-dasharray="4 5"/>
      <g stroke="var(--vp-c-brand-1)" stroke-width="3">
        <line x1="260" y1="204" x2="418" y2="204"/>
        <line x1="260" y1="204" :x2="x(state.c)" :y2="y(state.s)"/>
      </g>
      <text x="426" y="225">A</text><text :x="x(state.c)" :y="y(state.s)-12" text-anchor="middle">B</text>
      <text x="260" y="231" text-anchor="middle">0</text>
      <line x1="260" y1="204" :x2="x(state.x)" :y2="y(state.y)" stroke="var(--warm)" stroke-width="4"/>
      <circle :cx="x(state.x)" :cy="y(state.y)" r="6" fill="var(--warm)"/>
    </svg>
    <div class="readings">
      <span>A 下降量 / η <strong>{{show(state.ga)}}</strong></span>
      <span>B 下降量 / η <strong>{{show(state.gb)}}</strong></span>
      <span>合梯度范数 <strong>{{show(Math.hypot(state.x,state.y))}}</strong></span>
    </div>
    <div class="buttons"><button @click="angle=120;weight=.5">同时改善</button><button @click="angle=120;weight=.9">偏向 A</button><button @click="angle=180;weight=.5">完全抵消</button></div>
    <small>橙线是混合梯度。预测下降量为负，意味着该领域的损失一阶近似上升。为零时要检查二阶项。</small>
  </section>
</template>
