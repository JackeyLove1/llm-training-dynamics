<script setup lang="ts">
import {ref,computed} from 'vue'
const files = import.meta.glob('../../../examples/*.json', {eager:true,import:'default'}) as Record<string,number[][]>
const seed=ref(42), index=ref(150), metric=ref(4)
function load(which:string){
  return files['../../../examples/'+which+(seed.value===42?'':'-'+seed.value)+'.json']
}
const tracks=computed(()=>[
  {data:load('grokking'), col:metric.value-2, label:'训练集', color:'var(--vp-c-brand-1)'},
  {data:load('grokking'), col:metric.value, label:'留出集', color:'var(--warm)'},
  {data:load('control'), col:metric.value, label:'留出集 · 无衰减', color:'var(--vp-c-text-2)'}
])
const maxY = computed(()=>metric.value===4?1:22)
const x=(i:number)=>54+i*472/600
const y=(v:number)=>224-v*196/maxY.value
const paths = computed(()=>tracks.value.map(t=>t.data.map((row,i)=>x(i).toFixed(2)+','+y(row[t.col]).toFixed(2)).join(' ')))
const display=(v:number)=>metric.value===4?(v*100).toFixed(1)+'%':v.toFixed(4)
</script>
<template>
  <section class="lab" aria-label="模加法训练与留出集实测曲线">
    <span class="labtag">04 / CPU 实测 · 每 20 步记录一次</span>
    <div class="buttons">
      <button v-for="s in [42,7,123]" :key="s" :class="{active:s===seed}" :aria-pressed="seed===s" @click="seed=s">种子 {{s}}</button>
      <button :class="{active:metric===4}" @click="metric=4">准确率</button>
      <button :class="{active:metric===3}" @click="metric=3">交叉熵</button>
    </div>
    <svg class="plot" viewBox="-6 0 568 265" role="img" aria-label="训练集、留出集以及无衰减对照组的结果随训练步数变化">
      <g v-for="v in (metric===4?[0,.25,.5,.75,1]:[0,5,10,15,20])" :key="v">
        <path :d="'M54 '+y(v)+'H526'" stroke="currentColor" opacity=".2"/>
        <text x="48" :y="y(v)+5" text-anchor="end">{{metric===4?v*100+'%':v}}</text>
      </g>
      <text v-for="k in [0,150,300,450,600]" :key="k" :x="x(k)" y="248" text-anchor="middle">{{20*k}}</text>
      <path :d="'M'+x(index)+' 21V226'" stroke="currentColor" opacity=".6" stroke-dasharray="4 4"/>
      <g v-for="(t,j) in tracks" :key="j">
        <polyline :points="paths[j]" :stroke="t.color" :stroke-dasharray="j===2?'6 4':undefined" stroke-width="2.5" fill="none"/>
        <circle :cx="x(index)" :cy="y(t.data[index][t.col])" r="4" :fill="t.color"/>
      </g>
    </svg>
    <div class="knobs"><label>读取第 {{index*20}} 步<input v-model.number="index" type="range" min="0" max="600"></label></div>
    <div class="readings"><span v-for="t in tracks" :key="t.label" :style="{color:t.color}">{{t.label}} {{display(t.data[index][t.col])}}</span></div>
    <small>灰色虚线表示同一种子、关闭权重衰减的留出集。前两条曲线均使用权重衰减 1.0。</small>
  </section>
</template>
