<script setup lang="ts">
import { ref,computed } from 'vue'
const scale=ref(1)
const scores=[[1],[.8,1.5],[.6,1.4,1.1],[-.3,1.9,.8,1.1],[0,1.2,2.1,.8,1.6]]
const tokens=['今天','的','风','很','轻']
const rows=computed(()=>scores.map(row=>{
  const w=row.map(z=>Math.exp(scale.value*(z-Math.max(...row))))
  const total=w.reduce((a,b)=>a+b,0)
  return w.map(v=>v/total)
}))
const last=computed(()=>rows.value[4])
const entropy=computed(()=>-last.value.reduce((sum,p)=>sum+p*Math.log(p),0))
</script>
<template>
  <section class="lab" aria-label="注意力热力图">
    <span class="labtag">03 / 因果注意力 · 示例分数</span>
    <div class="knobs"><label>分数倍率 α <b>{{scale.toFixed(1)}}</b><input type="range" min="0" max="12" step=".1" v-model.number="scale"></label></div>
    <svg viewBox="0 0 440 281" class="plot" role="img" aria-label="因果掩码下的注意力矩阵，每行和为一，空白位置不可见">
      <text x="8" y="23">Q ↓</text>
      <g v-for="(row,i) in rows" :key="i">
        <text :x="98+i*73" y="23" text-anchor="middle">{{tokens[i]}}</text>
        <text x="49" :y="63+i*48" text-anchor="end">{{tokens[i]}}</text>
        <g v-for="(p,j) in row" :key="j">
          <rect :x="64+73*j" :y="36+i*48" width="69" height="44" rx="6" fill="#4632b1" :opacity=".07+.93*p"/>
          <text :x="98+73*j" :y="63+i*48" :fill="p>.61?'white':'var(--vp-c-text-1)'" text-anchor="middle">{{(100*p).toFixed(1)}}%</text>
        </g>
      </g>
    </svg>
    <div class="readings"><span>末行熵 <strong>{{entropy.toFixed(3)}} nat</strong></span>
    <span>有效位置数 <strong>{{Math.exp(entropy).toFixed(2)}} / 5</strong></span>
    <span>最大权重 {{(100*Math.max(...last)).toFixed(1)}}%</span></div>
    <small>行是发出查询的词，列是它能看到的词。留白表示被遮挡，紫色深浅随权重连续变化。仅对末行统计，百分比经过舍入。</small>
  </section>
</template>
