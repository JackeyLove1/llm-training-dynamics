<script setup lang="ts">
import {computed,ref} from 'vue'
const alpha=ref(.34), beta=ref(.28), budget=ref(10), share=ref(.5)
const opt=computed(()=>beta.value/(alpha.value+beta.value))
function loss(s:number){
  return beta.value*budget.value**(-alpha.value*s)+alpha.value*budget.value**(-beta.value*(1-s))
}
const cost=computed(()=>100*(loss(share.value)/loss(opt.value)-1))
const xy=(s:number)=>[40+460*s,173-138*(loss(s)-loss(opt.value))/(Math.max(loss(0),loss(1))-loss(opt.value))]
const curve=computed(()=>Array.from({length:101},(_,i)=>xy(i/100)).join(' '))
</script>
<template>
  <section class="lab" aria-label="计算预算分配器">
    <span class="labtag">04 / 从最优基线出发 · 固定新增算力</span>
    <div class="knobs">
      <label>模型指数 α <b>{{alpha.toFixed(2)}}</b><input type="range" min=".1" max=".6" step=".01" v-model.number="alpha"></label>
      <label>数据指数 β <b>{{beta.toFixed(2)}}</b><input type="range" min=".1" max=".6" step=".01" v-model.number="beta"></label>
      <label>算力倍数 k <b>{{budget}}</b><input type="range" min="2" max="100" v-model.number="budget"></label>
    </div>
    <svg viewBox="0 0 540 218" class="plot" role="img" aria-label="横轴是分给模型的对数预算比例，纵轴是可约损失，曲线最低点为最优分配">
      <path d="M40 15V184H500" fill="none" stroke="currentColor" opacity=".5"/>
      <polyline :points="curve" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="3"/>
      <path :d="'M'+xy(opt)[0]+' 40V184'" stroke="currentColor" stroke-dasharray="4 4"/>
      <text :x="xy(opt)[0]" y="26" text-anchor="middle">最优 {{opt.toFixed(3)}}</text>
      <circle :cx="xy(share)[0]" :cy="xy(share)[1]" r="6" fill="var(--warm)"/>
      <text x="40" y="207">全给数据</text><text x="500" y="207" text-anchor="end">全给模型</text>
    </svg>
    <div class="knobs"><label>模型的对数预算份额 s <b>{{share.toFixed(3)}}</b><input type="range" min="0" max="1" step=".001" v-model.number="share"></label></div>
    <div class="readings"><span>参数 × {{(budget**share).toFixed(2)}}</span><span>数据 × {{(budget**(1-share)).toFixed(2)}}</span><span>可约损失高出 <strong>{{cost.toFixed(3)}}%</strong></span></div>
    <button @click="share=opt">采用最优分配</button>
    <small>曲线越低越好。每次更改指数都重新假设起点已最优，纵轴随之缩放。橙点是你的选择。</small>
  </section>
</template>
