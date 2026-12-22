<script setup lang="ts">
import { ref, computed, onUnmounted, watch } from 'vue'
const eta = ref(.18), beta = ref(.6), step = ref(24), playing=ref(false)
const series = computed(() => {
  let x=-3, y=1.55, a=0, b=0
  return Array.from({length:61},() => {
    const state = {x,y,loss:(x*x+8*y*y)/2}
    a=beta.value*a + x
    b=beta.value*b + 8*y
    x-=eta.value*a
    y-=eta.value*b
    return state
  })
})
const limit = computed(()=> (1+beta.value)/4)
const curr = computed(()=>series.value[step.value])
const offscreen=computed(()=>{
  const {x,y}=curr.value
  const u=270+57*x, v=133-57*y
  return u<0 || u>540 || v<6 || v>259
})
const visible = computed(()=>series.value.slice(0,step.value+1))
const points = computed(()=>visible.value.map(p=>[270+57*p.x,133-57*p.y].join(',')).join(' '))
let played = false
let timer: ReturnType<typeof setInterval>
function stop(){clearInterval(timer);playing.value=false}
function play(){
  if(playing.value) return stop()
  if(step.value===60 || (step.value===24 && !played)) step.value=0
  played=true
  playing.value=true
  timer=setInterval(()=>{if(++step.value>=60) stop()},170)
}
function preset(e:number,b:number){stop();played=false;eta.value=e;beta.value=b;step.value=24}
watch([eta,beta],stop)
onUnmounted(stop)
</script>
<template>
  <section class="lab" aria-label="梯度下降模拟器">
    <span class="labtag">01 / 二次损失 · L = (x² + 8y²) / 2</span>
    <div class="knobs">
      <label>学习率 η <b>{{eta.toFixed(2)}}</b><input v-model.number="eta" type="range" min=".01" max=".55" step=".01"></label>
      <label>动量 β <b>{{beta.toFixed(2)}}</b><input v-model.number="beta" type="range" min="0" max=".95" step=".05"></label>
    </div>
    <div class="buttons">
      <button @click="preset(.1,0)">慢收敛</button>
      <button @click="preset(.3,0)">震荡发散</button>
      <button @click="preset(.3,.6)">加入动量</button>
    </div>
    <svg class="plot" viewBox="0 0 540 268" role="img" aria-label="二次函数等高线与橙色参数轨迹">
      <defs><clipPath id="viewGD"><rect y="6" width="540" height="253"/></clipPath></defs>
      <g clip-path="url(#viewGD)">
        <path d="M0 133H540M270 0V268" stroke="currentColor" opacity=".35" stroke-dasharray="4 5"/>
        <ellipse v-for="r in [26,60,94,128,162,196,230,264,298,332,366]" :key="r" cx="270" cy="133" :rx="r" :ry="r/Math.sqrt(8)" stroke="var(--vp-c-brand-1)" stroke-opacity=".45" fill="var(--vp-c-brand-soft)"/>
        <polyline :points="points" fill="none" stroke="var(--warm)" stroke-width="2.3"/>
        <circle v-for="(p,i) in visible" :key="i" :cx="270+57*p.x" :cy="133-57*p.y" :r="i===step?5:2.4" :fill="i===step?'currentColor':'var(--warm)'"/>
      </g>
      <text x="53" y="42">起点</text><text x="521" y="126">x</text><text x="280" y="18">y</text>
    </svg>
    <div class="knobs"><label>第 {{step}} 步 / 60<input type="range" min="0" max="60" v-model.number="step" @input="stop"></label></div>
    <div class="buttons">
      <button @click="play">{{playing?'暂停':'播放'}}</button><button @click="stop();step=0">回到起点</button>
      <button @click="stop();step=Math.min(step+1,60)">单步 +1</button>
    </div>
    <div class="readings"><span>当前损失 <strong>{{curr.loss.toExponential(3)}}</strong></span>
      <span>临界学习率 {{limit.toFixed(4)}} · {{Math.abs(eta-limit)<1e-9?'临界振荡':eta<limit?'收敛':'发散'}}</span>
    </div>
    <small>橙线连接历次更新，实心大圆点表示当前位置。{{ offscreen?'当前点已超出画面，请观察损失读数。':'越靠近中心，损失越低。' }}</small>
  </section>
</template>
