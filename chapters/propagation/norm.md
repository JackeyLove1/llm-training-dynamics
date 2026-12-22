# LayerNorm、RMSNorm 与归一化位置

同一个 token 进入下一层时，有时整条向量一起变大，有时所有坐标一起抬高。前者类似调音量，后者类似给波形加直流偏置。RMSNorm 调整整体幅度，LayerNorm 还先去掉共同的偏移。

## 一张公式写出两种归一化

只看一个 token，隐藏向量 $x\in\mathbb R^d$，所有统计量都沿隐藏维计算，不跨 batch。记 $\mathbf1$ 为全 1 向量，均值 $\bar x=\mathbf1^\top x/d$。从每个坐标减去均值，相当于做投影

$$
Px=x-\mathbf1\bar x,\qquad
P=I-\frac{\mathbf1\mathbf1^\top}{d}.
$$

因为 $\mathbf1^\top\mathbf1=d$，可验证 $P\mathbf1=0$、$P^2=P=P^\top$。令 $A=P$ 得到 LayerNorm 的核心，令 $A=I$ 得到 RMSNorm 的核心：

$$
u=Ax,\qquad s=\sqrt{u^\top u/d+\epsilon},\qquad y=u/s .
$$

LayerNorm 一般输出 $\gamma\odot y+b$，RMSNorm 常只乘可学习的 $\gamma$。以下先令 $\gamma=\mathbf1,b=0$。分母加 $\epsilon>0$ 避免除零。输出的均方值为

$$
\frac{\|y\|^2}{d}
=\frac{\|u\|^2/d}{\|u\|^2/d+\epsilon}
=1-\frac{\epsilon}{s^2}.
$$

所以只有投影后的均方值 $\|Ax\|^2/d$ 远大于 $\epsilon$ 才近似等于 1。令 $x=(1,3)$，忽略 $\epsilon$ 时，LayerNorm 先得到 $(-1,1)$，再除以 1。RMSNorm 直接给出 $(1,3)/\sqrt5$，保留了原方向。

## 沿哪个方向梯度会被压小

把输入微调 $\mathrm dx$，先有 $\mathrm du=A\,\mathrm dx$。对 $s^2=u^\top u/d+\epsilon$ 两侧求微分：

$$
2s\,\mathrm ds=\frac{2u^\top\mathrm du}{d},
\qquad \mathrm ds=\frac{u^\top A\,\mathrm dx}{d\,s}.
$$

这里分母 $ds$ 表示维数 $d$ 乘尺度 $s$。再用商法则，注意 $u^\top A=u^\top$：

$$
\begin{aligned}
\mathrm dy
&=\frac{\mathrm du}{s}-\frac{u}{s^2}\mathrm ds\\
&=\left(\frac A s-\frac{uu^\top}{d s^3}\right)\mathrm dx,\\
J&=\frac1s\left(A-\frac{yy^\top}{d}\right).
\end{aligned}
$$

取非零径向向量 $u$，有 $Au=u$。代入 $Ju=u/s-u\|u\|^2/(ds^3)=\epsilon u/s^3$。若某个向量 $v$ 满足 $Av=v$ 且 $u^\top v=0$，则 $Jv=v/s$。LayerNorm 对全 1 方向还额外满足 $J\mathbf1=0$。反传乘 $J^\top$，此处 $J$ 对称，所以这些倍率也适用于反向。带可学习增益时要先将上游梯度逐元素乘 $\gamma$。

<figure>
<svg viewBox="0 0 540 236" role="img" aria-label="左侧 LayerNorm 先投影再缩放，右侧 RMSNorm 沿原射线缩放">
<g stroke="currentColor" fill="none" opacity=".4"><path d="M20 126H250M132 20V215M286 126H520M400 20V215"/><circle cx="132" cy="126" r="74"/><circle cx="400" cy="126" r="74"/><path d="M50 44L214 208" stroke-dasharray="5 5"/></g>
<g stroke="var(--vp-c-brand-1)" stroke-width="3" fill="var(--vp-c-brand-1)"><path d="M132 126L162 36M400 126L430 36"/><circle cx="162" cy="36" r="3"/><circle cx="430" cy="36" r="3"/></g>
<path d="M162 36L102 96" stroke="currentColor" stroke-dasharray="4 3"/><circle cx="102" cy="96" r="3" fill="currentColor"/>
<g stroke="var(--warm)" stroke-width="3" fill="var(--warm)"><path d="M132 126L80 74M400 126L423.4 55.8"/><circle cx="80" cy="74" r="4"/><circle cx="423.4" cy="55.8" r="4"/></g>
<g fill="currentColor" font-size="14"><text x="171" y="33">x</text><text x="440" y="33">x</text><text x="96" y="230">LayerNorm</text><text x="366" y="230">RMSNorm</text><text x="78" y="111">Px</text></g>
</svg>
<figcaption>紫色为输入，橙色为输出。忽略 ε，两者都落在半径为 √d 的球面上。左图还要落在均值为零的子空间里，二维时只剩 2 个交点。</figcaption>
</figure>

<<< @/examples/norm_jacobian.py

代码直接逐项比较自动微分和手推矩阵。把输入缩小到接近零时，$1/s$ 可以很大。归一化对某些方向有放大作用，不能简单理解为梯度裁剪。

## Pre-LN 与 Post-LN 的通路

把每个注意力或 MLP 子层记为 $F$，归一化记为 $N$。现在只交换归一化的位置：

```mermaid
flowchart LR
  X["Pre-LN 输入"] --> N["归一化"] --> F["子层"] --> A(("＋"))
  X -->|直路| A
  A --> Y["输出"]
  U["Post-LN 输入"] --> G["子层"] --> B(("＋"))
  U -->|直路| B
  B --> M["归一化"] --> V["输出"]
```

对两种函数逐项求导。把 $J_F$、$J_N$ 的求值点写全，就能看清哪条路经过了归一化：

$$
\begin{aligned}
y_{\rm pre}&=x+F(N(x)),\\
J_{\rm pre}&=I+J_F(N(x))J_N(x),\\[4pt]
y_{\rm post}&=N(x+F(x)),\\
J_{\rm post}&=J_N(x+F(x))(I+J_F(x)).
\end{aligned}
$$

Pre-LN 的直路保持 $I$。Post-LN 的直路也要穿过 $J_N$。最容易看出差别的实验是令 $F=0$，选择所有坐标之和作为读出。Pre-LN 输出就是输入，求和的梯度全是 1。Post-LN 使用无仿射 LayerNorm 时，输出之和恒为 0，梯度为零。

<<< @/examples/norm_order.py

这个读出刻意挑了 LayerNorm 的零空间，展示的是结构差异。实际 Pre-LN 通常还会在网络末端归一化，残差流自身也可能随深度增长。[Xiong 等](https://arxiv.org/abs/2002.04745) 在特定初始化假设下分析了两种结构的梯度差异和预热需求。实际选型可以固定数据与初始权重，按层画出输入 RMS、分支与残差的范数比、参数梯度范数三条曲线，再比较不同位置的效果。

继续阅读 [Layer Normalization](https://arxiv.org/abs/1607.06450) 与 [RMSNorm](https://arxiv.org/abs/1910.07467)。
