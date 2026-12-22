# 高维几何、损失地形与鞍点

在纸上画两支方向随机的箭头，很容易看见它们指向相似的地方。换成几千个坐标的参数向量，两个独立随机方向却几乎垂直。这个事实能帮我们理解为什么一张二维损失图可能漏掉最危险的方向。

## 高维里的直角

把两个单位向量的内积想成一支箭头在另一支上的影子。固定第一支 $u$，让第二支 $v$ 在 $d$ 维单位球面上均匀取向。旋转坐标轴令第一轴恰好沿 $u$，旋转不改变均匀分布，所以 $u^\top v=v_1$。

反转第一轴不改变分布，因此 $\mathbb E[v_1]=0$。各轴互换也不改变分布，而每个样本都满足 $\sum_i v_i^2=1$，故

$$
1=\mathbb E\left[\sum_{i=1}^d v_i^2\right]
=\sum_{i=1}^d\mathbb E[v_i^2]
=d\,\mathbb E[v_1^2].
$$

因此余弦的标准差为 $1/\sqrt d$。还可以给「几乎」一个上界。事件 $|v_1|\ge a$ 发生时 $v_1^2\ge a^2$，于是

$$
\mathbb E[v_1^2]\ge a^2 P(|v_1|\ge a)
\quad\Longrightarrow\quad
P(|u^\top v|\ge a)\le \frac1{da^2}.
$$

当 $d=4096$，标准差只有 $1/64$。画一张二维切片相当于再选一个正交方向，固定单位向量在随机二维平面上的投影长度平方期望为 $2/d$。训练梯度通常有结构，不能直接把均匀随机的结论套到它身上。

<<< @/examples/angles.py

这里利用标准高斯密度只依赖半径的性质，归一化后方向均匀。先看 `rms` 是否跟着理论值一起减半，再想为什么不能只看有正有负的均值。

## 沿一个方向读损失地形

想象站在山路上。脚下的坡度回答「走一点会怎样」，坡度的变化率回答「再走远一点还靠谱吗」。把高维位移写成 $su$，其中 $u$ 为单位向量，定义一维曲线 $h(s)=L(\theta+su)$。假设局部二阶连续可微，链式法则给出

$$
\begin{aligned}
h'(s)&=\sum_i\partial_i L(\theta+su)u_i,\\
h''(s)&=\sum_i\sum_j u_i\partial_{ij} L(\theta+su)u_j .
\end{aligned}
$$

记 $g=\nabla L(\theta)$，$H_{ij}=\partial_{ij} L(\theta)$，$H$ 称作 Hessian 矩阵。将上式带回一维泰勒公式：

$$
h(s)=L(\theta)+s g^\top u+\tfrac12 s^2u^\top Hu+o(s^2).
$$

$g^\top u$ 是方向导数。由 $g^\top u=\|g\|\cos\phi$，非零梯度的反方向让一阶增量最小。若各坐标单位改变，单位球的定义也变了，最陡方向随之变化。

## 驻点为什么不一定是谷底

在 $g=0$ 的地方，一阶信息失效。实对称矩阵 $H$ 有一组正交单位特征向量 $q_i$。把 $u=\sum_i c_iq_i$ 代入二次项，利用 $Hq_j=\lambda_jq_j$ 和 $q_i^\top q_j=\mathbf1_{i=j}$：

$$
u^\top Hu=\sum_{i,j}c_i c_j\lambda_j q_i^\top q_j
=\sum_i\lambda_i c_i^2,\qquad \sum_i c_i^2=1.
$$

特征值全正，所有小位移都抬高损失。若有正有负，沿两条特征轴分别上升、下降，这就是严格鞍点的一种典型情形。若只有非负特征值而存在零值，二阶信息可能不够，例如 $x^4$ 和 $-x^4$ 在原点的二阶导都为零。

<figure>
<svg viewBox="0 0 550 215" role="img" aria-label="同一鞍点分别沿 x 轴向上弯、沿 y 轴向下弯">
<g fill="none" stroke="currentColor" opacity=".45"><path d="M20 104H252M136 15V193M298 104H530M414 15V193"/></g>
<g fill="none" stroke-width="3.5"><path d="M36 24Q136 184 236 24" stroke="var(--vp-c-brand-1)"/><path d="M314 184Q414 24 514 184" stroke="var(--warm)"/></g>
<g fill="currentColor" text-anchor="middle" font-size="15"><circle cx="136" cy="104" r="5"/><circle cx="414" cy="104" r="5"/><text x="136" y="145">沿 x 轴 · 正曲率</text><text x="414" y="68">沿 y 轴 · 负曲率</text><text x="275" y="210">同一驻点的两条截线</text></g>
</svg>
<figcaption>取 L = x² − y²。原点的切线都水平，分别沿 x 轴和 y 轴移动一个单位，损失变化却分别为 +1 和 −1。</figcaption>
</figure>

对 $L=x^2-y^2$，直接算出 $g=(2x,-2y)$。学习率取 $\eta>0$，梯度下降一步将两个坐标变为

$$
x'=(1-2\eta)x,\qquad y'=(1+2\eta)y.
$$

若 $0<\eta<1$，前者收缩，后者放大。精确从 $y=0$ 出发会一直留在那条轴上。带一点负曲率方向的扰动就会逐渐偏离，随机梯度噪声是否有帮助取决于噪声方向。

<<< @/examples/saddle.py

看第二行输出。仅仅检查总梯度范数很小，无法区分谷底、鞍点和缓坡。在大型模型上，可以用自动微分计算 $Hv=\nabla_\theta(g^\top v)$，其中 $v$ 固定。这样只需要一个向量大小的结果，无需存下 $d^2$ 个元素。

::: details 自测 · 随机切片会不会把鞍点看成谷底？
取一个特征值为 $-1$，另 $d-1$ 个为 $+1$。随机方向的曲率是 $1-2v_1^2$，期望为 $1-2/d$。只有 $v_1^2>1/2$ 才能看见负曲率。上面的概率界给出这一事件的概率至多 $2/d$。
:::

延伸阅读：[Li 等对损失地形可视化与尺度的讨论](https://arxiv.org/abs/1712.09913)。
