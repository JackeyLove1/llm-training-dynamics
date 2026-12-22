# 神经切线核与样本学习速度

两道题都需要同一条公式。若对第一题的修正也能帮到第二题，两个答案的共同部分就能很快学会。若两题的正确答案恰好相反，难点就变成怎样把它们区分开。神经切线核（NTK）把这种联系写成一张输入之间的表。

## 从参数空间走到预测空间

先看每条输入产生一个实数输出的情形。对一批固定输入，模型输出为 $f_\theta\in\mathbb R^n$，目标为 $y$，残差 $r=f_\theta-y$。取**求和**平方损失

$$
L=\tfrac12\sum_{i=1}^n r_i^2,\qquad
J_{ij}=\frac{\partial f_i}{\partial\theta_j}.
$$

第 $j$ 个参数的导数是 $\sum_i r_i J_{ij}$。把它们排成列，得到梯度 $J^\top r$。做一步学习率为 $\eta$ 的梯度下降，再在原参数处展开输出：

$$
\begin{aligned}
\Delta\theta&=-\eta J^\top r,\\
f_{\theta+\Delta\theta}&\approx f_\theta+J\Delta\theta\\
&=f_\theta-\eta JJ^\top r,\\
r_{\rm new}&\approx(I-\eta K)r,\qquad K=JJ^\top .
\end{aligned}
$$

$K$ 是这批输入上的经验神经切线核矩阵。它的元素 $K_{ij}=\nabla f_i^\top\nabla f_j$ 衡量输出对同一组参数变化的敏感方向有多相似。若只对第 $j$ 个样本做一次更新，第 $i$ 个输出的一阶变化就是 $-\eta K_{ij}r_j$。符号还取决于被修正的残差。

## 为什么有些差异学得特别慢

任意向量 $z$ 满足 $z^\top Kz=\|J^\top z\|^2\ge0$，所以 $K$ 的特征值非负。现在额外假设训练期间 $J$ 不变。对线性模型 $f=X\theta$，这是精确关系。将递推投影到单位特征向量 $q$ 上，利用对称性：

$$
\begin{aligned}
q^\top r_{t+1}&=q^\top(I-\eta K)r_t\\
&=(1-\eta\lambda)q^\top r_t,\\
q^\top r_t&=(1-\eta\lambda)^tq^\top r_0.
\end{aligned}
$$

在 $0\le\eta\lambda\le1$ 的区间里，特征值大的模式衰减更快。若 $\lambda=0$，这一模式在固定核模型里无法被纠正。超过 1 后要重新看绝对值，接近 2 时可能振荡很久。

## 两道很像的题

令两行输出梯度的长度都为 1、内积为 $c$。于是

$$
K=\begin{pmatrix}1&c\\c&1\end{pmatrix}.
$$

分别乘 $(1,1)^\top$ 和 $(1,-1)^\top$，得到 $(1+c)(1,1)^\top$ 与 $(1-c)(1,-1)^\top$。前者描述共同升降，后者描述一升一降。若 $c=0.8,\eta=0.4$，每步共同误差乘 0.28，差异误差乘 0.92。

<figure>
<svg viewBox="0 0 540 224" role="img" aria-label="对数纵轴上共同误差的下降斜率比差异误差大">
<path d="M66 24V191H506M66 24H506M66 80H506M66 136H506" fill="none" stroke="currentColor" opacity=".24"/>
<path d="M66 24L506 178.8" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="3"/>
<path d="M66 24L506 34.14" fill="none" stroke="var(--warm)" stroke-width="3"/>
<g fill="currentColor" font-size="15"><text x="45" y="28">1</text><text x="13" y="85">10⁻²</text><text x="13" y="141">10⁻⁴</text><text x="61" y="211">0</text><text x="481" y="211">10 步</text><text x="357" y="61" fill="var(--warm)">差异 · 0.92ᵗ</text><text x="304" y="161" fill="var(--vp-c-brand-1)">共同 · 0.28ᵗ</text></g>
</svg>
<figcaption>纵轴是剩余误差幅度占初始值的比例，按对数刻度绘制。两条轨迹使用同一套输入和步长，只有目标方向不同。</figcaption>
</figure>

<<< @/examples/kernel.py

代码构造两条单位输入 $(1,0)$、$(0.8,0.6)$，每一步都比较自动微分的真实更新与核递推。第 10 步共同误差只剩约 $2.96\times10^{-6}$，差异误差还剩约 43.44%。若把两条输入变成完全相同，差异模式的特征值就会降到零。

## 接回语言模型

把一批位置的所有词表分数堆成向量 $z$，把对应的 Jacobian 记为 $J_z$。由链式法则，先求 $\nabla_\theta L=J_z^\top\nabla_zL$，再代入输出线性化：

$$
\Delta z\approx-\eta J_zJ_z^\top\nabla_zL .
$$

对每个有效位置，平均交叉熵的分数梯度是 $(p-e_y)/N$。它会随概率变化，无法原样套用平方损失的残差递推。若需估算核在向量 $u$ 上的作用，可以先计算 $J_z^\top u$，再做一次 Jacobian 与向量的乘法，避免构造全部位置和词表之间的矩阵。

[Jacot 等的原始研究](https://arxiv.org/abs/1806.07572) 给出了特定无限宽条件下的理论。有限宽模型可能明显改变特征。实测时可固定小批输入，在不同训练步比较 $K_t$ 与 $K_0$ 的相对差异，再检验冻结 $K_0$ 能否预测接下来几步。分母采用同一个损失口径，若将求和改成均值，步长因子也要相应除以样本数。
