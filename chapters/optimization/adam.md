# Adam、AdamW 与隐式偏置

假设两个旋钮分别以米和毫米刻度记录，同样的物理变化会对应相差 1000 倍的数字。自适应优化器给每个坐标带上一把根据历史梯度更新的尺子。尺子既影响走多快，也可能影响最终走到哪里。

## Adam 的两份记忆

从第 1 次梯度 $g_1$ 开始编号。先在一个坐标上计算，向量情形逐元素进行。Adam 记录有符号的平均方向和无符号的平方尺度，初值 $m_0=v_0=0$：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

为什么要做偏差修正？连续展开第一条递推，旧梯度每往前一步多乘一个 $\beta_1$：

$$
\begin{aligned}
m_t&=(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i,\\
\mathbb E[m_t]&=(1-\beta_1)\mu\sum_{j=0}^{t-1}\beta_1^j\\
&=(1-\beta_1)\mu\frac{1-\beta_1^t}{1-\beta_1}
=(1-\beta_1^t)\mu.
\end{aligned}
$$

第二行假设每一步梯度期望同为 $\mu$，无需独立。把 $g_i$ 换成 $g_i^2$ 可得相同的二阶矩修正。若梯度分布在变，修正后的量仍是归一化的历史加权平均，会滞后于当前值。

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
\Delta\theta_t=-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

这里用的是原始二阶矩 $\mathbb E[g^2]$，减去均值平方才是方差。第一步 $\hat m_1=g_1,\hat v_1=g_1^2$，若 $|g_1|\gg\epsilon$，更新接近 $-\eta_1\operatorname{sign}(g_1)$。一个很小的权重也可能收到相对很大的第一步。

<figure>
<svg viewBox="0 0 530 162" role="img" aria-label="两个尺度相差百倍的正梯度经 Adam 第一步归一化后更新幅度接近一致">
<g fill="currentColor" font-size="15"><text x="26" y="24">梯度绝对值</text><text x="303" y="24">首步位移 / η</text><text x="5" y="65">1</text><text x="5" y="112">2</text></g>
<g fill="var(--vp-c-brand-1)"><rect x="26" y="48" width="180" height="22" rx="2"/><rect x="26" y="95" width="1.8" height="22"/></g>
<g fill="var(--warm)"><rect x="302" y="48" width="180" height="22" rx="2"/><rect x="302" y="95" width="180" height="22" rx="2"/></g>
<g fill="currentColor" font-size="15"><text x="213" y="65">100</text><text x="36" y="112">1</text><text x="488" y="65">≈1</text><text x="488" y="112">≈1</text><text x="239" y="94">→</text></g>
</svg>
<figcaption>两个坐标的原始梯度分别是 100 和 1。忽略极小的 ε 后，第一步更新等长。以后两份记忆的时间尺度不同，比例不必相同。</figcaption>
</figure>

<<< @/examples/adam_step.py

## AdamW 把衰减放在哪里

给目标函数加 $\lambda\|\theta\|^2/2$，逐坐标求导得到额外的 $\lambda\theta$。对普通 SGD：

$$
\theta'=\theta-\eta(g+\lambda\theta)
=(1-\eta\lambda)\theta-\eta g.
$$

换成一把固定的对角尺 $P$，同样的惩罚会给出 $-\eta\lambda P\theta$。大刻度的坐标收缩得更多。在 Adam 中，把惩罚加到梯度上还会改变两份历史记录。AdamW 让历史只记录数据梯度，再单独收缩权重：

$$
\theta_t=(1-\eta_t\lambda)\theta_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

物理上，可以把它看成每步先把所有参与衰减的坐标向原点拉回相同比例，再加上学习位移。若始终是显式零梯度且初始动量为零，$T$ 步后只剩 $\theta_0\prod_t(1-\eta_t\lambda)$。所以同一衰减系数配不同学习率曲线，累计效果也不同。实现中梯度为 `None` 的参数可能直接跳过更新。

<<< @/examples/decay.py

实验从 $(1,10)$ 出发。耦合惩罚在第一步把两个正数都减去约 $0.1$，解耦衰减将它们都乘 $0.99$。这能直接区分两种算法。

## 隐式偏置如何选中一个解

即使没有显式惩罚，更新规则也会偏向某些解。考虑只有一个观测的拟合任务：

$$
L(w)=\tfrac12(a^\top w-1)^2,\qquad a=(1,2)^\top.
$$

所有满足 $w_1+2w_2=1$ 的点都有零损失。梯度为 $(a^\top w-1)a$。令 $P$ 为固定正定对角矩阵，从零出发，每步都沿 $Pa$，所以 $w_t=c_tPa$。代入更新式得到

$$
\begin{aligned}
c_{t+1}&=c_t-\eta(c_ta^\top Pa-1),\\
c_{t+1}-\frac1{a^\top Pa}
&=(1-\eta a^\top Pa)\left(c_t-\frac1{a^\top Pa}\right).
\end{aligned}
$$

若 $0<\eta a^\top Pa<2$，则 $w_\infty=Pa/(a^\top Pa)$。当 $P=I$ 得 $(0.2,0.4)$，当 $P=\operatorname{diag}(4,1)$ 得 $(0.5,0.25)$。

几何上，第一条路径垂直撞上解直线，第二条斜着撞上去。任取其他解 $w_\infty+u$ 有 $a^\top u=0$，交叉项 $w_\infty^\top P^{-1}u=a^\top u/(a^\top Pa)=0$。故它的加权平方长度比前者多 $u^\top P^{-1}u$。算法找到了这把尺子下的最短解。

<<< @/examples/bias.py

这个证明依赖零初值、固定的 $P$ 和线性任务。Adam 的动态尺度与动量会改变路径，上式只能作为理解隐式偏置的可解例子。

原始文献可对照 [Adam 的矩估计](https://arxiv.org/abs/1412.6980) 和 [AdamW 的解耦衰减](https://arxiv.org/abs/1711.05101)。
