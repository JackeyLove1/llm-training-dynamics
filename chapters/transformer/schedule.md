# Warmup 与余弦退火

开始骑车时，先轻踩几下可以判断路面阻力，接近目的地时逐渐减速可以减少来回修正。训练中前后两段调速针对的风险不同。预热控制早期相对更新和稳定性，衰减帮助降低后期随机扰动。

## 为什么第一步值得单独分析

取包含 $d$ 个参数的矩阵，展平成向量。定义相对更新量 $R_t=\|\Delta\theta_t\|_2/(\|\theta_{t-1}\|_2+\delta)$，其中 $\delta$ 是记录指标时防止除零的小数。设初始化的均方根为 $\sigma$，则 $\|\theta_0\|_2=\sqrt d\,\sigma$。

回忆 [Adam 的首步](../optimization/adam)。忽略衰减，若 $m$ 个坐标的梯度绝对值明显大于优化器的 $\epsilon$、其余可忽略，就有

$$
\begin{aligned}
\|\Delta\theta_1\|_2^2
&=\eta_1^2\sum_i\frac{g_i^2}{(|g_i|+\epsilon)^2}
\approx m\eta_1^2,\\
R_1&\approx\frac{\eta_1\sqrt m}{\sigma\sqrt d}
=\frac{\eta_1}{\sigma}\sqrt{\frac md}.
\end{aligned}
$$

设 $\sigma=0.02$、$m=d$，直接用 $\eta_1=0.002$ 会走出约 10% 的相对位移。把第 1 步设成峰值的 $1/100$，相对位移变为约 0.1%。零初始化的参数没有有意义的相对尺度，此时应同时报告绝对位移或输出变化。

<<< @/examples/first_update.py

## 预热怎样跨过高曲率阶段

把局部最陡方向简化为随时间变化的标量二次模型 $L_t(x)=\lambda_t x^2/2$。普通梯度下降满足

$$
x_T=x_0\prod_{t=1}^T(1-\eta_t\lambda_t).
$$

举例令前 3 步曲率为 12，之后为 3，峰值步长为 0.3。直接启动，前 3 步的振幅会放大 $|1-0.3\times12|^3=17.576$ 倍。若线性预热 6 步，前 3 步的乘数依次是 $0.4,-0.2,-0.8$，振幅只剩 $0.064$ 倍。第 4 步曲率已降到 3，即使达到峰值也能稳定。

这里**事先给定**了曲率下降。如果曲率一直是 12，任何最终长期停在 0.3 的计划都可能重新发散。[Kalra 与 Barkeshli](https://arxiv.org/abs/2406.09405) 研究了预热如何改变实际网络所到达区域的曲率。对 Adam，局部几何还会被预条件和梯度记忆改变，上面的数值只能用来理解机制。

## 余弦衰减与噪声下限

靠近谷底以后，若每个批次的梯度都带着零均值、方差为 $v$ 的独立噪声 $\xi_t$，则 $x_{t+1}=(1-\eta\lambda)x_t-\eta\xi_t$。两边平方取期望，交叉项因 $\mathbb E[x_t\xi_t]=0$ 消失。设 $q_t=\mathbb E[x_t^2]$：

$$
\begin{aligned}
q_{t+1}&=(1-\eta\lambda)^2q_t+\eta^2v,\\
q_\infty[1-(1-\eta\lambda)^2]&=\eta^2v,\\
q_\infty&=\frac{\eta v}{\lambda(2-\eta\lambda)}.
\end{aligned}
$$

最后两步假设固定学习率满足 $0<\eta\lambda<2$ 且已经达到稳态。减小学习率可以压低稳态波动。旧偏差消失得快不快，要看乘数的**绝对值**。因为噪声均值为零，取期望得到

$$
|\mathbb E[x_t]|=|1-\eta\lambda|^t|\mathbb E[x_0]|.
$$

当 $0<\eta\lambda<1$，继续降速会让旧偏差消失得更慢。当 $1<\eta\lambda<2$，朝 1 降低乘积反而会加速收缩。例如从 1.8 降到 1.2，每步保留的偏差幅度由 80% 降到 20%。在 $\eta\lambda=1$ 时，一步就能消掉旧均值，但仍会引入新噪声。

<<< @/examples/noise_floor.py

训练后期逐步降速是一种折中。时变学习率的瞬时误差通常还没达到对应稳态。

取总步数 $T$、预热步数 $0<W<T$，从 $t=1$ 开始计数。要让衰减部分起点和终点都平滑，先把时间映到 $u=(t-W)/(T-W)\in[0,1]$。余弦在 $0,\pi$ 分别为 $1,-1$，平移缩放成 $(1+\cos(\pi u))/2$，再映射到目标区间：

$$
\eta_t=\begin{cases}
\eta_{\max}t/W,&t\le W,\\
\eta_{\min}+(\eta_{\max}-\eta_{\min})
\frac{1+\cos(\pi u)}2,&W<t\le T.
\end{cases}
$$

余弦段的导数正比于 $-\sin(\pi u)$，在两端为零。与线性段连接处函数值连续，左右斜率不同。这个选择来自平滑插值需求，前面的噪声公式并未唯一指定余弦。

<figure>
<svg viewBox="0 0 540 205" role="img" aria-label="前 10% 步数线性预热，随后沿半个余弦周期平滑衰减至峰值的十分之一">
<path d="M44 12V171H519M89 171V24H44M44 156H500" stroke="currentColor" opacity=".4" fill="none" stroke-dasharray="4 3"/>
<path d="M44 171L89 24" stroke="var(--warm)" stroke-width="3" fill="none"/>
<path d="M89 24C157.5 24 226 55.4 294.5 90C363 124.6 431.5 156 500 156" stroke="var(--vp-c-brand-1)" stroke-width="3" fill="none"/>
<g fill="currentColor" font-size="14"><text x="3" y="28">峰值</text><text x="85" y="112">预热</text><text x="258" y="46">余弦衰减</text><text x="33" y="192">0</text><text x="82" y="192">W</text><text x="496" y="192">T</text><text x="452" y="143">下限</text></g>
</svg>
<figcaption>橙色段压小起始更新，紫色段逐步减小后期波动。图中的 10% 是演示值，预热长度应结合早期日志确定。</figcaption>
</figure>

<<< @/examples/schedule.py

程序把峰值设在第 6 步，下限设在第 60 步。实践中要确认学习率究竟在更新前还是更新后设置。若改变全局批量，预热 1000 步覆盖的 token 数也会变化。下一节讨论在相同数据预算下如何比较。
