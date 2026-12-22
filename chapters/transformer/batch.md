# 梯度噪声与临界批量

请同学估计食堂的平均排队时间。独立访问更多人能让均值更准，但如果大家刚好排在同一条队伍里，新增回答提供的信息就少得多。批量增大的收益同样取决于梯度之间的相关性。

## 平均梯度中的噪声

固定参数，记单个样本的梯度 $g_i=G+\xi_i$，其中 $G$ 是总体平均梯度，噪声均值为零、协方差为 $\Sigma=\mathbb E[\xi_i\xi_i^\top]$。取 $B$ 个独立同分布的样本，批梯度为 $\bar g=G+\frac1B\sum_i\xi_i$。对平均噪声做外积：

$$
\begin{aligned}
\operatorname{Cov}(\bar g)
&=\frac1{B^2}\sum_i\sum_j\mathbb E[\xi_i\xi_j^\top]\\
&=\frac1{B^2}\sum_i\Sigma=\frac{\Sigma}B.
\end{aligned}
$$

不同样本的交叉项为零。向量平方长度等于各分量平方和，故总噪声能量是协方差对角线之和，即迹：

$$
\mathbb E\|\bar g-G\|^2=\frac{\operatorname{tr}\Sigma}B.
$$

令它等于 $\|G\|^2$，得到简单噪声尺度 $B_{\rm simple}=\operatorname{tr}\Sigma/\|G\|^2$。当 $G$ 接近零，分母估计很不稳定。这个量是估计批量收益的起点。

如果每对标量误差都有共同相关系数 $\rho$、方差为 $\sigma^2$，则 $B(B-1)$ 个交叉项各贡献 $\rho\sigma^2$。平均后的方差变成 $\sigma^2[1+(B-1)\rho]/B$。例如 $B=100,\rho=0.1$ 时只相当于约 $100/10.9=9.17$ 个独立样本。同一段文本里的相邻 token 就可能相关。

<<< @/examples/noise.py

## 临界批量怎样进入学习率

我们想最大化一次更新带来的**期望损失下降**。先把总体损失在当前参数附近二阶展开，位移为 $-\eta\bar g$，局部 Hessian 为 $H$：

$$
L(\theta-\eta\bar g)\approx L(\theta)-\eta G^\top\bar g
+\tfrac12\eta^2\bar g^\top H\bar g.
$$

一阶项取期望得 $-\eta\|G\|^2$。令 $e=\bar g-G$，二阶项中的交叉项含 $\mathbb E[e]=0$，剩下

$$
\begin{aligned}
\mathbb E[\bar g^\top H\bar g]
&=G^\top HG+\sum_{ij} H_{ij}\mathbb E[e_i e_j]\\
&=G^\top HG+\frac{\operatorname{tr}(H\Sigma)}{B}.
\end{aligned}
$$

记 $A=G^\top HG>0$，$C=\operatorname{tr}(H\Sigma)>0$。近似下降量为 $D(\eta)=\eta\|G\|^2-\eta^2(A+C/B)/2$。令 $D'(\eta)=\|G\|^2-\eta(A+C/B)=0$，由于二阶导为负，解是极大点：

$$
\begin{aligned}
\eta_*&=\frac{\|G\|^2}{A+C/B}
=\frac{\|G\|^2}{A}\cdot\frac{B}{B+B_*},\\
B_*&=\frac{C}{A},\\
D(\eta_*)&=\frac{\|G\|^4}{2A}\cdot\frac{B}{B+B_*}.
\end{aligned}
$$

在这个局部模型里，临界批量 $B_*$ 让单步收益达到无限批量极限的一半。若 $H=hI$ 且 $h>0$，分子分母中的 $h$ 恰好抵消，得到简单噪声尺度。更一般地，把两个尺度相除：

$$
\frac{B_*}{B_{\rm simple}}=
\frac{\operatorname{tr}(H\Sigma)/\operatorname{tr}\Sigma}
     {G^\top HG/\|G\|^2}.
$$

只要噪声加权的平均曲率与梯度方向的曲率相同，两个尺度就相等。取 $H=\operatorname{diag}(1,9)$、$\Sigma=I$、$G=(1,1)^\top$，前者是 $(1+9)/2=5$，后者也是 5。虽然两个方向的曲率相差 9 倍，两个尺度仍然都是 1。若把梯度转到第一轴、保持长度不变，比值就变成 5。负曲率占主导时，二次近似甚至可能不给出有限最优解。

<<< @/examples/batch_geometry.py

<figure>
<svg viewBox="0 0 540 243" role="img" aria-label="相对单步收益随批量增长，临界批量时为一半，4 倍临界批量时为百分之八十">
<path d="M52 18V201H507" stroke="currentColor" fill="none"/>
<path d="M52 21H502M52 111H127V201M52 57H352V201" stroke="currentColor" opacity=".4" fill="none" stroke-dasharray="5 4"/>
<path d="M52 201Q60 181 67 171T82 149.57L97 133.5L112 121L127 111L145.75 101L164.5 93L202 81L239.5 72.43L277 66L314.5 61L352 57L389.5 53.73L427 51L464.5 48.69L502 46.71" stroke="var(--vp-c-brand-1)" stroke-width="3" fill="none"/>
<g fill="var(--warm)"><circle cx="127" cy="111" r="5"/><circle cx="352" cy="57" r="5"/></g>
<g font-size="14" fill="currentColor"><text x="5" y="25">100%</text><text x="12" y="62">80%</text><text x="12" y="116">50%</text><text x="46" y="222">0</text><text x="116" y="222">B*</text><text x="337" y="222">4B*</text><text x="459" y="222">批量</text><text x="139" y="133">临界点</text></g>
</svg>
<figcaption>横轴是每次更新汇总的独立样本数。批量从 B* 增至 4B*，每步收益从 50% 增至 80%，但每步要读 4 倍样本。</figcaption>
</figure>

<<< @/examples/critical_batch.py

当 $B\ll B_*$，最优步长近似正比于 $B$，这是线性缩放的一个来源。当 $B\gg B_*$，步长接近常数。这里分析的是局部 SGD。对带动量和自适应分母的 AdamW，需要另做批量扫描。[McCandlish 等](https://arxiv.org/abs/1812.06162) 也讨论了用梯度噪声尺度预估可用并行度的经验依据。

## 把推导放回训练日志

假设 8 个数据并行副本，每个副本每次读 4 条长度为 2048 的样本，累积 8 次再更新。若所有位置都有效，一步是 $8\times4\times2048\times8=524288$ 个 token。张量并行分片共享同一份输入，不再乘一次。掩码和不同有效长度存在时应汇总实际计数。

把累积次数翻倍，同样的 token 预算只有一半更新步。要判断是否值得，至少同时比较达到固定验证损失所需的 token 数和墙钟时间，并给每种批量重新选择合理的学习率。若某个配置每步更快却要多读大量样本，吞吐量一项无法回答训练成本问题。实际实现还需检查 [梯度累积的分母](../data/tokens)。
