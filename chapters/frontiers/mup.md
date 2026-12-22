# μP 与宽度迁移

把一个隐藏层的宽度从 256 扩到 4096，原来调好的学习率还能用吗？先想象一排人一起拉绳。随机使力时，正负抵消，总力的典型大小按人数的平方根增长。听到口令后大家朝同一方向拉，总力就按人数增长。初始化和训练更新恰好可能落在这两种不同的情形里。

## 前向稳定还缺什么

取隐藏矩阵的一行 $w$，输入 $x$ 的宽度为 $n$，输出一个标量 $h=\sum_i w_i x_i$。为单独考察宽度，令 $x_i\in\{-1,1\}$，固定不动。权重独立初始化为零均值、方差 $1/n$。利用交叉项为零：

$$
\mathbb E[h]=0,\qquad
\mathbb E[h^2]=\sum_i x_i^2\mathbb E[w_i^2]
=n\cdot\frac1n=1.
$$

这说明初始输出的均方根不随宽度改变。现在观察同一输入在一步学习后的变化。记上游标量梯度为 $\delta\ne0$，则 $\partial L/\partial w_i=\delta x_i$。Adam 首步忽略 $\epsilon$ 及衰减时，更新近似为

$$
\Delta w_i=-\eta_n\frac{\delta x_i}{|\delta x_i|}
=-\eta_n\operatorname{sign}(\delta)x_i .
$$

将所有权重的影响加起来，得到

$$
\begin{aligned}
\Delta h&=\sum_i x_i\Delta w_i\\
&=-\eta_n\operatorname{sign}(\delta)\sum_i x_i^2\\
&=-n\eta_n\operatorname{sign}(\delta).
\end{aligned}
$$

每项符号相同，无法用初始化时的独立性消掉交叉项。若希望 $|\Delta h|$ 随宽度保持常数量级且不消失，就要令 $\eta_n\propto1/n$。设基准宽度为 $n_0$，基准学习率为 $\eta_0$，代入 $\eta_n=\eta_0n_0/n$ 就能让每次位移都为 $n_0\eta_0$。

<figure>
<svg viewBox="0 0 530 181" role="img" aria-label="独立符号贡献互相抵消，对齐的更新贡献同向累加">
<defs><marker id="tipMu" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="context-stroke"/></marker></defs>
<g font-size="15" fill="currentColor"><text x="12" y="38">随机贡献</text><text x="12" y="122">对齐贡献</text><text x="429" y="45">约 √n</text><text x="429" y="131">约 n</text></g>
<g stroke="var(--vp-c-brand-1)" stroke-width="2.5" marker-end="url(#tipMu)"><path d="M115 41h36"/><path d="M199 41h-36"/><path d="M213 41h36"/><path d="M263 41h36"/><path d="M349 41h-36"/><path d="M363 41h36"/></g>
<g stroke="var(--warm)" stroke-width="2.5" marker-end="url(#tipMu)"><path d="M115 125h36"/><path d="M163 125h36"/><path d="M213 125h36"/><path d="M263 125h36"/><path d="M313 125h36"/><path d="M363 125h36"/></g>
</svg>
<figcaption>用未归一化、单项大小为 1 的贡献比较求和规律。上行描述随机和的典型尺度，下行是对齐后的确定性累加。</figcaption>
</figure>

<<< @/examples/width.py

保持学习率 0.001 时，输出位移从约 0.256 增至 4.096。采用反比步长后都约为 0.256。代码只抽取一行，使用固定上游梯度，直接验证相干累加这一环。

## 把局部例子放进 μP

最大更新参数化（Maximal Update Parametrization，μP）关注的是扩大宽度时，隐藏特征仍能以合适的量级学习。[Yang 等](https://arxiv.org/abs/2203.03466) 给出了成套的参数化与迁移实验。不同的张量有不同的输入、输出维度，不能把上面的单行结果应用到所有参数。

| 张量角色 | 扩宽时的变化 | 实现时检查 |
| --- | --- | --- |
| 词嵌入 | 词表固定，隐藏维增大 | 逐行查表没有对隐藏维求和，单独处理输入增益 |
| 隐藏线性层 | 输入和输出维都随宽度变化 | 核对初始化方差及 Adam 参数组的宽度倍率 |
| 归一化增益与偏置 | 逐坐标缩放或平移 | 不按双宽度矩阵处理 |
| 读出层 | 隐藏维增大，词表固定 | 联合检查输出倍率、初始方差与学习率 |

例如固定词表的读出 $z=\sum_i r_i h_i$，若训练使 $r_i h_i$ 的均值变成常数，读出会按 $n$ 增长。在前向显式除以宽度倍率是一种控制方式。另一种参数化可能把尺度吸收到权重和学习率里。两套写法叠加会重复缩放。

## 实操时先看坐标，再调超参数

1. 选一个小基准模型和一个只改变宽度的模型，标出会增长的维度。固定头数与固定头维会改变不同的轴，尤其要记录注意力分数的缩放约定。
2. 取同一批输入，在初始化、更新 1 步、更新数步后，记录各层平均绝对激活、输出 RMS 和同一输入的特征变化 RMS。宽度扩大 4 倍时，检查是否出现接近 4 倍或缩到 1/4 的系统偏差。
3. 先解决参数组、共享权重和读出层的尺度问题，再在小模型扫描基础学习率。在较大模型上保留少量邻近值复核最优区间。若同时改深度、序列长度或批量，单独评估这些变化。

可以对照 [μP 参考实现中的基准形状和坐标检查](https://github.com/microsoft/mup) 与 [MuAdam 的参数分组](https://github.com/microsoft/mup/blob/main/mup/optim.py)。超参数迁移的收益要看实际验证曲线，首步尺度相同只是一个必要的排错信号。
