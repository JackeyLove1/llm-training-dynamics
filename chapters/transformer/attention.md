# 注意力的梯度与熵坍缩

阅读「她把书放在桌上，然后翻开它」时，模型需要在可见的词里寻找相关线索。把当前位置的查询 $q$ 看成检索条件，把历史位置的键 $k_j$ 当作索引，值 $v_j$ 是取回的内容。注意力先决定各处读多少，再混合内容。训练时这两件事收到的梯度并不相同。

## 从点积到一行概率

单头自注意力把同一个输入矩阵 $X$ 投影成 $Q=XW_Q,K=XW_K,V=XW_V$。若输入有 $T$ 个位置，每个查询和键有 $d_k$ 个坐标，则 $QK^\top$ 的形状为 $T\times T$。取其中第 $i$ 行，对因果掩码允许的 $j\le i$ 计算

$$
s_j=\frac{q^\top k_j}{\sqrt{d_k}},\qquad
p_j=\frac{e^{s_j}}{\sum_{r\le i}e^{s_r}},\qquad
o=\sum_{j\le i}p_jv_j.
$$

为什么除以根号？假设初始化时每对分量 $q_a,k_{ja}$ 独立、均值为零、方差为 1，并且不同维度的乘积不相关。则 $\mathbb E[q_a k_{ja}]=0$，$\mathbb E[q_a^2 k_{ja}^2]=1$。于是

$$
\operatorname{Var}(q^\top k_j)=\sum_{a=1}^{d_k}\operatorname{Var}(q_a k_{ja})=d_k,
\quad
\operatorname{Var}(s_j)=\frac{d_k}{d_k}=1 .
$$

这解释了 [Transformer 原论文](https://arxiv.org/abs/1706.03762) 的点积缩放。训练后查询和键可以相关，模长也会变，这个分母无法强制方差一直为 1。

## 反传怎样在候选位置间分配

令 $Z=\sum_r e^{s_r}$。分子只依赖一个分数，分母依赖所有分数。对 softmax 使用商法则：

$$
\frac{\partial p_i}{\partial s_j}
=\frac{\mathbf1_{i=j} e^{s_i} Z-e^{s_i}e^{s_j}}{Z^2}
=p_i(\mathbf1_{i=j}-p_j).
$$

这里 $i$ 暂时改作同一行内的候选下标。记输出收到的梯度为 $g=\nabla_o L$。由 $o=\sum_i p_iv_i$ 得 $\partial L/\partial p_i=g^\top v_i$。代入并拆开求和：

$$
\begin{aligned}
\delta_j=\frac{\partial L}{\partial s_j}
&=\sum_i g^\top v_i\,p_i(\mathbf1_{i=j}-p_j)\\
&=p_jg^\top v_j-p_jg^\top\sum_i p_i v_i\\
&=p_j g^\top(v_j-o).
\end{aligned}
$$

再对点积求导，单个查询对三个通路的贡献分别是

$$
\nabla_q L=\sum_j\delta_j k_j/\sqrt{d_k},\quad
\nabla_{k_j}L=\delta_j q/\sqrt{d_k},\quad
\nabla_{v_j}L=p_jg.
$$

共享的键和值会累加来自多行的贡献。若一行几乎只选一个位置，落选者 $p_j$ 很小，胜者 $v_j-o$ 很小。在 $g,V$ 有界时分数梯度都趋小，胜者的值向量仍收到接近完整的 $g$。这给出了「检索分配难以改变、被读内容还能学」的局部机制。

<<< @/examples/attention_grad.py

代码用标量损失 $g^\top o$ 确保上游梯度正好是选定的 $g$。还可以把所有值改成同一向量，即使权重很均匀，分数梯度也为零，因为重新分配读量不会改变输出。

## 熵坍缩怎样发生

想象调大相机的对比度。对一组固定分数 $s$ 同乘 $\alpha\ge0$，令 $p_j(\alpha)\propto e^{\alpha s_j}$，用熵衡量分布有多分散。记 $Z(\alpha)=\sum_j e^{\alpha s_j}$，$\bar s=\sum_j p_js_j$。先把对数展开：

$$
H=-\sum_jp_j\log p_j
=-\sum_jp_j(\alpha s_j-\log Z)
=\log Z-\alpha\bar s.
$$

依次求导，$Z'/Z=\bar s$，$p'_j=p_j(s_j-\bar s)$，因此

$$
\begin{aligned}
\bar s'&=\sum_jp_j(s_j-\bar s)s_j
=\sum_j p_js_j^2-\bar s^2,\\
H'&=\bar s-\bar s-\alpha\bar s'
=-\alpha\operatorname{Var}_p(s)\le0.
\end{aligned}
$$

均匀分给 $m$ 个位置时 $H=\log m$，所以 $e^H$ 可以读作「相当于均匀关注几个位置」。单一最大分数在 $\alpha\to\infty$ 时独占权重。若有 $r$ 个并列最大值，极限熵为 $\log r$。

<AttentionLab />

把倍率从 0 拖到 12。观察最后一行的有效位置数，同时留意第一行从头到尾只有一个可见位置。将这两行原始熵直接平均，序列长度变化也会改变结果。实践中可按层、头、相似上下文长度分组，或对 $m>1$ 的行记录 $H/\log m$。

<<< @/examples/entropy.py

## 怎样解读训练中的低熵

[Zhai 等](https://arxiv.org/abs/2303.06296) 在多组实验中观察到注意力熵快速下降与训练不稳同时出现，并研究了限制权重谱范数的重参数化方法。稳定的复制头也可能长期低熵。判断时应看**变化速度和影响范围**。

1. 先排除掩码错误、全被遮挡的行，以及样本长度分布变化。统计要取自 attention dropout 之前。
2. 同时画出 Q/K 范数、每行最大分数与次大分数的差，以及梯度范数。若只有一个头一直很尖，先对照其任务行为。
3. 若多层熵突然下降并伴随分数范围扩大，固定检查点和输入，分别试验较小步长或 Q/K 归一化。比较验证损失和后续更新幅度，避免只优化熵这个代理指标。

上面的导数针对固定分数的整体缩放。参数更新会同时改变排序、向量方向和残差通路，因此从这条导数推不出整网梯度一定消失或爆炸。
