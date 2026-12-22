# DPO 如何改变回答偏好

同一道问题有两个回答，评审只说「更喜欢第一个」。这是一条相对信息。模型可以提高优选回答的概率，也可以更快地压低落选回答的概率。直接偏好优化（DPO）的一个关键问题，就是这两种变化怎样反映在损失里。

## 从受约束的奖励目标出发

固定提示 $x$，暂时略去条件记号。设候选集合有限，参考策略 $q(y)>0$，待求策略为 $\pi(y)$，回答的奖励为 $r(y)$。希望期望奖励高，同时偏离参考策略要付出代价。用 KL 散度衡量偏离，取 $\beta>0$：

$$
\mathcal J(\pi)=\sum_y\pi(y)r(y)
-\beta\sum_y\pi(y)\log\frac{\pi(y)}{q(y)}.
$$

加入概率和为 1 的约束，构造 $\mathcal F=\mathcal J+\lambda(\sum_y\pi(y)-1)$。用 $\mathrm d(u\log u)/\mathrm du=\log u+1$，逐项求导并令它为零：

$$
\begin{aligned}
0&=r(y)-\beta\left(\log\frac{\pi(y)}{q(y)}+1\right)+\lambda,\\
\log\frac{\pi(y)}{q(y)}
&=\frac{r(y)}{\beta}+\frac{\lambda}{\beta}-1,\\
\pi(y)&=q(y)e^{r(y)/\beta}e^{\lambda/\beta-1}.
\end{aligned}
$$

最后一个因子与回答无关。令 $Z=\sum_y q(y)e^{r(y)/\beta}$，由归一化可知该因子是 $1/Z$。二阶导数为 $-\beta/\pi(y)<0$，不同坐标的交叉导数为零，目标严格凹，所以得到唯一最优解。取对数再移项：

$$
\pi^*(y)=\frac{q(y)e^{r(y)/\beta}}{Z},
\qquad
r(y)=\beta\log\frac{\pi^*(y)}{q(y)}+\beta\log Z.
$$

## 为什么不必计算所有回答的归一化常数

设优选回答为 $w$、落选回答为 $l$。Bradley–Terry 模型假设评审偏好 $w$ 的概率是 $\sigma(r(w)-r(l))$，其中 $\sigma(z)=1/(1+e^{-z})$。同一提示下两份奖励有相同的 $\beta\log Z$，做差后消掉。

[DPO 原论文](https://arxiv.org/abs/2305.18290) 用可训练策略 $\pi_\theta$ 参数化上述隐式奖励。记相对于参考策略的对数概率比差为

$$
m=\log\frac{\pi_\theta(w)}{q(w)}
-\log\frac{\pi_\theta(l)}{q(l)}.
$$

观测到 $w$ 胜出，一对样本的负对数似然就是

$$
\ell=-\log\sigma(\beta m)
=\log(1+e^{-\beta m}).
$$

对多 token 回答，条件对数概率是各回复 token 对数概率之和。应分别沿两个回答的真实前缀计算，固定相同提示和结束符约定。若对每个回答改用 token 平均值，就改变了这里推导的序列目标。

## 梯度什么时候最强

对间隔 $m$ 求导，再把链式法则传回参数，参考策略保持冻结：

$$
\begin{aligned}
\frac{\mathrm d\ell}{\mathrm dm}
&=\frac{-\beta e^{-\beta m}}{1+e^{-\beta m}}
=-\beta\sigma(-\beta m),\\
\nabla_\theta\ell
&=-\beta\sigma(-\beta m)
\left(\nabla_\theta\log\pi_\theta(w)
-\nabla_\theta\log\pi_\theta(l)\right).
\end{aligned}
$$

当策略等于参考策略时 $m=0$，损失为 $\log2$，对间隔的导数为 $-\beta/2$。当 $m$ 很大时，偏好已被满足，系数趋零。若 $m$ 很负，系数绝对值趋近 $\beta$。实际参数梯度还取决于两份分数梯度的差。若两份方向几乎相同，即使偏好对被排反，也可能更新很小。

<PreferenceLab />

固定 $m>0$ 调大 $\beta$，一方面外面的乘数增大，一方面 sigmoid 更快饱和。两者合在一起，不能仅凭 $\beta$ 更大就断定所有样本的参数更新都更大。图里的纵轴是单对损失，右侧越来越平，曲线下方给出当前斜率。

## 一个会误导人的胜率提升

参考策略给优选、落选、其他回答的概率分别是 $(0.4,0.3,0.3)$。若新策略给出 $(0.3,0.1,0.6)$，优选概率下降，但优选与落选的比从 $4/3$ 变成 3。代入可得

$$
m=\log\frac{0.3/0.1}{0.4/0.3}=\log 2.25>0 .
$$

取 $\beta=0.5$，损失由 0.6931 降至 0.5108。相对排序获得更大间隔的同时，生成优选回答的绝对概率却从 40% 降到了 30%。这是两个策略的对比，没有假定单独用这一对样本更新一步就必然得到后者。

<<< @/examples/dpo.py

代码把三个完整回答当作三个互斥类别。因为 $\log p_w-\log p_l=z_w-z_l$，共同的 log-softmax 归一化项抵消，第三个分数的直接导数为零。在自回归模型里，两份回答走过的上下文往往不同，不可把整条序列简化成两个末位分数之差。

实际监控时，把优选和落选回答的条件对数概率分别画出来，并保留长度、间隔分布和独立的生成质量评测。训练对上的偏好损失下降，只能直接说明这个目标改善了。
