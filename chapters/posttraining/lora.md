# LoRA 的首步梯度与低秩约束

给一架固定的调音台加一条旁路。旁路先把很多输入汇总成少数几个信号，再把这些信号分给各个输出。原来的接线可以保持不动，旁路能改变的方向却受到中间通道数限制。低秩适配（LoRA）把这个想法应用到线性层。

## 矩阵形状决定能改多少

令预训练矩阵 $W_0\in\mathbb R^{d\times k}$ 冻结，输入 $x\in\mathbb R^k$。增加两个可训练矩阵 $A\in\mathbb R^{r\times k}$ 和 $B\in\mathbb R^{d\times r}$，取固定缩放 $s=\alpha/r$：

$$
h=W_0x+sB(Ax),\qquad W_{\rm eff}=W_0+sBA.
$$

对任意输入，$B(Ax)$ 都是 $B$ 的 $r$ 个列向量的线性组合，因此 $\operatorname{rank}(sBA)\le r$。受限的是**增量**，原矩阵加上增量后仍可能满秩。

可训练参数从 $dk$ 个变为 $rk+dr=r(k+d)$ 个。例如 $d=k=4096,r=8$，有 65536 个可训练参数，占原矩阵的 $1/256$。这只比较这一层可训练的权重，训练显存还包括冻结的基座、激活、梯度和优化器状态。

```mermaid
flowchart LR
  X["输入 x"] --> W["冻结 W₀"]
  X --> A["降到 r 维"] --> B["升到 d 维并缩放"]
  W --> S(("＋"))
  B --> S
  S --> Y["输出"]
```

## 两个因子怎样收到梯度

把整个网络传给有效矩阵的梯度记为 $G=\partial L/\partial W_{\rm eff}$。先把某个元素写开：

$$
(W_{\rm eff})_{ij}=(W_0)_{ij}+s\sum_{u=1}^rB_{iu}A_{uj}.
$$

对 $B_{ab}$ 求导，只有 $i=a,u=b$ 的项保留。再乘上每条路径的上游梯度并求和：

$$
\begin{aligned}
\frac{\partial L}{\partial B_{ab}}
&=\sum_{ij}G_{ij}\,s\mathbf1_{i=a}A_{bj}\\
&=s\sum_jG_{aj}A_{bj}
=(sGA^\top)_{ab}.
\end{aligned}
$$

对 $A_{ab}$ 则只有 $u=a,j=b$ 的项保留：

$$
\frac{\partial L}{\partial A_{ab}}
=s\sum_i B_{ia}G_{ib}
=(sB^\top G)_{ab}.
$$

[LoRA 原论文](https://arxiv.org/abs/2106.09685) 使用随机初始化的 $A$ 和全零的 $B$。于是初始旁路对输出的贡献为零，$\nabla_A L=0$，而 $\nabla_B L=sGA^\top$ 通常非零。若两者都初始化为零，两份数据梯度都会消失，普通梯度下降无法让旁路启动。

## 第一步朝哪个方向走

先只看无动量、无衰减、两个参数组采用相同步长的 SGD。令 $G_0$ 为初始梯度。代入刚求出的结果：

$$
\begin{aligned}
A_1&=A_0,\qquad B_1=-\eta s G_0 A_0^\top,\\
W_1-W_0&=sB_1A_1\\
&=-\eta s^2G_0 A_0^\top A_0 .
\end{aligned}
$$

全量 SGD 的更新是 $-\eta G_0$。这里右侧多了一个半正定矩阵 $A_0^\top A_0$ 和缩放 $s^2$。如果某个输入方向 $v$ 满足 $A_0v=0$，那么第一步对这个方向的输出改变量严格为零。若 $A_0$ 的行正交归一，$A_0^\top A_0$ 才是到行空间上的正交投影。一般随机矩阵还会在子空间内改变各方向尺度。

<<< @/examples/lora_step.py

代码构造了一个 $5\times4$ 的线性层，旁路宽度为 2。自动微分得到首步 A 梯度范数为 0、B 梯度范数约为 11.334，有效矩阵位移的秩为 2。把 $B$ 的初始化换成小随机值，会发生什么？此时模型初始输出已改变，A 通常也能收到梯度。

## 从第二步起，子空间会移动

当 $B$ 不再为零，写 $A'=A+\Delta A$、$B'=B+\Delta B$，把乘积逐项展开：

$$
\begin{aligned}
\Delta W_{\rm eff}
&=s[(B+\Delta B)(A+\Delta A)-BA]\\
&=s(B\Delta A+\Delta B A+\Delta B\Delta A).
\end{aligned}
$$

固定当前参数和梯度，代入 SGD 位移，前两项给出 $-\eta s^2(BB^\top G+GA^\top A)$，最后一项是步长的二阶量。因子都在学习，最初被屏蔽的方向以后可能打开。比较不同秩时，固定 $\alpha$ 也会改变 $s$，应分别记录可训练参数量、实际缩放和同一批输入上的输出变化。

AdamW 还会对两个因子的梯度分别归一化并施加衰减。即便初始 A 的数据梯度为零，若它收到显式零梯度且所在参数组有衰减，它仍可能被收缩。因此不要将这里的首步 SGD 公式直接用作 AdamW 的精确更新式。
