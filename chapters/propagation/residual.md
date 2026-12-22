# 残差连接与梯度流

把文章交给 50 个人依次编辑。让每个人重写全文，早期的信息很容易丢失。保留原稿、每次只加修改量，就多了一条让信息直接通过的路径。残差连接将这条路径写成恒等映射。

## 一次相加会改变什么

设 $x_\ell$ 是进入第 $\ell$ 个块的向量，$F_\ell$ 是这个块学到的修正，$\alpha$ 为分支系数。两边维度必须相同：

$$
x_{\ell+1}=x_\ell+\alpha F_\ell(x_\ell).
$$

将向量长度平方展开，并记 $q_\ell=\mathbb E\|x_\ell\|^2/d$、$r_\ell=\mathbb E\|F_\ell(x_\ell)\|^2/d$：

$$
q_{\ell+1}=q_\ell+\frac{2\alpha}d\mathbb E[x_\ell^\top F_\ell(x_\ell)]+\alpha^2 r_\ell.
$$

若对固定输入，随机分支的条件均值是零，则交叉项为零。若每个分支又近似贡献相同的 $r$，累加 $D$ 层有 $q_D=q_0+D\alpha^2r$。希望整段新增量保持常数量级，便可试 $\alpha=1/\sqrt D$。

这个推导可以被一个反例检验。若所有分支都等于同一向量 $b$，$x_D=x_0+D\alpha b$，新增位移的平方随 $D^2\alpha^2$ 增长。此时要控制位移就需要 $1/D$ 量级。分支相关性会改变答案。

## 反向为什么有一条直路

记 $J_\ell=\partial F_\ell/\partial x_\ell$，上游梯度为列向量 $g_{\ell+1}$。对第 $j$ 个输入坐标，用 $\partial x_i/\partial x_j=\mathbf1_{i=j}$：

$$
\begin{aligned}
g_{\ell,j}
&=\sum_i(\mathbf1_{i=j}+\alpha J_{\ell,ij})g_{\ell+1,i}\\
&=g_{\ell+1,j}+\alpha (J_\ell^\top g_{\ell+1})_j,\\
g_\ell&=(I+\alpha J_\ell)^\top g_{\ell+1}.
\end{aligned}
$$

两层时展开 $(I+\alpha J_0^\top)(I+\alpha J_1^\top)$，得到 $I+\alpha J_0^\top+\alpha J_1^\top+\alpha^2J_0^\top J_1^\top$。第一项没有经过任何分支矩阵，最后一项则经过两层。乘法次序很重要，矩阵一般不能交换。

```mermaid
flowchart LR
  X["输入 x"] --> F["分支 αF"]
  F --> S(("＋"))
  X -->|恒等通路| S
  S --> Y["输出 y"]
```

反向读这张图，加号把同一份上游梯度传给两侧，到输入时再加起来。若分支梯度恰好与直路反向，两者仍然可以抵消。

## 用放大镜看一个方向

把上游梯度当作箭头，分支会把另一支箭头接到它的末端。令 $\|J\|_2$ 表示单位向量能被 $J$ 拉长的最大倍数。用三角不等式及其反向形式，

$$
(1-|\alpha|\|J\|_2)\|g\|
\le \|g+\alpha J^\top g\|
\le (1+|\alpha|\|J\|_2)\|g\|.
$$

若每层 $|\alpha|\|J_\ell\|_2\le c/D$，连乘上界为 $(1+c/D)^D\le e^c$。这个最坏方向的界与前面的平均能量计算回答不同的问题。特别是 $J=-I,\alpha=1$ 会使整个块的梯度为零。

<<< @/examples/residual.py

普通链的导数是 $a^D$，残差链是 $(1+\alpha a)^D$。当 $a=0.1$ 时直路把极小的导数变成可能偏大的导数。把 $a$ 换成负值，观察分支何时削弱直路。下一篇要研究归一化插在哪条路径上。
