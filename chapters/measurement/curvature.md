# 不存 Hessian，怎样测量曲率？

想知道一块地有多弯，可以沿选定方向走一小段，观察坡度向量变了多少。参数有 $d$ 个时，完整的 Hessian 有 $d^2$ 个数。仅为了测一个方向，不必把每对参数的相互作用都存下来。

## 对梯度再求一次导

记 $L:\mathbb R^d\to\mathbb R$ 二阶连续可微，$g_i=\partial L/\partial\theta_i$，$H_{ij}=\partial g_i/\partial\theta_j$。固定向量 $v$。梯度向量沿 $v$ 的一阶展开为

$$
g(\theta+h v)=g(\theta)+hHv+o(h).
$$

所以 $Hv$ 是沿这条路走时，整个坡度向量的变化率。可以通过两次梯度的差商近似计算，但 $h$ 太小会发生相近浮点数相减。自动微分提供另一条路：先求出 $g$，与 $v$ 点乘成标量，再求梯度。

$$
\begin{aligned}
\frac{\partial(g^\top v)}{\partial\theta_j}
&=\frac{\partial}{\partial\theta_j}\sum_i g_iv_i\\
&=\sum_i v_i\frac{\partial g_i}{\partial\theta_j}
=(H^\top v)_j=(Hv)_j .
\end{aligned}
$$

最后一步用了混合偏导的对称性。若 $v$ 由当前参数算出又保留了计算图，乘法求导还会带出额外的 $(\partial v/\partial\theta)^\top g$。所以例子中用 `detach()` 固定探针，用 `create_graph=True` 保留第一次求导的操作。

```mermaid
flowchart LR
  A["标量损失"] --> B["梯度 g"]
  B --> C["点积成标量"]
  V["固定探针 v"] --> C
  C --> D["再求导得到 Hv"]
```

若 $v$ 是单位向量，再点乘一次得到 $v^\top Hv$，就是沿该方向的二阶导。非单位向量要除以 $v^\top v$，这称为 Rayleigh 商。

## 幂迭代究竟锁定哪条轴

每轮把 $v$ 替换为 $Hv/\|Hv\|$。把初始向量写成正交特征向量的组合 $v_0=\sum_i c_iq_i$。先忽略归一化，因为每次只是整体乘一个正数：

$$
Hv_0=\sum_i c_i\lambda_iq_i,\qquad
H^k v_0=\sum_i c_i\lambda_i^kq_i.
$$

记绝对值最大的特征值为 $\lambda_*$。若它唯一、非零，且 $c_*\ne0$，其他分量相对它的幅度为

$$
\frac{|c_i|}{|c_*|}
\left|\frac{\lambda_i}{\lambda_*}\right|^k
\longrightarrow0.
$$

所以迭代趋近的是**绝对值最大**的特征方向。如果对应负特征值，箭头每步会反向，Rayleigh 商仍会保留负号。取

$$
H=\begin{pmatrix}2&1\\1&-4\end{pmatrix},\qquad
\det(H-\lambda I)=\lambda^2+2\lambda-9 .
$$

解二次方程得 $\lambda=-1\pm\sqrt{10}$。幂迭代测得约 $-4.1623$，代数最大值却是 $2.1623$。把前者的绝对值直接用于 [梯度下降的正曲率阈值](../optimization/descent)，会把鞍点上的不同方向混在一起。

## 随机探针怎样估计总曲率

若只想看特征值的和，也就是迹，可以投出一组独立、等概率取 $+1,-1$ 的坐标 $r_i$。异坐标乘积期望为 0，同一坐标平方为 1：

$$
\mathbb E[r^\top Hr]
=\sum_{ij}H_{ij}\mathbb E[r_ir_j]
=\sum_i H_{ii}=\operatorname{tr}H .
$$

这个估计没有除以 $r^\top r$，除以 $d$ 后对应平均特征值。对上面的二维矩阵，$(1,1)$ 和 $(1,-1)$ 分别给出 0 与 $-4$，平均是 $-2$。每一支探针单独看都偏离真实值。正负曲率还可能彼此抵消，迹接近零无法排除很陡的方向。

<<< @/examples/hvp.py

代码里的显式矩阵只用作小规模答案核验。真实模型中还需为二阶求导保留中间激活，省掉 $d^2$ 个元素并不等于免费。遇到不支持二阶导的融合算子，可以在可控子网络上换成可微参考实现，先比较前向和一阶梯度是否一致。

## 放到训练日志里

固定检查点、批次、监督分母和随机状态。迭代的每一步都要乘同一个矩阵，若每次换样本，前面的 $H^k$ 推导就失效。报告 Rayleigh 商外，最好计算残差 $\|Hv-\lambda v\|$。残差小表示它近似某条特征轴，仍需检查是否找到了目标轴。

若需要代数最大特征值，可以用对称矩阵的 Lanczos 方法在小型子空间中同时保留正负谱信息，或者在已知下界时平移矩阵。比如已知 $\lambda_{\min}\ge-5$，对 $H+5I$ 做幂迭代后再减去 5，排序就与代数大小一致。将曲率和学习率放在一起读，还得注意下一篇里的时间变化。
