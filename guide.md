# 符号表与实验指南

## 运行示例 {#setup}

所有代码都在项目根目录的 `examples/` 下。文章通过 VitePress 直接引用源文件，代码块右上角可以复制。阅读网页只需 Node.js 环境，执行训练示例才需要 Python。本次使用 Python 3.12 和 CPU 版运算验证。

```bash
# 在 math 目录下，使用 uv 创建独立环境
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python examples/token_loss.py
python examples/tiny_lm.py
```

也可用 `python3.12 -m venv .venv`，激活后执行 `python -m pip install -r requirements.txt`。依赖固定为本次验证的版本。跨平台、跨版本的浮点归约顺序可能不同，长训练的阈值步数尤其敏感。

## 常用符号

| 符号 | 含义 | 读图时注意 |
| --- | --- | --- |
| $t,\ell$ | 更新步、层号 | 一步可包括多个微批次 |
| $z,p,y$ | 分数、概率、目标下标 | 掩码影响概率的归一化范围 |
| $L,g,H$ | 损失、梯度、Hessian | 注意力章节的 $H$ 也表示熵 |
| $\theta,\Delta\theta$ | 参数、实际位移 | 梯度范数与位移范数不同 |
| $\eta,\beta_1,\beta_2$ | 学习率、一阶与二阶矩衰减率 | 重球法与指数平均的系数不同 |
| $J^\top$ | Jacobian 的转置 | 上游梯度为列向量，反传左乘它 |
| $\mathbb E,\operatorname{Var},\operatorname{tr}$ | 期望、方差、矩阵的迹 | 二阶矩等于方差加均值平方 |
| $B,T,d$ | 批量、序列长度、隐藏维数 | 批量单位可能是样本或有效 token |
| $N,D,C$ | 参数量、训练 token 数、训练运算量 | 规模章节使用，传播章节中 $D$ 表示深度 |
| $\epsilon$ | 分母中的稳定项 | Adam 与归一化中的位置和单位不同 |
| $H v$ | Hessian 与固定探针的乘积 | 从中能读出方向曲率 |
| $K=JJ^\top$ | 输入批次上的经验神经切线核 | 要说明输出与损失的归一化 |
| $r$ | LoRA 旁路宽度 | 有效增量的秩至多为 $r$ |
| $m,\beta$ | DPO 的相对对数比差与正系数 | 对数概率按完整回答求和 |

## 按问题找实验

| 问题 | 跳转 | 先调什么 |
| --- | --- | --- |
| loss 为什么来回跳？ | [动量沙盘](/chapters/optimization/descent#experiment) | 固定学习率 0.3，对比有无动量 |
| 激活为什么越传越大？ | [深度倍率](/chapters/propagation/signal) | 固定 96 层，比较 0.97 和 1.03 |
| 每个头在看几个位置？ | [注意力热力图](/chapters/transformer/attention) | 提高分数倍率，读末行熵 |
| 预算该分给模型还是数据？ | [计算预算](/chapters/frontiers/scaling) | 先让两个指数相同 |
| 训练集满分后还在变什么？ | [模加法实测](/chapters/frontiers/grokking) | 切换交叉熵与准确率 |
| 两类数据能同时学好吗？ | [梯度配比](/chapters/data/mixture) | 固定 120°，试试 50% 和 90% |
| 曲率越界就一定发散吗？ | [曲率诊断](/chapters/measurement/edge) | 对比第 11、12 步的两条曲率 |
| 偏好损失和回答概率是什么关系？ | [DPO 曲线](/chapters/posttraining/dpo) | 点击「文中例子」，读取斜率 |
| 如何对齐训练指标？ | [综合实验](/lab) | 比较更新前后两次测量 |

## 如何检查全套示例

激活环境后，运行 `npm run check:examples`。它会在临时目录运行每个示例，复查模加法数据的采样间隔与阈值，并验证综合实验的损失下降。单独运行 `grokking.py` 会写入图表数据文件，若只是想检查代码，优先使用临时目录中的批量测试。

## 怎样读待验证的结论

- **等式**可沿推导逐项检查，例如 softmax 的导数。先确认维度和求和范围。
- **模型近似**依赖假设，例如独立噪声、固定曲率。优先找一个能破坏该假设的反例。
- **经验结果**依赖数据和训练配置，例如算力拟合、顿悟时间。正文在相应讨论处给出论文链接或本地实验参数，比较结论时先核对横轴、预算和评价指标。
