# 大模型训练动力学 · 审查记录

本轮复核原有 5 章的推导、可执行示例、公式渲染和交互图。扩写后共 8 章、25 篇教程。以下列出会改变读者判断或实验结果的发现，均已在对应文件修改。

## 影响结论的修正

| 位置 | 发现及依据 | 修正与验证 |
| --- | --- | --- |
| [学习率调度](chapters/transformer/schedule.md) | 原文将「降学习率会减慢偏差消失」推广到整个稳定区。在单位曲率下，步长从 1.8 降到 1.2，每步保留的偏差幅度从 0.8 降到 0.2。 | 区分均值收缩率和稳态二阶矩，分别讨论振荡区与非振荡区。[数值检查](examples/noise_floor.py) |
| [临界批量](chapters/transformer/batch.md) | 原文把各向同性写成两个噪声尺度相等的必要条件。Hessian 对角线为 1、9，平均梯度为 (1,1)、噪声协方差为单位阵时，两个尺度都等于 1。 | 推导尺度之比，补入只转动梯度后比值变为 5 的对照。[反例](examples/batch_geometry.py) |
| [信号传播](chapters/propagation/signal.md) | 仅从权重均值为零无法推出 ReLU 后二阶矩减半。等概率取 2、−1、−1 时，二阶矩从 2 变为 4/3。 | 明确使用对称分布这一充分条件，检查前向和反向的倍率。[验证](examples/initialization.py) |
| [混合精度](chapters/frontiers/precision.md) | FP32 中直接计算 `448 / 1e-38` 得到无穷大，零元素再乘它会产生 NaN。 | 修改教学示例的运算顺序，先除以块最大值、再乘格式上限，全零块独立处理。[极小值检查](examples/float8_scale.py) |
| [延迟泛化](chapters/frontiers/grokking.md) | 训练集满分后，交叉熵仍有下降空间，但参数共享意味着每一步未必扩大每个样本的间隔。无衰减组的留出零分也不能单凭总分归因。 | 分离单个偏导与实际净更新，增加逐题预测检查。3 组实验各有 462、466、469 个预测在两次训练集查找中均命中，总数均为 481。[实验](examples/grokking.py) |

## 图表与工程修正

- [注意力热力图](.vitepress/theme/components/AttentionLab.vue) 的旧色阶在 50% 权重处不连续，容易把平滑的概率变化显示成突然加深。现在透明度是概率的连续线性函数，浏览器检查逐格比较显示值与色阶。
- [梯度下降](.vitepress/theme/components/DescentLab.vue) 的越界提示使用实际裁剪矩形，避免近似阈值与点是否可见不一致。
- [首页](.vitepress/theme/components/HomePage.vue) 的章节与篇数由目录统计。站点测试按 Markdown 源文件逐一核对构建输出、首页文章入口和展示代码。
- 扩写后在 320 px 屏幕上复现了一处行内公式溢出。[重放章节](chapters/data/replay.md) 已改成分行推导。

## 扩写内容

| 章节 | 文章 |
| --- | --- |
| 第 5 章 · 数据配比与遗忘 | [有效 token 权重](chapters/data/tokens.md) · [梯度冲突](chapters/data/mixture.md) · [重放与遗忘](chapters/data/replay.md) |
| 第 6 章 · 曲率诊断与学习速度 | [Hessian 向量积](chapters/measurement/curvature.md) · [稳定性边缘](chapters/measurement/edge.md) · [神经切线核](chapters/measurement/kernel.md) |
| 第 7 章 · 微调与偏好优化 | [监督微调与掩码](chapters/posttraining/sft.md) · [LoRA](chapters/posttraining/lora.md) · [DPO](chapters/posttraining/dpo.md) |

## 复测

按 [README](README.md) 安装依赖后，在项目根目录执行：

```bash
npm run docs:build
npm run check:site
source .venv/bin/activate
STRICT_REPLAY=1 npm run check:examples
```

站点检查覆盖 28 个页面、962 个数学表达式、10 张 Mermaid 图、8 个 Vue 交互实验、41 份展示代码及 187 个站内链接和锚点。浏览器检查使用本机 Chrome，页面宽度取 320、390、1360 px。严格重放模式会比较本地生成的 6 条模加法曲线与存档的每个采样点。跨平台复测可去掉 `STRICT_REPLAY=1`，保留趋势与阈值检查。

所有训练测量来自 CPU 小实验。梯度同步示例用单进程模拟归约，混合精度示例验证格式转换，未运行多机通信或 GPU FP8 训练。图表渲染和断言通过不能代替对所有推导的形式化证明。
