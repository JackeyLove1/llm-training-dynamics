export const chapters = [
  { title: '导论与路线图', dir: 'start', desc: '从一个 token 的预测误差，追踪到下一次参数更新。', pages: [
    ['roadmap', '训练时，究竟什么在变化？']
  ] },
  { title: '数学与优化基础', dir: 'optimization', desc: '把地形拆成一组方向，判断步长何时让误差收缩。', pages: [
    ['geometry', '高维几何、损失地形与鞍点'],
    ['descent', '梯度下降与动量的稳定区间'],
    ['adam', 'Adam、AdamW 与隐式偏置']
  ] },
  { title: '前向与反向传播动力学', short: '前向与反向传播', dir: 'propagation', desc: '沿网络深度检查信号、梯度和残差通路。', pages: [
    ['signal', '信号传播与权重初始化'],
    ['residual', '残差连接与梯度流'],
    ['norm', 'LayerNorm、RMSNorm 与归一化位置']
  ] },
  { title: 'Transformer 训练动力学', short: 'Transformer', dir: 'transformer', desc: '观察注意力如何集中，再把学习率与批量放到同一条时间轴上。', pages: [
    ['attention', '注意力的梯度与熵坍缩'],
    ['schedule', 'Warmup 与余弦退火'],
    ['batch', '梯度噪声与临界批量']
  ] },
  { title: '宏观规律与前沿现象', dir: 'frontiers', desc: '分配算力预算，分辨能力变化、训练异常和数值误差。', pages: [
    ['scaling', 'Scaling Laws 与计算最优分配'],
    ['emergence', '涌现与评测尺度'],
    ['grokking', 'Grokking 与延迟泛化'],
    ['spikes', 'Loss Spike 的诊断与缓解'],
    ['mup', 'μP 与宽度迁移'],
    ['precision', 'BF16、FP8 与混合精度']
  ] },
  { title: '数据配比与遗忘', dir: 'data', desc: '从有效 token 的权重出发，比较混合比例和训练顺序如何改变更新。', pages: [
    ['tokens', '梯度累积与有效 token 权重'],
    ['mixture', '数据配比与梯度冲突'],
    ['replay', '数据顺序、重放与遗忘']
  ] },
  { title: '曲率诊断与学习速度', short: '曲率与学习速度', dir: 'measurement', desc: '沿训练轨迹测量曲率，解释短暂越界和样本之间的学习速度差异。', pages: [
    ['curvature', '不存 Hessian，怎样测量曲率？'],
    ['edge', '稳定性边缘与瞬时越界'],
    ['kernel', '神经切线核与样本学习速度']
  ] },
  { title: '微调与偏好优化', dir: 'posttraining', desc: '检查监督位置，推导低秩适配的第一步和偏好学习的梯度。', pages: [
    ['sft', '监督微调中的标签移位与掩码'],
    ['lora', 'LoRA 的首步梯度与低秩约束'],
    ['dpo', 'DPO 如何改变回答偏好']
  ] }
]
export const appendix = [
  { text: '实战 · 训练微型语言模型', link: '/lab' },
  { text: '符号表与实验指南', link: '/guide' }
]
