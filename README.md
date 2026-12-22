# 大模型训练动力学 · LLM Training Dynamics

**[在线阅读](https://jackeylove1.github.io/llm-training-dynamics/)** · [从第 0 章开始](https://jackeylove1.github.io/llm-training-dynamics/chapters/start/roadmap.html) · [综合实验](https://jackeylove1.github.io/llm-training-dynamics/lab.html) · [符号与实验指南](https://jackeylove1.github.io/llm-training-dynamics/guide.html)

学习率加倍以后，损失为什么会从平稳下降变成来回震荡？在[梯度下降实验](https://jackeylove1.github.io/llm-training-dynamics/chapters/optimization/descent.html#experiment)里，把动量调到 0，再把学习率从 0.24 调到 0.26。观察轨迹在 0.25 两侧的变化，然后用书中的递推式解释这个临界值。

<a href="https://jackeylove1.github.io/llm-training-dynamics/chapters/optimization/descent.html#experiment"><img src="assets/gradient-descent.png" width="500" alt="点击进入梯度下降实验，调整学习率、动量和训练步数，观察二次损失等高线上的轨迹"></a>

面向掌握基础微积分、线性代数和概率论的读者。全站包含 8 章 25 篇中文教程、1 个 CPU 综合实验及查阅指南。站点完全本地构建，阅读时不需要远程图片、字体、公式服务或搜索 API。

## 章节导航

| 章节 | 重点 | 试一试 |
| --- | --- | --- |
| [0 · 导论](https://jackeylove1.github.io/llm-training-dynamics/chapters/start/roadmap.html) | 交叉熵与每一步更新 | [手算一个 token 的损失](examples/token_loss.py) |
| [1 · 数学与优化](https://jackeylove1.github.io/llm-training-dynamics/chapters/optimization/geometry.html) | 高维几何、梯度下降、动量与 AdamW | [学习率与动量](https://jackeylove1.github.io/llm-training-dynamics/chapters/optimization/descent.html#experiment) |
| [2 · 前向与反向传播](https://jackeylove1.github.io/llm-training-dynamics/chapters/propagation/signal.html) | 初始化、残差与归一化 | [跨层信号传播](https://jackeylove1.github.io/llm-training-dynamics/chapters/propagation/signal.html) |
| [3 · Transformer](https://jackeylove1.github.io/llm-training-dynamics/chapters/transformer/attention.html) | 注意力、学习率调度与批量 | [注意力熵](https://jackeylove1.github.io/llm-training-dynamics/chapters/transformer/attention.html) |
| [4 · 宏观规律与前沿现象](https://jackeylove1.github.io/llm-training-dynamics/chapters/frontiers/scaling.html) | 计算最优分配、涌现、顿悟、损失尖峰与数值精度 | [比较 6 条训练曲线](https://jackeylove1.github.io/llm-training-dynamics/chapters/frontiers/grokking.html) |
| [5 · 数据配比与遗忘](https://jackeylove1.github.io/llm-training-dynamics/chapters/data/tokens.html) | 有效 token、梯度冲突与数据顺序 | [混合两个领域的梯度](https://jackeylove1.github.io/llm-training-dynamics/chapters/data/mixture.html) |
| [6 · 曲率诊断与学习速度](https://jackeylove1.github.io/llm-training-dynamics/chapters/measurement/curvature.html) | Hessian 向量积、稳定性边缘与神经切线核 | [跟踪曲率变化](https://jackeylove1.github.io/llm-training-dynamics/chapters/measurement/edge.html) |
| [7 · 微调与偏好优化](https://jackeylove1.github.io/llm-training-dynamics/chapters/posttraining/sft.html) | SFT、LoRA 与 DPO | [调节偏好间隔](https://jackeylove1.github.io/llm-training-dynamics/chapters/posttraining/dpo.html) |

## 本地阅读

推荐使用 Node.js 22 或 24 和 npm。克隆后进入项目目录运行。

```bash
npm ci
npm run docs:dev
```

需要预览生产构建时运行以下命令。

```bash
npm run docs:build
npm run docs:preview
```

浏览器打开终端显示的本机地址。产物在 `.vitepress/dist/`。重新构建后请重启生产预览服务，以加载新资源清单。开发期间可直接用带热更新的 `docs:dev`。

[审查记录](REVIEW.md) 列出本轮修正、反例与新增章节。

## 验证

```bash
npm run docs:build
npm run check:site
```

站点测试会临时启动本机预览并使用无头 Chrome，结束后自动关闭。默认寻找 Google Chrome，也可设置环境变量 `CHROME_PATH` 指向可用的 Chromium 可执行文件。测试会比较源码与 SSR 中的公式、代码和图表，校验站内链接、离线资源、搜索、三种页面宽度与交互实验读数。更新章节、增删示例或组件后，记得同步更新 `tests/check-site.mjs` 中的数量断言。

下面的命令会单独运行 Python 示例。阅读网页和构建网站仅需 Node.js 及其依赖。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
npm run check:examples
```

脚本在临时目录运行 41 份示例，包含 3 个种子各 2 组模加法实验及 2 组微型 Transformer 训练。在本次验证的环境中，还可运行 `STRICT_REPLAY=1 npm run check:examples` 对 6 条模加法曲线逐点复核。跨硬件或跨版本可能出现浮点差异。详见 [实验指南](guide.md)。不使用 uv 时可用 `python3.12 -m venv .venv` 和 `python -m pip install -r requirements.txt`。

## 发布 GitHub Pages

源码保存在 `main`。默认构建使用根路径，Pages 版从 [package.json](package.json) 的 `homepage` 读取站点前缀。若部署到另一个仓库，请同步修改 `homepage`、`repository.url` 与本文中的链接。

```bash
npm run docs:pages
npm run check:pages
```

拥有仓库写权限的维护者可以使用以下命令重新构建、验证和发布网站。发布前应先推送相应的源码更改。首次使用时，在仓库的 Settings → Pages 中选择从 `gh-pages` 分支的根目录发布。

```bash
npm run pages:publish
```

等发布完成后，在保留同一次构建产物的目录运行 `npm run check:pages -- --remote`。测试会从线上读取每个资源与本地文件比较，再用浏览器复查导航、公式、搜索与交互。

## 可选的内部部署

[部署脚本](deploy/) 还支持基于 SSH 的私有预览，以及从共享文件系统读取静态资源的内网预览服务。普通本地构建和 GitHub Pages 无需配置这两种方式。

如需使用，复制 [配置模板](deploy/intranet.example.json) 为 `deploy/intranet.json`，填写有权限的 SSH 主机别名、部署根目录、预览服务地址和共享目录。共享目录与部署根目录须是同一父目录下的不同路径。真实配置仅保留在本机，不进入版本库。

- `npm run cml:share` 发布至已有的文件预览服务。服务需支持 `/view/<绝对路径去掉开头的斜杠>`，并正确返回 HTML、CSS、JavaScript 和字体。此版本的首页为 `home.html`。
- `npm run cml:publish` 在远端 Linux 开发机上启动或更新私有预览。它需要 Python 3.10+、tmux、curl、tar、flock 和常见的 GNU 命令。服务仅监听回环地址。
- `npm run cml:connect` 重建本机到私有预览的 SSH 转发。

## 维护

- `.vitepress/catalog.ts` 是首页和侧边栏共用的目录。正文按章节放在 `chapters/` 下。
- `.vitepress/config.mts` 使用 VitePress 的 MathJax 支持和本地搜索。Mermaid 围栏用 beautiful-mermaid 构建成内联 SVG，测试另用 Mermaid 官方解析器校验语法。当前样式以 flowchart 为主。
- `.vitepress/theme/components/` 包含首页和 8 个 Vue 实验。章节数和文章数由目录自动计算。
- 正文通过 `<<< @/examples/文件名.py` 引用实际代码。`examples/grokking*.json` 和 `examples/control*.json` 是模加法曲线的实测记录。手动运行 `grokking.py` 会更新对应文件，复测用 `npm run check:examples` 可保留原始记录。
- `lab.md` 解释每个训练指标的计算时机，并附可复现的基准读数。所有实测均为教学用的 CPU 小实验，未做生产规模训练。

## 许可

本仓库的原创文章、示例、交互组件与实验数据采用 [MIT 许可证](LICENSE)。依赖包、引用的论文及外部链接内容遵循各自的许可条款。
