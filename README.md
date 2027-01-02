# T-Mamba 论文草稿

**Exchange States, Not Tokens: Lead–Lag Forecasting with a Carried Mamba State**，ICML 格式（`icml2026.sty`），正文 8 页以内，附录另计。
编译好的文件是 [`main.pdf`](main.pdf)。代码在 [t-mamba](https://github.com/unforgettablerep/t-mamba)。

> 这是用 Claude Code 写的初稿。投稿前请作者自己核对：数字、对相关工作的描述、参考文献，以及下面“投稿前要做的事”。

## 论文讲什么

1. **时滞加在哪里**（第 3 节）：同一个时滞信号放进 S-Mamba 的不同位置，用已知最优解的合成数据和 NOAA 气压衡量。起作用的不是哪一层，
   而是信号能不能越过预测起点。
2. **模型**（第 4 节）：从状态空间递推的四个性质推出：状态在窗口开始之前就在运行（周历 + 水平，闭式观测器修正）、状态会继续运行（预测 = 自由响应）、
   状态会旋转而时滞就是旋转（变量之间在预测起点交换状态）、参数由输入选择（输入矩阵、时滞）。窗口之前的状态该沿用还是清零，不事先规定：
   两条流各取一种，预测是两者的加权平均，每个变量一个权重（第 4.5 节）。
3. **一套配置**（第 4.6 节）：所有数据集用同样的模块、同样的超参数、同样的训练过程，预测一律来自完整的、训练好的模型。每一部分有多强，由训练集上的同一条交叉验证规则决定；第 5.2 节和附录 D.1 列出这条规则在每个数据集上找到了什么。
4. **实验**（第 5 节）：合成时滞、气压、13 个公开数据集（L = 96）、消融；第 5.4 节和附录 E 是与六个自己训练的基线比较的效率、鲁棒性和个例，以及超参数敏感性。
   时滞实验里还有两个对照：LIFT（官方代码）和经典的向量自回归。
5. **讨论**（第 6 节）：依次是核心结果回顾、与已有工作的比较和差异原因、研究价值、局限与后续方向。

**状态（2027 年 1 月 2 日）：** 公开基准、消融、效率、鲁棒性、敏感性和气压上的完整模型都是 GPU 结果（NVIDIA L4，PyTorch 2.8）。对比的模型换过一次：

- **表 3**：加入两个基于 Mamba 的模型，DeMa（2026，同样利用变量之间的时延）和 CMamba；去掉 GTR。线性模型只留下 OLinear 和 vLinear，它们是最强的对手。
- **第 5.4 节和附录 E**：CMamba 代替 DLinear。CMamba 目前只在 CPU 上训练过：误差和鲁棒性用 CPU 的结果，耗时和显存留空（灰色横线），ECL 没有训练过。个例要求五个模型的窗口一致，所以 ETTm2、ETTm1、Exchange 三个序列暂时都用 CPU 上训练的权重；ECL 用旧名单的 GPU 结果，不再画 DLinear，CMamba 一格留空（其余基线以前在 CPU 上只训练了 4 轮，不能用）。
- 在 GPU 上补跑之后，这些都会自动换成 GPU 的结果，见下面“换上新的 GPU 结果”。

实验的规模：

- 13 个公开数据集（新增 PEMS03、PEMS07）和气压，每个预测长度 3 个种子。
- 消融是 1 个种子：主要部分在最短的预测长度上覆盖 11 个数据集（PEMS03、PEMS07 还没有跑“去掉关系”和“去掉选择”）；全部 13 个变体在 ETTh2、ETTm1、Weather、Exchange 上有四个预测长度，在 Solar 和 PEMS08 上有最短的一个。
- 敏感性是 3 个种子，附录 E 的基线是 1 个种子。
- 仍然来自 CPU 的部分列在下面“数字的来源”里。同一批 92 次运行在 GPU 和 CPU 上的 MSE 平均相差 0.23%，最大 1.7%，比换一个随机种子的差别小。

GPU 结果改变过两处结论：

- **效率。** 在 4 核 CPU 上，T-Mamba 在 ECL 上每步最快；在 GPU 上，变量少时它每步最慢（很多小运算，Mamba-3 层没有编译好的 CUDA 核），在 ECL 上居中。它的训练显存仍然比测过的基线都少，更新步数也最少。论文按 GPU 的结果写。
- **与 OLinear 的比较。** 加入 PEMS03（更差）和 PEMS07（更好）后，13 个数据集上的符号秩检验分不出两个模型（MSE 的 p = 0.17，MAE 的 p = 0.31），论文写成“相当”，不写“更好”。

和之前版本的区别：最早的 CarryMamba 按数据集选择开关和学习率，还有一种“跨窗口不清零”的协议，这两样早已去掉。上一版 T-Mamba 还会按验证误差在“闭式解”和“训练后的模型”之间二选一，
等于在部分任务上没有用训练过的模型；现在这个选择也去掉了，改为两条各有自己权重的流的加权平均；训练里加入取反的窗口作为先验，份量对所有数据集都固定。全部数字用唯一的一套配置重新跑过。

## 改名

方法名只在 `main.tex` 的 `\newcommand{\model}{T-Mamba}` 定义一次。标题在 `main.tex` 的 `\icmltitle` 和 `\icmltitlerunning`。
医学图像领域已经有一个同名的 T-Mamba（牙齿分割，2024），投稿前请考虑是否换名。

## 目录

| 路径 | 内容 |
|---|---|
| `main.tex`、`sections/` | 正文与附录 |
| `results/` | GPU 上的实验结果，每行一次运行；来自 `t-mamba` 的脚本 |
| `results/cpu/` | 只在 CPU 上跑过的实验。`results/` 里有了同一次运行的 GPU 结果，就不再用这里的那一次，见下面“换上新的 GPU 结果” |
| `tables/src/make_tables.py` | 由 `results/` 生成全部表格、正文里的数字（`tables/numbers.tex`，正文用 `\val{...}` 引用）和数据图的源文件；它会导入同目录的 `studies.py`（效率、消融、鲁棒性、敏感性、个例）和 `common.py`，并逐条检查正文里的结论是否还成立 |
| `tables/src/baselines.py` | 其他模型的公开结果，逐项注明来源 |
| `tables/src/agreement.py` | 比较同一批运行在 GPU 和 CPU 上的误差 |
| `figures/src/` | 图的 TikZ / pgfplots 源文件；`bash figures/src/build.sh` 生成 `figures/*.pdf`。图里自己的模型统一标成 “Ours” |
| `references.bib` | 参考文献 |

重新生成：

```bash
python3 tables/src/make_tables.py        # 只用标准库；缺的运行会列出来，表里显示为灰色横线
bash figures/src/build.sh                # 需要 pdflatex、TikZ、pgfplots、standalone
latexmk -pdf main.tex
```

## 换上新的 GPU 结果

`t-mamba` 的 `scripts/gpu.sh` 把结果写到 `results/gpu/`。把里面的文件按原来的名字复制到这里的 `results/`（不用带 `weights/`），再运行上面三条命令：

| 新文件 | 代替 / 增加什么 |
|---|---|
| `baselines.jsonl`、`robustness.jsonl`、`robustness_variates.jsonl` | 里面多出 CMamba 之后，代替它的 CPU 结果，并补上 ECL |
| `efficiency.jsonl`、`scaling.jsonl` | 里面多出 CMamba 之后，补上它的参数量、耗时和显存，气泡图里也会出现 |
| `cases/*.json` | 现在 `results/cases/` 里的四个文件是旧名单（有 DLinear，没有 CMamba）。论文只用其中的 ECL，另外三个用 `results/cpu/cases/`；新文件里有了 CMamba 就改用新的 |
| `lookback.jsonl` | 新增回看长度一节（附录 D）：三个面板的图和一张表。文件不存在时论文里没有这一节 |
| `ablation.jsonl` | 里面多出 PEMS03、PEMS07 之后，消融表自动加上这两个数据集 |
| `synthetic.jsonl`、`synthetic_delays.json`、`placement.jsonl`、`relations.jsonl` | 表 1、合成数据的图和时滞追踪 |
| `noaa.jsonl`、`relations.jsonl`、`air_pressure.json` | 表 2 里除 T-Mamba 完整模型以外的各行，气压的逐站分析 |
| `rolling.jsonl`、`pems08_sensors.json` | 滚动起点验证、PEMS08 逐传感器误差 |

- `*.jsonl` 逐次运行地替换：某一次运行有 GPU 结果就用 GPU 的，没有就仍用 `results/cpu/` 里的。`*.json` 整个文件替换（`cases/*.json` 要有现在的五个模型才算数）。
- 正文和附录里“哪些在 CPU 上算”的句子也由记录生成，会跟着变；全部换完之后正文写“全部实验在一块 GPU 上完成”。
- 正文里的结论由 `make_tables.py` 逐条检查，不再成立的会标成 `WRONG`，那些句子要人工改写。

## 数字的来源

- **GPU（NVIDIA L4）**：公开基准、气压上的完整模型、全部消融、效率、敏感性，以及除 CMamba 以外的基线和它们的鲁棒性，原始记录在 `results/`。
- **CPU**：基线 CMamba 的误差和鲁棒性（`baselines.jsonl`、`robustness.jsonl`、`robustness_variates.jsonl`），以及用作者的训练脚本对它做的核对（`cmamba_check.jsonl`，ETTm1、96 步、种子 2021）、三个个例（`cases/`：ETTm2、ETTm1、Exchange）、表 1 的全部合成实验和 S-Mamba 放置实验、表 2 里除 T-Mamba 完整模型以外的各行（OLinear、LIFT、向量自回归、T-Mamba 的变体）、气压的逐站分析、时滞追踪、滚动起点验证、PEMS08 逐传感器误差，以及附录 D.6、D.7 的对照，原始记录在 `results/cpu/`，文件和 `t-mamba` 的 `results/cpu/` 相同；其中 `control.jsonl`、`leaderstates.json`、`liftleaders.json`、`memory.json`、`season.json`、`agreement.json` 是只为论文附录做的对照，`t-mamba` 里没有。
- **第 5.4 节和附录 E 的六个基线**：自己训练的，OLinear、S-Mamba、CMamba、iTransformer、TimeMixer、PatchTST。模型代码来自公开仓库（OLinear、S-Mamba、CMamba、PatchTST 用作者的仓库，iTransformer、TimeMixer 用 Time-Series-Library；S-Mamba 和 CMamba 在 GPU 上用 mamba-ssm 的 CUDA 核）。OLinear 和 CMamba 用官方脚本里每个数据集各自的设置（CMamba 没有给 Exchange 设置，用它的四套 ETT 设置里验证误差最低的一套），其余每个模型一套设置，没有调参。附录 E.1 的表把它们和论文公布的误差放在一起；CMamba 的公布值抄自它自己论文的表 11，iTransformer、PatchTST 的抄自 S-Mamba 论文的表 3 和表 4，TimeMixer 的抄自 MillGNN 论文的表 2，后三个都不是直接抄自这几个模型自己的论文。`results/` 的记录里还有 `DLinear`（多了一步窗口归一化）和 `DLinear-raw`（官方原版），现在不再参加比较；只有附录 E.1 的一句话用到它：Exchange 的 96 步上，官方原版 DLinear 的 MSE（0.077）比 T-Mamba（0.081）低。
- **表 3 的其他模型**：引用论文，没有重跑。
  - 每个数都和原文的表对照过：vLinear（[arXiv 2601.13768](https://arxiv.org/abs/2601.13768)，表 4、27、28），OLinear 和 TimeMixer++（[OLinear 论文](https://arxiv.org/abs/2505.08550)第 2 版，表 15），DeMa（[arXiv 2601.05527](https://arxiv.org/abs/2601.05527)，表 2），CMamba（[arXiv 2406.05316](https://arxiv.org/abs/2406.05316) 第 3 版，表 11；它自己没有 Exchange 和 Solar，这两个取自 DeMa 论文的表 2），TimePro（[arXiv 2505.20774](https://arxiv.org/abs/2505.20774)，表 2 和附录），S-Mamba（[arXiv 2403.11144](https://arxiv.org/abs/2403.11144)，表 2–4），TimeFilter（PMLR 上的原文）。
  - DeMa 在 PEMS 上只报了 12、24、48 步，没有 96 步，所以表里留空；CMamba 没有报 PEMS。
  - **GTR** 不再放进表里：它也是以线性层和 MLP 为主的模型，平均比 T-Mamba 弱（MSE 高 2.3%，MAE 高 5.2%），但在 ETTm1、ETTm2、ETTh2、Solar、PEMS03 上 MSE 比 T-Mamba 低。数字留在 `tables/src/baselines.py` 的 `ASIDE` 里，想放回去把它移回 `BASELINES` 就行。
- 模板文件（`icml2026.sty`、`icml2026.bst` 等）和大部分参考文献条目取自 `Mamba-DLT-paper`。参考文献共 53 条，都是 2017 年及以后的；每一条都用检索确认过存在，页码等信息请再核对。

## 投稿前要做的事

- 补齐还没有在 GPU 上跑的实验：清单和命令见 [t-mamba 的说明](https://github.com/unforgettablerep/t-mamba#还缺的-gpu-实验)，先补 CMamba 的各项（耗时和显存现在空着），再补回看长度的实验（从来没有跑过）。
- 表 3 的基线是引用的。自己重跑的六个基线只覆盖 ETTm1、ETTm2（四个长度）和 Weather、Exchange、ECL（96 步），1 个种子。
- 测试误差在开发过程中是可见的。配置按验证集选，但稳妥的做法是在没参与开发的数据集上再验证一次。
- 换成当年的 ICML 样式文件，并按当年的要求补充清单（checklist）。
