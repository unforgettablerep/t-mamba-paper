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
4. **实验**（第 5 节）：合成时滞、气压、11 个公开数据集（L = 96）、消融，以及在同一个训练循环里重跑的 OLinear（ETTm1、Weather）。
   第 5.4 节和附录 E 是在同一台 4 核机器上和六个自己训练的基线比较的效率、鲁棒性、超参数敏感性和个例。
   时滞实验里还有两个对照：LIFT（官方代码）和经典的向量自回归。

**状态：** 11 个数据集 × 4 个预测长度全部跑完，ETTh1、ETTh2、ETTm1、ETTm2、Weather、Exchange 各 3 个种子，ECL、Traffic、Solar、PEMS04、PEMS08 各 1 个种子。消融是 1 个种子：主要部分在最短的预测长度上覆盖全部数据集；全部 13 个变体在 ETTh2、ETTm1、Weather、Exchange 上跑了四个预测长度，在 Solar 和 PEMS08 上跑了最短的一个。敏感性是 3 个种子。附录 E 的基线是 1 个种子。表 3 是已有种子的平均。

和之前版本的区别：最早的 CarryMamba 按数据集选择开关和学习率，还有一种“跨窗口不清零”的协议，这两样早已去掉。上一版 T-Mamba 还会按验证误差在“闭式解”和“训练后的模型”之间二选一，
等于在部分任务上没有用训练过的模型；现在这个选择也去掉了，改为两条各有自己权重的流的加权平均；训练里加入取反的窗口作为先验，份量对所有数据集都固定。全部数字用唯一的一套配置重新跑过。

## 改名

方法名只在 `main.tex` 的 `\newcommand{\model}{T-Mamba}` 定义一次。标题在 `main.tex` 的 `\icmltitle` 和 `\icmltitlerunning`。
医学图像领域已经有一个同名的 T-Mamba（牙齿分割，2024），投稿前请考虑是否换名。

## 目录

| 路径 | 内容 |
|---|---|
| `main.tex`、`sections/` | 正文与附录 |
| `results/` | 实验结果，每行一次运行；来自 `t-mamba` 的训练脚本 |
| `tables/src/make_tables.py` | 由 `results/` 生成全部表格、正文里的数字（`tables/numbers.tex`，正文用 `\val{...}` 引用）和数据图的源文件；它会导入同目录的 `studies.py`（效率、消融、鲁棒性、敏感性、个例）和 `common.py`，并逐条检查正文里的结论是否还成立 |
| `tables/src/baselines.py` | 其他模型的公开结果，逐项注明来源 |
| `figures/src/` | 图的 TikZ / pgfplots 源文件；`bash figures/src/build.sh` 生成 `figures/*.pdf` |
| `references.bib` | 参考文献 |

重新生成：

```bash
python3 tables/src/make_tables.py        # 只用标准库；缺的运行会列出来，表里显示为灰色横线
bash figures/src/build.sh                # 需要 pdflatex、TikZ、pgfplots、standalone
latexmk -pdf main.tex
```

## 数字的来源

- **T-Mamba、S-Mamba 放置实验、向量自回归、LIFT、气压数据上的 OLinear、附录 D.6 里的 OLinear 对照**：自己跑的，全部在 4 核 CPU 上，原始记录在 `results/`。
- **第 5.4 节和附录 E 的六个基线**：用官方模型代码自己训练的（OLinear 用官方脚本里每个数据集各自的设置，其余每个模型一套设置，没有调参；DLinear 多了一步窗口归一化，记录里的 `DLinear-raw` 是不加这一步的官方原版），记录在 `results/baselines.jsonl`、`robustness.jsonl`、`efficiency.jsonl`、`scaling.jsonl` 和 `cases/`。附录 E.1 的表把它们和论文公布的误差放在一起；其中 iTransformer、PatchTST、DLinear 的公布值抄自 S-Mamba 论文的表 3 和表 4，TimeMixer 的抄自 MillGNN 论文的表 2，都不是直接抄自这几个模型自己的论文。
- **表 3 的其他模型**：引用论文，没有重跑。
  - OLinear、TimeMixer++：对照过 OLinear 论文的表；TimeFilter：对照过 PMLR 上的原文；TimePro：对照过其官方仓库的结果图；S-Mamba：对照过 S-Mamba 论文的表。
  - **vLinear（2026）**：打不开原文，数字来自搜索引擎对原文表格的摘录；Exchange 和 PEMS04 没有找到，表里留空。**投稿前必须对照原文。**
  - **GTR**：抄自同伴仓库 `Mamba-DLT-paper` 的 `tables/src/reported.py`。ECL 和 PEMS04 两项已经和它官方仓库里的海报核对一致，其余**投稿前请对照原文**。
- 模板文件（`icml2026.sty`、`icml2026.bst` 等）和大部分参考文献条目取自 `Mamba-DLT-paper`；新加的条目（Mamba-3、vLinear、TimePro、AdaMamba、ASGMamba、LagLLM、
  Harvey、DeepState、Breiman 等）由检索结果整理，页码等信息请再核对。

## 投稿前要做的事

- 用 GPU 按完整训练量重跑大数据集（ECL、Traffic、Solar、PEMS），补 PEMS03 / PEMS07，并给所有数据集跑多个种子。
- 在同一套代码里重跑表 3 的主要基线（现在只在 ETTm1、ETTm2、Weather、Exchange、ECL 上重跑了六个，1 个种子），而不只是引用。
- 测试误差在开发过程中是可见的。配置按验证集选，但稳妥的做法是在没参与开发的数据集上再验证一次。
- 换成当年的 ICML 样式文件，并按当年的要求补充清单（checklist）。
