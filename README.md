# CarryMamba 论文草稿

**Exchange States, Not Tokens: Lead–Lag Forecasting with a Carried Mamba State**，ICML 格式（`icml2026.sty`），正文 8 页以内，附录另计。
编译好的文件是 [`main.pdf`](main.pdf)。代码和实验在 `unforgettablerep/paperlib` 的 `CarryMamba/` 目录（分支 `claude/peaceful-babbage-qzmzv3`）。

> 这是用 Claude Code 写的初稿。投稿前请作者自己核对：数字、对相关工作的描述、参考文献，以及下面“投稿前要做的事”。

## 论文讲什么

1. **时滞加在哪里**（第 3 节）：同一个时滞信号放进 S-Mamba 的不同位置，用已知最优解的合成数据和 NOAA 气压衡量。起作用的不是哪一层，
   而是信号能不能越过预测起点。
2. **模型**（第 4 节）：从状态空间递推的四个性质推出：状态不必清零（日历状态 + 闭式观测器）、状态会继续运行（预测 = 自由响应）、
   状态会旋转而时滞就是旋转（变量之间在预测起点交换状态）、参数由输入选择（输入矩阵、重置、时滞）。
   交换的状态要保留水平：常用的逐窗口归一化会把领先变量的水平丢掉。
3. **实验**（第 5 节）：合成时滞、气压、11 个公开数据集（L = 96）、不清零协议、消融、同等训练量下的 OLinear 对照。
   时滞实验里还有两个对照：LIFT（官方代码）和经典的向量自回归。

**状态：** 还差一组对照（表 2 第二行，OLinear 去掉窗口归一化），其余实验都已完成。小数据集 3 个种子，大数据集（ECL、Traffic、Solar、PEMS）只有 1 个种子。

## 改名

方法名只在 `main.tex` 的 `\newcommand{\model}{CarryMamba}` 定义一次（例如改成 T-Mamba 只改这一行）。标题在 `main.tex` 的 `\icmltitle` 和 `\icmltitlerunning`。

## 目录

| 路径 | 内容 |
|---|---|
| `main.tex`、`sections/` | 正文与附录 |
| `results/` | 实验结果，每行一次运行；来自 `paperlib/CarryMamba` 的训练脚本 |
| `tables/src/make_tables.py` | 由 `results/` 生成全部表格、正文里的数字（`tables/numbers.tex`，正文用 `\val{...}` 引用）和图 3 至图 5 的源文件 |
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

- **CarryMamba、S-Mamba 放置实验、向量自回归、LIFT、气压数据上的 OLinear、附录对照表（`tables/control.tex`）里的 OLinear**：自己跑的，全部在 4 核 CPU 上，原始记录在 `results/`。
- **表 3 的其他模型**：引用论文，没有重跑。
  - OLinear、TimeMixer++：对照过 OLinear 论文的表；TimeFilter：对照过 PMLR 上的原文；TimePro：对照过其官方仓库的结果图；
    S-Mamba、iTransformer：对照过 S-Mamba 论文的表。
  - **GTR**：抄自同伴仓库 `Mamba-DLT-paper` 的 `tables/src/reported.py`。ECL 和 PEMS04 两项已经和它官方仓库里的海报核对一致，其余**投稿前请对照原文**。
- 模板文件（`icml2026.sty`、`icml2026.bst` 等）和大部分参考文献条目取自 `Mamba-DLT-paper`；新加的条目（Mamba-3、TimePro、AdaMamba、ASGMamba、LagLLM、
  Harvey、DeepState、TAFAS）由检索结果整理，页码等信息请再核对。

## 投稿前要做的事

- 用 GPU 按完整训练量重跑大数据集（ECL、Traffic、Solar、PEMS），补 PEMS03 / PEMS07，并给所有数据集跑多个种子。
- 在同一套代码里重跑主要基线，而不只是引用。
- 测试误差在开发过程中是可见的。设置按验证集选，但稳妥的做法是在没参与开发的数据集上再验证一次。
- 换成当年的 ICML 样式文件，并按当年的要求补充清单（checklist）。
