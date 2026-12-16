# 大模型中的线性结构：Beamer汇报

`main.tex` 为主文件，使用 LuaLaTeX 编译。

按汇报顺序重写的分析代码在 [../../code/README.md](../../code/README.md)；本目录保留汇报源文件与逐图复现代码。

## 文件

- `大模型中的线性结构_修订版.pdf`：汇报PDF，共28页。
- `references.bib`：本项目引用文献；沿用原版作者年份格式。
- `midcenturymodern.sty`：原样复制自提供的旧Beamer工程，未修改主题。
- `fonts/`：与旧工程相同的Tiempos英文、ming-body及ming-title中文字体。
- `figures/`：11张真实实验结果的矢量PDF。
- `图表证据索引.md`：PDF页码、图表及原始记录的对应关系。
- `plots/实验图逐张复现.ipynb`：已运行的逐图绘图代码，配套`utils`位于同目录。

## 编译

在本目录依次运行：

```sh
lualatex -interaction=nonstopmode -halt-on-error main.tex
biber main
lualatex -interaction=nonstopmode -halt-on-error main.tex
lualatex -interaction=nonstopmode -halt-on-error main.tex
```

也可以上传完整工程至Overleaf，主文件选`main.tex`，编译器选LuaLaTeX。编译本汇报不需要访问原始实验目录，矢量图已包含在工程中。

## 正文与页码

PDF第1页为封面，第2页为研究路线，第3至23页对应已确定的21个正文逻辑环节。第24、25页为参考文献，第26页为原版风格结束页，第27、28页为附录。结束页不计入页脚页数。

保留4处待补区：真实错误样例、C0逐轮距离、实际前向hook记录、实际干预前后方向坐标。没有用示意图或合成观测填充。

## 重画实验图

在`plots/`目录打开notebook，从上到下运行。数据仍读取原项目目录；换电脑时修改首个代码单元中的`PROJECT`路径。输出位于`plots/notebook_figures/`，主文件优先读取该目录；`figures/`保留发布时的PDF副本。

配色直接调用提供的`utils/palettes.py`中的`beamer_kraft`主题。QQ、C2与置信区间读取已有实验记录；AUROC、配对计分、响应均值和方向坐标按notebook中展示的计算复算。本次没有重新训练大模型或运行新的模型前向。

## Beamer专用色板

新增主题名为 `beamer_kraft`，也可作为同名离散色板使用。既有主题与默认设置保持原样。

```python
from utils import palettes
palettes.set_theme("beamer_kraft")
colors = palettes.get_palette(n=6)
```

主色和对比色分别取自模板的赭红与鼠尾草绿。`THEMES["beamer_kraft"]["background"]` 为模板米白底色，可在绘图端显式设置背景；已在随附notebook中设置预览底色；导出的SVG、PDF、PNG均使用 `transparent=True`，画布与坐标区背景透明。
