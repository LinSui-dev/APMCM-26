# 五问流程图

| 文件 | 内容 | 用途 |
| --- | --- | --- |
| [`fig_roadmap.drawio`](../figures/fig_roadmap.drawio) | 附件识别与分级、横州本地观测、格网暴露和物资分配五环节 | 可在 DrawIO 中编辑节点、颜色和连线 |
| [`fig_roadmap.pdf`](../figures/fig_roadmap.pdf) | 同一源文件的矢量导出 | 论文引言 |

实线以数据派生为依据。Q2 到 Q3 的虚线表示迁移检验，提醒读者对输入域差异和现场精度单独验证。地图及各组实验指标由各问实证脚本直接生成。

本机无可用的 DrawIO 桌面导出命令，使用 `python code/render_roadmap.py` 从原 XML 中读出文字、几何、配色及控制点后导出。已渲染并核对矢量 PDF 的连线、节点、边距和文字。源码和导出可以随同论文复现。
