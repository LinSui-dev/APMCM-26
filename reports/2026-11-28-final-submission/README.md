# APMCM A 题最终论文与复现材料

- [论文 PDF（142 页，精简附录）](Aapmcm26305273.pdf)
- [AI 使用说明 PDF](Aapmcm26305273ai.pdf)
- [第三问复算入口、数据与分析](hengzhou-event/README.md)
- [上一阶段实验、模型权重及脚本](../2026-11-28-paper-evidence/README.md)

## 下载和编辑

从 GitHub 下载当前分支的完整 ZIP 或检出分支。保留仓库目录结构。最终版源于仓库内的 [上一版论文 PDF](../APMCM-2026-A-revised.pdf)。当前仓库的底稿为 PDF，论文生成脚本内保存了本轮可编辑的新增段落、附录、图表和排版规则。底稿原有段落继续从该 PDF 载入。

| 要改的内容 | 文件 |
| --- | --- |
| 摘要、第三问正文更新、参考文献、AI 使用说明 | [format_apmcm_q3.py](paper/format_apmcm_q3.py) |
| 第三问附录 C5、C6、衍生图表 | [q3_supplement.py](paper/q3_supplement.py) |
| 新版流程图、观测时间线、双仓路线对照 | [paper_figures_final.py](paper/paper_figures_final.py) |
| 源代码清单、排除条目、双栏布局 | [trim_submission_appendix.py](paper/trim_submission_appendix.py) |
| 事件期图件判读、光谱复算、地理留出拟合 | [hengzhou-event](hengzhou-event/) |

安装 Python 3.12 和构建依赖后，从仓库根目录运行：

```sh
python -m pip install -r reports/2026-11-28-final-submission/paper/requirements.txt
python reports/2026-11-28-final-submission/paper/build_release.py
```

重建结果写入本目录的 `_build/final/`，归档的两个提交文件可继续下载。构建使用归档的分析输出，可离线运行，无需训练或原始竞赛数据。Windows 优先使用系统字体，其他环境优先使用 Liberation 字体。需要指定同一套字体时可用 `APMCM_FONT_DIR`，跨字体环境时请复核排版。

重新计算第三问可按 [复算说明](hengzhou-event/README.md) 执行。复跑第一、二问的训练时，需要团队手中的原始比赛附件，按[上一阶段实验说明](../2026-11-28-paper-evidence/README.md)提供数据路径。部分历史全尺度实验的原始权重和派生产品在此前的快照中缺失，详见论文附录 B 和上一阶段实验说明。
