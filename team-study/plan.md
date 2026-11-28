# APMCM 2026 A 题队内学习方案

## 用户偏好与交付

- 论文使用英文 LaTeX，由 XeLaTeX 编译。沿用本地已有的 APMCM 英文格式类，将封面和页眉标为学习参考。
- 范围为 2026 年亚太杯 A 题的五个编号问题及给横州应急管理部门的建议信。赛题和附件以组委会发布文件为准。
- 用户确认本轮产物只作学习参考。先保存本地，在 2026 年 11 月 30 日香港时间 09:00 比赛结束后同步到 `LinSui-dev/APMCM-26` 的 `study/apmcm-2026-a` 分支。
- 以 GitHub `main` 的 `096a967b34ba7018d5fb98898d487812cd754d7a` 为仓库基线，以 `share/20261127-teammate-review` 的 `4550989b7b06ef1b459fb7921aab4fb6f98d176e` 为既有实证结果的版本锚点。

## 工作阶段

| 阶段 | 技能 | 产物 |
| --- | --- | --- |
| 题意、数据和模型设计 | `2analysis-modeling` | `reports/ANALYSIS_MODELING_REPORT.md`，列出模型接口和验证方案 |
| 实现、复算与绘图 | `3coding-visual` | `code/`、`results/`、`figures/` 中的实证图与 `reports/RESULTS_REPORT.md` |
| 总体路线示意 | `4drawio` | `figures/fig_roadmap.drawio`、`figures/fig_roadmap.pdf`、`reports/DRAWIO_REPORT.md` |
| 英文论文 | `5writing` | `paper/main.tex`、逐问章节、建议信、引用和可编译 PDF |
| 复现、数值与版式验收 | `6verity` | `reports/VERIFY_REPORT.md`、编译及图表核对记录 |

保持本地输入 ZIP、已有正式参赛草稿、队友历史归档和本轮学习成果的路径清晰。评估指标要与源数据对齐，优先复用同一留出样本上的成对对照。变化检测报告应注明有效覆盖域和采集时刻。计算暴露时区分候选淹没像元、真实人员受灾和道路通行状态。优化场景说明决策时刻、库存、车力及可用性假设，并回代检验物资守恒、约束残差和整数变量。

组委会原始信息见 [赛题发布](https://www.apmcm.org/detail/2514)、[比赛时段及纪律](https://m.saikr.com/contest/notice_detail/50843) 和 [2026 年 AI 使用规定](https://m.saikr.com/contest/notice_detail/50212)。
