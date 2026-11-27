# DELIVERY — p2-intensity（第二问四级淹没强度分级）

**交付日期**：2026-11-27（本机 Linux，仅冒烟；正式运行在工作电脑，等 concat 掩膜导出后进行）
**状态**：冒烟跑通（exit 0，完整流水线：标定 → 分级 → 转移矩阵 → 敏感性 → 临界单元），完整模式行为已按要求验证。**本目录不含任何正式数字**——冒烟阈值与分级均标 NOT OFFICIAL。

## 写出的文件

| 文件 | 说明 |
|---|---|
| `README.md` | 中文：数据路径、正式命令（Windows 可复制）、换规则方法、纪律重申 |
| `方案.md` | 技术方案：空间单元与 A_study 口径、核心指标、**非官方阈值**声明、分位数标定规则（50/75/90，写死 method=linear 与理由）、二维/自定义可选规则、退化回退、误差与不确定性分析、锁定数字原样引用、局限 |
| `run_intensity.py` | 入口（`--config`，可覆盖 `--split-csv` / `--pred-masks-dir` / `--outputs-dir`） |
| `configs/full.yaml` | 工作电脑完整配置（官方 split 硬校验、模型掩膜、默认分位数规则） |
| `configs/smoke.yaml` | 本机冒烟配置（17 片子集、合成掩膜、子集上标定阈值） |
| `intensity/config.py` | YAML 配置加载 + 校验（含**拒绝 calibrate_splits 含 test** 的硬校验） |
| `intensity/common.py` | 只读复用 unet_fusion 的 sys.path 装配、split 硬校验、掩膜读取/合成、NOT OFFICIAL 规则 |
| `intensity/calibrate.py` | 阈值标定（quantile/custom/two_dimensional）+ 分级函数（p 为主、A_new 下限可选）+ 退化回退 |
| `intensity/grade.py` | 逐图真值/预测 A_new、A_study、p、等级、临界单元、转移矩阵、换级比例 |
| `intensity/sensitivity.py` | p ±5/±10 pp（截断 [0,100]）、A_new ±20% 缩放 → 换级清单与汇总 |
| `intensity/report.py` | 阈值表（含标定来源与样本数）、分级表、转移矩阵、敏感性表、等级直方图 + 转移热力图（matplotlib 可选） |
| `requirements.txt` | numpy / Pillow / PyYAML / matplotlib（均复用已有依赖；无 PyTorch） |
| `outputs/smoke/split/smoke_split.csv` + `smoke_split_notes.txt` | 17 片子集划分（train 9 / val 4 / test 4；1001→test、1375/1700→val），不是官方划分 |
| `outputs/smoke/20261127_005017/` | 冒烟产物（见下） |

## 冒烟命令（本机，exit 0）

```bash
cd /workspace/apmcm-26-analysis/p2-intensity
python run_intensity.py --config configs/smoke.yaml     # 用 support/.venv-smoke 的 python
```

- **跑通**：exit 0。在冒烟 train+val（13 片）真值 p 上标定阈值（分位数规则，未退化），在其 test（4 片）+ val（4 片）上完成真值/预测分级、转移矩阵、±5/±10 pp 与 ±20% 敏感性、临界单元。
- 无官方掩膜 → **合成掩膜**（标签 + 种子 20261127、翻转 3%），写入 `pred_masks_synthetic/`，不是模型输出。
- 冒烟产物（`outputs/smoke/20261127_005017/`）：
  `thresholds.csv` + `threshold_calibration.csv`、`grading_{test,val}.csv`、`transition_{test,val}.csv` + `transition_summary_{test,val}.csv`、`sensitivity_shifts_{test,val}.csv` + `sensitivity_summary_{test,val}.csv`、`grade_histogram_*.png`、`transition_*.png`、`run_info.json`、`run_log.txt`、`NOT_OFFICIAL.txt`。
- **冒烟阈值（来自 17 片子集）不是正式阈值**，未写入方案正文当正式结论；方案正文只放了"仅示意"表并写明以代码标定为准。

## 完整模式行为（本机已验证，按预期退出）

- `configs/full.yaml` 在本机直接跑 → **exit 1**：split CSV 不在本机（提示工作电脑路径，绝不重切）。
- 掩膜缺失（临时配置 `dir_template` 指向不存在目录）→ **exit 1**：明确提示先导出 concat 掩膜，不发明掩膜、不重训。
- 配置层拒绝 `calibrate_splits` 含 `test`（阈值绝不在测试集上标定）；退化标定（样本过少/分位非严格递增）自动回退占位常量并标 NOT OFFICIAL（冒烟本次未触发：n=13、τ 严格递增）。

## 纪律核对

- 未修改 `p1-unet-fusion/`、`p1-sar-baseline/` 任何源文件与已有 outputs（只读 `sys.path` 复用 georef/io_data/split_io/utils）。
- 未解压官方根压缩包；未下载大型公开数据；未做 GPU/模型训练；未安装 PyTorch。
- 划分只读取，完整模式硬校验 684/160/156；不重切、不静默补划；测试集绝不参与选阈值。
- 阈值明确为"本文操作性定义、只适用于 256×256 斑块单元"，未写成官方标准，未预装成县域阈值。
- 敏感性只扰动分级输入（p、A_new），未动已锁定的测试集二值化阈值。
- 异常片（1001/1225/1375/1700）只标记；全零标签（1250）正常参与（p=0 → 一般级）。
- 锁定数字仅在第 8 节方案与 run_info 中原样引用，未重算、未四舍五入成新结果。
