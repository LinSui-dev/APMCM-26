# P1 SAR 单源基线（2026 APMCM Problem A）

灾后 SAR 新增淹没面积估计的**单源、CPU-only** 基线流水线。这是后续面积数字与 P2–P5 的基础。

- **模型**：SAR 低灰度水体阈值（验证集上调阈值 + 可选形态学开闭），备选像素级 LR/RF 分类器（SAR 灰度 + 邻域统计）。默认无任何 GPU / 深度学习路径。
- **数据**：直接读取官方数据包里的**内层 zip**（不要求也不执行解压根目录压缩包）；可选逐文件磁盘缓存。只读灾后 SAR 与标签，不读光学。
- **划分**：按 patch 中心经纬度聚类做**空间分块** train/val/test（默认 70/15/15，同一簇不得跨集合），固定种子并落盘 CSV；随机划分仅作乐观上界对照。
- **指标**：像素级 P/R/F1/IoU/Dice、新增淹没面积误差（有符号/MAE/RMSE，逐 patch 后汇总）、相对面积误差（同时报有符号平均 `mean_rel_err` 与平均绝对相对误差 `mean_abs_rel_err`，正式结果以后者为准；分母处理见 `方案.md`）、淹没区空间重叠、边界 F1、按真实淹没占比分层报告。
- **口径**：标签 1 = 新增淹没；全 0 标签片是有效样本不丢弃；已确认异常片 1001、1375 单独标记，1700 标待核并记入审计；均不改口径、不从训练集删除。

---

## 1. 环境（Windows，CPU 即可）

建议 Python 3.10–3.12（64 位）。在 `D:\Grok_working_space\apmcm-26\p1-sar-baseline` 下：

```bat
cd /d D:\Grok_working_space\apmcm-26\p1-sar-baseline
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-geo.txt   :: 可选；装不上就直接跳过
```

`requirements-geo.txt` 里的 rasterio 只是**可选**加速/兜底：装不上时代码自动走纯 Pillow 的 GeoTIFF 标签解析路径，功能完整。

依赖检查（应全部 import 成功）：

```bat
python -c "import numpy, scipy, sklearn, PIL, yaml; print('deps ok')"
python -c "import rasterio; print('rasterio ok')"   :: 可选
```

## 2. 一条命令跑完（正式全量）

```bat
python run_baseline.py --config configs\default.yaml
```

- 默认数据路径（可在 `configs\default.yaml` 或命令行修改）：
  - 灾后 SAR zip：`D:\Grok_working_space\apmcm-26\Problem A Dataset 1\Problem A Dataset 1\Dataset\post-disaster SAR images.zip`
  - 标签 zip：`D:\Grok_working_space\apmcm-26\Problem A Dataset 1\Problem A Dataset 1\Dataset\label information.zip`
- 文件命名 `after_gf3_hh_<id>.TIF` / `label_<id>.tif`，id 1001–2000。
- 输出目录：`outputs\run_<时间戳>\`（结构见 `outputs/README.md`）。
- 全程 CPU；1000 组 256×256 片在普通办公机上预期在几十分钟内完成（大头是 zip 逐文件读取与验证集调阈值）。

## 3. 冒烟测试（少量 ID，数字**不是**正式结果）

```bat
python run_baseline.py --config configs\default_smoke.yaml
```

- 只取前 12 个 id（1001–1012），几分钟内跑完 split → tune → eval 全流程。
- 结果落在 `outputs\smoke\<时间戳>\`，目录与日志文件头都写明 **NOT OFFICIAL**；任何冒烟数字都不得写进论文。

其他常用变体：

```bat
:: 指定 id
python run_baseline.py --sample-ids 1001,1500,2000
:: 数据已解压为目录时（zip 与目录都支持）
python run_baseline.py --sar-source D:\data\sar --label-source D:\data\label
:: 随机划分（仅乐观上界对照，不是主结果）
python run_baseline.py --split-use random
:: 像素级逻辑回归 / 随机森林（可选模型，CPU 上 RF 较慢）
python run_baseline.py --model pixel_lr
python run_baseline.py --model pixel_rf
:: 只跑某几步：split | tune | eval（如先 split 看划分，再 tune,eval）
python run_baseline.py --steps split
```

## 4. 命令行参数

| 参数 | 说明 |
| --- | --- |
| `--config` | YAML 配置（默认 `configs/default.yaml`，合并到代码内默认值） |
| `--steps` | `split,tune,eval` 或 `all`（默认 `all`） |
| `--run-name` | 输出目录前缀（默认 `run`；含 `smoke` 字样会标记为非正式） |
| `--sar-source` / `--label-source` | 覆盖数据源（内层 zip 路径或已解压目录） |
| `--sample-ids` | 逗号分隔 id 列表 |
| `--max-samples N` | 只取前 N 个 id（冒烟用） |
| `--model` | `threshold` / `pixel_lr` / `pixel_rf` |
| `--split-use` | `spatial`（主）/ `random`（对照） |
| `--eval-splits` | 评估哪些集合（默认 `test`；test 只在最后评一次） |
| `--cache-dir` | 逐文件磁盘缓存目录（null 关闭） |
| `--backend` | `auto` / `rasterio` / `pil` |

## 5. 关键输出

| 文件 | 内容 |
| --- | --- |
| `split/spatial_split.csv` | **主划分**：id、split、块号、中心经纬度 |
| `split/random_split.csv` | 随机划分（对照，勿当主结果） |
| `split/patch_meta.csv` | 每片地理参考（像素尺度、CRS、来源） |
| `tuning/threshold_tuning_val.csv` | 每个候选阈值×形态学在验证集上的 IoU/面积误差 |
| `tuning/selected_model.json` | 最终选中的阈值参数（按验证集 IoU 或面积误差） |
| `eval/test/per_patch_metrics.csv` | 测试集逐 patch 全部指标 |
| `eval/test/summary_metrics.csv` | micro/macro 汇总、面积误差、总量与相对误差 |
| `eval/test/strata_metrics.csv` | 按真实淹没占比分层 |

指标定义、面积换算公式、空 patch 处理约定见 [`方案.md`](方案.md)。

## 6. 常见问题

- **rasterio 装不上**：不用装，代码自动用纯 Pillow 解析 GeoTIFF 标签（33550/33922/34264/34735/34737）。`data.backend: pil` 可强制。
- **路径含空格**：YAML 里用引号包住即可（默认配置已处理）。
- **报 `zip source not found`**：检查 `sar_source`/`label_source` 是否指向内层 zip 的实际位置。
- **想在别处跑**：改 `configs/default.yaml` 的 `data.sar_source` / `data.label_source`，或直接传 `--sar-source` / `--label-source`。
- **本仓库不包含**：官方数据、云机抽样路径、GPU 训练代码。本机冒烟日志（如有）在 `outputs/smoke/` 且明确标注非正式。
