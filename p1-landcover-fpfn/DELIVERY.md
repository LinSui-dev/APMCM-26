# DELIVERY — p1-landcover-fpfn（土地覆盖分层误检/漏检分析）

**交付日期**：2026-11-27（本机 Linux，仅冒烟；正式运行在工作电脑，等 concat 掩膜导出后进行）
**状态**：冒烟跑通（exit 0），完整模式行为已按要求验证。**本目录不含任何正式数字**——所有冒烟产物均标 NOT OFFICIAL。

## 写出的文件

| 文件 | 说明 |
|---|---|
| `README.md` | 中文：数据路径、WorldCover 裁剪准备、掩膜就位后的正式命令、纪律重申 |
| `方案.md` | 技术方案：目的、代理性质、地类映射、采样方法、分层统计定义（TP/FP/FN/TN、P/R/IoU、ΔA、share）、划分、局限、锁定数字原样引用 |
| `run_landcover.py` | 入口（`--config`，可覆盖 `--split-csv` / `--pred-masks-dir` / `--outputs-dir`） |
| `configs/full.yaml` | 工作电脑完整配置（官方 split 硬校验、WorldCover 必需、模型掩膜） |
| `configs/smoke.yaml` | 本机冒烟配置（17 片子集、合成掩膜、光学 KMeans 回退代理） |
| `landcover_fpfn/config.py` | YAML 配置加载 + 校验（含"拒绝 test 用于…"类不变量检查） |
| `landcover_fpfn/common.py` | 只读复用 unet_fusion 的 sys.path 装配、split 硬校验、掩膜读取/合成、NOT OFFICIAL 规则 |
| `landcover_fpfn/worldcover.py` | WorldCover 10 m 采样（rasterio 主后端 + 纯 Pillow 回退；最近邻、窗口读取、多瓦片合并） |
| `landcover_fpfn/optical_proxy.py` | 固定种子 KMeans 回退代理（纯 numpy，k=4–6 可配） |
| `landcover_fpfn/stratify.py` | 分层统计：按类 TP/FP/FN/TN、P/R/IoU（分母 0 写空）、A(FP)/A(FN)/ΔA/share |
| `landcover_fpfn/report.py` | CSV 输出 + ΔA 柱状图（matplotlib 可选） |
| `requirements.txt` | numpy / Pillow / PyYAML / matplotlib（均复用已有依赖；无 PyTorch） |
| `outputs/smoke/split/smoke_split.csv` + `smoke_split_notes.txt` | 17 片子集划分（train 9 / val 4 / test 4；1001→test、1375/1700→val），不是官方划分 |
| `outputs/smoke/20261127_005012/` | 冒烟产物（见下） |

## 冒烟命令（本机，exit 0）

```bash
cd /workspace/apmcm-26-analysis/p1-landcover-fpfn
python run_landcover.py --config configs/smoke.yaml     # 用 support/.venv-smoke 的 python
```

- **跑通**：exit 0；test 4 片 + val 4 片全部分层完成，无跳过。
- 走的路径：无 WorldCover → **光学 KMeans 回退代理**（K=4，种子 42）；无官方掩膜 → **合成掩膜**（标签 + 种子 20261127、翻转 3%）。
- 冒烟产物（`outputs/smoke/20261127_005012/`）：
  `landcover_summary_{test,val}.csv`、`landcover_perpatch_{test,val}.csv`、`landcover_cluster_map_{test,val}.csv`（簇编号表）、`landcover_delta_a_{test,val}.png`、`pred_masks_synthetic/`、`run_info.json`、`run_log.txt`、`NOT_OFFICIAL.txt`。
- **冒烟数字一律不是正式结果**（簇代理 + 合成掩膜 + 子集划分），方案正文未引用任何冒烟数字作结论。

## 完整模式行为（本机已验证，按预期退出）

- `configs/full.yaml` 在本机直接跑 → **exit 1**：split CSV 不在本机（提示工作电脑路径，绝不重切）。
- 完整模式 WorldCover 缺失（临时配置 `proxy.mode: worldcover` + 空路径）→ **exit 1**：明确提示把区域裁剪 GeoTIFF 放到 `D:/Grok_working_space/apmcm-26/layers/worldcover/`，光学聚类回退只允许冒烟。
- 掩膜缺失（临时配置 `dir_template` 指向不存在目录）→ **exit 1**：明确提示先导出 concat 掩膜，不发明掩膜、不重训。
- WorldCover 采样数学用合成瓦片双后端验证过（rasterio 与 Pillow 结果一致，最近邻正确，越界记 nodata）。

## 纪律核对

- 未修改 `p1-unet-fusion/`、`p1-sar-baseline/` 任何源文件与已有 outputs（只读 `sys.path` 复用 georef/io_data/split_io/utils）。
- 未解压官方根压缩包；未下载 WorldCover/任何大型数据；未做 GPU/模型训练；未安装 PyTorch。
- 划分只读取，完整模式硬校验 684/160/156；不重切、不静默补划。
- 测试集只用已导出掩膜（正式运行时），不再推理、不重选阈值。
- 异常片（1001/1225/1375/1700）只标记；全零标签（1250）正常参与统计。
- 锁定数字仅在第 8 节方案与 run_info 中原样引用，未重算、未四舍五入成新结果。
