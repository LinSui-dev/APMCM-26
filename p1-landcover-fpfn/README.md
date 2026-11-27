# p1-landcover-fpfn — 土地覆盖分层误检/漏检分析（P1 配套后处理）

对通道拼接（concat）U-Net 导出的预测掩膜做**土地覆盖分层**的误检（FP）/漏检（FN）分析：按地类统计 TP/FP/FN/TN、P/R/IoU，并把 FP/FN 换算成面积贡献
ΔA_s = A(FP_s) − A(FN_s)，解释各地类把新增淹没面积估计推高还是拉低。

- 只做后处理：**不训练网络、不重新推理、不重选阈值、不重算已锁定的正式指标**。
- 土地覆盖用 **ESA WorldCover 10 m 代理**（不是真值，不进训练）；本机没有 WorldCover 时冒烟走**光学 RGB 固定种子 KMeans 回退代理**（明确不是正式分层）。
- 划分沿用 `spatial_split.csv`（684 train / 160 val / 156 test），启动硬校验，**绝不重切**。

技术方案见 [`方案.md`](方案.md)。

## 目录结构

```
p1-landcover-fpfn/
├── run_landcover.py          # 入口
├── configs/
│   ├── full.yaml             # 工作电脑完整运行配置
│   └── smoke.yaml            # 本机冒烟配置（NOT OFFICIAL）
├── landcover_fpfn/
│   ├── config.py             # 配置加载（YAML 合并默认值）
│   ├── common.py             # split 硬校验 / 掩膜读取 / 合成掩膜 / NOT OFFICIAL
│   ├── worldcover.py         # WorldCover 采样（rasterio / 纯 Pillow 双后端）
│   ├── optical_proxy.py      # 固定种子 KMeans 回退代理（纯 numpy）
│   ├── stratify.py           # 分层统计：TP/FP/FN/TN、P/R/IoU、ΔA、share
│   └── report.py             # CSV / 柱状图 / run_info
├── outputs/smoke/            # 本机冒烟产物（全部 NOT OFFICIAL）
├── requirements.txt
├── 方案.md
└── README.md
```

复用只读：`../p1-unet-fusion/unet_fusion/`（georef/io_data/split_io/utils），不修改、不复制这些源文件。

## 依赖

```bash
pip install -r requirements.txt      # numpy / Pillow / PyYAML / matplotlib
pip install rasterio                 # 可选：WorldCover 读取主后端（工作电脑建议装）
```

不装 PyTorch、不需要 GPU、不下载任何权重。代码在 CPU 上运行。

## 一、本机冒烟（已跑通，数字全部 NOT OFFICIAL）

```bash
cd /path/to/apmcm-26-analysis/p1-landcover-fpfn
python run_landcover.py --config configs/smoke.yaml
# 本机（分析 Linux 机）请用 ../support/.venv-smoke/bin/python
```

- 只读 `../support/samples/` 与 `../support/samples-extra/` 里实际存在的 17 张样例（缺的 id 跳过并记录，不会因缺图失败）。
- 划分用 `outputs/smoke/split/smoke_split.csv`（17 片子集，train 9 / val 4 / test 4，**不是**官方 684/160/156）。
- 无官方预测掩膜 → 用固定种子从标签合成掩膜（翻转 3%），写入 `outputs/smoke/<ts>/pred_masks_synthetic/`，**不是真实模型输出**。
- 无 WorldCover → 光学 KMeans 聚类回退（K=4，种子 42），输出中类名是 `optcluster_k`，明确标注为聚类代理。
- 产物在 `outputs/smoke/<时间戳>/`，含 `NOT_OFFICIAL.txt`；冒烟数字**不得**当正式结果。

## 二、工作电脑正式运行

### 前提 1：官方划分 CSV 在位

默认路径 `D:\Grok_working_space\apmcm-26\p1-sar-baseline\outputs\run_20261126_180431\split\spatial_split.csv`。**不要改它、不要重切**；完整模式启动时硬校验 684/160/156，对不上直接退出。

### 前提 2：等待拼接模型 pred_masks 就位（已导出到新目录）

拼接预测掩膜已导出到新目录（不要写入已锁定的 `outputs/concat/20261126_235633`）：

```
D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs\concat_pred_masks\from_20261126_235633\test\pred_1001.npy ...
D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs\concat_pred_masks\from_20261126_235633\val\pred_1002.npy ...
```

掩膜是 256×256 uint8（0/1）。若时间戳不同，改 `configs/full.yaml` 里的 `pred_masks.dir_template`（`{split}` 占位）。**掩膜缺失时程序明确报错退出，不会发明掩膜、不会重新训练**。测试集只用已导出掩膜，**不再推理、不再调阈值**。

### 前提 3：准备 WorldCover 10 m 区域裁剪（用户自行下载）

完整模式**必须有** WorldCover，缺失会退出并提示路径。准备步骤（在能联网的机器上）：

1. 从 ESA WorldCover（<https://esa-worldcover.org/>，v200，2021，CC BY 4.0，引用 ESA WorldCover 2021 v200）下载覆盖**附件 1 全部 tile 范围**的 10 m 瓦片；已知抽样片的范围约 112.7–117.0°E、28.6–29.3°N（对应 3° 瓦片大致为 `E111N27`、`E114N27`，请用 `spatial_split.csv` 里全部 patch 的 center_lon/center_lat 核实实际覆盖范围后再下载）。
2. 建议直接裁剪成一张覆盖研究区的 GeoTIFF（**保持 EPSG:4326 地理坐标**，官方瓦片本身就是 EPSG:4326；可用 ESA 下载器按范围裁剪，或下载整瓦后裁剪），放到：

   ```
   D:\Grok_working_space\apmcm-26\layers\worldcover\
   ```

3. `configs/full.yaml` 中 `worldcover.paths` 已默认指向该目录（目录会被递归扫描 `*.tif`；也可以直接列出瓦片文件路径）。多张瓦片都放进去即可，代码按瓦片范围自动选择并把跨瓦片像元合并（first-valid-wins）。
4. 若工作电脑没装 rasterio：`pip install rasterio`（否则走纯 Pillow 回退，仅支持 EPSG:4326 且整瓦读入内存，区域裁剪下也完全可用）。

### 正式命令（Windows，在交付目录下运行）

```bat
cd /d D:\Grok_working_space\apmcm-26\p1-landcover-fpfn
python run_landcover.py --config configs\full.yaml
```

产物在 `outputs\run_<时间戳>\`：
`landcover_summary_test.csv`（**正式分层表**）、`landcover_summary_val.csv`（参考，非正式）、
`landcover_perpatch_*.csv`、`run_info.json`（数据路径、代理类型、划分校验、NOT_OFFICIAL 规则、异常片清单、锁定数字引用块）、`run_log.txt`、柱状图。

可选覆盖：`--split-csv <path>`、`--pred-masks-dir <path>`、`--outputs-dir <path>`。

## 纪律重申

- 标签口径：**1 = 新增淹没**，不改写；全零标签是合法样本。
- 划分不要改；训练集不作为评价指标，只有 test（正式）/ val（参考）输出。
- 测试集不再推理、不重选阈值；已锁定正式数字只引用、不重算。
- WorldCover 是代理不是真值；年份/分辨率不匹配要写进论文局限。
- 异常片（1001/1225/1375/1700）只标记、不改、不删。
- 冒烟产物全部 NOT OFFICIAL；冒烟阈值或分层数字不要写进方案正文当正式结论。
