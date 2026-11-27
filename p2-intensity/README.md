# p2-intensity — 第二问四级淹没强度分级（P2 斑块级后处理）

以新增淹没面积 $A_{\text{new}}$（km²）及其占斑块总面积的比例 $p=A_{\text{new}}/A_{\text{study}}$ 为核心，把附件 1 的每张 256×256 影像（一块研究斑块）分成四级：**一般 / 较强 / 强 / 极强**（general / relatively strong / strong / extremely strong），并分析面积误差与不确定性对分级的影响。

- 阈值**只用 train+val 真值 p 标定**（默认分位数规则：50/75/90 分位，`np.quantile(method='linear')` 写死），**测试集绝不参与选阈值**；题面没有官方阈值——标定值是本文的操作性定义，**不是官方/国家标准**，且只适用于"单张 256×256 斑块"这一空间单元（搬到 P3 县域或 1 km 网格必须重新标定）。
- 只做后处理：**不训练网络、不重新推理、不重选阈值、不重算已锁定的正式指标**（锁定数字只在方案与 run_info 中原样引用）。
- 划分沿用 `spatial_split.csv`（684 train / 160 val / 156 test），启动硬校验，**绝不重切**。

技术方案见 [`方案.md`](方案.md)。

## 目录结构

```
p2-intensity/
├── run_intensity.py          # 入口
├── configs/
│   ├── full.yaml             # 工作电脑完整运行配置
│   └── smoke.yaml            # 本机冒烟配置（NOT OFFICIAL）
├── intensity/
│   ├── config.py             # 配置加载（YAML 合并默认值）
│   ├── common.py             # split 硬校验 / 掩膜读取 / 合成掩膜 / NOT OFFICIAL
│   ├── calibrate.py          # 阈值标定（分位数/自定义/二维） + 分级函数
│   ├── grade.py              # 逐图真值/预测分级、转移矩阵、临界单元
│   ├── sensitivity.py        # p ±5/±10pp、A_new ±20% 敏感性
│   └── report.py             # 阈值表 / 分级表 / 转移矩阵 / 图
├── outputs/smoke/            # 本机冒烟产物（全部 NOT OFFICIAL）
├── requirements.txt
├── 方案.md
└── README.md
```

复用只读：`../p1-unet-fusion/unet_fusion/`（georef/io_data/split_io/utils），不修改、不复制这些源文件。

## 依赖

```bash
pip install -r requirements.txt      # numpy / Pillow / PyYAML / matplotlib
```

不装 PyTorch、不需要 GPU、不下载任何权重。代码在 CPU 上运行。

## 一、本机冒烟（已跑通，数字全部 NOT OFFICIAL）

```bash
cd /path/to/apmcm-26-analysis/p2-intensity
python run_intensity.py --config configs/smoke.yaml
# 本机（分析 Linux 机）请用 ../support/.venv-smoke/bin/python
```

- 只读 `../support/samples/` 与 `../support/samples-extra/` 里实际存在的 17 张样例（缺的 id 跳过并记录，不会因缺图失败）。
- 划分用 `outputs/smoke/split/smoke_split.csv`（17 片子集，train 9 / val 4 / test 4，**不是**官方 684/160/156）。
- 无官方预测掩膜 → 固定种子从标签合成掩膜（翻转 3%），写入 `outputs/smoke/<ts>/pred_masks_synthetic/`，**不是真实模型输出**。
- 阈值在冒烟的 train+val（13 片）真值 p 上标定；若分位退化（样本太少或非严格递增）自动回退 5/15/30 占位常量并写日志、标 NOT OFFICIAL。
- 在冒烟的 test（4 片）与 val（4 片）上走完整流水线：真值/预测分级、转移矩阵、±5/±10 pp 与 ±20% 敏感性、临界单元。
- 产物在 `outputs/smoke/<时间戳>/`，含 `NOT_OFFICIAL.txt`；冒烟阈值**不得**写入论文当正式阈值。

## 二、工作电脑正式运行

### 前提 1：官方划分 CSV 在位

默认路径 `D:\Grok_working_space\apmcm-26\p1-sar-baseline\outputs\run_20261126_180431\split\spatial_split.csv`。**不要改它、不要重切**；完整模式启动时硬校验 684/160/156，对不上直接退出。

### 前提 2：等待拼接模型 pred_masks 就位（已导出到新目录）

导出后目录形如：

```
D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs\concat_pred_masks\from_20261126_235633\test\pred_1001.npy ...
D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs\concat_pred_masks\from_20261126_235633\val\pred_1002.npy ...
```

掩膜是 256×256 uint8（0/1）。若时间戳不同，改 `configs/full.yaml` 里的 `pred_masks.dir_template`（`{split}` 占位）。**掩膜缺失时程序明确报错退出，不会发明掩膜、不会重新训练**。测试集只用已导出掩膜，**不再推理、不再调阈值**。

### 正式命令（Windows，在交付目录下运行）

```bat
cd /d D:\Grok_working_space\apmcm-26\p2-intensity
python run_intensity.py --config configs\full.yaml
```

产物在 `outputs\run_<时间戳>\`：
`thresholds.csv` + `threshold_calibration.csv`（阈值表：各级 p 区间、二维规则时的 A_new 下限、标定来源与样本数）、
`grading_test.csv`（**正式分级表**）、`grading_val.csv`（参考，非正式）、
`transition_*.csv` / `transition_summary_*.csv`（转移矩阵与换级比例）、
`sensitivity_shifts_*.csv` / `sensitivity_summary_*.csv`（±5/±10 pp、±20% 敏感性）、
`run_info.json`（全部 τ、标定规则、划分校验、临界单元统计、锁定数字引用块）、`run_log.txt`、可选图。

可选覆盖：`--split-csv <path>`、`--pred-masks-dir <path>`、`--outputs-dir <path>`。

### 换规则

- `intensity.rule: quantile`（默认）：`quantile_rule.q` 可改（写进方案的理由是 50/75/90）。
- `intensity.rule: custom`：用 `custom_thresholds_pct`（操作性定义，非官方标准）。
- `intensity.rule: two_dimensional`：p 为主 + `two_dim_a_lower_km2` 下限（0.1/0.5/1.0 是占位常量；正式运行须按 train/val 真值 $A_{\text{new}}$ 分布标定或明确写成假设）。

## 纪律重申

- 标签口径：**1 = 新增淹没**，不改写；全零标签是合法样本（p=0 → 一般级）。
- 阈值绝不在测试集上标定；这套斑块级阈值**不是官方标准**，也不适用于 P3 县域/1 km 网格。
- 测试集不再推理、不重选阈值；已锁定正式数字只引用、不重算。
- 敏感性只扰动分级输入（p、A_new），**不改测试集二值化阈值**。
- 异常片（1001/1225/1375/1700）只标记、不改、不删。
- 冒烟产物全部 NOT OFFICIAL；冒烟阈值或分级数字不要写进方案正文当正式结论。
