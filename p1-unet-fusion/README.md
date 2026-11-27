# P1 U-Net 融合方案（通道拼接 / 双分支）— 2026 APMCM 问题 A

两套**小型 U-Net** 逐像素分割方案，用于问题 A 第 1 问（标签 1 = 新增淹没）：

| 方案 | 输入 | 结构 | 参数量 |
|---|---|---|---|
| **A 通道拼接 (concat)** | 灾前光学 4 通道 + 灾后 SAR 1 通道 → 5 通道单张图 | 单个小型 U-Net | ≈ 0.49 M |
| **B 双分支融合 (dual)** | 光学 4 通道、SAR 1 通道各一个编码器 | 瓶颈融合 + 单解码器（每层双跳过连接） | ≈ 1.24 M |

两套模型**用完全相同的输入通道**（光学第 4 通道按未知辅助波段处理），输出 256×256 的新增淹没概率图，经验证集选定的阈值二值化得到掩膜，面积由掩膜按影像自身地理参考加总（与 SAR 阈值基线同一套公式）。

**重要**：完整 1000 张的训练与正式评估在 Windows 工作电脑上进行；`outputs/smoke/` 里的任何数字都是**冒烟测试，不是正式结果**。

---

## 0. 目录结构

```
p1-unet-fusion/
├── run_unet.py                  # 命令行入口（train / evaluate / all / compare）
├── unet_fusion/                 # 代码包
│   ├── config.py                # 默认配置 + YAML 合并 + 校验
│   ├── io_data.py               # 读内层 zip / 目录 / 缓存，光学 RGBA 解码
│   ├── georef.py                # 地理参考解析与逐行像元面积（与基线同源）
│   ├── metrics.py               # 指标（与基线同一套定义，增加 mean_abs_rel_err）
│   ├── split_io.py              # 加载并硬校验已有 spatial_split.csv（绝不重切）
│   ├── models.py                # UNetConcat / UNetDual
│   ├── train.py                 # 训练、早停、验证集选阈值、曲线
│   ├── evaluate.py              # val/test 评估，输出三类 CSV
│   └── compare.py               # 对照表（拼接 vs 双分支 vs 阈值基线）
├── configs/
│   ├── concat.yaml              # 方案 A 全量运行配置
│   ├── dual.yaml                # 方案 B 全量运行配置
│   └── smoke.yaml               # 冒烟配置（子集，结果 NOT OFFICIAL）
├── requirements*.txt
├── README.md / 方案.md
└── outputs/                     # 所有产物（run dir、冒烟、对照表）
```

## 1. 环境安装（Windows 工作电脑）

需要 Python 3.10–3.13（推荐 3.11/3.12）。在项目根目录：

```bat
python -m venv venv
venv\Scripts\activate
```

**仅 CPU**（无 NVIDIA 驱动；代码没有 GPU 也能跑，办公机可完成冒烟）：

```bat
pip install -r requirements-torch-cpu.txt
pip install -r requirements.txt
```

**有 CUDA**（NVIDIA GPU；按驱动/CUDA 版本选 cu118/cu121/cu124，见 https://pytorch.org/get-started/locally/ ，Windows 上直接 `pip install torch` 也自带 CUDA 支持）：

```bat
pip install -r requirements-torch-cu121.txt
pip install -r requirements.txt
```

代码启动时自动检测：有 CUDA 用 GPU，没有用 CPU；也可用 `--device cpu` 或 `--device cuda` 强制。

可选：`pip install -r requirements-geo.txt`（rasterio 地理参考后端；不装则自动用纯 Pillow 的 TIFF 标签解析，功能相同）。

## 2. 数据路径与划分（默认值，全部可改）

代码直接读官方**内层 zip**，绝不先解压官方根目录压缩包：

| 数据 | 默认路径（Windows） |
|---|---|
| 灾后 SAR | `D:\Grok_working_space\apmcm-26\Problem A Dataset 1\Problem A Dataset 1\Dataset\post-disaster SAR images.zip` |
| 标签 | `D:\Grok_working_space\apmcm-26\Problem A Dataset 1\Problem A Dataset 1\Dataset\label information.zip` |
| 灾前光学 | `D:\Grok_working_space\apmcm-26\Problem A Dataset 2\Problem A Dataset 2\Dataset\pre-disaster optical images.zip` |
| 划分 CSV | `D:\Grok_working_space\apmcm-26\p1-sar-baseline\outputs\run_20261126_180431\split\spatial_split.csv` |

- 划分**必须沿用**基线空间划分（684 train / 160 val / 156 test）。启动时检查该 CSV 存在且三类计数恰好为 684/160/156，**对不上直接报错退出**，绝不悄悄重切。指向别的 CSV 用 `--split-csv <path>`。
- 路径覆盖用 `--optical-source` / `--sar-source` / `--label-source`（zip 或已解压目录；目录可以是 `;` 分隔的多个根，仅冒烟用）。
- 文件级磁盘缓存默认 `D:/Grok_working_space/apmcm-26/p1-unet-cache`（把单文件从 zip 拷出，不整包解压；1000×光学约 262 MB + SAR/标签各约 66 MB）。可用 `--cache-dir` 改或置 `null` 关闭。
- 解码后的像素数组默认缓存在内存（`data.ram_cache`，全集约 400 MB），训练每个 epoch 不重复读盘；内存紧张可在配置里关掉。

## 3. 训练与评估（各一条命令）

在项目根目录（先激活 venv）：

```bat
:: 方案 A：通道拼接 —— 训练 + 验证集选阈值 + 最终评估测试集
python run_unet.py all --config configs\concat.yaml

:: 方案 B：双分支融合
python run_unet.py all --config configs\dual.yaml
```

也可分步（train 只训练并在验证集上选阈值；evaluate 用已保存权重评估，测试集只在最终评估时用一次）：

```bat
python run_unet.py train    --config configs\concat.yaml
python run_unet.py evaluate --config configs\concat.yaml
```

训练过程（全部写进 `方案.md` 第 5–7 节）：训练集拟合权重；早停看**验证集 pooled IoU@0.5**（默认 patience 10）；二值化阈值在**验证集**上按 pooled IoU 在 [0.05, 0.95] 网格中选取（`train.select_on: iou`，绝不按 accuracy）；保存最佳验证 IoU 权重；训练曲线写入 run dir。主要可调参数：`--epochs 60 --batch-size 8 --lr 0.001`（默认值即 concat.yaml / dual.yaml 的值）；固定随机种子 42（`train.seed`）。

输出目录 `outputs\<concat|dual>\<时间戳>\`（`outputs\<名称>\last_run.txt` 记录最近一次）：

```
run_log.txt  run_info.json  split/split_check.txt
weights/best_val_iou.pt
train_history.csv  train_curves.png
tuning/threshold_tuning_val.csv  tuning/selected_model.json
eval/val/*.csv   eval/test/*.csv        # per_patch / summary / strata
```

## 4. 对照表（一条命令）

```bat
python run_unet.py compare --a concat --b dual
```

- `--a/--b` 接受运行目录路径、运行名（经 `outputs\<名称>\last_run.txt` 解析）或指针文件。
- 同时读取阈值基线的测试集汇总 CSV（默认 `D:\Grok_working_space\apmcm-26\p1-sar-baseline\outputs\run_20261126_180431\eval\test\summary_metrics.csv`，可 `--baseline-csv` 覆盖）。**基线 CSV 读不到就留空并在输出里注明，绝不凭记忆填数字**。
- 产物：`outputs\compare_<时间戳>\comparison.csv`（含基线是否读到的说明文件）。

## 5. 冒烟运行（只验证流程，NOT OFFICIAL）

子集冒烟（17 个抽样片，划分是 `outputs/smoke/split/smoke_split.csv` 的**子集划分**，不是正式 684/160/156；缓存用相对路径 `outputs/smoke/cache`）：

```bat
python run_unet.py all --config configs\smoke.yaml                 :: 方案 A 冒烟
python run_unet.py all --config configs\smoke.yaml --model-name dual   :: 方案 B 冒烟
```

在分析用 Linux 电脑（本仓库所在地）上冒烟，用本地抽样目录覆盖数据源：

```bash
python run_unet.py all --config configs/smoke.yaml \
  --optical-source "/path/samples;/path/samples-extra" \
  --sar-source     "/path/samples;/path/samples-extra" \
  --label-source   "/path/samples;/path/samples-extra"
```

冒烟产物全部落在 `outputs/smoke/`，每个 run dir 和该目录都有 `NOT_OFFICIAL.txt`，日志打横幅。**冒烟数字（17 片、3 epoch）只是验证管线能跑通，任何情况下不得写进论文。**

## 6. 运行时间量级（诚实预估，以工作电脑实测为准）

- 本机 CPU 冒烟实测：方案 A 约 0.6–0.9 秒/epoch（9 train + 4 val 片）；方案 B 约 1.0 秒/epoch。
- 全集（684 train + 160 val）按片数线性外推，CPU 大约 0.5–1 分钟/epoch（方案 B 约 1.5 倍），60 epoch 约 1 小时量级；首次从 zip 读全部文件还需数分钟。有 NVIDIA GPU 会明显更快。
- 以上只是外推量级；正式训练时间以工作电脑实测为准。

## 7. 已知限制与注意

- 完整训练与正式评估只在工作电脑进行；本仓库没有任何 1000 张上的正式指标。
- 不改动 `p1-sar-baseline` 的任何代码与正式结果（只读其划分 CSV 与指标定义）。
- 光学第 4 通道按**未知辅助波段**处理（两套模型同输入），不叫它近红外，第一版不做通道组合消融。
- 异常片 1001 / 1375（审计清单）、1700（待核）只做标记（`per_patch_metrics.csv` 的 `anomaly_note` 列），不改标签、不从任何集合删除；它们在正式划分中的位置（1001 → test，1375/1700 → val）由代码启动时读取 CSV 自动核对并写入 run_info。
- 全 0 标签片是有效样本（可能是“无新增淹没”），不会丢弃。
- 网络刻意做小（底通道 16、4 层），便于办公机 CPU 冒烟与工作电脑全集训练；更深更大的结构不在默认配置里。

详见 `方案.md`。
