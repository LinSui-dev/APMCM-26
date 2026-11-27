# outputs/

本目录由流水线自动生成，git 中只保留这份说明。每次运行产出：

```
outputs/
├── split/                             # 划分的共享副本（split 步骤同时写到这里，
│   │                                  # 便于后续 --steps tune,eval 复用同一划分）
├── run_<时间戳>/                      # 正式运行（默认 run_baseline.py --config configs/default.yaml）
│   ├── run_log.txt                    # 完整日志（UTF-8）
│   ├── run_info.json                  # 配置回显、划分计数、选中模型、警告、耗时
│   ├── split/
│   │   ├── patch_meta.csv             # 每个 patch 的地理参考（中心经纬度、像素尺度、CRS、来源）
│   │   ├── spatial_split.csv          # 主划分：id, split, block_id, center_lon, center_lat
│   │   ├── random_split.csv           # 随机划分（仅乐观上界对照）
│   │   └── *_notes.txt                # 划分方法说明
│   ├── tuning/
│   │   ├── threshold_tuning_val.csv   # 每个候选阈值×形态学在验证集上的全部指标
│   │   └── selected_model.json        # 按验证集 IoU/面积误差选出的最终参数
│   └── eval/test/
│       ├── per_patch_metrics.csv      # 测试集逐 patch 的像素级/面积级/边界指标
│       ├── summary_metrics.csv        # 汇总指标（micro/macro、面积误差、总量）
│       └── strata_metrics.csv         # 按真实淹没占比分层汇总
│
└── smoke/                             # 冒烟运行（仅验证流水线，数字一律不是正式结果）
    ├── NOT_OFFICIAL.txt
    └── <时间戳>/                      # 结构同 run_<时间戳>
```

约定：

- `spatial_split.csv` 是论文主结果；`random_split.csv` 只是乐观上界对照，不得作为正式结果。
- 测试集只在最终评估时使用一次；阈值/超参在验证集上按 IoU 或面积误差选择，从不按 accuracy。
- `outputs/smoke/` 下的所有数字都**不是**正式基线结果。
