# P3 派生产物登记

**主产品（当前口径，2026-11-27 定稿）** —— 详见 `analysis/p3_hengzhou_note.md`

| 文件 | 含义 |
|---|---|
| `newflood_final_20260716.tif` | **新增淹没掩膜**，uint8：1=新增淹没，0=非淹没，255=AOI 外。10 m，EPSG:32649，5710×5049 |
| `newflood_final_20260704.tif` | 同上，洪峰前 2 天 |
| `p3_final_stats.csv` / `.json` | 主结果：新增面积、占比、消退、净增量、灾前/灾后水体 |
| `p3_clusters_<date>.csv` | 前 10 大连片（面积 ha、经纬度、像元数） |
| `p3_grid_final_<date>.csv` | 5 km 格网汇总（lon/lat/area_ha） |
| `p3_distance_decay_<date>.csv` | 到灾前水体的距离分层富集度（空间合理性检验） |
| `preflood_water.tif` | 灾前水体掩膜（S2 L2A），1/0/255，131.02 km² |
| `optical_pre_32649_10m.tif` | 灾前光学镶嵌，5 波段 B02,B03,B04,B08,SCL，uint16 |

**核心数字**：2026-07-16 新增淹没 **38.96 km²**（占有效区 1.351%），净增水 **+37.27 km²**，
灾后水体 168.3 km²（灾前 131.0）；2026-07-04 新增 8.56 km²。阈值区间 23–88 km²。

**输入对齐层（中间产物）**

| 文件 | 含义 |
|---|---|
| `GF3like8bit_<date>_VV.tif` | S1 VV dB 映射到附件1 的 GF-3 8bit DN 尺度（pooled LUT，用 06-27 标定） |
| `GF3like8bit_<date>_VV_py.tif` | 同上，但 LUT 对齐到鄱阳（亮陆地）子集 |
| `GF3like8bit_<date>_VV_ml3.tif` / `_ml5.tif` | 3×3 / 5×5 多视后再映射（斑点敏感性试验） |
| `prob_<date>.tif` / `prob_<date>_py.tif` | P1 concat UNet 的淹没概率（float32，-1 为无效） |

**口径/敏感性试验**

| 文件 | 含义 |
|---|---|
| `p3_definitions.csv` / `p3_definitions_py.csv` | 6 种"新增淹没"定义（M/D/C/M&C/M&C&W/C&W）面积对照 |
| `p3_variants.csv` | 滞后阈值 + 多视变化量变体 |
| `s1_quantile_mapping_summary.csv`、`gf3_dn_to_s1_db.csv`、`quantile_mapping.json` | 辐射映射记录 |

**⚠ 已作废（论文不要引用，仅留档）**

- `flood_<date>.tif`、`newflood_<date>.tif`、`p3_stats.csv`、`p3_grid_<date>.csv` —— 第一版
  `p3_analysis.py` 产物：灾前光学未剔云（24.6% 云被当成陆地），且"新增"直接把模型输出当结果，
  面积 160 km²，与净增量自相矛盾，已废弃。
- `prob_<date>_bgr.tif` —— 通道顺序敏感性试验（若存在）。
