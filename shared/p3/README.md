# P3 共享数据目录 — 横州（Hengzhou）2026-07-06 洪水

所有人（含 P3 以外的同学）**只往这里写、只从这里读**，避免重复下载。

```
D:\Grok_working_space\apmcm-26\shared\p3\
├─ s1_rtc\         Sentinel-1 RTC（Planetary Computer），已裁剪到研究区，float32 dB
│   └─ manifest.json
├─ s2_l2a\         灾前 Sentinel-2 L2A 反射率，已镶嵌到统一 10 m 网格，uint16 DN
│   └─ manifest.json
├─ derived\        派生产品（水体掩膜、淹没面积统计、分级结果…）
├─ stac\           STAC 检索请求/响应 JSON（可复现检索）
├─ fetch_s1.py     S1 下载脚本（幂等，已存在即跳过）
└─ fetch_s2.py     S2 下载脚本（多 granule 镶嵌，幂等）
```

## 研究区（AOI）

- 经纬度：109.00–109.55°E，22.45–22.90°N（覆盖横州市区、云表镇、镇龙乡、六蓝水库、云表水库）
- 投影：EPSG:32649（UTM 49N），10 m
- 统一栅格：5710 × 5049 像元，UL = (294186, 2533843)，单像元 100 m²
- S1 与 S2 使用**同一张网格**，可直接逐像元运算

## 影像清单

| 日期 | 传感器 | 用途 | ID |
|---|---|---|---|
| 2026-06-27 | Sentinel-1 VV/VH RTC | 灾前基准 | S1A_IW_GRDH_1SDV_20260627T105002_..._065154_08368F_rtc |
| 2026-07-04 | Sentinel-1 VV/VH RTC | 灾中（7/6 溃口前两天） | S1D_IW_GRDH_1SDV_20260704T104923_..._003523_0063E9_rtc |
| 2026-07-16 | Sentinel-1 VV/VH RTC | 灾后 | S1D_IW_GRDH_1SDV_20260716T104923_..._003698_0069DD_rtc |
| 2026-05-31 | Sentinel-2 L2A | 灾前光学主参考（最近且晴） | S2C_MSIL2A_20260531T030521_R075_* |
| 2026-04-09 | Sentinel-2 L2A | 灾前光学补云备用 | S2B/S2C_MSIL2A_20260409* |

数据源与获取时间见各 `manifest.json`（含 `retrieved_utc`、SAS 签发时间、STAC item id、覆盖度）。
**S1/S2 每次打开都要重新申请 Planetary Computer SAS token，token 约 15 分钟过期，不要写死到配置里。**

## 约定

- 不要覆盖别人已生成的文件；新产物另起文件名，并在 `derived\README.md` 登记。
- 大文件（>100 MB）不要再复制一份到别处，用这里的路径。
- 单像元面积：S1/S2 统一网格上是 100 m²（10 m × 10 m）；附件 1 那套 256×256 影像才是 75.01 m²/像元，两者不要混用。
