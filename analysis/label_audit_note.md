# 附件1 标签与辐射一致性审计（P1/P2 论文用）

生成脚本与数据：
- `analysis/scene_strata.py` → `analysis/scene_strata_test.csv`、`analysis/label_audit.csv`、`analysis/scene_strata_report.md`
- `analysis/gf3_s1_mapping.py`、`analysis/preflood_water_vs_label.py`（后者**结论不可用**，见 §5）

> 口径提醒：以下全部基于 **1000 片全集**（id 1001–2000）与**官方 concat UNet 测试集 156 片**（`p1-unet-fusion/outputs/concat/20261126_235633`）。单像元 75.0108 m²。

## 1. 1000 片其实来自两个互不相连的场景

| 场景 | 经度范围 | 片数 | 全淹片(>90%) | 空片(0%) | 标签占比中位数 | p90 | 除全淹外均值 |
|---|---|---|---|---|---|---|---|
| 洞庭（Dongting） | 112.699–114.0°E | 534 | **67** | 3 | 2.18% | **93.35%** | 10.32% |
| 鄱阳（Poyang） | 115.5–116.924°E | 466 | **7** | 12 | 7.68% | 44.95% | 15.18% |
| 合计 | — | 1000 | 74 | 15 | 3.76% | 79.98% | 12.73% |

两段之间 114.0–115.5°E 没有任何片（间隔 >150 km），因此 KMeans 空间分块天然把它们分开，但**划分从未按场景或淹没率分层**：train/val/test 的平均标签占比是 0.1177 / 0.4614 / 0.2283。这是 val 阈值偏激进的直接原因。

## 2. 两个场景的 SAR 辐射特性完全不同（这是硬事实，不是推断）

取「5% < 标签占比 < 90%」的 383 片（有水体可比、又不至于整幅淹没），统计标签内（水）与标签外（陆地）的 8-bit DN：

| 场景 | n | 水体 p10/p50/p90 | 陆地 p10/p50/p90 | 分离度中位数 | 对比度反号片占比 |
|---|---|---|---|---|---|
| 洞庭 | 112 | **16 / 24 / 84** | 18 / 76 / 112 | **34** | **8.9%** |
| 鄱阳 | 271 | 29 / 52 / 70 | 122 / 160 / 183 | **107** | 0.4% |

- 鄱阳的陆地中位 DN 是洞庭的 **2.1 倍**，水陆分离度是洞庭的 **3.1 倍**。
- 洞庭有 8.9% 的片**水比陆地还亮**（对比度反号），鄱阳只有 0.4%。
- 全淹片 SAR 均值 36.3、暗像素占比 0.948；其余 926 片 SAR 均值 114.1、暗像素 0.409 —— 全淹片确实是"整幅黑"，不是文件损坏。

**结论（可直接写进论文）**：一个全局阈值（P1 基线用 80.758）无法同时适配两个场景；阈值模型为此付出了 P 0.45 / 面积 +99.6% 的代价。这也解释了为什么 concat UNet 在洞庭 IoU 0.916 / 面积 +0.4%，在鄱阳 IoU 0.725 / 面积 **−11.0%**（系统性低估）。

## 3. 官方 concat UNet 的分层结果（测试集 156 片）

| 场景 | 标签占比分层 | n | 真值 km² | 预测 km² | 面积偏差 | pooled P | pooled R | pooled IoU | 逐片 IoU 均值 | |rel err| 均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| 洞庭 | (0,1]% | 29 | 0.65 | 1.15 | **+78.2%** | 0.268 | 0.478 | 0.208 | 0.226 | 1.431 |
| 洞庭 | (1,5]% | 27 | 3.37 | 3.44 | +2.2% | 0.575 | 0.587 | 0.409 | 0.397 | 0.359 |
| 洞庭 | (5,20]% | 13 | 6.64 | 6.83 | +2.8% | 0.752 | 0.773 | 0.616 | 0.591 | 0.183 |
| 洞庭 | (20,90]% | 12 | 27.76 | 27.60 | −0.6% | 0.963 | 0.957 | 0.923 | 0.881 | 0.093 |
| 洞庭 | (90,100]% | 16 | 77.25 | 77.15 | −0.1% | 0.996 | 0.995 | 0.991 | 0.991 | 0.006 |
| 鄱阳 | (1,5]% | 2 | 0.39 | 0.47 | +19.0% | 0.477 | 0.568 | 0.350 | 0.375 | 0.685 |
| 鄱阳 | (5,20]% | 30 | 19.38 | 15.27 | **−21.2%** | 0.852 | 0.671 | 0.601 | 0.583 | 0.221 |
| 鄱阳 | (20,90]% | 26 | 39.63 | 37.13 | −6.3% | 0.914 | 0.857 | 0.792 | 0.776 | 0.076 |
| 全体 | — | 156 | 175.07 | 169.05 | −3.4% | 0.935 | 0.903 | 0.849 | 0.582 | 0.415 |

要点（论文里必须写）：**0.849 是 16 片全淹片抬起来的**。去掉这 16 片，140 片的 pooled IoU 只有 0.748、面积 −6.1%；其中 (0,1]% 层 29 片 IoU 0.208、面积 +78%。鄱阳的 (5,20]% 层低估 21% 是最典型的漏检分层。

## 4. 可以直接引用的英文表述

> **Radiometric and annotation heterogeneity.** The 1,000 labelled patches are not drawn
> from one homogeneous acquisition. They fall into two spatially disjoint blocks
> (Dongting, 112.7–114.0°E, 534 patches; Poyang, 115.5–116.9°E, 466 patches) separated by
> more than 150 km. The two blocks differ in radiometry by a large margin: over the 383
> patches that contain between 5% and 90% labelled water, the median backscatter of
> *unlabelled* (land) pixels is 76 DN in Dongting but 160 DN in Poyang, the median
> land–water separation is 34 DN versus 107 DN, and the fraction of patches in which water
> is *brighter* than land is 8.9% versus 0.4%. A single global threshold therefore cannot
> serve both blocks, and the resulting single-threshold baseline over-predicts the total
> inundated area by 99.6%.
>
> **Practical label semantics.** The released masks are documented as "newly inundated
> water", but this is not uniformly honoured. Patch 1607 (Dongting) labels a lake that is
> already visible in the pre-disaster optical image as fully inundated, and the model that
> learns the Dongting convention obtains IoU 0.949 there, whereas it remains at 0.039 on
> patch 1854. We did not relabel the data: the masks were used as delivered, and the
> discrepancy is reported as a limitation (Section X) instead of being silently corrected.

## 5. 做过但**不可用**的检验（不要写进论文，或只写"不可靠"）

`analysis/preflood_water_vs_label.py` 试图用灾前光学第 4 通道构造 NDWI，再用 Otsu 分出"灾前已是水体"的像元，检验标签是否包含永久水体。**失败原因**：附件 2 的光学是逐片独立拉伸的 8-bit，通道间无统一辐射基准，NDWI 与 Otsu 分出来的"水体"占全片 43–46%，明显不成立（真实水体占比应在 5–20%）。**教训**：任何跨通道指数在这份数据上都不可靠，第 4 通道只能在"同片内相对比较"的前提下用作辅助证据。

## 6. 与 P2 的接口

P2 的三项改进正好对应上面三个缺口：
1. **场景自适应归一化**（per-tile 或 per-scene 直方图匹配）→ 解决 §2 的辐射差异；
2. **灾前水体排除**（用灾前光学掩膜减掉永久水体）→ 解决 (0,1]% 层 +78% 的过检；
3. **按淹没率分层报告** → 让 0.849 这个数字的构成对读者透明。
