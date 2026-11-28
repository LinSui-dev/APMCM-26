# 第三问事件期分析

刊载影像参考来自 [Shan 等，Remote Sensing 18(23), 4011，CC BY](https://www.mdpi.com/2072-4292/18/23/4011) 的图 3–6。主计算读取图 3、6，另外两幅用于解读图例和空间背景。数据目录包含引用原图，事件参考掩膜是定位后提取的派生数据。

Sentinel 裁剪栅格为 UTM 49N、20 m、1000 × 770 像元。产品 ID、波段和非空像元计数详见 [sentinel_assets.json](data/sentinel_assets.json)。栅格为处理后的 Copernicus Sentinel 数据（2026）。[download_corridor.py](download_corridor.py) 可重新取得裁剪，离线复算使用已归档的栅格。

使用 Python 3.12 和 [科学计算依赖列表](../../2026-11-28-paper-evidence/requirements.txt)。从本目录运行：

```sh
python event_reference.py
python spectral_support.py
python retrospective_transfer.py
```

第三步从同仓库上一阶段实验目录载入已归档的 U-Net 检查点，不需要先重训。脚本会更新本目录 `results/` 下的同名结果。绘制论文时读取这些 JSON 和 PNG。

| 文件 | 内容 |
| --- | --- |
| [event_reference.json](results/event_reference.json) | 6–7 日共同图幅、独立传感器结果、20 像素定位扰动 |
| [optical_checks.json](results/optical_checks.json) | 12 日共同晴空支持、增退面积、NDWI 阈值与 NDMI 匹配 |
| [wetness_pairs.csv](results/wetness_pairs.csv) | 500 m 湿度比较的逐网格配对 |
| [retrospective_transfer.json](results/retrospective_transfer.json) | 40、80 m 边界排除下的面积与 IoU、三带留出结果及系数 |
| `event_reference_masks.tif`、`optical_wetness.tif`、`retrospective_models.tif` | 中间掩膜和栅格预测 |

AIRSAT-05 公开快视图未通过定位检验，论文主分析不使用它。诊断代码、拟合日志和匹配计数一并保存。如需重跑定位诊断，从[东莞理工学院遥感实验室的原始发布页](https://eslab.dgut.edu.cn/posts/guang-xi-heng-zhou-liu-lan-shui-ku-fa-sheng)获取 7 月 7 日快视 PNG，放到 `data/AIRSAT05_preview.png`。特征匹配脚本另需 OpenCV。
