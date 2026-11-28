# 横州洪水论文修订与复现实验

[新版英文论文](../APMCM-2026-A-revised.pdf) · [逐项修改与结果](修改与验证.md) · [本轮 AI 辅助记录](AI使用记录.md)

本目录与 11 月 27 日审查报告同级。原稿为 data/team-study.pdf。本版保留了原文的五问、公式、图表和建议信，改写正文并增加四页带实测值的附录。父目录单独存放新版 PDF。基准为分享分支提交 4550989。

## 数据与证据

| 位置 | 内容 |
| --- | --- |
| data/ | 输入原稿、8 幅公开 Sentinel-2 场景分类层、3 个多波段小窗口及同位置的 7 月 4 日雷达。原始比赛数据使用比赛发放的 ZIP。 |
| results/unet_* | 两个 55 轮模型的最佳验证集权重、日志、阈值扫描、156 张测试片清单和本地迁移结果。32 × 32 输出的粗尺度 U-Net 与原稿 Table 2 全分辨率网络是不同跑次。 |
| results/rank_* | 低复杂度秩分箱对照。两个拟合都达到预设的 400 次优化迭代上限。阈值选在搜索下界。 |
| results/checkpoint_replay.json | 独立进程重载两个已保存权重，重新推断全部测试片，检查 TP、FP、FN 与面积，并统计固定分级错误和稀疏片 MAE。 |
| results/optical_*、crossdate_* | 20 m 光学转换图与分母，782 个完全可见的 500 m 网格逐格双日期数据和重叠。 |
| results/*masks*.tif、*overlap*.png | 3 个点位 × 2 个日期。GeoTIFF 保留网格和波段名。彩图用于阅读，计算用原栅格。 |
| results/budgets.csv、lane_stress.csv | 三种巡查名额下的覆盖收益、八种库存与线路组合的最差服务率。 |
| data_sources.csv、SHA256SUMS.txt | 原始数据身份及可复核的文件摘要。 |

## 离线重跑

使用 Python 3.12。依赖版本见 requirements.txt，PyTorch 使用 CPU wheel。工作目录为本证据目录。DATA_PARENT 是比赛两组数据文件夹的共同父目录。训练沿用仓库中的模型定义、面积换算和空间划分。原稿和公开影像已随包保存，生成论文和检查既有权重可全程离线。

```text
python train_rank_model.py "DATA_PARENT"
python train_unet.py "DATA_PARENT"
python regional_checks.py
python transfer_unet.py
python verify_models.py "DATA_PARENT"
python build_paper.py
python verify_release.py
```

仅重建论文可直接运行最后两个命令。重算会更新同名生成文件，复现时可在另一个检出目录中运行。依赖版本与 CPU 指令集影响浮点末位。文稿构建时若系统有 Times New Roman 则使用该字体，其他环境采用 PDF 标准 Times 字体。SHA256SUMS.txt 收录交付时的版本，文本文件统一换算为 LF 行尾后校验，二进制按原样校验。PDF 的生成时间等元数据可能随重建改变。

## 公共数据的获取与地图解释

Sentinel-1 RTC 的正功率取自 VV 波段。SCL 使用 Copernicus Sentinel-2 L2A 产品，SCL 4/5/6 对应参与比较的清晰地表，6 对应水类。下载时使用的 Planetary Computer 公共签名不写入仓库。链接和数据身份见 data_sources.csv。fetch_public.py 可重新获取灾前 SCL 和三个窗口，fetch_onset.py 重建同位置的 7 月 4 日波段。7 月 12、15 日的 SCL TIFF 已直接随包归档；需要重新获取时使用清单内 STAC item 的 SCL 资产。公开数据含修改后的 Copernicus Sentinel 数据（2026）。

光学转换栅格的编码为 0 无可比观测、1 稳定清晰陆地、2 保持水体、3 陆地变水类、4 水类变陆地。局部对比排除灾前水、边界和无效像元，模型与 VV 规则使用相同清理。热点是从归档 7 月 16 日斑块中有意选取，另两窗以区块位置选取。每窗面积 6.5536 km²。掩膜和图像均无事故点真值，不能据此估计精度或恢复洪峰面积。

## 原始证据的边界

原稿 Table 2 全分辨率面积感知网络的逐片输出和权重、Table 5 扩展窗口的所有原始像元、Table 8 原版的逐品类发运表，以及全区域 10 m 候选掩膜均未包含在分享快照中。原稿里的历史数值按来源保留。此次归档的区域光学转换、三窗迁移、巡查名额和 23 节点线路压力试验均由随附脚本实际产生，后者仅求最大最差满足率。GeoTIFF 地区和日期由各自的登记文件确定。
