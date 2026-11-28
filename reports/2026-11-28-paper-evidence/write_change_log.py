"""Regenerate the team-facing change record from archived outputs."""
import csv
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
def main():
    fits=json.loads((OUT/'unet_fit.json').read_text())
    replay=json.loads((OUT/'checkpoint_replay.json').read_text())
    chk=json.loads((OUT/'unet_checks.json').read_text())
    with (OUT/'unet_transfer.csv').open() as f:
        tr=[r for r in csv.DictReader(f) if r['penalty']=='2' and r['encoding']=='RGB_NIR']
    lines=['# 论文逐项修改与验证','',
           '修订以原稿 22 页为底稿。原编号不变，新增证据在第 23–26 页。','',
           '| 位置 | 实际修订 | 对应证据 |','| --- | --- | --- |',
           '| 摘要、第 19 页建议信和结论 | 区分标签面积、跨日期遥感候选、人口当量和情景满足率；将关键数字同步到建议。 | 新稿页 1、19 和 C1–C4 |',
           '| Q1，第 4 页 | 9 片异常中 4 片全零，6 片正常对照相符。增加分层盲判的分母：46 片随机样本中 17 片能共同辨水，15 片与标签有交；共同圈定水面像元的加权重叠为 2.0%。没有改训练标签。 | 仓库 audits/label-registration/ |',
           '| Q2，第 7–8、23 页 | 把原稿匹配消融的 0.54% 与跨流程的 10.3% 区分；新增冻结划分、55 轮成对训练、权重重载和四个块的重加权。 | results/unet_fit.json、checkpoint_replay.json、unet_checks.json |',
           '| Q3，第 10、12、24–25 页 | 区分原表、20 m 光学转变、500 m 占用一致性以及本地训练网络的同域迁移。加入三窗两日期和三种目标编码，列出共同有效陆地。 | results/optical_support.csv、crossdate_occupancy.csv、unet_transfer.csv 和对应 GeoTIFF |',
           '| Q4，第 14、19、26 页 | 以 74、148、296 个格子逐项对照人口、道路、候选面积的覆盖收益；把学校邻域上界和医院几何缺失写入建议。 | results/budgets.csv |',
           '| Q5，第 17、19、26 页 | 保持需求和车队固定，分别移除 0、6、12、23 条备选线路；保留最近仓库，求最大最差满足率，复核全部 LP 可行性。 | results/lane_stress.csv |',
           '| 附录 B、参考文献 | 标明原作者报告的数字、本轮新算的数字和无法逐行复现的原产物，单列 AI 辅助来源。 | data/team-study.pdf、data_sources.csv、AI使用记录.md |',
           '','## 新训练的可核对结果','',
           '| 面积项系数 | 最优轮次 | 阈值 | 测试 pooled IoU | 测试 MAE（km²/片） | 稀疏片 MAE | 分级错误 / 156 |',
           '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r,b in zip(fits,replay):
        lines.append(f"| {r['penalty']} | {r['epoch']} | {r['cut']:.3f} | {r['test']['iou']:.5f} | {r['test']['mae_km2']:.5f} | {b['sparse_mae_km2']:.5f} | {b['wrong_grade']} |")
    lo,hi=chk['range_2_5_to_97_5_km2']
    lines+=['',f'面积项减对照的配对 MAE 差在四块重抽样中的 2.5%–97.5% 范围是 [{lo:+.5f}, {hi:+.5f}] km²/片。仅有四个测试地理块。训练输入用 8 × 8 平均聚合，输出网格为 32 × 32，正类分数和评估计数保留原 256 × 256 像元。原稿 0.06946 与 0.06984 属于原全分辨率实验。',
            '','## 同格局部迁移','',
            '下表使用面积项网络、RGB + B08 假设、统一灾前水排除和清理。单位为 km²。Jaccard 对比两种方法。热点根据归档结果选取，另两窗由几何位置确定。','','| 日期 | 窗口 | 可比陆地 | 网络候选 | VV 变化候选 | 方法 Jaccard |','| --- | --- | ---: | ---: | ---: | ---: |']
    for r in tr:
        lines.append('| '+ ' | '.join([r['date'],r['case']]+[f'{float(r[k]):.4f}' for k in ['support_km2','filtered_km2','change_km2','jaccard']])+ ' |')
    lines+=['','公开 SCL 显示 7 月 12 日共有 1,010.2748 km² 可与灾前比较，清晰陆地转为水类 21.2516 km²。7 月 15 日可比分母为零，面积留空。完全清晰的 782 个 500 m 格子中，两期（12 日光学、16 日雷达）的占用 Jaccard 为 0.107，按每格至少 0.25 ha 计则为 0.067。覆盖和观测日期不支持推断 6–7 日洪峰。',
            '','在 148 个名额时，综合排序比仅按洪水排序多覆盖人口和道路，但少覆盖候选面积；在 74 个名额时三项均增加。固定两仓低库存时，全连通最低满足率 60.00%，只留最近线路为 48.98%。这是指定需求分布与线路假设下的压力测试。','']
    (HERE/'修改与验证.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
