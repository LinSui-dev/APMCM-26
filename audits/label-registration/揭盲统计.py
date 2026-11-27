"""两位判读者完成后，运行 python 揭盲统计.py 判读_甲.json 判读_乙.json。
输出审计统计至指定目录，不改动标签、模型或比赛指标。依赖 Pillow 和 NumPy。
"""
import argparse
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


def read_form(path, role, aliases):
    form = json.loads(path.read_text(encoding="utf-8-sig"))
    if form.get("version") != "hz-optical-audit-20261126-v1" or form.get("role") != role:
        raise ValueError(f"{path} 的版本或判读者不匹配")
    records = form["records"]
    if set(records) != set(aliases) or any(r.get("done") is not True for r in records.values()):
        raise ValueError(f"判读者{role}尚未确认全部样本，请完成后重新导出")
    return records


def masks(record):
    maps = {s: Image.new("L", (256, 256)) for s in ("water", "uncertain")}
    for region in record["regions"]:
        xy = region["points"]
        if len(xy) < 3 or any(len(p) != 2 or any(type(v) is not int or not 0 <= v < 256 for v in p) for p in xy):
            raise ValueError("发现无效的多边形顶点")
        ImageDraw.Draw(maps[region["type"]]).polygon([tuple(p) for p in xy], fill=1)
    water, uncertain = (np.asarray(maps[s], dtype=bool) for s in ("water", "uncertain"))
    return water & ~uncertain, uncertain


def image_data(zipfile, name, with_label):
    with Image.open(io.BytesIO(zipfile.read(name))) as im:
        sx, sy = im.tag_v2[33550][:2]
        px, py, _, x, y, _ = im.tag_v2[33922]
        return (x-px*sx, y+py*sy, sx, sy), np.asarray(im).copy() if with_label else None


def geo_label(label, src, target):
    pix = np.arange(256) + .5
    x = np.floor((target[0]+pix*target[2]-src[0])/src[2]).astype(int)
    y = np.floor((src[1]-target[1]+pix*target[3])/src[3]).astype(int)
    valid = ((x>=0)&(x<256))[None,:] & ((y>=0)&(y<256))[:,None]
    return label[np.ix_(y.clip(0,255), x.clip(0,255))], valid


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def indexed(z):
    return {int(m[1]): n for n in z.namelist() if (m := re.search(r"_(\d+)\.tif$", n, re.I))}


def main():
    home = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--root", type=Path, default=home.parents[2], help="含原始数据包的比赛目录")
    parser.add_argument("--output", type=Path, default=home/"揭盲结果")
    args = parser.parse_args()
    with (home/"样本及盲码对照_勿发给判读者.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    reviewers = [read_form(p, r, [s[c] for s in rows]) for p,r,c in
                 [(args.a,"甲","reader_A"),(args.b,"乙","reader_B")]]
    detail = []
    with ZipFile(next(args.root.glob("Problem A Dataset */Dataset/pre-disaster*zip"))) as oz, \
         ZipFile(next(args.root.glob("Problem A Dataset */Dataset/label*zip"))) as lz:
        oi, li = indexed(oz), indexed(lz)
        for row in rows:
            k = int(row["id"])
            target, _ = image_data(oz, oi[k], False)
            src, raw = image_data(lz, li[k], True)
            geo, valid = geo_label(raw, src, target)
            ra, rb = (reviewers[i][row[c]] for i,c in enumerate(["reader_A","reader_B"]))
            (a,ua),(b,ub) = masks(ra), masks(rb)
            for method, lab, v in [("row_column",raw,np.ones_like(valid)),("geographic",geo,valid)]:
                for name,water,unknown in [("A",a,ua),("B",b,ub),("both",a&b,ua|ub|(a^b))]:
                    water = water & v
                    detail.append(dict(id=k, geoblock=row["geoblock"], band=row["positive_band"],
                        random_sample=int(row["random_sample"]), forced_case=int(row["forced_case"]),
                        registration_review=int(row["needs_registration_review"]),
                        weight=float(row["design_weight"]), method=method, reader=name,
                        seen=int(bool(ra.get("seen") if name=="A" else rb.get("seen") if name=="B" else ra.get("seen") or rb.get("seen"))),
                        water_px=int(water.sum()), overlap_px=int((water & (lab==1)).sum()),
                        uncertain_or_disputed_px=int((unknown&v).sum()), valid_label_grid_px=int(v.sum())))
    summaries=[]
    for method in ("row_column","geographic"):
        for reader in ("A","B","both"):
            for prior in ("all","exclude_recognized"):
                eligible=[s for s in detail if s["random_sample"] and s["method"]==method and s["reader"]==reader and (prior=="all" or not s["seen"])]
                wet=[s for s in eligible if s["water_px"]>0]
                wt=sum(s["weight"] for s in wet)
                total=sum(s["weight"]*s["water_px"] for s in wet)
                summaries.append(dict(method=method,reader=reader,prior=prior,n_random_usable=len(eligible),
                    n_identified_water_tiles=len(wet),n_overlap_tiles=sum(s["overlap_px"]>0 for s in wet),
                    water_tiles_weighted_any_overlap=sum(s["weight"] for s in wet if s["overlap_px"]>0)/wt if wt else "",
                    water_tiles_weighted_at_least_10pct=sum(s["weight"] for s in wet if s["overlap_px"]>=.10*s["water_px"])/wt if wt else "",
                    identified_water_pixels_weighted_overlap=sum(s["weight"]*s["overlap_px"] for s in wet)/total if total else ""))
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/"逐图重叠.csv",detail)
    write_csv(args.output/"分层加权摘要.csv",summaries)


if __name__ == "__main__":
    main()
