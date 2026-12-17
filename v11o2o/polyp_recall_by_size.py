# -*- coding: utf-8 -*-
"""息肉 recall 依「息肉大小」分組（逐張影像層級；直接用 eval_image_level.py 已算好的分數，不用重新推論、不用 GPU）。

    python polyp_recall_by_size.py --dataset <資料集> --run v4b=runs\\merged_v4b_neg10_640_mosaic --run v7=runs\\merged_v7_neg10_800_flipud

每張有息肉的影像依「最大的息肉框面積占整張影像的比例」分組，然後看它在 val 決定的門檻下有沒有被判為有息肉：
  * R@t_P90：val 上 P≥0.9 的門檻（thresholds_val.json）
  * R@t_F1 ：val 上 F1 最高的門檻
  * 分數中位數：該組影像的息肉最高信心值
只用 Python 標準函式庫。結果印在畫面上，也存成 polyp_recall_by_size.md。
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

BINS = [(0, 0.005, "< 0.5%"), (0.005, 0.01, "0.5–1%"), (0.01, 0.03, "1–3%"), (0.03, 0.10, "3–10%"), (0.10, 1.01, "≥ 10%")]
SOURCES = ["polypgen", "real_colon", "kvasir_seg", "cvc_clinicdb", "polypgen_sf", "polypsset"]
SPLITS = ["val", "test"]


def max_polyp_area(path):
    best = 0.0
    try:
        for ln in Path(path).read_text(encoding="utf-8").splitlines():
            t = ln.split()
            if len(t) == 5 and int(float(t[0])) == 1:
                best = max(best, float(t[3]) * float(t[4]))
    except FileNotFoundError:
        pass
    return best


def bin_of(a):
    for lo, hi, name in BINS:
        if lo <= a < hi:
            return name
    return BINS[-1][2]


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="v4b / v7 用的資料集（同一份）")
    ap.add_argument("--run", action="append", required=True, help="名稱=runs\\<RUN_TAG>，可重複")
    ap.add_argument("--model", default="int8_deploy_folded", help="int8_deploy_folded 或 fp32_relu")
    ap.add_argument("--out", default="polyp_recall_by_size.md")
    ap.add_argument("--subdir", default="image_level", help="image_level_o2o = 用 --head one2one 的分數")
    a = ap.parse_args()
    root = Path(a.dataset)

    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["source"] in SOURCES and r["split"] in SPLITS and int(r["polyp_boxes"]) > 0]
    area = {r["image"]: max_polyp_area(root / r["label"]) for r in rows}
    meta = {r["image"]: (r["source"], r["split"]) for r in rows}

    L = [f"# 息肉 recall 依大小分組（{a.model}，逐張影像）", "",
         "分組依據：影像中最大的息肉框面積 ÷ 整張影像面積。門檻都是各 run 自己在 val 上決定的。", ""]
    for spec in a.run:
        name, _, d = spec.partition("=")
        il = Path(d) / "results" / a.subdir
        alt = Path(d) / "results" / f"on_{root.name}" / a.subdir  # v10: eval_image_level.py --dataset
        if alt.exists():
            il = alt
        th = json.loads((il / "thresholds_val.json").read_text(encoding="utf-8"))[f"{a.model}/polyp"]
        t90, tf1 = th["t_P90"], th["t_F1"]
        score = {}
        with open(il / f"scores_{a.model}.csv", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["image"] in meta:
                    score[r["image"]] = float(r["polyp_score"])
        missing = len(meta) - len(score)
        g = defaultdict(list)
        for img, (src, sp) in meta.items():
            if img in score:
                for key in ((src, sp), ("全部大腸鏡", sp)):
                    g[key + (bin_of(area[img]),)].append(score[img])
        t90s = "—" if t90 is None or t90 != t90 else f"{t90:.3f}"
        L += [f"## {name}（t_P90={t90s}，t_F1={tf1:.3f}）" + (f"　※ {missing} 張找不到分數" if missing else ""), ""]
        L += ["| 來源 | 集合 | 息肉大小 | 影像 | R@t_P90 | R@t_F1 | 分數中位數 |", "|---|---|---|---:|---:|---:|---:|"]
        for src in SOURCES + ["全部大腸鏡"]:
            for sp in SPLITS:
                for _, _, b in BINS:
                    v = g.get((src, sp, b))
                    if not v:
                        continue
                    r90 = "—" if t90s == "—" else f"{sum(x >= t90 for x in v) / len(v):.3f}"
                    L.append(f"| {src} | {sp} | {b} | {len(v)} | {r90} | {sum(x >= tf1 for x in v) / len(v):.3f} | "
                             f"{st.median(v):.3f} |")
        L.append("")
    L += ["## 怎麼解讀", "",
          "- 小息肉組（< 1%）的 R 遠低於大息肉組 → 瓶頸是小物件：下一步試 imgsz 960 或切塊推論，比加大顆息肉的資料集有效。",
          "- 各大小組的 R 都差不多低 → 不是大小問題，比較像外觀／中心差異：加入 Kvasir-SEG、CVC-ClinicDB 等資料較有幫助。",
          "- 比較 v4b 與 v7 同一組的 R：若 800 只讓小息肉組進步，代表解析度有效，960 值得一試。", ""]
    text = "\n".join(L)
    print(text)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"已存：{Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
