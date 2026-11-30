# -*- coding: utf-8 -*-
"""檢查息肉資料：PolypGen / REAL-Colon 在 train / val / test 的「中心、序列、影片」分布，以及息肉框大小。

用來回答兩個問題：
  1. PolypGen test 是不是 train/val 沒出現過的醫學中心（跨中心 domain shift）？
  2. test 的息肉是不是比 train 小（加大 imgsz 有沒有道理）？

    python check_polyp_split.py --dataset D:\\...\\gi_bleeding_polyp_wce_seeai_neg10_20261125
只用 Python 標準函式庫；只讀不寫（報告印在畫面上，也存成資料集外的 polyp_split_report.md）。
"""
import argparse
import csv
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = ["polypgen", "real_colon"]
SPLITS = ["train", "val", "test"]
COLS = ["group_id", "group_type", "original_video_id", "sequence_id", "patient_id", "annotation_category"]


def center_of(r):
    """PolypGen file names / paths usually carry the center as C1..C6."""
    for k in ("source_image", "image", "group_id", "sequence_id"):
        m = re.search(r"(?<![A-Za-z0-9])C([1-6])(?![0-9])", r.get(k, "") or "")
        if m:
            return f"C{m.group(1)}"
    return "?"


def box_areas(path, cls=1):
    out = []
    try:
        for ln in Path(path).read_text(encoding="utf-8").splitlines():
            t = ln.split()
            if len(t) == 5 and int(float(t[0])) == cls:
                out.append(float(t[3]) * float(t[4]))
    except FileNotFoundError:
        pass
    return out


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="polyp_split_report.md")
    a = ap.parse_args()
    root = Path(a.dataset)
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    L = [f"# 息肉資料切分檢查：{root.name}", ""]

    for src in SOURCES:
        sel = [r for r in rows if r["source"] == src and r["split"] in SPLITS]
        if not sel:
            continue
        L += [f"## {src}", ""]
        # center table (PolypGen)
        cen = defaultdict(Counter)
        for r in sel:
            cen[center_of(r)][r["split"]] += 1
        if len(cen) > 1 or "?" not in cen:
            L += ["### 中心 × 集合（影像數；括號內為有息肉框的影像）", "", "| 中心 | train | val | test |", "|---|---:|---:|---:|"]
            pos = defaultdict(Counter)
            for r in sel:
                if int(r["polyp_boxes"]) > 0:
                    pos[center_of(r)][r["split"]] += 1
            for c in sorted(cen):
                L.append(f"| {c} | " + " | ".join(f"{cen[c][s]} ({pos[c][s]})" for s in SPLITS) + " |")
            only_test = [c for c in cen if cen[c]["test"] and not cen[c]["train"]]
            L += ["", f"**只出現在 test、train 沒有的中心：{', '.join(only_test) or '無'}**", ""]
        # id columns: how many distinct ids, and overlap between splits
        L += ["### 各欄位的不同值數量與跨集合重疊", "", "| 欄位 | train | val | test | train∩test | val∩test | test 的值（最多 8 個） |",
              "|---|---:|---:|---:|---:|---:|---|"]
        for col in COLS:
            vals = {s: {r.get(col, "") for r in sel if r["split"] == s and r.get(col, "")} for s in SPLITS}
            if not any(vals.values()):
                continue
            L.append(f"| {col} | {len(vals['train'])} | {len(vals['val'])} | {len(vals['test'])} | "
                     f"{len(vals['train'] & vals['test'])} | {len(vals['val'] & vals['test'])} | "
                     f"{', '.join(sorted(vals['test'])[:8])} |")
        # box sizes
        L += ["", "### 息肉框大小（面積占整張影像比例）", "", "| 集合 | 框數 | 10% | 中位數 | 90% | 面積 < 1% 的比例 |", "|---|---:|---:|---:|---:|---:|"]
        for s in SPLITS:
            ar = [x for r in sel if r["split"] == s for x in box_areas(root / r["label"])]
            if ar:
                small = sum(x < 0.01 for x in ar) / len(ar)
                L.append(f"| {s} | {len(ar)} | {q(ar, .1):.4f} | {st.median(ar):.4f} | {q(ar, .9):.4f} | {small:.1%} |")
        L.append("")

    L += ["## 怎麼解讀", "",
          "- 「只出現在 test 的中心」不是「無」，或 train∩test 的 sequence / patient 都是 0 而 val∩train 很多，"
          "代表 val 和 train 很像、test 是新的中心或病人：val 分數會偏樂觀，PolypGen test 應在論文中當成跨中心外部測試報告。",
          "- test 的息肉中位面積明顯比 train 小、或面積 < 1% 的比例高，加大 imgsz（v7）就有機會改善 recall。", ""]
    text = "\n".join(L)
    print(text)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"\n已存：{Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
