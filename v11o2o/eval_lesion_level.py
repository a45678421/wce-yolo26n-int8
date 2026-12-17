# -*- coding: utf-8 -*-
"""REAL-Colon 病灶層級評估（直接用 eval_image_level.py 已算好的逐張分數，不用 GPU、不用重新推論）。

    python eval_lesion_level.py --dataset <v11資料夾> --run v10b=runs\\merged_v10b_pgsf_nogain_800 --run v11=runs\\merged_v11_realcolon_800 --out runs\\compare_v10b_v11\\lesion_level.md

需要 v11 資料夾裡的 realcolon_lesion_frames.csv（make_v11_realcolon.py build 產生）。
val／test 的 REAL-Colon 影像是每 10 格一張，所以可以算時間。門檻用各 run 自己在 val 決定的 t_P90（也列 t_F1）。

指標（每個 run × 集合）
  * 病灶偵測率：該息肉至少有 --min-hits 張影格分數 ≥ 門檻的比例（每顆息肉算一次，不管它有幾張影格）
  * 影格 recall：每顆息肉自己的影格 recall，再對息肉取平均（不會被影格多的息肉主導）
  * 首次偵測時間：從息肉第一張被抽到的影格，到第一張分數 ≥ 門檻的影格，經過幾秒（中位數；沒抓到的不算）
  * 背景誤報率：沒有息肉的影格中分數 ≥ 門檻的比例；以及「每分鐘誤報事件」：連續的誤報影格算一次事件，
    除以這些背景影格代表的影片時間（每張代表 10 格）
  * 依息肉實際大小（mm）與「框短邊（640 下）中位數」分組的病灶偵測率
這裡的「偵測」是逐張影像分數（整張影像最高的息肉信心，等同部署時不用 NMS 的判斷），沒有檢查框的位置。
只用 Python 標準函式庫。
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

STRIDE = 10


def load_scores(run, dataset, model, sub="image_level"):
    il = Path(run) / "results" / sub
    alt = Path(run) / "results" / f"on_{Path(dataset).name}" / sub
    if alt.exists():
        il = alt
    th = json.loads((il / "thresholds_val.json").read_text(encoding="utf-8"))[f"{model}/polyp"]
    sc = {}
    with open(il / f"scores_{model}.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sc[r["image"]] = float(r["polyp_score"])
    return sc, th, il


def size_bin_mm(x):
    try:
        x = float(x)
    except ValueError:
        return "?"
    return "≤ 2 mm" if x <= 2 else ("3–5 mm" if x <= 5 else "≥ 6 mm")


def short_bin(x):
    return "< 32 px" if x < 32 else ("32–64 px" if x < 64 else "≥ 64 px")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", action="append", required=True, help="名稱=runs\\<RUN_TAG>，可重複")
    ap.add_argument("--model", default="int8_deploy_folded")
    ap.add_argument("--min-hits", type=int, default=1, help="一顆息肉至少幾張影格過門檻才算抓到")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--out", default="lesion_level.md")
    ap.add_argument("--subdir", default="image_level", help="image_level_o2o = 用 --head one2one 的分數")
    a = ap.parse_args()
    root = Path(a.dataset)
    splits = [s for s in a.splits.split(",") if s]
    lf = root / "realcolon_lesion_frames.csv"
    if not lf.exists():
        sys.exit(f"[錯誤] 找不到 {lf}（要用 make_v11_realcolon.py build 建的資料夾）")
    with open(lf, encoding="utf-8-sig", newline="") as f:
        lrows = [r for r in csv.DictReader(f) if r["split"] in splits]
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        neg = [r for r in csv.DictReader(f)
               if r["source"] == "real_colon" and r["split"] in splits and int(r["polyp_boxes"] or 0) == 0]
    fps = {r["video"]: float(r["fps"] or 25) for r in lrows}

    les = defaultdict(list)  # (split, lesion) -> [(frame, image, short)]
    info = {}
    for r in lrows:
        k = (r["split"], r["lesion_id"])
        les[k].append((int(r["frame"]), r["image"], float(r["short640"])))
        info[k] = (r["video"], r["size_mm"], r["histology"])
    for k in les:
        les[k].sort()

    L = [f"# REAL-Colon 病灶層級評估（{a.model}，逐張影像分數；至少 {a.min_hits} 張過門檻 = 抓到）", ""]
    per_lesion_tables = []
    for spec in a.run:
        name, _, d = spec.partition("=")
        sc, th, il = load_scores(d, root, a.model, a.subdir)
        for tname in ("t_P90", "t_F1"):
            t = th.get(tname)
            if t is None or t != t:
                continue
            L += [f"## {name}　門檻 {tname} = {t:.3f}", "",
                  "| 集合 | 息肉 | 病灶偵測率 | 影格 recall（息肉平均） | 首次偵測秒數中位數 | 背景影格 | 背景誤報率 | 每分鐘誤報事件 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            groups = defaultdict(lambda: [0, 0])
            for sp in splits:
                ks = [k for k in les if k[0] == sp]
                if not ks:
                    continue
                det, recs, ttd = 0, [], []
                for k in ks:
                    fr = [(f, img, s) for f, img, s in les[k] if img in sc]
                    if not fr:
                        continue
                    hits = [f for f, img, _ in fr if sc[img] >= t]
                    ok = len(hits) >= a.min_hits
                    det += ok
                    recs.append(len(hits) / len(fr))
                    if ok:
                        ttd.append((hits[a.min_hits - 1] - fr[0][0]) / fps[info[k][0]])
                    shorts = [s for _, _, s in fr]
                    for g in (f"大小 {size_bin_mm(info[k][1])}", f"框短邊中位數 {short_bin(st.median(shorts))}",
                              f"組織 {info[k][2]}"):
                        groups[(sp, g)][0] += ok
                        groups[(sp, g)][1] += 1
                    if tname == "t_P90":
                        per_lesion_tables.append((name, sp, k[1], info[k][0], info[k][1], info[k][2], len(fr),
                                                  st.median(shorts), len(hits) / len(fr), ok))
                n = len(recs)
                nv = [r for r in neg if r["split"] == sp and r["image"] in sc]
                by_vid = defaultdict(list)
                for r in nv:
                    fi = int(Path(r["image"]).stem.rsplit("_", 1)[1])
                    by_vid[r["original_video_id"]].append((fi, sc[r["image"]] >= t))
                fp = sum(x for v in by_vid.values() for _, x in v)
                events, minutes = 0, 0.0
                for v, xs in by_vid.items():
                    xs.sort()
                    prev = None
                    for fi, x in xs:
                        if x and not (prev is not None and prev[1] and fi - prev[0] <= 3 * STRIDE):
                            events += 1
                        prev = (fi, x)
                    minutes += len(xs) * STRIDE / fps.get(v, 25.0) / 60
                L.append(f"| {sp} | {n} | {det / n if n else 0:.3f}（{det}/{n}） | {st.mean(recs) if recs else 0:.3f} | "
                         f"{st.median(ttd) if ttd else float('nan'):.1f} | {len(nv)} | {fp / len(nv) if nv else 0:.3f} | "
                         f"{events / minutes if minutes else 0:.2f} |")
            L += ["", "| 集合 | 分組 | 病灶偵測率 |", "|---|---|---:|"]
            for (sp, g), (ok, n) in sorted(groups.items()):
                L.append(f"| {sp} | {g} | {ok / n:.3f}（{ok}/{n}） |")
            L.append("")
    L += ["## 每顆息肉（門檻 t_P90）", "",
          "| run | 集合 | 息肉 | 影片 | mm | 組織 | 影格 | 框短邊中位數 | 影格 recall | 抓到 |", "|---|---|---|---|---:|---|---:|---:|---:|---|"]
    for row in per_lesion_tables:
        L.append("| {} | {} | {} | {} | {} | {} | {} | {:.0f} | {:.3f} | {} |".format(*row[:9], "✓" if row[9] else "✗"))
    L += ["", "背景誤報事件：同一支影片中相隔 ≤ 30 格的連續誤報影格算一次。每張背景影格代表 10 格影片時間。", ""]
    text = "\n".join(L)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"已存：{Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
