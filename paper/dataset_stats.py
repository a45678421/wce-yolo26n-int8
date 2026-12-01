"""統計資料集結構：各來源 × 切分的影像數、陽性/陰性影像、出血框、息肉框。
用法：python dataset_stats.py --dataset <v8資料夾> [--out dataset_stats.md]
只用 Python 標準函式庫；讀 manifest.csv，並確認影像檔存在。"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--out", default="dataset_stats.md")
a = ap.parse_args()
ds = Path(a.dataset)
rows = list(csv.DictReader(open(ds / "manifest.csv", encoding="utf-8-sig", newline="")))
K = ["images", "bleed_pos", "polyp_pos", "negative", "bleeding_boxes", "polyp_boxes"]
st = defaultdict(lambda: dict.fromkeys(K, 0))
missing = 0
for r in rows:
    if not (ds / r["image"]).exists():
        missing += 1
        continue
    b, p = int(r.get("bleeding_boxes") or 0), int(r.get("polyp_boxes") or 0)
    for key in [(r["source"], r["split"]), ("ALL", r["split"])]:
        d = st[key]
        d["images"] += 1; d["bleed_pos"] += b > 0; d["polyp_pos"] += p > 0
        d["negative"] += (b == 0 and p == 0); d["bleeding_boxes"] += b; d["polyp_boxes"] += p
order = {"train": 0, "val": 1, "test": 2}
keys = sorted(st, key=lambda k: (k[0] == "ALL", k[0], order.get(k[1], 9)))
lines = [f"# 資料集結構：{ds.name}", "", f"manifest 共 {len(rows)} 列；找不到影像檔而略過 {missing} 列。", "",
         "| 來源 | 切分 | 影像 | 出血陽性 | 息肉陽性 | 陰性 | 陰性比例 | 出血框 | 息肉框 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for k in keys:
    d = st[k]
    lines.append(f"| {k[0]} | {k[1]} | {d['images']:,} | {d['bleed_pos']:,} | {d['polyp_pos']:,} | {d['negative']:,} | "
                 f"{d['negative']/max(d['images'],1):.1%} | {d['bleeding_boxes']:,} | {d['polyp_boxes']:,} |")
Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
with open(Path(a.out).with_suffix(".csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["source", "split"] + K)
    for k in keys: w.writerow(list(k) + [st[k][x] for x in K])
print("\n".join(lines))
print(f"\n已寫出 {a.out} 與 {Path(a.out).with_suffix('.csv')}")
