# -*- coding: utf-8 -*-
"""從現有資料集（例如 v3 gi_bleeding_polyp_wce_seeai_20261124）建立「移除／減少陰性（空標註）影像」的新資料集。

只動 train（預設）；val、test、test_external 原封不動，才能和 v2/v3 公平比較。
來源資料夾只讀不寫；影像在同一顆磁碟時用硬連結（幾乎不佔空間），否則複製。

    # 先看會留下多少（不寫任何檔案）
    python make_nonneg.py --src <v3資料夾> --out <新資料夾> --neg-frac 0 --dry-run
    # 完全移除 train 的陰性
    python make_nonneg.py --src <v3資料夾> --out <..._nonneg_20261125> --neg-frac 0
    # 對照組：每個來源保留陰性，使其約佔該來源 train 的 10%
    python make_nonneg.py --src <v3資料夾> --out <..._neg10_20261125> --neg-frac 0.1

產生的資料夾與 merge_seeai.py 的 verify / relocate 相容。
"""
import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ["train", "val", "test", "test_external"]


def log(m=""):
    print(m, flush=True)


def die(m):
    log(f"[錯誤] {m}")
    sys.exit(1)


def fwd(p):
    return str(p).replace("\\", "/")


def yaml_path(p):
    m = re.search(r"^path:\s*(.+)$", Path(p).read_text(encoding="utf-8"), re.M)
    return m.group(1).strip().rstrip("/") if m else None


def replace_root(text, old, new):
    return re.sub(r"(?mi)(^|\s)" + re.escape(old) + r"(?=/|\s|$)", lambda m: m.group(1) + new, text)


def write_yaml(path, root, train, val, test):
    path.write_text(f"path: {fwd(root)}\ntrain: {train}\nval: {val}\ntest: {test}\n"
                    "names:\n  0: bleeding\n  1: polyp\nnc: 2\n", encoding="utf-8")


def is_neg(r):
    return int(r["bleeding_boxes"]) + int(r["polyp_boxes"]) == 0


def link_or_copy(src, dst, copy):
    if not copy:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def pick_spread(rows, k, rng):
    """隨機挑 k 張，盡量分散到不同 group_id（輪流從各組取）。"""
    if k <= 0:
        return []
    by_g = defaultdict(list)
    for r in rows:
        by_g[r["group_id"] or r["image"]].append(r)
    groups = list(by_g.values())
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(g)
    out, i = [], 0
    while len(out) < k:
        progressed = False
        for g in groups:
            if i < len(g):
                out.append(g[i])
                progressed = True
                if len(out) == k:
                    break
        if not progressed:
            break
        i += 1
    return out


def counts_of(rows):
    c = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        for key in (r["source"], "total"):
            d = c[key][r["split"]]
            d["images"] += 1
            d["bleeding_images"] += int(r["bleeding_boxes"]) > 0
            d["polyp_images"] += int(r["polyp_boxes"]) > 0
            d["empty_images"] += is_neg(r)
            d["bleeding_boxes"] += int(r["bleeding_boxes"])
    return c


def table(c, splits=SPLITS):
    lines = ["| 來源 | 集合 | 影像 | 有出血框 | 有息肉框 | 空標註 | 出血框數 |", "|---|---|---:|---:|---:|---:|---:|"]
    for src in sorted(k for k in c if k != "total") + ["total"]:
        for s in splits:
            d = c[src].get(s)
            if d:
                name = "**合計**" if src == "total" else src
                lines.append(f"| {name} | {s} | {d['images']:,} | {d['bleeding_images']:,} | {d['polyp_images']:,} | "
                             f"{d['empty_images']:,} | {d['bleeding_boxes']:,} |")
    return "\n".join(lines)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="來源資料集（只讀），例如 gi_bleeding_polyp_wce_seeai_20261124")
    ap.add_argument("--out", required=True, help="新資料集資料夾（必須不存在）")
    ap.add_argument("--neg-frac", type=float, default=0.0,
                    help="每個來源保留的陰性占該來源 train 的比例；0 = 全部移除，0.1 = 約 10%%")
    ap.add_argument("--splits", default="train", help="要處理的集合，逗號分隔；預設只有 train（建議 val 不動）")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--copy", action="store_true", help="一律複製影像，不建立硬連結")
    ap.add_argument("--dry-run", action="store_true", help="只印出統計，不寫任何檔案")
    a = ap.parse_args()

    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    if any(s in ("test", "test_external") for s in splits):
        die("test / test_external 不能改，否則無法和 v2/v3 比較")
    if not 0 <= a.neg_frac < 1:
        die("--neg-frac 必須在 0 與 1 之間（不含 1）")
    if not (src / "manifest.csv").exists():
        die(f"{src} 沒有 manifest.csv")
    if out.exists() and not a.dry_run:
        die(f"{out} 已存在；請換一個新資料夾名稱（不會覆蓋任何東西）")

    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)

    rng = random.Random(a.seed)
    keep, removed = [], []
    plan = {}
    by_ss = defaultdict(list)
    for r in rows:
        by_ss[(r["split"], r["source"])].append(r)
    for (s, so), sel in sorted(by_ss.items()):
        if s not in splits:
            continue
        pos = [r for r in sel if not is_neg(r)]
        neg = [r for r in sel if is_neg(r)]
        k = min(len(neg), round(len(pos) * a.neg_frac / (1 - a.neg_frac))) if a.neg_frac > 0 else 0
        chosen = {r["image"] for r in pick_spread(neg, k, rng)}
        plan[f"{s}/{so}"] = {"positive": len(pos), "negative_before": len(neg), "negative_kept": len(chosen)}
        for r in neg:
            if r["image"] not in chosen:
                removed.append(r)
    rm = {r["image"] for r in removed}
    keep = [r for r in rows if r["image"] not in rm]

    before, after = counts_of(rows), counts_of(keep)
    log("== 處理前 ==\n" + table(before))
    log("\n== 處理後 ==\n" + table(after))
    log(f"\n移除 {len(removed):,} 張（{', '.join(splits)}），保留 {len(keep):,} 張")
    if a.dry_run:
        log("\n[dry-run] 沒有寫入任何檔案。")
        return

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    how = Counter()
    for n, r in enumerate(keep):
        how[link_or_copy(src / r["image"], out / r["image"], a.copy)] += 1
        shutil.copy2(src / r["label"], out / r["label"])
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(keep)}")
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)
    with open(out / "removed_negatives.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(removed)

    old_root = yaml_path(src / "data.yaml") or fwd(src)
    new_root = fwd(out)
    write_yaml(out / "data.yaml", out, "images/train", "images/val", "images/test")
    write_yaml(out / "data_test_external.yaml", out, "images/train", "images/val", "images/test_external")
    rm_abs = {(old_root + "/" + i).lower() for i in rm} | {fwd(src / i).lower() for i in rm}
    (out / "source_configs").mkdir()
    for p in (src / "source_configs").iterdir():
        if not p.is_file():
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        if p.suffix.lower() == ".txt":
            lines = [ln for ln in lines if ln.strip().lower() not in rm_abs]
        text = replace_root("\n".join(lines) + "\n", old_root, new_root)
        (out / "source_configs" / p.name).write_text(text, encoding="utf-8")
    for p in src.iterdir():
        if p.is_file() and (re.match(r"data_.+\.yaml$", p.name) or re.match(r"list_.+\.txt$", p.name)) \
                and p.name != "data_test_external.yaml":
            shutil.copy2(p, out / p.name)
    for p in ("DATASET_README.md", "build_report.json", "verification_merge.json"):
        if (src / p).exists():
            shutil.copy2(src / p, out / f"parent_{p}")

    rep = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "parent_dataset": str(src),
           "splits_modified": splits, "neg_frac": a.neg_frac, "seed": a.seed, "image_files": dict(how),
           "removed": len(removed), "kept": len(keep), "per_split_source": plan}
    (out / "build_report_nonneg.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    desc = "完全移除" if a.neg_frac == 0 else f"每個來源保留陰性約占 {a.neg_frac:.0%}"
    (out / "DATASET_README.md").write_text(
        f"# {out.name}\n\n由 `{src.name}` 產生：{', '.join(splits)} 的空標註（陰性）影像{desc}；"
        f"其他集合原封不動（test / test_external 與母資料集完全相同）。\n\n"
        f"- 被移除的影像清單：`removed_negatives.csv`\n- 抽樣種子：{a.seed}（每個來源的陰性分散到不同 group_id 抽）\n"
        f"- 母資料集的說明與報告：`parent_DATASET_README.md`、`parent_build_report.json`\n\n"
        f"## 處理前\n\n{table(before)}\n\n## 處理後\n\n{table(after)}\n", encoding="utf-8")
    log(f"\n完成：{out}（影像 {dict(how)}）")
    log("下一步：python merge_seeai.py verify --dataset <新資料夾>")


if __name__ == "__main__":
    main()
