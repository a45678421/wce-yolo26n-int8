# -*- coding: utf-8 -*-
"""從 v4b（gi_bleeding_polyp_wce_seeai_neg10_20261125）建立 v5：拔除 train 裡品質較差的影像。

只動 train；val、test、test_external 原封不動，才能和 v3 / v4a / v4b 直接比較。
來源資料夾只讀不寫；影像在同一顆磁碟時用硬連結，否則複製。只用 Python 標準函式庫。

移除規則（每張被移除的影像都記下原因，寫在 removed_v5.csv）：
  kvasir_copied_box      Kvasir-Capsule 出血影像：同一段連續影格裡框完全相同（框是複製的，不跟著畫面移動），
                         每段只留中間一張（--kvasir dedup，預設）；--kvasir drop 整個來源的 train 都拿掉；keep 不處理
  seeai_unlabeled_lesion SEE-AI 出血影像中原本還有 erosion / erythema / angiodysplasia 等框被捨棄，
                         這些紅色病灶在 v3 變成「背景」
  polypgen_empty_in_pos  PolypGen「positive」序列裡沒有框的影格（例如 seq1、seq7 整段都沒框），很可能是漏標的息肉
  bad_box                類別不是 0/1、座標超出 [0,1]、或寬高 < --min-wh（預設 0.004，640 輸入約 2.5 像素）
  nested_box             同一類別有一個大框（面積 >= --nested-area）完整包住另一個框，兩種標法互相矛盾
  full_frame             框寬高都 >= --full-frame（預設關閉；SEE-AI 與 test_external 也有很多合理的大框）
  neg_rebalance          移除後每個來源的陰性再修到不超過 --neg-frac（預設 0.1，與 v4b 一致；只減不增）

    # 先試算（不寫任何檔案），會印出每條規則在各來源拿掉多少
    python make_v5.py --src <v4b資料夾> --out <v5資料夾> --dry-run
    # 建立
    python make_v5.py --src <v4b資料夾> --out <v5資料夾>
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
RULES = ["kvasir_copied_box", "seeai_unlabeled_lesion", "polypgen_empty_in_pos", "bad_box", "nested_box",
         "full_frame", "neg_rebalance"]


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


def nboxes(r):
    return int(r["bleeding_boxes"]) + int(r["polyp_boxes"])


def link_or_copy(src, dst, copy):
    if not copy:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def read_boxes(path):
    """回傳 [(cls, cx, cy, w, h)]；格式錯的行回傳 None。"""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if not p:
            continue
        try:
            out.append((int(float(p[0])),) + tuple(float(v) for v in p[1:5]) if len(p) >= 5 else None)
        except ValueError:
            out.append(None)
    return out


def box_issues(boxes, a):
    """回傳這張影像命中的框規則（bad_box / nested_box / full_frame）以及統計用的旗標。"""
    hit = []
    tol = 1e-3
    for b in boxes:
        if b is None or b[0] not in (0, 1):
            hit.append("bad_box")
            break
        _, cx, cy, w, h = b
        if (w < a.min_wh or h < a.min_wh or cx - w / 2 < -tol or cy - h / 2 < -tol
                or cx + w / 2 > 1 + tol or cy + h / 2 > 1 + tol):
            hit.append("bad_box")
            break
    good = [b for b in boxes if b is not None]
    for i, B in enumerate(good):
        if B[3] * B[4] < a.nested_area:
            continue
        bx1, by1, bx2, by2 = B[1] - B[3] / 2, B[2] - B[4] / 2, B[1] + B[3] / 2, B[2] + B[4] / 2
        for j, s in enumerate(good):
            if i == j or s[0] != B[0]:
                continue
            sx1, sy1, sx2, sy2 = s[1] - s[3] / 2, s[2] - s[4] / 2, s[1] + s[3] / 2, s[2] + s[4] / 2
            iw = max(0.0, min(bx2, sx2) - max(bx1, sx1))
            ih = max(0.0, min(by2, sy2) - max(by1, sy1))
            if s[3] * s[4] > 0 and iw * ih / (s[3] * s[4]) >= 0.9 and s[3] * s[4] < B[3] * B[4]:
                hit.append("nested_box")
                break
        if "nested_box" in hit:
            break
    is_full = any(b[3] >= a.full_frame_thr and b[4] >= a.full_frame_thr for b in good)
    if a.drop_full_frame and is_full:
        hit.append("full_frame")
    return hit, is_full


def frame_no(r):
    m = re.search(r"_(\d+)\.[A-Za-z]+$", r["image"])
    return int(m.group(1)) if m else None


def kvasir_dedup(rows):
    """同一支影片、連續影格（號碼差 1）且 label 完全相同的一段，只留中間那張。回傳要移除的 image 集合。"""
    by_vid = defaultdict(list)
    for r in rows:
        by_vid[r["group_id"]].append(r)
    drop = set()
    for vid, rs in by_vid.items():
        rs = sorted(rs, key=lambda r: (frame_no(r) is None, frame_no(r) or 0, r["image"]))
        block = []
        for r in rs + [None]:
            if block and (r is None or frame_no(r) is None or frame_no(block[-1]) is None
                          or frame_no(r) != frame_no(block[-1]) + 1
                          or r["label_sha256"] != block[-1]["label_sha256"]):
                keep = block[len(block) // 2]
                drop.update(x["image"] for x in block if x is not keep)
                block = []
            if r is not None:
                block.append(r)
    return drop


def pick_spread(rows, k, rng):
    """隨機挑 k 張，盡量分散到不同 group_id。"""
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
            d["empty_images"] += nboxes(r) == 0
            d["bleeding_boxes"] += int(r["bleeding_boxes"])
            d["polyp_boxes"] += int(r["polyp_boxes"])
    return c


def table(c, splits=SPLITS):
    lines = ["| 來源 | 集合 | 影像 | 有出血框 | 有息肉框 | 空標註 | 出血框數 | 息肉框數 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for src in sorted(k for k in c if k != "total") + ["total"]:
        for s in splits:
            d = c[src].get(s)
            if d:
                name = "**合計**" if src == "total" else src
                lines.append(f"| {name} | {s} | {d['images']:,} | {d['bleeding_images']:,} | {d['polyp_images']:,} | "
                             f"{d['empty_images']:,} | {d['bleeding_boxes']:,} | {d['polyp_boxes']:,} |")
    return "\n".join(lines)


def rule_table(removed_by, sources):
    lines = ["| 規則 | " + " | ".join(sources) + " | 合計 |", "|---|" + "---:|" * (len(sources) + 1)]
    for rule in RULES:
        row = [removed_by[rule].get(s, 0) for s in sources]
        if sum(row):
            lines.append(f"| {rule} | " + " | ".join(f"{v:,}" for v in row) + f" | {sum(row):,} |")
    return "\n".join(lines)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="母資料集（只讀），建議 v4b：gi_bleeding_polyp_wce_seeai_neg10_20261125")
    ap.add_argument("--out", required=True, help="新資料集資料夾（必須不存在）")
    ap.add_argument("--kvasir", choices=["dedup", "drop", "keep"], default="dedup",
                    help="Kvasir-Capsule train 出血影像：dedup（預設）／drop 整個拿掉／keep")
    ap.add_argument("--no-seeai-lesion", action="store_true", help="不套用 seeai_unlabeled_lesion")
    ap.add_argument("--no-polypgen-empty", action="store_true", help="不套用 polypgen_empty_in_pos")
    ap.add_argument("--min-wh", type=float, default=0.004, help="框寬或高小於此值視為壞框")
    ap.add_argument("--nested-area", type=float, default=0.5, help="大框面積門檻（nested_box）")
    ap.add_argument("--drop-full-frame", action="store_true", help="啟用 full_frame 規則（預設只統計不移除）")
    ap.add_argument("--full-frame-thr", type=float, default=0.95)
    ap.add_argument("--neg-frac", type=float, default=0.1,
                    help="移除後每個來源 train 陰性比例上限（只減不增）；負值 = 不調整")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--copy", action="store_true", help="一律複製影像，不建立硬連結")
    ap.add_argument("--dry-run", action="store_true", help="只印出統計，不寫任何檔案")
    a = ap.parse_args()

    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if not (src / "manifest.csv").exists():
        die(f"{src} 沒有 manifest.csv")
    if out.exists() and not a.dry_run:
        die(f"{out} 已存在；請換一個新資料夾名稱（不會覆蓋任何東西）")

    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    for need in ("source", "split", "image", "label", "group_id", "label_sha256", "merge_note"):
        if need not in fields:
            die(f"manifest.csv 缺欄位 {need}")

    train = [r for r in rows if r["split"] == "train"]
    reason = {}  # image -> rule
    full_stats = Counter()

    def mark(r, rule):
        reason.setdefault(r["image"], rule)

    # 1) 依 manifest 的規則
    kv = [r for r in train if r["source"] == "kvasir_capsule" and nboxes(r) > 0]
    if a.kvasir == "drop":
        for r in train:
            if r["source"] == "kvasir_capsule":
                mark(r, "kvasir_copied_box")
    elif a.kvasir == "dedup":
        drop = kvasir_dedup(kv)
        for r in kv:
            if r["image"] in drop:
                mark(r, "kvasir_copied_box")
    for r in train:
        if (not a.no_seeai_lesion and r["source"] == "seeai" and nboxes(r) > 0
                and r["merge_note"].startswith("dropped_other_lesion_boxes")):
            mark(r, "seeai_unlabeled_lesion")
        if (not a.no_polypgen_empty and r["source"] == "polypgen" and nboxes(r) == 0
                and ":positive:" in r["group_id"]):
            mark(r, "polypgen_empty_in_pos")

    # 2) 讀標註檔檢查框
    log(f"檢查 train 的 {sum(nboxes(r) > 0 for r in train):,} 個標註檔 ...")
    for r in train:
        if nboxes(r) == 0:
            continue
        hits, is_full = box_issues(read_boxes(src / r["label"]), a)
        if is_full:
            full_stats[r["source"]] += 1
        for h in hits:
            mark(r, h)

    # 3) 陰性重新平衡（每個來源，只減不增）
    if a.neg_frac >= 0:
        rng = random.Random(a.seed)
        by_src = defaultdict(list)
        for r in train:
            if r["image"] not in reason:
                by_src[r["source"]].append(r)
        for so, sel in sorted(by_src.items()):
            pos = [r for r in sel if nboxes(r) > 0]
            neg = [r for r in sel if nboxes(r) == 0]
            k = min(len(neg), round(len(pos) * a.neg_frac / (1 - a.neg_frac)))
            keep = {r["image"] for r in pick_spread(neg, k, rng)}
            for r in neg:
                if r["image"] not in keep:
                    mark(r, "neg_rebalance")

    removed = [dict(r, v5_reason=reason[r["image"]]) for r in rows if r["image"] in reason]
    keep = [r for r in rows if r["image"] not in reason]
    sources = sorted({r["source"] for r in train})
    removed_by = defaultdict(Counter)
    for r in removed:
        removed_by[r["v5_reason"]][r["source"]] += 1

    before, after = counts_of(rows), counts_of(keep)
    log("\n== 各規則移除的 train 影像數 ==\n" + rule_table(removed_by, sources))
    log(f"\n（統計）train 內寬高都 >= {a.full_frame_thr} 的整張框影像："
        + ", ".join(f"{k} {v}" for k, v in sorted(full_stats.items())) + ("（已移除）" if a.drop_full_frame else "（未移除）"))
    log("\n== 處理前（train）==\n" + table(before, ["train"]))
    log("\n== 處理後（train）==\n" + table(after, ["train"]))
    log(f"\n移除 {len(removed):,} 張 train 影像，保留 {len(keep):,} 張（val / test / test_external 不變）")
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
    with open(out / "removed_v5.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["v5_reason"] + fields)
        w.writeheader()
        w.writerows(removed)

    rm = set(reason)
    old_root = yaml_path(src / "data.yaml") or fwd(src)
    new_root = fwd(out)
    write_yaml(out / "data.yaml", out, "images/train", "images/val", "images/test")
    write_yaml(out / "data_test_external.yaml", out, "images/train", "images/val", "images/test_external")
    rm_abs = {(old_root + "/" + i).lower() for i in rm} | {fwd(src / i).lower() for i in rm}
    (out / "source_configs").mkdir()
    if (src / "source_configs").is_dir():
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
    for p in ("DATASET_README.md", "build_report.json", "build_report_nonneg.json", "verification_merge.json"):
        if (src / p).exists():
            shutil.copy2(src / p, out / f"parent_{p}")

    opts = {k: v for k, v in vars(a).items() if k not in ("src", "out", "dry_run")}
    rep = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "parent_dataset": str(src),
           "options": opts, "image_files": dict(how), "removed": len(removed), "kept": len(keep),
           "removed_by_rule": {k: dict(v) for k, v in removed_by.items()},
           "full_frame_images_in_train": dict(full_stats)}
    (out / "build_report_v5.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "DATASET_README.md").write_text(
        f"# {out.name}\n\n由 `{src.name}` 產生：拔除 train 中品質較差的影像，val / test / test_external 與母資料集完全相同。\n\n"
        f"規則與參數見 `make_v5.py` 開頭說明與 `build_report_v5.json`；被移除的影像與原因在 `removed_v5.csv`。\n\n"
        f"## 各規則移除數（train）\n\n{rule_table(removed_by, sources)}\n\n"
        f"## 處理前\n\n{table(before)}\n\n## 處理後\n\n{table(after)}\n", encoding="utf-8")
    log(f"\n完成：{out}（影像 {dict(how)}）")
    log("下一步：python merge_seeai.py verify --dataset <新資料夾>")


if __name__ == "__main__":
    main()
