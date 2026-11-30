# -*- coding: utf-8 -*-
"""v8：在 v4b 資料集上加入兩個大腸鏡息肉資料集 Kvasir-SEG 與 CVC-ClinicDB（只加不刪）。

    python make_v8.py --src <v4b資料夾> --kvasir-seg <Kvasir-SEG解壓資料夾> --cvc <CVC-ClinicDB解壓資料夾> --out <v8資料夾> --dry-run
    python make_v8.py --src <v4b資料夾> --kvasir-seg <...> --cvc <...> --out <v8資料夾>

做法
  * v4b 的所有影像、標註、切分原封不動（影像用硬連結）。
  * 遮罩 → 框：每個連通區域一個 polyp 框（面積 < MIN_AREA 的雜點略過）；Kvasir-SEG 若有 kavsir_bboxes.json 則優先用它。
  * 切分：以「組」為單位，85% → train、15% → test（新來源各自成為 test__kvasir_seg、test__cvc_clinicdb）。
      - CVC-ClinicDB 是約 29–31 段影片的連續影格：依影格編號排序，在相鄰差異最大的 24 處切開成 25 段（--cvc-seqs），
        同一段不會跨集合；段數取得比官方少，只會把整段影片合併，不會把同一影片拆開。
      - Kvasir-SEG：完全相同的影像（雜湊相同）視為同一組。
    val 不加新影像，所以 best.pt 的挑選標準與 v4b / v7 相同；舊來源的 test 分組（test__polypgen 等）也完全相同。
  * 自動尋找常見的解壓結構（多包一層資料夾也可以）；CVC 有 PNG 與 TIF 兩份時用 PNG。
需要 opencv-python、numpy（pipeline 的 Python 已有）。輸出與 merge_seeai.py verify 相容。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ["train", "val", "test", "test_external"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def log(m=""):
    print(m, flush=True)


def die(m):
    log(f"[錯誤] {m}")
    sys.exit(1)


def fwd(p):
    return str(p).replace("\\", "/")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def imread(p, flag=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
    if img is None:
        raise ValueError(f"無法讀取：{p}")
    return img


def images_in(d):
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def num_key(p):
    m = re.findall(r"\d+", p.stem)
    return (int(m[-1]) if m else 1 << 30, p.stem)


# --------------------------------------------------------------------------- locate datasets
def find_dir(root, names, must_have_images=True):
    """First directory under root (any depth) whose name matches one of names (case-insensitive)."""
    names = {n.lower() for n in names}
    cands = [root] + sorted((p for p in Path(root).rglob("*") if p.is_dir()), key=lambda p: len(p.parts))
    for p in cands:
        if p.name.lower() in names and (not must_have_images or images_in(p)):
            return p
    return None


def locate_kvasir(root):
    root = Path(root)
    js = next(iter(sorted(root.rglob("kavsir_bboxes.json"))), None) or next(iter(sorted(root.rglob("*bboxes*.json"))), None)
    base = js.parent if js else root
    img = find_dir(base, ["images"]) or find_dir(root, ["images"])
    msk = find_dir(base, ["masks"]) or find_dir(root, ["masks"])
    if not img:
        die(f"在 {root} 找不到 Kvasir-SEG 的 images 資料夾")
    return img, msk, js


def locate_cvc(root):
    root = Path(root)
    pairs = []
    for orig in sorted((p for p in root.rglob("*") if p.is_dir() and p.name.lower() in ("original", "images")),
                       key=lambda p: len(p.parts)):
        for gt_name in ("Ground Truth", "GroundTruth", "ground_truth", "masks", "Masks", "gt"):
            gt = orig.parent / gt_name
            if gt.is_dir() and images_in(orig):
                ext = Counter(p.suffix.lower() for p in images_in(orig)).most_common(1)[0][0]
                pairs.append((0 if ext == ".png" else 1, orig, gt))
    if not pairs:
        die(f"在 {root} 找不到 CVC-ClinicDB 的 Original 與 Ground Truth 資料夾")
    pairs.sort(key=lambda x: x[0])
    return pairs[0][1], pairs[0][2]


def mask_for(img_path, mask_dir):
    if mask_dir is None:
        return None
    for p in mask_dir.iterdir():
        if p.stem == img_path.stem and p.suffix.lower() in IMG_EXT:
            return p
    return None


# --------------------------------------------------------------------------- boxes
def boxes_from_mask(mask, min_area):
    h, w = mask.shape[:2]
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area / (w * h) < min_area:
            continue
        out.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    return out


def boxes_from_json(entry, w, h, min_area):
    out = []
    for b in entry.get("bbox", []):
        x1, y1, x2, y2 = (float(b[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) / (w * h) < min_area:
            continue
        out.append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return out


def label_text(boxes):
    return "".join(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in boxes)


# --------------------------------------------------------------------------- collect items
def collect_kvasir(root, min_area):
    img_dir, msk_dir, js = locate_kvasir(root)
    meta = json.loads(js.read_text(encoding="utf-8")) if js else {}
    log(f"Kvasir-SEG：images={img_dir}  masks={msk_dir}  json={js}")
    items, nomask = [], 0
    for p in images_in(img_dir):
        img = imread(p)
        h, w = img.shape[:2]
        if p.stem in meta:
            bx = boxes_from_json(meta[p.stem], w, h, min_area)
        else:
            m = mask_for(p, msk_dir)
            if m is None:
                nomask += 1
                continue
            bx = boxes_from_mask(imread(m, cv2.IMREAD_GRAYSCALE), min_area)
        if not bx:
            continue
        items.append({"src": p, "stem": p.stem, "boxes": bx, "w": w, "h": h, "img_sha": sha(p.read_bytes())})
    groups = defaultdict(list)  # identical images stay together
    for it in items:
        groups[it["img_sha"]].append(it)
    for k, (g, sel) in enumerate(sorted(groups.items())):
        for it in sel:
            it["group"] = f"kvasir_seg:img{k:04d}"
    if nomask:
        log(f"  [注意] {nomask} 張找不到遮罩也不在 json，略過")
    return items


def collect_cvc(root, min_area, n_seq):
    """CVC-ClinicDB = consecutive frames of ~29-31 videos. Cut the frame order at the (n_seq-1) largest
    neighbour differences; fewer cuts than the true count only merges whole videos (no leakage)."""
    orig, gt = locate_cvc(root)
    log(f"CVC-ClinicDB：Original={orig}  Ground Truth={gt}")
    files = sorted(images_in(orig), key=num_key)
    imgs, thumbs = [], []
    for p in files:
        img = imread(p)
        imgs.append(img)
        thumbs.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64),
                                 interpolation=cv2.INTER_AREA).astype(np.float32))
    diffs = np.array([float(np.abs(thumbs[i] - thumbs[i - 1]).mean()) for i in range(1, len(thumbs))])
    k = max(0, min(n_seq - 1, len(diffs)))
    cuts = set((np.argsort(-diffs)[:k] + 1).tolist()) if k else set()
    if len(diffs):
        srt = np.sort(diffs)[::-1]
        log(f"  切成 {k + 1} 段（--cvc-seqs {n_seq}）：最小的切點差異 {srt[k - 1] if k else float('nan'):.1f}，"
            f"下一個未切的差異 {srt[k] if k < len(srt) else float('nan'):.1f}，一般相鄰影格中位數 {np.median(diffs):.1f}")
    items, seq = [], 0
    for i, (p, img) in enumerate(zip(files, imgs)):
        if i in cuts:
            seq += 1
        m = mask_for(p, gt)
        if m is None:
            continue
        bx = boxes_from_mask(imread(m, cv2.IMREAD_GRAYSCALE), min_area)
        if not bx:
            continue
        h, w = img.shape[:2]
        items.append({"src": p, "stem": p.stem, "boxes": bx, "w": w, "h": h, "group": f"cvc_clinicdb:seq{seq:02d}",
                      "img": img})
    return items


def split_groups(items, test_frac, rng):
    by = defaultdict(list)
    for it in items:
        by[it["group"]].append(it)
    keys = sorted(by)
    rng.shuffle(keys)
    target, n_test = test_frac * len(items), 0
    for k in keys:
        split = "test" if n_test < target else "train"
        if split == "test":
            n_test += len(by[k])
        for it in by[k]:
            it["split"] = split


# --------------------------------------------------------------------------- main
def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="v4b 資料夾（只讀）")
    ap.add_argument("--kvasir-seg", default="")
    ap.add_argument("--cvc", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--min-area", type=float, default=0.0005, help="小於此面積比例的遮罩區塊視為雜點")
    ap.add_argument("--cvc-seqs", type=int, default=25, help="CVC 切成幾段序列（官方約 29–31 段；取小一點較保守）")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if not (src / "manifest.csv").exists():
        die(f"{src} 沒有 manifest.csv")
    if out.exists() and not a.dry_run:
        die(f"{out} 已存在；請換一個新資料夾名稱")
    if not a.kvasir_seg and not a.cvc:
        die("至少要給 --kvasir-seg 或 --cvc")

    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames)
        rows = list(rd)
    rng = random.Random(a.seed)
    new = {}
    if a.kvasir_seg:
        new["kvasir_seg"] = collect_kvasir(a.kvasir_seg, a.min_area)
    if a.cvc:
        new["cvc_clinicdb"] = collect_cvc(a.cvc, a.min_area, a.cvc_seqs)

    old_sha = {r.get("image_sha256", "") for r in rows}
    log("\n| 來源 | 影像 | 框 | 組數 | train | test | 框面積中位數 | 面積 ≥ 10% 的框 |")
    log("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, items in new.items():
        split_groups(items, a.test_frac, rng)
        areas = [bw * bh for it in items for (_, _, bw, bh) in it["boxes"]]
        c = Counter(it["split"] for it in items)
        log(f"| {name} | {len(items)} | {len(areas)} | {len({it['group'] for it in items})} | {c['train']} | {c['test']} | "
            f"{np.median(areas):.3f} | {sum(x >= 0.1 for x in areas) / max(1, len(areas)):.0%} |")
    if a.dry_run:
        log("\n[dry-run] 沒有寫入任何檔案。確認數量合理（Kvasir-SEG 約 1000 張、CVC-ClinicDB 612 張）再正式執行。")
        return

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    log("\n連結 v4b 影像…")
    for n, r in enumerate(rows):
        try:
            os.link(src / r["image"], out / r["image"])
        except OSError:
            shutil.copy2(src / r["image"], out / r["image"])
        shutil.copy2(src / r["label"], out / r["label"])
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(rows)}")

    added = []
    for name, items in new.items():
        for it in items:
            ext = ".png" if it["src"].suffix.lower() in (".tif", ".tiff") else it["src"].suffix.lower()
            rel_img = f"images/{it['split']}/{name}__{it['stem']}{ext}"
            rel_lab = f"labels/{it['split']}/{name}__{it['stem']}.txt"
            if ext != it["src"].suffix.lower():  # TIF -> PNG
                ok, buf = cv2.imencode(".png", it.get("img") if it.get("img") is not None else imread(it["src"]))
                buf.tofile(str(out / rel_img))
            else:
                shutil.copy2(it["src"], out / rel_img)
            lt = label_text(it["boxes"]).encode("utf-8")
            (out / rel_lab).write_bytes(lt)
            img_sha = sha((out / rel_img).read_bytes())
            if img_sha in old_sha:
                log(f"  [注意] {rel_img} 與 v4b 既有影像完全相同")
            r = {k: "" for k in fields}
            r.update({"source": name, "modality": "colonoscopy", "group_id": it["group"],
                      "group_type": "sequence" if name == "cvc_clinicdb" else "image",
                      "sequence_id": it["group"].split(":")[-1] if name == "cvc_clinicdb" else "",
                      "annotation_category": "polyp", "split": it["split"], "image": rel_img, "label": rel_lab,
                      "box_count": len(it["boxes"]), "bleeding_boxes": 0, "polyp_boxes": len(it["boxes"]),
                      "width": it["w"], "height": it["h"], "image_sha256": img_sha, "label_sha256": sha(lt),
                      "source_image": fwd(it["src"]), "merge_note": "v8 mask->box"})
            added.append({k: r.get(k, "") for k in fields})
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows + added)

    m = re.search(r"^path:\s*(.+)$", (src / "data.yaml").read_text(encoding="utf-8"), re.M) if (src / "data.yaml").exists() else None
    old_root, new_root = (m.group(1).strip().rstrip("/") if m else fwd(src)), fwd(out)

    def rr(text):
        for old in {old_root, fwd(src)}:
            text = re.sub(r"(?mi)(^|\s)" + re.escape(old) + r"(?=/|\s|$)", lambda mm: mm.group(1) + new_root, text)
        return text

    for p in src.iterdir():
        if p.is_file() and p.suffix.lower() in (".yaml", ".txt"):
            (out / p.name).write_text(rr(p.read_text(encoding="utf-8")), encoding="utf-8")
        elif p.is_file() and p.suffix.lower() in (".md", ".json", ".csv") and p.name != "manifest.csv":
            shutil.copy2(p, out / f"parent_{p.name}")
    if (src / "source_configs").is_dir():
        (out / "source_configs").mkdir()
        for p in (src / "source_configs").iterdir():
            if p.is_file():
                (out / "source_configs" / p.name).write_text(rr(p.read_text(encoding="utf-8")), encoding="utf-8")
    c = Counter((r["source"], r["split"]) for r in added)
    (out / "DATASET_README.md").write_text(
        f"# {out.name}\n\n由 `{src.name}`（v4b）加上 Kvasir-SEG、CVC-ClinicDB（大腸鏡息肉，遮罩轉框）。"
        f"v4b 的影像與切分完全不變；新來源 85% → train、15% → test，val 不變。\n\n"
        + "\n".join(f"- {s} / {sp}：{n} 張" for (s, sp), n in sorted(c.items())) + "\n", encoding="utf-8")
    (out / "build_report_v8.json").write_text(json.dumps(
        {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "parent": str(src), "added": {f"{s}/{sp}": n for (s, sp), n in c.items()},
         "test_frac": a.test_frac, "min_area": a.min_area, "cvc_seqs": a.cvc_seqs, "seed": a.seed},
        ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\n完成：{out}（新增 {len(added)} 張）")
    log("下一步：python merge_seeai.py verify --dataset <v8資料夾>")


if __name__ == "__main__":
    main()
