# -*- coding: utf-8 -*-
"""v10：在 v8 資料集上再加入兩批大腸鏡息肉資料（只加不刪），提高醫院／設備多樣性。

    python make_v10.py --src <v8資料夾> --polypgen-sf <PolypGen 資料夾> --polypsset <PolypsSet 解壓資料夾> --out <v10資料夾> --dry-run
    python make_v10.py --src <v8資料夾> --polypgen-sf <...> --polypsset <...> --out <v10資料夾>

新來源
  * polypgen_sf：PolypGen 的「單張影像」（data_C1 … data_C6，6 個醫學中心，有遮罩）。v1–v9 只用了 PolypGen 的
    序列資料（sequenceData），單張影像一直沒用到。遮罩 → 框（每個連通區域一個框）。
      - C1–C5 → train；C6（--pg-test-centers）→ test，成為 test__polypgen_sf，是 train 沒出現過的中心。
  * polypsset：Li et al. 2021「PolypsSet」（KUMC 80 支影片＋CVC-ColonDB＋GLRC＋MICCAI2017，共 155 段序列、
    37,899 張，VOC XML 框，類別 adenomatous / hyperplastic 都轉成 polyp）。作者已依序列切好 train / val / test：
      - 作者的 train（已打散、沒有序列編號）→ 隨機抽 --polypsset-train-max 張進我們的 train；
      - 作者的 val ＋ test（39 段序列，每段資料夾就是一段影片）→ 我們的 test，每段平均取 --polypsset-test-per-seq 張，
        成為 test__polypsset（跨資料集的外部測試）。
    val 不加新影像，所以 best.pt 的挑選標準與 v8 / v9b 相同；舊來源的 test 分組也完全相同，可直接比較。

防止洩漏
  * 每張新影像算 64-bit dHash：要進 train 的新影像，若與既有 val / test / test_external 任一張距離 ≤ --dup-thr 就丟掉；
    要進 test 的新影像，若與任何 train（既有＋新加）距離 ≤ --dup-thr 也丟掉。PolypsSet 的 MICCAI2017 序列和
    CVC-ClinicDB 同一家醫院，這一步會把可能重疊的影格排除。
  * PolypsSet 只收有框的影格（沒有框的影格不確定是不是漏標，不當陰性）。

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
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ["train", "val", "test", "test_external"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
POPCNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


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


def images_in(d, recursive=False):
    it = Path(d).rglob("*") if recursive else Path(d).iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMG_EXT)


def safe(s):
    return re.sub(r"[^0-9A-Za-z_-]+", "-", str(s)).strip("-") or "x"


# --------------------------------------------------------------------------- near-duplicate check
def dhash(path):
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if g is None:
        return None
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


class HashBank:
    def __init__(self):
        self.h = np.zeros(0, np.uint64)
        self._pending = []

    def add(self, h):
        if h is not None:
            self._pending.append(h)

    def _flush(self):
        if self._pending:
            self.h = np.concatenate([self.h, np.array(self._pending, np.uint64)])
            self._pending = []

    def min_dist(self, h):
        self._flush()
        if h is None or not len(self.h):
            return 64
        x = (self.h ^ np.uint64(h)).view(np.uint8).reshape(-1, 8)
        return int(POPCNT[x].sum(1).min())


# --------------------------------------------------------------------------- boxes
def boxes_from_mask(mask, min_area):
    h, w = mask.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area / (w * h) < min_area:
            continue
        out.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    return out


def label_text(boxes):
    return "".join(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in boxes)


# --------------------------------------------------------------------------- PolypGen single frames
def collect_polypgen_sf(root, min_area, test_centers):
    root = Path(root)
    cdirs = sorted({p for p in root.rglob("data_C*") if p.is_dir() and re.fullmatch(r"data_C[1-6]", p.name)},
                   key=lambda p: p.name)
    if not cdirs:
        die(f"在 {root} 找不到 data_C1 … data_C6")
    items, empty = [], Counter()
    for cd in cdirs:
        c = cd.name.split("_")[1]
        img_dir = next((d for d in cd.iterdir() if d.is_dir() and d.name.lower().startswith("images")), None)
        msk_dir = next((d for d in cd.iterdir() if d.is_dir() and d.name.lower().startswith("masks")), None)
        if not img_dir or not msk_dir:
            log(f"  [注意] {cd} 缺 images_/masks_ 資料夾，略過")
            continue
        masks = {p.stem.lower(): p for p in images_in(msk_dir)}
        for p in images_in(img_dir):
            m = masks.get(p.stem.lower() + "_mask") or masks.get(p.stem.lower())
            if m is None:
                empty[c] += 1
                continue
            mk = imread(m, cv2.IMREAD_GRAYSCALE)
            bx = boxes_from_mask(mk, min_area)
            if not bx:
                empty[c] += 1
                continue
            h, w = mk.shape[:2]
            items.append({"src": p, "stem": f"{c}_{p.stem}", "boxes": bx, "w": w, "h": h, "center": c,
                          "group": f"polypgen_sf:{c}", "split": "test" if c in test_centers else "train"})
    log(f"PolypGen 單張：{len(cdirs)} 個中心資料夾（{', '.join(d.name for d in cdirs)}）；"
        f"沒有遮罩或遮罩空白而略過：{dict(empty)}")
    return items


# --------------------------------------------------------------------------- PolypsSet
def find_child(d, prefix):
    for p in sorted(Path(d).iterdir()):
        if p.is_dir() and p.name.lower().startswith(prefix):
            return p
    return None


def locate_polypsset(root):
    root = Path(root)
    found = {}
    for p in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts)):
        n = p.name.lower()
        for part in ("train", "val", "test"):
            if part in found or not n.startswith(part):
                continue
            if (find_child(p, "image") and find_child(p, "annotation")) or (
                    any(True for _ in p.rglob("*.xml")) and any(True for _ in images_in(p, recursive=True))):
                found[part] = p  # Image/ + Annotation/ subfolders, or images and XML side by side
    if not found:
        die(f"在 {root} 找不到 PolypsSet 的 train2019 / val2019 / test2019（底下要有 Image 與 Annotation）")
    return found


def parse_voc(xml_path, w, h, min_area):
    try:
        r = ET.parse(xml_path).getroot()
    except Exception:
        return None
    out = []
    for o in r.iter("object"):
        b = o.find("bndbox")
        if b is None:
            continue
        try:
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        except Exception:
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) / (w * h) < min_area:
            continue
        out.append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return out


def polypsset_frames(part_dir):
    img_root, ann_root = find_child(part_dir, "image"), find_child(part_dir, "annotation")
    if not (img_root and ann_root):
        img_root = ann_root = part_dir
    for p in images_in(img_root, recursive=True):
        rel = p.relative_to(img_root)
        x = ann_root / rel.with_suffix(".xml")
        yield p, rel, (x if x.exists() else None)


def item_from_frame(p, rel, x, part, min_area):
    if x is None:
        return None
    img = imread(p)
    h, w = img.shape[:2]
    bx = parse_voc(x, w, h, min_area)
    if not bx:
        return None
    seq = rel.parent.as_posix() if rel.parent.as_posix() != "." else ""
    return {"src": p, "stem": f"{part}_{safe(seq) + '_' if seq else ''}{safe(p.stem)}", "boxes": bx, "w": w, "h": h,
            "group": f"polypsset:{part}:{seq or 'shuffled'}", "seq": seq}


# --------------------------------------------------------------------------- main
def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="v8 資料夾（只讀）")
    ap.add_argument("--polypgen-sf", default="", help="含 data_C1 … data_C6 的 PolypGen 資料夾")
    ap.add_argument("--polypsset", default="", help="PolypsSet.zip 解壓後的資料夾")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pg-test-centers", default="C6", help="PolypGen 單張影像哪些中心放 test（逗號分隔；空字串 = 全部 train）")
    ap.add_argument("--polypsset-train-max", type=int, default=6000)
    ap.add_argument("--polypsset-test-per-seq", type=int, default=60)
    ap.add_argument("--dup-thr", type=int, default=4, help="dHash 漢明距離 ≤ 此值視為近似重複")
    ap.add_argument("--min-area", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if not (src / "manifest.csv").exists():
        die(f"{src} 沒有 manifest.csv")
    if out.exists() and not a.dry_run:
        die(f"{out} 已存在；請換一個新資料夾名稱")
    if not a.polypgen_sf and not a.polypsset:
        die("至少要給 --polypgen-sf 或 --polypsset")
    rng = random.Random(a.seed)
    test_centers = {c.strip().upper() for c in a.pg_test_centers.split(",") if c.strip()}

    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames)
        rows = list(rd)
    if any(r["source"] in ("polypgen_sf", "polypsset") for r in rows):
        die("--src 已經含有 polypgen_sf / polypsset；請用 v8 資料夾當 --src")

    log(f"計算既有 {len(rows)} 張影像的 dHash（只讀，約數分鐘）…")
    bank_eval, bank_train = HashBank(), HashBank()
    for n, r in enumerate(rows):
        h = dhash(src / r["image"])
        (bank_train if r["split"] == "train" else bank_eval).add(h)
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(rows)}")

    new = {}
    drop = Counter()

    def accept_train(it):
        h = dhash(it["src"])
        if bank_eval.min_dist(h) <= a.dup_thr:
            drop[(it["source"], "train：與既有 val/test 近似重複")] += 1
            return False
        it["dh"] = h
        return True

    # ---- PolypGen single frames
    if a.polypgen_sf:
        items = collect_polypgen_sf(a.polypgen_sf, a.min_area, test_centers)
        kept = []
        for it in items:
            it["source"] = "polypgen_sf"
            if it["split"] == "train" and accept_train(it):
                kept.append(it)
                bank_train.add(it["dh"])
        for it in items:
            if it["split"] == "test":
                kept.append(it)  # checked against all train below
        new["polypgen_sf"] = kept

    # ---- PolypsSet
    if a.polypsset:
        parts = locate_polypsset(a.polypsset)
        log("PolypsSet：" + "  ".join(f"{k}={v}" for k, v in parts.items()))
        kept = []
        if "train" in parts:
            frames = list(polypsset_frames(parts["train"]))
            rng.shuffle(frames)
            n_try = n_ok = 0
            for p, rel, x in frames:
                if n_ok >= a.polypsset_train_max:
                    break
                n_try += 1
                it = item_from_frame(p, rel, x, "train", a.min_area)
                if it is None:
                    drop[("polypsset", "train：沒有框")] += 1
                    continue
                it.update(source="polypsset", split="train")
                if accept_train(it):
                    kept.append(it)
                    bank_train.add(it["dh"])
                    n_ok += 1
            log(f"  PolypsSet train：作者 train 共 {len(frames)} 張，檢查 {n_try} 張後取到 "
                f"{sum(k['split'] == 'train' for k in kept)} 張")
        for part in ("val", "test"):
            if part not in parts:
                continue
            by_seq = defaultdict(list)
            for p, rel, x in polypsset_frames(parts[part]):
                by_seq[rel.parent.as_posix()].append((p, rel, x))
            for seq, fr in sorted(by_seq.items()):
                fr.sort(key=lambda t: [int(z) if z.isdigit() else z for z in re.split(r"(\d+)", t[0].stem)])
                cand = [it for it in (item_from_frame(p, rel, x, part, a.min_area) for p, rel, x in fr) if it]
                drop[("polypsset", f"{part}：沒有框")] += len(fr) - len(cand)
                k = a.polypsset_test_per_seq
                if len(cand) > k:
                    idx = np.linspace(0, len(cand) - 1, k).round().astype(int)
                    cand = [cand[i] for i in sorted(set(idx.tolist()))]
                for it in cand:
                    it.update(source="polypsset", split="test")
                    kept.append(it)
        new["polypsset"] = kept

    # ---- test images must not be near-duplicates of any train image (old + new)
    for name, items in new.items():
        keep = []
        for it in items:
            if it["split"] == "test":
                h = dhash(it["src"])
                if bank_train.min_dist(h) <= a.dup_thr:
                    drop[(name, "test：與 train 近似重複")] += 1
                    continue
            keep.append(it)
        new[name] = keep

    log("\n| 來源 | 集合 | 影像 | 框 | 組（序列／中心） | 框面積中位數 | 面積 < 1% | 面積 ≥ 10% |")
    log("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, items in new.items():
        for sp in ("train", "test"):
            sel = [it for it in items if it["split"] == sp]
            if not sel:
                continue
            ar = [bw * bh for it in sel for (_, _, bw, bh) in it["boxes"]]
            log(f"| {name} | {sp} | {len(sel)} | {len(ar)} | {len({it['group'] for it in sel})} | {np.median(ar):.3f} | "
                f"{sum(x < 0.01 for x in ar) / len(ar):.0%} | {sum(x >= 0.1 for x in ar) / len(ar):.0%} |")
    if drop:
        log("\n排除：" + "；".join(f"{s} {why} {n} 張" for (s, why), n in sorted(drop.items())))
    old_train = sum(r["split"] == "train" for r in rows)
    add_train = sum(it["split"] == "train" for v in new.values() for it in v)
    log(f"\ntrain：{old_train} → {old_train + add_train} 張（+{add_train}）；val 不變。")
    if a.dry_run:
        log("\n[dry-run] 沒有寫入任何檔案。")
        return

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    log("\n連結 v8 影像…")
    for n, r in enumerate(rows):
        try:
            os.link(src / r["image"], out / r["image"])
        except OSError:
            shutil.copy2(src / r["image"], out / r["image"])
        shutil.copy2(src / r["label"], out / r["label"])
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(rows)}")

    added = []
    log("寫入新影像…")
    for name, items in new.items():
        for it in items:
            ext = it["src"].suffix.lower()
            if ext in (".tif", ".tiff", ".bmp"):
                ext = ".png"
            rel_img = f"images/{it['split']}/{name}__{it['stem']}{ext}"
            rel_lab = f"labels/{it['split']}/{name}__{it['stem']}.txt"
            if ext != it["src"].suffix.lower():
                cv2.imencode(".png", imread(it["src"]))[1].tofile(str(out / rel_img))
            else:
                shutil.copy2(it["src"], out / rel_img)
            lt = label_text(it["boxes"]).encode("utf-8")
            (out / rel_lab).write_bytes(lt)
            r = {k: "" for k in fields}
            r.update({"source": name, "modality": "colonoscopy", "group_id": it["group"],
                      "group_type": "center" if name == "polypgen_sf" else "sequence",
                      "sequence_id": it.get("seq", "") or it.get("center", ""),
                      "annotation_category": "polyp", "split": it["split"], "image": rel_img, "label": rel_lab,
                      "box_count": len(it["boxes"]), "bleeding_boxes": 0, "polyp_boxes": len(it["boxes"]),
                      "width": it["w"], "height": it["h"], "image_sha256": sha((out / rel_img).read_bytes()),
                      "label_sha256": sha(lt), "source_image": fwd(it["src"]), "merge_note": "v10 add"})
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
            shutil.copy2(p, out / (p.name if p.name.startswith("parent_") else f"parent_{p.name}"))
    if (src / "source_configs").is_dir():
        (out / "source_configs").mkdir()
        for p in (src / "source_configs").iterdir():
            if p.is_file():
                (out / "source_configs" / p.name).write_text(rr(p.read_text(encoding="utf-8")), encoding="utf-8")
    c = Counter((r["source"], r["split"]) for r in added)
    (out / "DATASET_README.md").write_text(
        f"# {out.name}\n\n由 `{src.name}`（v8）加上 PolypGen 單張影像（C1–C6，{','.join(sorted(test_centers)) or '無'} 放 test）"
        f"與 PolypsSet（作者 train → train 抽樣；作者 val+test 序列 → test）。v8 的影像與切分完全不變，val 不變。\n\n"
        + "\n".join(f"- {s} / {sp}：{n} 張" for (s, sp), n in sorted(c.items()))
        + "\n\n排除：\n" + "\n".join(f"- {s} {why}：{n}" for (s, why), n in sorted(drop.items())) + "\n", encoding="utf-8")
    (out / "build_report_v10.json").write_text(json.dumps(
        {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "parent": str(src),
         "added": {f"{s}/{sp}": n for (s, sp), n in c.items()}, "dropped": {f"{s}/{w}": n for (s, w), n in drop.items()},
         "args": vars(a)}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\n完成：{out}（新增 {len(added)} 張）")
    log("下一步：python merge_seeai.py verify --dataset <v10資料夾>")


if __name__ == "__main__":
    main()
