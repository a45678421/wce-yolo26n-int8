# -*- coding: utf-8 -*-
"""
Merge WCEBleedGen v2 (train/val) and Auto-WCEBleedGen Test 1/2 (external test)
into an existing 2-class YOLO dataset (0=bleeding, 1=polyp) WITHOUT modifying it.

Subcommands
  plan      Parse, convert, hash and split. Writes plan.json + report + review images. No dataset writes.
  build     Create a NEW dataset folder from the base dataset + plan.json.
  verify    Check files, hashes, labels and split leakage of the new dataset.
  relocate  Rewrite absolute paths in data yaml / source_configs after moving the folder (e.g. to another PC).

Requires only Pillow + numpy (both come with ultralytics).
"""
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

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = 1
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BASE_COLUMNS = ["source", "modality", "group_id", "group_type", "original_video_id", "sequence_id",
                "patient_id", "annotation_category", "split", "image", "label", "box_count",
                "bleeding_boxes", "polyp_boxes", "width", "height", "image_sha256", "label_sha256",
                "source_image", "source_label", "archive_crc32", "bbox_corrections"]
EXTRA_COLUMNS = ["phash", "merge_note"]
SPLITS = ["train", "val", "test", "test_external"]


# ----------------------------------------------------------------------------- helpers
def log(msg=""):
    print(msg, flush=True)


def die(msg):
    print("\n[錯誤] " + msg, file=sys.stderr, flush=True)
    sys.exit(2)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def child_ci(parent, *names):
    """Case-insensitive child lookup; each name may be a list of alternatives."""
    cur = Path(parent)
    for name in names:
        alts = name if isinstance(name, (list, tuple)) else [name]
        alts_l = [a.lower() for a in alts]
        found = None
        if cur.is_dir():
            for c in cur.iterdir():
                if c.name.lower() in alts_l:
                    found = c
                    break
        if found is None:
            return None
        cur = found
    return cur


def find_dir(root, predicate, max_depth=4):
    root = Path(root)
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        if predicate(d):
            return d
        if depth < max_depth:
            try:
                kids = sorted([c for c in d.iterdir() if c.is_dir()], reverse=True)
            except PermissionError:
                continue
            stack.extend((c, depth + 1) for c in kids)
    return None


def list_images(d):
    return sorted([p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT],
                  key=lambda p: natural_key(p.stem))


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def pair_key(stem):
    """'img- (12)' -> '12', 'ann- (12)' -> '12', 'A0012' -> '12'. Fallback: lowercased stem."""
    m = re.findall(r"\d+", stem)
    return str(int(m[-1])) if m else stem.lower()


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")


def numbers_in(text):
    return [float(t) for t in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]


def load_rgb(p):
    with Image.open(p) as im:
        im.load()
        return im.convert("RGB")


# ----------------------------------------------------------------------------- hashing
_DCT = None


def _dct_matrix(n=32):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


def phash64(rgb, center_crop=0.8):
    """64-bit DCT perceptual hash on the central part of the frame (reduces the black capsule border's influence)."""
    global _DCT
    if _DCT is None:
        _DCT = _dct_matrix(32)
    w, h = rgb.size
    cw, ch = int(round(w * center_crop)), int(round(h * center_crop))
    l, t = (w - cw) // 2, (h - ch) // 2
    g = rgb.crop((l, t, l + cw, t + ch)).convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float64)
    d = _DCT @ a @ _DCT.T
    low = d[:8, :8].flatten()
    bits = low > np.median(low)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_block(a_rows, b_all):
    x = np.bitwise_xor(a_rows[:, None], b_all[None, :])
    return _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(axis=-1)


# ----------------------------------------------------------------------------- boxes
def parse_pixel_boxes(path):
    """TXT folder format: x1 y1 x2 y2, possibly several boxes on one line (groups of 4)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    nums = numbers_in(text)
    if len(nums) % 4 != 0:
        return None, f"數字個數 {len(nums)} 不是 4 的倍數"
    return [tuple(nums[i:i + 4]) for i in range(0, len(nums), 4)], None


def parse_yolo_boxes(path):
    """YOLO folder format: cls cx cy w h (normalised). Returns list of (cls, x1,y1,x2,y2) normalised."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    nums = numbers_in(text)
    if len(nums) % 5 != 0:
        return None
    out = []
    for i in range(0, len(nums), 5):
        c, cx, cy, w, h = nums[i:i + 5]
        out.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def clean_boxes(raw, W, H, min_px=2.0):
    """Clip/repair pixel xyxy boxes. Returns (yolo_lines_data, corrections)."""
    boxes, corr, seen = [], [], set()
    for b in raw:
        x1, y1, x2, y2 = b
        orig = [x1, y1, x2, y2]
        notes = []
        if x2 < x1:
            x1, x2 = x2, x1
            notes.append("swap_x")
        if y2 < y1:
            y1, y2 = y2, y1
            notes.append("swap_y")
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            notes.append("clip")
        if cx2 - cx1 < min_px or cy2 - cy1 < min_px:
            corr.append({"original": orig, "action": "dropped_degenerate", "notes": notes})
            continue
        key = (round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2))
        if key in seen:
            corr.append({"original": orig, "action": "dropped_duplicate"})
            continue
        seen.add(key)
        if notes:
            corr.append({"original": orig, "corrected": [cx1, cy1, cx2, cy2], "notes": notes})
        boxes.append((cx1, cy1, cx2, cy2))
    yolo = [(0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H) for x1, y1, x2, y2 in boxes]
    return boxes, yolo, corr


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def yolo_text(yolo):
    return "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in yolo)


# ----------------------------------------------------------------------------- discovery
def discover_wce(wce_root):
    bleed = find_dir(wce_root, lambda d: d.name.lower() == "bleeding" and child_ci(d, "Images") is not None)
    if bleed is None:
        die(f"在 {wce_root} 下找不到 bleeding\\Images 資料夾")
    top = bleed.parent
    nonb = child_ci(top, ["non-bleeding", "non bleeding", "nonbleeding"])
    if nonb is None:
        die(f"在 {top} 下找不到 non-bleeding 資料夾")
    d = {
        "bleed_images": child_ci(bleed, "Images"),
        "bleed_txt": child_ci(bleed, ["Bounding boxes", "Bounding box"], "TXT"),
        "bleed_yolo": child_ci(bleed, ["Bounding boxes", "Bounding box"], ["YOLO_TXT", "YOLO TXT", "YOLO"]),
        "bleed_mask": child_ci(bleed, ["Annotations", "Annotation"]),
        "non_images": child_ci(nonb, "images"),
        "non_mask": child_ci(nonb, ["annotation", "annotations"]),
    }
    for k in ("bleed_images", "bleed_txt", "non_images"):
        if d[k] is None:
            die(f"WCEBleedGen 缺少必要資料夾：{k}")
    return d


def discover_auto(auto_root):
    sets = {}
    for tag, names in (("test1", ["Test Dataset 1"]), ("test2", ["Test Dataset 2"])):
        d = find_dir(auto_root, lambda p, n=names: p.name.lower() in [x.lower() for x in n])
        if d is None:
            log(f"[警告] 找不到 {names[0]}，略過")
            continue
        img = child_ci(d, ["Unmarked Images", "Images"])
        lab = child_ci(d, ["Lables", "Labels"], "TXT")
        yol = child_ci(d, ["Lables", "Labels"], ["YOLO TXT", "YOLO_TXT", "YOLO"])
        msk = child_ci(d, ["Annotations", "Annotation"])
        if img is None or lab is None:
            die(f"{d} 缺少影像或 Lables\\TXT 資料夾（注意：Marked Images 有畫框，不能用）")
        sets[tag] = {"root": d, "images": img, "txt": lab, "yolo": yol, "mask": msk}
    if not sets:
        die("Auto-WCEBleedGen 測試資料一個都沒找到")
    return sets


# ----------------------------------------------------------------------------- plan
def make_item(role, source, category, img_path, txt_path, yolo_path, mask_path, positive_expected):
    return {"role": role, "source": source, "category": category, "src_image": str(img_path),
            "src_label": str(txt_path) if txt_path else "", "src_yolo": str(yolo_path) if yolo_path else "",
            "src_mask": str(mask_path) if mask_path else "", "positive_expected": positive_expected}


def analyse_item(it, stats):
    rgb = load_rgb(it["src_image"])
    W, H = rgb.size
    it["width"], it["height"] = W, H
    it["file_sha256"] = sha256_file(it["src_image"])
    it["pixel_sha256"] = sha256_bytes(np.asarray(rgb).tobytes() + f"{W}x{H}".encode())
    it["phash"] = f"{phash64(rgb):016x}"
    it["boxes_px"], it["yolo"], it["bbox_corrections"] = [], [], []
    it["checks"] = {}
    if it["role"] == "base":
        return
    if it["src_label"]:
        raw, err = parse_pixel_boxes(it["src_label"])
        if raw is None:
            it["exclude"] = "label_parse_error: " + err
            stats["label_parse_error"] += 1
            return
        boxes, yolo, corr = clean_boxes(raw, W, H)
        it["boxes_px"], it["yolo"], it["bbox_corrections"] = boxes, yolo, corr
        if corr:
            stats["files_with_box_corrections"] += 1
        if it["positive_expected"] and not boxes:
            stats["positive_folder_but_no_box"] += 1
        # cross-check with the dataset's own YOLO file
        if it["src_yolo"] and Path(it["src_yolo"]).exists():
            yb = parse_yolo_boxes(it["src_yolo"])
            if yb is None:
                stats["yolo_txt_unparseable"] += 1
            else:
                for c, *_ in yb:
                    stats["yolo_txt_class_" + str(c)] += 1
                nb = [(x1 * W, y1 * H, x2 * W, y2 * H) for _, x1, y1, x2, y2 in yb]
                if len(nb) != len(boxes):
                    stats["yolo_txt_box_count_mismatch"] += 1
                    it["checks"]["yolo_count_mismatch"] = [len(boxes), len(nb)]
                elif boxes:
                    m = min(max(iou(a, b) for b in nb) for a in boxes)
                    it["checks"]["yolo_min_iou"] = round(m, 3)
                    if m < 0.7:
                        stats["yolo_txt_iou_below_0.7"] += 1
        # cross-check with the segmentation mask
        if it["src_mask"] and Path(it["src_mask"]).exists():
            with Image.open(it["src_mask"]) as mk:
                m = np.asarray(mk.convert("L")) > 127
            if m.shape != (H, W):
                stats["mask_size_mismatch"] += 1
            else:
                total = int(m.sum())
                if total:
                    cover = np.zeros_like(m)
                    for x1, y1, x2, y2 in boxes:
                        cover[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
                    frac = float((m & cover).sum()) / total
                    it["checks"]["mask_inside_boxes"] = round(frac, 3)
                    if frac < 0.9:
                        stats["mask_coverage_below_0.9"] += 1
                if total and not boxes:
                    stats["mask_but_no_box"] += 1
                if boxes and not total:
                    stats["box_but_empty_mask"] += 1
    elif it["role"] == "wce" and not it["positive_expected"]:
        # non-bleeding: no boxes; check that mask is empty
        if it["src_mask"] and Path(it["src_mask"]).exists():
            with Image.open(it["src_mask"]) as mk:
                if int((np.asarray(mk.convert("L")) > 127).sum()) > 0:
                    stats["nonbleeding_mask_not_empty"] += 1
                    it["checks"]["nonbleeding_mask_not_empty"] = True


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def cmd_plan(a):
    base = Path(a.base).resolve()
    work = Path(a.work).resolve()
    if not (base / "manifest.csv").exists():
        die(f"{base} 裡沒有 manifest.csv")
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    # ---------- collect items
    items = []
    with open(base / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        base_rows = list(csv.DictReader(f))
    for r in base_rows:
        if r["source"] == "kvasir_capsule":
            it = make_item("base", "kvasir_capsule", r["annotation_category"], base / r["image"], None, None, None, None)
            it["split"] = r["split"]
            it["base_image"] = r["image"]
            items.append(it)
    n_base = len(items)

    wd = discover_wce(a.wce_root)
    log("WCEBleedGen 資料夾：")
    for k, v in wd.items():
        log(f"  {k:13s} {v}")
    unpaired = Counter()

    def index(d, exts=None):
        if d is None:
            return {}
        out = {}
        for p in Path(d).iterdir():
            if p.is_file() and (exts is None or p.suffix.lower() in exts):
                out.setdefault(pair_key(p.stem), p)
        return out

    txt_i, yolo_i, mask_i = index(wd["bleed_txt"], {".txt"}), index(wd["bleed_yolo"], {".txt"}), index(wd["bleed_mask"], IMG_EXT)
    for p in list_images(wd["bleed_images"]):
        k = pair_key(p.stem)
        t = txt_i.get(k)
        if t is None:
            unpaired["wce_bleeding_without_txt"] += 1
            continue
        it = make_item("wce", "wcebleedgen", "bleeding", p, t, yolo_i.get(k), mask_i.get(k), True)
        it["key"] = k
        items.append(it)
    nmask_i = index(wd["non_mask"], IMG_EXT)
    for p in list_images(wd["non_images"]):
        k = pair_key(p.stem)
        it = make_item("wce", "wcebleedgen", "non-bleeding", p, None, None, nmask_i.get(k), False)
        it["key"] = k
        items.append(it)

    ad = discover_auto(a.auto_root)
    for tag, d in ad.items():
        log(f"Auto-WCEBleedGen {tag}：影像 {d['images']}  標註 {d['txt']}")
        ti, yi, mi = index(d["txt"], {".txt"}), index(d["yolo"], {".txt"}), index(d["mask"], IMG_EXT)
        imgs = list_images(d["images"])
        img_keys = {pair_key(p.stem) for p in imgs}
        for k in ti:
            if k not in img_keys:
                unpaired[f"auto_{tag}_label_without_unmarked_image"] += 1
        for p in imgs:
            k = pair_key(p.stem)
            t = ti.get(k)
            if t is None:
                unpaired[f"auto_{tag}_image_without_label"] += 1
                continue
            it = make_item("ext", f"auto_wcebleedgen_{tag}", "challenge_test", p, t, yi.get(k), mi.get(k), None)
            it["key"] = safe_name(p.stem)
            items.append(it)

    log(f"\n共 {len(items)} 張要分析（含現有 Kvasir {n_base} 張，只用來查重）...")
    stats = Counter()
    for i, it in enumerate(items):
        if not Path(it["src_image"]).exists():
            die(f"找不到影像：{it['src_image']}")
        analyse_item(it, stats)
        if (i + 1) % 500 == 0:
            log(f"  {i + 1}/{len(items)}")
    for it in items:
        if it["role"] == "ext":
            it["category"] = "bleeding" if it["yolo"] else "non-bleeding"

    # ---------- exact duplicates (decoded pixels)
    by_px = defaultdict(list)
    for i, it in enumerate(items):
        by_px[it["pixel_sha256"]].append(i)
    exact_groups = [g for g in by_px.values() if len(g) > 1]

    # ---------- near duplicates (pHash hamming)
    H = np.array([int(it["phash"], 16) for it in items], dtype=np.uint64)
    T = a.threshold
    REV = max(T + 6, 16)
    near_pairs, review = [], defaultdict(list)
    nn = np.full(len(items), 64, dtype=np.int64)
    roles = np.array([it["role"] for it in items])
    is_base = roles == "base"
    nprng = np.random.default_rng(a.seed)
    for s in range(0, len(items), 256):
        e = min(len(items), s + 256)
        D = hamming_block(H[s:e], H).astype(np.int16)
        rows_idx = np.arange(s, e)[:, None]
        cols_idx = np.arange(len(items))[None, :]
        D[rows_idx == cols_idx] = 99
        # nearest neighbour distance (excluding self)
        nn[s:e] = D.min(axis=1)
        valid = (cols_idx > rows_idx) & ~(is_base[s:e][:, None] & is_base[None, :])
        rr, cc = np.nonzero(valid & (D <= T))
        near_pairs.extend((int(s + r), int(c), int(D[r, c])) for r, c in zip(rr, cc))
        for d in range(REV + 1):
            if len(review[d]) >= 40:
                continue
            rr, cc = np.nonzero(valid & (D == d))
            if len(rr):
                pick = nprng.choice(len(rr), size=min(4, len(rr)), replace=False)
                review[d].extend((int(s + rr[k]), int(cc[k])) for k in pick)
    for d in review:
        rng.shuffle(review[d])

    # ---------- clusters among WCE
    uf = UF(len(items))
    for i, j, d in near_pairs:
        if roles[i] == "wce" and roles[j] == "wce":
            uf.union(i, j)
    for g in exact_groups:
        w = [i for i in g if roles[i] == "wce"]
        for x in w[1:]:
            uf.union(w[0], x)
    clusters = defaultdict(list)
    for i, it in enumerate(items):
        if it["role"] == "wce":
            clusters[uf.find(i)].append(i)

    # constraints from base / ext neighbours
    touch = defaultdict(set)  # cluster root -> {"ext", "base:train", ...}
    ext_flags = defaultdict(set)
    for i, j, d in near_pairs:
        for x, y in ((i, j), (j, i)):
            if roles[x] == "wce":
                if roles[y] == "ext":
                    touch[uf.find(x)].add("ext")
                elif roles[y] == "base":
                    touch[uf.find(x)].add("base:" + items[y]["split"])
            if roles[x] == "ext":
                if roles[y] == "base":
                    ext_flags[x].add("base:" + items[y]["split"])
                elif roles[y] == "ext" and d == 0 and x > y:
                    ext_flags[x].add("ext_duplicate")

    # exact duplicates inside WCE: label conflicts / repeated copies
    for g in exact_groups:
        w = [i for i in g if roles[i] == "wce"]
        if len(w) > 1:
            cats = {items[i]["category"] for i in w}
            if len(cats) > 1:
                for i in w:
                    items[i]["exclude"] = "exact_duplicate_with_conflicting_label"
            else:
                for i in w[1:]:
                    items[i].setdefault("exclude", "exact_duplicate_of_" + Path(items[w[0]]["src_image"]).name)

    # ---------- assign clusters
    cid_of = {}
    strata_target = {}
    cl_list = []
    for n, (root, mem) in enumerate(sorted(clusters.items(), key=lambda kv: min(kv[1]))):
        cid = f"wce_c{n:04d}"
        for i in mem:
            cid_of[i] = cid
        cats = Counter(items[i]["category"] for i in mem)
        stratum = cats.most_common(1)[0][0]
        cl_list.append({"cid": cid, "root": root, "members": mem, "stratum": stratum, "touch": sorted(touch[root])})
    for st in ("bleeding", "non-bleeding"):
        tot = sum(len([i for i in c["members"] if "exclude" not in items[i]]) for c in cl_list if c["stratum"] == st)
        strata_target[st] = int(round(tot * a.val_fraction))
    val_count = Counter()
    rng.shuffle(cl_list)
    forced = []
    free = []
    for c in cl_list:
        t = c["touch"]
        if "ext" in t:
            c["decision"] = "exclude:near_duplicate_of_external_test"
        elif "base:test" in t:
            c["decision"] = "exclude:near_duplicate_of_base_test"
        elif "base:train" in t and "base:val" in t:
            c["decision"] = "exclude:near_duplicate_of_base_train_and_val"
        elif "base:train" in t:
            c["decision"] = "train"
            forced.append(c)
        elif "base:val" in t:
            c["decision"] = "val"
            forced.append(c)
        else:
            free.append(c)
    for c in forced:
        if c["decision"] == "val":
            val_count[c["stratum"]] += len(c["members"])
    for c in free:
        n = len([i for i in c["members"] if "exclude" not in items[i]])
        if val_count[c["stratum"]] + n <= strata_target[c["stratum"]]:
            c["decision"] = "val"
            val_count[c["stratum"]] += n
        else:
            c["decision"] = "train"
    for c in cl_list:
        for i in c["members"]:
            it = items[i]
            it["group_id"] = c["cid"]
            if "exclude" in it:
                continue
            if c["decision"].startswith("exclude:"):
                it["exclude"] = c["decision"][8:]
            else:
                it["split"] = c["decision"]
    for i, it in enumerate(items):
        if it["role"] != "ext" or "exclude" in it:
            continue
        f = ext_flags.get(i, set())
        if "ext_duplicate" in f:
            it["exclude"] = "exact_duplicate_inside_external_test"
        elif "base:train" in f or "base:val" in f:
            it["exclude"] = "near_duplicate_of_base_train_or_val"
        else:
            it["split"] = "test_external"
            it["group_id"] = it["source"]
            if "base:test" in f:
                it["note"] = "near_duplicate_of_base_kvasir_test"

    # ---------- review sheets
    rev_dir = work / "near_dup_review"
    rev_dir.mkdir(exist_ok=True)
    for d in sorted(review):
        pairs = review[d][:8]
        if not pairs:
            continue
        tile = 150
        sheet = Image.new("RGB", (tile * 2 + 20, (tile + 22) * len(pairs)), (255, 255, 255))
        dr = ImageDraw.Draw(sheet)
        for r, (i, j) in enumerate(pairs):
            for c, k in enumerate((i, j)):
                im = load_rgb(items[k]["src_image"]).resize((tile, tile))
                sheet.paste(im, (c * (tile + 20), r * (tile + 22) + 20))
            dr.text((2, r * (tile + 22) + 4),
                    f"d={d}  {items[i]['role']}:{Path(items[i]['src_image']).name[:22]} | {items[j]['role']}:{Path(items[j]['src_image']).name[:22]}",
                    fill=(0, 0, 0))
        sheet.save(rev_dir / f"dist_{d:02d}.png")

    # ---------- write plan + report
    for it in items:
        it.pop("boxes_px", None)
    plan = {"schema": SCHEMA, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "args": {k: str(v) for k, v in vars(a).items() if k != "func"},
            "base": str(base), "threshold": T, "seed": a.seed, "val_fraction": a.val_fraction,
            "items": [it for it in items if it["role"] != "base"]}
    (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(work / "near_duplicate_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hamming", "role_a", "image_a", "role_b", "image_b"])
        for i, j, d in sorted(near_pairs, key=lambda x: x[2]):
            w.writerow([d, items[i]["role"], items[i]["src_image"], items[j]["role"], items[j]["src_image"]])

    sizes = Counter(len(c["members"]) for c in cl_list)
    wce_nn = nn[roles == "wce"]
    out = Counter()
    for it in items:
        if it["role"] == "base":
            continue
        key = (it["source"], it["category"], it.get("split") or "EXCLUDED")
        out[key] += 1
    excl = Counter(it["exclude"] for it in items if it.get("exclude"))
    report = {
        "pairing_problems": dict(unpaired),
        "annotation_checks": dict(stats),
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_pairs_le_threshold": len(near_pairs),
        "wce_clusters": len(cl_list),
        "wce_cluster_size_hist": dict(sorted(sizes.items())),
        "largest_cluster": max(sizes) if sizes else 0,
        "wce_nearest_neighbour_distance_hist": {int(k): int(v) for k, v in sorted(Counter(wce_nn.tolist()).items()) if k <= 20},
        "exclusions": dict(excl),
        "result": {" / ".join(k): v for k, v in sorted(out.items())},
    }
    (work / "plan_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    log("\n================ 規劃摘要（請貼回給 Claude） ================")
    log(f"pHash 門檻 = {T}，val 比例 = {a.val_fraction}，seed = {a.seed}")
    log("配對問題：" + (json.dumps(dict(unpaired), ensure_ascii=False) if unpaired else "無"))
    log("標註檢查：" + json.dumps(dict(stats), ensure_ascii=False))
    log(f"完全相同影像群組：{len(exact_groups)}；門檻內近似影像對：{len(near_pairs)}")
    log(f"WCE 分群：{len(cl_list)} 群，最大群 {report['largest_cluster']} 張；群大小分布 {report['wce_cluster_size_hist']}")
    log("WCE 最近鄰距離分布（0–20）：" + json.dumps(report["wce_nearest_neighbour_distance_hist"]))
    log("排除原因：" + (json.dumps(dict(excl), ensure_ascii=False) if excl else "無"))
    log("結果：")
    for k, v in sorted(out.items()):
        log(f"  {' / '.join(k):60s} {v}")
    log(f"\n輸出：{work}\\plan.json、plan_report.json、near_duplicate_pairs.csv、near_dup_review\\dist_XX.png")
    log("請打開 near_dup_review 看各距離的影像對，確認門檻內（d <= 門檻）確實是同一場景的近似影格。")


# ----------------------------------------------------------------------------- build
def link_or_copy(src, dst, copy):
    if not copy:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def fwd(p):
    return str(p).replace("\\", "/")


def counts_template():
    return {"images": 0, "bleeding_images": 0, "polyp_images": 0, "background_images": 0,
            "bleeding_boxes": 0, "polyp_boxes": 0}


def add_count(c, nb, npo):
    c["images"] += 1
    c["bleeding_boxes"] += nb
    c["polyp_boxes"] += npo
    if nb:
        c["bleeding_images"] += 1
    if npo:
        c["polyp_images"] += 1
    if not nb and not npo:
        c["background_images"] += 1


def write_yaml(path, root, train, val, test):
    path.write_text(
        f"path: {fwd(root)}\ntrain: {train}\nval: {val}\ntest: {test}\nnames:\n  0: bleeding\n  1: polyp\nnc: 2\n",
        encoding="utf-8")


def cmd_build(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    base = Path(plan["base"])
    out = Path(a.out).resolve()
    if out.exists():
        die(f"{out} 已存在；請換一個新資料夾名稱（不會覆蓋任何東西）")
    with open(base / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        base_rows = list(csv.DictReader(f))
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    (out / "source_configs").mkdir()

    rows, how = [], Counter()
    log(f"連結／複製現有資料集 {len(base_rows)} 張...")
    for n, r in enumerate(base_rows):
        how[link_or_copy(base / r["image"], out / r["image"], a.copy)] += 1
        shutil.copy2(base / r["label"], out / r["label"])
        r = {k: r.get(k, "") for k in BASE_COLUMNS}
        r["phash"], r["merge_note"] = "", "from_base_dataset"
        rows.append(r)
        if (n + 1) % 2000 == 0:
            log(f"  {n + 1}/{len(base_rows)}")

    excluded = []
    for it in plan["items"]:
        if it.get("exclude") or not it.get("split"):
            excluded.append(it)
            continue
        split = it["split"]
        if it["source"] == "wcebleedgen":
            stem = f"wce_{'bleed' if it['category'] == 'bleeding' else 'nonbleed'}_{int(it['key']):04d}" \
                if it["key"].isdigit() else f"wce_{it['category']}_{safe_name(it['key'])}"
        else:
            stem = f"autowce_{it['source'].split('_')[-1]}_{it['key']}"
        ext = Path(it["src_image"]).suffix.lower()
        img_rel, lab_rel = f"images/{split}/{stem}{ext}", f"labels/{split}/{stem}.txt"
        if (out / img_rel).exists():
            stem = f"{stem}_{safe_name(Path(it['src_image']).stem)}"
            img_rel, lab_rel = f"images/{split}/{stem}{ext}", f"labels/{split}/{stem}.txt"
            if (out / img_rel).exists():
                die(f"檔名重複：{img_rel}")
        shutil.copy2(it["src_image"], out / img_rel)
        if sha256_file(out / img_rel) != it["file_sha256"]:
            die(f"複製後雜湊不符：{img_rel}")
        txt = yolo_text(it["yolo"])
        (out / lab_rel).write_text(txt, encoding="utf-8", newline="\n")
        nb = len(it["yolo"])
        rows.append({
            "source": it["source"], "modality": "capsule", "group_id": it.get("group_id", ""),
            "group_type": "phash_cluster" if it["source"] == "wcebleedgen" else "external_test_set",
            "original_video_id": "", "sequence_id": "", "patient_id": "",
            "annotation_category": it["category"], "split": split, "image": img_rel, "label": lab_rel,
            "box_count": nb, "bleeding_boxes": nb, "polyp_boxes": 0, "width": it["width"], "height": it["height"],
            "image_sha256": it["file_sha256"], "label_sha256": sha256_bytes(txt.encode("utf-8")),
            "source_image": it["src_image"], "source_label": it["src_label"], "archive_crc32": "",
            "bbox_corrections": json.dumps(it["bbox_corrections"], ensure_ascii=False),
            "phash": it["phash"], "merge_note": it.get("note", ""),
        })

    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BASE_COLUMNS + EXTRA_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "merge_exclusions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "category", "reason", "group_id", "source_image", "phash"])
        for it in excluded:
            w.writerow([it["source"], it["category"], it.get("exclude", "no_split"), it.get("group_id", ""),
                        it["src_image"], it["phash"]])

    # yaml + source configs
    write_yaml(out / "data.yaml", out, "images/train", "images/val", "images/test")
    write_yaml(out / "data_test_external.yaml", out, "images/train", "images/val", "images/test_external")
    old_root = yaml_path(base / "data.yaml") or fwd(base)
    for p in (base / "source_configs").iterdir():
        txt = p.read_text(encoding="utf-8")
        (out / "source_configs" / p.name).write_text(replace_root(txt, old_root, fwd(out)), encoding="utf-8")
    lists = defaultdict(list)
    for r in rows:
        if r["source"] in ("wcebleedgen", "auto_wcebleedgen_test1", "auto_wcebleedgen_test2"):
            lists[(r["source"], r["split"])].append(fwd(out / r["image"]))
            if r["source"].startswith("auto_"):
                lists[("auto_wcebleedgen_external", r["split"])].append(fwd(out / r["image"]))
    for (src, split), paths in lists.items():
        (out / "source_configs" / f"{src}_{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    sc = out / "source_configs"
    write_yaml(sc / "wcebleedgen.yaml", out, fwd(sc / "wcebleedgen_train.txt"), fwd(sc / "wcebleedgen_val.txt"),
               fwd(sc / "wcebleedgen_val.txt"))
    for src in ("auto_wcebleedgen_external", "auto_wcebleedgen_test1", "auto_wcebleedgen_test2"):
        if (src, "test_external") in lists:
            write_yaml(sc / f"{src}.yaml", out, "images/train", "images/val", fwd(sc / f"{src}_test_external.txt"))

    # reports
    counts = defaultdict(lambda: defaultdict(counts_template))
    for r in rows:
        nb, npo = int(r["bleeding_boxes"]), int(r["polyp_boxes"])
        add_count(counts[r["source"]][r["split"]], nb, npo)
        add_count(counts["total"][r["split"]], nb, npo)
    counts = {k: dict(v) for k, v in counts.items()}
    for p in ("DATASET_README.md", "build_report.json", "verification_full.json"):
        if (base / p).exists():
            shutil.copy2(base / p, out / f"base_{p}")
    shutil.copy2(a.plan, out / "merge_plan.json")
    rep_p = Path(a.plan).with_name("plan_report.json")
    plan_report = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}
    build_report = {
        "schema_version": SCHEMA, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_dataset": str(base), "class_names": {"0": "bleeding", "1": "polyp"},
        "base_files": dict(how), "counts": counts, "excluded": len(excluded),
        "exclusion_reasons": dict(Counter(it.get("exclude", "no_split") for it in excluded)),
        "near_duplicate_threshold": plan["threshold"], "seed": plan["seed"], "val_fraction": plan["val_fraction"],
        "plan_report": plan_report, "merge_script_sha256": sha256_file(__file__),
    }
    (out / "build_report.json").write_text(json.dumps(build_report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_readme(out, base, counts, build_report)
    if how.get("copy") and not a.copy:
        log("[注意] 部分檔案無法建立硬連結，已改為複製（例如不同磁碟）。")
    log(f"\n完成：{out}")
    log(f"現有資料：{dict(how)}（link = 硬連結，不多佔空間）；新增 {len(rows) - len(base_rows)} 張；排除 {len(excluded)} 張")
    for src in counts:
        log(f"  {src}: " + ", ".join(f"{s}={c['images']}(出血{c['bleeding_images']})" for s, c in counts[src].items()))
    log("下一步：執行 verify。")


def write_readme(out, base, counts, rep):
    def tbl(src):
        lines = ["| 集合 | 影像 | 有出血框 | 有息肉框 | 空標註 | 出血框數 |", "|---|---:|---:|---:|---:|---:|"]
        for s in SPLITS:
            c = counts.get(src, {}).get(s)
            if c:
                lines.append(f"| {s} | {c['images']:,} | {c['bleeding_images']:,} | {c['polyp_images']:,} | "
                             f"{c['background_images']:,} | {c['bleeding_boxes']:,} |")
        return "\n".join(lines)

    text = f"""# 出血與息肉偵測資料集（加入 WCEBleedGen）

本資料夾由 `merge_wcebleedgen.py` 從基線資料集建立，基線資料夾未被修改：
`{base}`
基線說明保留為 `base_DATASET_README.md`；基線的所有限制仍然成立。類別不變：`0 = bleeding`、`1 = polyp`。

## 新增來源

| 來源 | 用途 |
|---|---|
| wcebleedgen（WCEBleedGen v2） | 出血正樣本與 non-bleeding 膠囊負樣本，只放入 train／val |
| auto_wcebleedgen_test1／test2（Auto-WCEBleedGen Challenge v2 測試集） | 外部測試 `test_external`，不參與訓練、調參或模型挑選 |

- 出血框取自 `Bounding boxes/TXT`（像素座標 x1 y1 x2 y2，一行可能有多個框），轉為 YOLO class 0；資料集自帶的 YOLO 檔與 mask 只用來交叉檢查。
- 座標超出影像者裁切至邊界，原始與修正值記錄在 `manifest.csv` 的 `bbox_corrections`。
- Test Dataset 1 只使用 Unmarked Images；Marked Images 已畫框，不使用。

## 切分與防洩漏

WCEBleedGen 沒有影片或病患 ID。做法：
1. 以解碼後像素的 SHA-256 找完全相同影像；同影像標籤衝突者全部排除，重複者只留一張。
2. 以 64-bit pHash（中央 80% 區域）計算漢明距離，距離 ≤ {rep['near_duplicate_threshold']} 視為近似影格，以 union-find 合併成群（`group_id`）；同一群只會在同一個集合。
3. 與外部測試或基線 Kvasir test 近似的群整群排除；與基線 train 或 val 近似者跟隨該集合。
4. 其餘群依出血／非出血分層，以 seed {rep['seed']} 隨機分配，val 目標比例 {rep['val_fraction']}。
5. 外部測試影像若與基線 Kvasir train／val 近似則排除。

近似判斷是影像相似度的近似方法，不等於病患獨立；WCEBleedGen 的病患來源未知。排除明細見 `merge_exclusions.csv`。

## 數量（全部）

{tbl('total')}

### WCEBleedGen
{tbl('wcebleedgen')}

### Auto-WCEBleedGen 外部測試
{tbl('auto_wcebleedgen_test1')}

{tbl('auto_wcebleedgen_test2')}

排除影像：{rep['excluded']}，原因：{json.dumps(rep['exclusion_reasons'], ensure_ascii=False)}

## 限制（新增）

- WCEBleedGen 影像為 224×224，與 Kvasir（336×336）及大腸鏡影像解析度不同，模型可能以解析度或外觀辨識來源；請分來源報告結果。
- 出血類別現在主要來自 WCEBleedGen，基線 Kvasir 的 test（12 張出血）仍很小。
- 外部測試集與 WCEBleedGen 由同一團隊發布，可能來自相近的設備或資料來源，「外部」程度有限。
- pHash 門檻是經驗值；請參考建立時的 `near_dup_review` 影像對。

## 檔案

`data.yaml`（train／val／test）、`data_test_external.yaml`（test = `images/test_external`）、`manifest.csv`（多 `phash`、`merge_note` 欄）、
`source_configs/`（含 wcebleedgen 與 auto_wcebleedgen_* 設定）、`build_report.json`、`merge_plan.json`、`merge_exclusions.csv`、`verification_merge.json`（執行 verify 後產生）。
基線影像以硬連結建立（若可行），不重複佔用空間；請勿直接編輯影像檔。
移到另一台電腦後，請執行 `merge_wcebleedgen.py relocate --dataset <新路徑>` 更新絕對路徑。
"""
    (out / "DATASET_README.md").write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- verify
def cmd_verify(a):
    root = Path(a.dataset)
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    errors, warn = [], []
    seen_img, sha_split = set(), defaultdict(set)
    for n, r in enumerate(rows):
        ip, lp = root / r["image"], root / r["label"]
        if not ip.exists():
            errors.append(f"缺影像 {r['image']}")
            continue
        if not lp.exists():
            errors.append(f"缺標註 {r['label']}")
            continue
        if r["image"] in seen_img:
            errors.append(f"manifest 重複列 {r['image']}")
        seen_img.add(r["image"])
        if not r["image"].startswith(f"images/{r['split']}/"):
            errors.append(f"split 與路徑不符 {r['image']}")
        if a.full and sha256_file(ip) != r["image_sha256"]:
            errors.append(f"影像雜湊不符 {r['image']}")
        lb = lp.read_bytes()
        if sha256_bytes(lb) != r["label_sha256"]:
            errors.append(f"標註雜湊不符 {r['label']}")
        nb = npo = 0
        for ln in lb.decode("utf-8").splitlines():
            if not ln.strip():
                continue
            t = ln.split()
            if len(t) != 5:
                errors.append(f"標註欄位數錯誤 {r['label']}")
                break
            try:
                c = int(float(t[0]))
                v = [float(x) for x in t[1:]]
            except ValueError:
                errors.append(f"標註無法解析 {r['label']}")
                break
            if c not in (0, 1):
                errors.append(f"類別錯誤 {r['label']}: {c}")
            if not all(0 <= x <= 1 for x in v) or v[2] <= 0 or v[3] <= 0 \
                    or v[0] - v[2] / 2 < -1e-4 or v[0] + v[2] / 2 > 1 + 1e-4 \
                    or v[1] - v[3] / 2 < -1e-4 or v[1] + v[3] / 2 > 1 + 1e-4:
                errors.append(f"座標超出範圍 {r['label']}")
            nb += c == 0
            npo += c == 1
        if nb != int(r["bleeding_boxes"]) or npo != int(r["polyp_boxes"]):
            errors.append(f"框數與 manifest 不符 {r['label']}")
        if r["source"].startswith("auto_") and r["split"] != "test_external":
            errors.append(f"外部測試影像出現在 {r['split']}：{r['image']}")
        if r["source"] == "wcebleedgen" and r["split"] not in ("train", "val"):
            errors.append(f"WCEBleedGen 出現在 {r['split']}：{r['image']}")
        sha_split[r["image_sha256"]].add(r["split"])
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(rows)}")
    for s in SPLITS:
        on_disk = {f"images/{s}/{p.name}" for p in (root / "images" / s).iterdir()}
        stray = on_disk - seen_img
        if stray:
            errors.append(f"images/{s} 有 {len(stray)} 個不在 manifest 的檔案")
    cross = [h for h, ss in sha_split.items() if len(ss) > 1]
    if cross:
        errors.append(f"{len(cross)} 個相同影像雜湊出現在多個集合")
    # group leakage
    g_split = defaultdict(set)
    for r in rows:
        if r["group_id"]:
            g_split[r["group_id"]].add(r["split"])
    leak = [g for g, ss in g_split.items() if len(ss) > 1 and not g.startswith("auto_")]
    if leak:
        errors.append(f"{len(leak)} 個 group_id 跨集合：{leak[:5]}")
    counts = defaultdict(lambda: defaultdict(counts_template))
    for r in rows:
        add_count(counts[r["source"]][r["split"]], int(r["bleeding_boxes"]), int(r["polyp_boxes"]))
    res = {"status": "PASS" if not errors else "FAIL", "full_image_verification": bool(a.full),
           "images": len(rows), "verified_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "errors": errors[:200], "error_count": len(errors), "warnings": warn,
           "counts": {k: dict(v) for k, v in counts.items()}}
    (root / "verification_merge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\n驗證結果：{res['status']}（{len(rows)} 張，錯誤 {len(errors)}）")
    for e in errors[:20]:
        log("  " + e)
    sys.exit(0 if not errors else 1)


# ----------------------------------------------------------------------------- relocate
def yaml_path(p):
    m = re.search(r"^path:\s*(.+)$", Path(p).read_text(encoding="utf-8"), re.M)
    return m.group(1).strip().rstrip("/") if m else None


def replace_root(text, old, new):
    """Replace an absolute root only where it starts a path (line start or after whitespace)."""
    return re.sub(r"(?mi)(^|\s)" + re.escape(old) + r"(?=/|\s|$)", lambda m: m.group(1) + new, text)


def cmd_relocate(a):
    root = Path(a.dataset).resolve()
    old = yaml_path(root / "data.yaml")
    if not old:
        die("data.yaml 沒有 path")
    new = fwd(root)
    if old == new:
        log("路徑已正確，不需更新。")
        return
    files = [root / "data.yaml", root / "data_test_external.yaml"] + list((root / "source_configs").iterdir())
    for p in files:
        if p.exists():
            p.write_text(replace_root(p.read_text(encoding="utf-8"), old, new), encoding="utf-8")
    log(f"已把 {old} 改成 {new}（{len(files)} 個檔案）")


# ----------------------------------------------------------------------------- main
def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--base", required=True, help="現有資料集資料夾（只讀）")
    p.add_argument("--wce-root", required=True, help="WCEBleedGen_v2 解壓縮資料夾")
    p.add_argument("--auto-root", required=True, help="AutoWCEBleedGen 測試集解壓縮資料夾")
    p.add_argument("--work", required=True, help="輸出 plan.json 與報告的資料夾")
    p.add_argument("--threshold", type=int, default=8, help="pHash 漢明距離門檻（0–64），預設 8")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20261123)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("build")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True, help="新資料集資料夾（必須不存在）")
    p.add_argument("--copy", action="store_true", help="完整複製現有影像，而不是建立硬連結")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("verify")
    p.add_argument("--dataset", required=True)
    p.add_argument("--full", action="store_true", help="也重新計算每張影像的 SHA-256")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("relocate")
    p.add_argument("--dataset", required=True)
    p.set_defaults(func=cmd_relocate)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
