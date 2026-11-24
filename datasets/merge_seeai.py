# -*- coding: utf-8 -*-
"""
Add SEE-AI (Kyushu Univ. small-bowel capsule, Kaggle capsuleyolo/kyucapsule, YOLO format) bleeding images
plus a sample of normal images to an existing merged dataset (0=bleeding, 1=polyp) WITHOUT modifying it.

Must sit in the same folder as merge_wcebleedgen.py (helpers are imported from it).

Subcommands
  plan      Discover SEE-AI, map classes, hash, dedup against the base capsule images, group and split.
            Writes plan.json + plan_report.json + box_style_review/*.png + near_dup_review/*.png. No dataset writes.
  build     Create a NEW dataset folder = base dataset (hard links) + SEE-AI items from plan.json.
  verify    Check files, hashes, labels and split/group leakage of the new dataset.
  relocate  Rewrite absolute paths after moving the folder to another PC.

Class policy
  * SEE-AI class whose name contains bleed/blood/hemorrh -> class 0 (bleeding). Only that class is kept.
  * Every other SEE-AI lesion box is dropped (not mapped to bleeding, not mapped to polyp).
  * Images whose only boxes are other lesions are NOT used (they are not "normal"; red lesions such as
    angiodysplasia/erythema would otherwise be silent negatives, "polyp-like" would contradict class 1).
    --hard-neg-classes can add selected lesion-only images to train as explicit negatives.
  * Bleeding images that also contain a polyp-like box are excluded (the polyp would be an unlabeled class 1).
  * Normal = image with no box of any class. Sampled at --neg-ratio x bleeding images per split.
"""
import argparse
import csv
import datetime as dt
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import merge_wcebleedgen as M
except ImportError:
    print("[錯誤] 找不到 merge_wcebleedgen.py，請把 merge_seeai.py 放在同一個資料夾", file=sys.stderr)
    sys.exit(2)

log, die = M.log, M.die
SRC = "seeai"
CAPSULE_SOURCES = {"kvasir_capsule", "wcebleedgen", "auto_wcebleedgen_test1", "auto_wcebleedgen_test2"}
SKIP_DIR_WORDS = ("mask", "visual", "vis_", "overlay", "marked", "__macosx", "runs")


# ----------------------------------------------------------------------------- discovery
def find_class_names(root):
    """Return (names list, file) from data.yaml / *.yaml / classes.txt / *.names."""
    root = Path(root)
    cands = sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml"))
    for p in cands:
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^names\s*:\s*\[(.*?)\]", txt, re.M | re.S)
        if m:
            names = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
            if names:
                return names, p
        m = re.search(r"^names\s*:\s*\n((?:[ \t]+.*\n?)+)", txt, re.M)
        if m:
            d = {}
            for ln in m.group(1).splitlines():
                mm = re.match(r"\s*(\d+)\s*:\s*(.+?)\s*$", ln)
                if mm:
                    d[int(mm.group(1))] = mm.group(2).strip("'\"")
                else:
                    mm = re.match(r"\s*-\s*(.+?)\s*$", ln)
                    if mm:
                        d[len(d)] = mm.group(1).strip("'\"")
            if d:
                return [d[i] for i in sorted(d)], p
    for pat in ("classes.txt", "*.names", "obj.names", "labels.txt"):
        for p in sorted(root.rglob(pat)):
            names = [l.strip() for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            if names and all(not re.fullmatch(r"[-\d.\s]+", n) for n in names):
                return names, p
    return None, None


def skip_dir(p, root):
    rel = [s.lower() for s in Path(p).relative_to(root).parts[:-1]]
    return any(any(w in s for w in SKIP_DIR_WORDS) for s in rel)


def discover(root):
    root = Path(root)
    imgs, txts = [], defaultdict(list)
    skipped = Counter()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if skip_dir(p, root):
            skipped[str(p.parent.relative_to(root))] += 1
            continue
        ext = p.suffix.lower()
        if ext in M.IMG_EXT:
            imgs.append(p)
        elif ext == ".txt" and p.name.lower() not in ("classes.txt", "labels.txt", "readme.txt"):
            txts[p.stem].append(p)
    imgs.sort(key=lambda p: M.natural_key(str(p.relative_to(root))))
    pairs, problems = [], Counter()
    for p in imgs:
        # 1) same relative position with images -> labels
        parts = list(p.parts)
        lab = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i].lower() == "images":
                q = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
                if q.exists():
                    lab = q
                break
        if lab is None:
            q = p.with_suffix(".txt")
            if q.exists():
                lab = q
        if lab is None:
            c = txts.get(p.stem, [])
            if len(c) == 1:
                lab = c[0]
            elif len(c) > 1:
                problems["ambiguous_label_stem"] += 1
        if lab is None:
            problems["image_without_label_file(treated_as_empty)"] += 1
        pairs.append((p, lab))
    return pairs, problems, skipped


def find_meta(root, override=None):
    """CSV with an image column and a video/patient column -> {image stem: group}."""
    cands = [Path(override)] if override else sorted(Path(root).rglob("*.csv"))
    for p in cands:
        try:
            with open(p, encoding="utf-8-sig", newline="", errors="replace") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if not rows:
            continue
        cols = list(rows[0].keys())
        gcol = next((c for c in cols if c and re.search(r"video|patient|case|subject|exam", c, re.I)), None)
        icol = next((c for c in cols if c and re.search(r"file|image|img|name|path|frame", c, re.I)), None)
        if gcol and icol:
            m = {}
            for r in rows:
                if r.get(icol) and r.get(gcol):
                    m[Path(r[icol].replace("\\", "/")).stem] = r[gcol].strip()
            if m:
                return m, p, gcol
    return None, None, None


def parse_label(path):
    """YOLO bbox or polygon lines -> list of (cls, x1, y1, x2, y2) normalised; None on parse error."""
    out = []
    if path is None:
        return out
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        t = ln.split()
        if not t:
            continue
        try:
            c = int(float(t[0]))
            v = [float(x) for x in t[1:]]
        except ValueError:
            return None
        if len(v) == 4:
            cx, cy, w, h = v
            out.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        elif len(v) >= 6 and len(v) % 2 == 0:
            xs, ys = v[0::2], v[1::2]
            out.append((c, min(xs), min(ys), max(xs), max(ys)))
        else:
            return None
    return out


def to_yolo(boxes):
    res, corr = [], []
    for c, x1, y1, x2, y2 in boxes:
        o = [x1, y1, x2, y2]
        a = [min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0), min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)]
        if a != o:
            corr.append({"original": o, "corrected": a, "notes": ["clip"]})
        if a[2] - a[0] < 1e-3 or a[3] - a[1] < 1e-3:
            corr.append({"original": o, "action": "dropped_degenerate"})
            continue
        res.append((0, (a[0] + a[2]) / 2, (a[1] + a[3]) / 2, a[2] - a[0], a[3] - a[1]))
    return res, corr


# ----------------------------------------------------------------------------- box style
def box_stats(yolos):
    w = np.array([b[3] for y in yolos for b in y]) if yolos else np.zeros(0)
    h = np.array([b[4] for y in yolos for b in y]) if yolos else np.zeros(0)
    if not len(w):
        return {}
    area = w * h
    q = lambda x: [round(float(v), 3) for v in np.percentile(x, [10, 25, 50, 75, 90])]
    return {"images": len(yolos), "boxes": int(len(w)), "boxes_per_image": round(len(w) / len(yolos), 2),
            "area_frac_p10_25_50_75_90": q(area), "w_p10_25_50_75_90": q(w), "h_p10_25_50_75_90": q(h),
            "share_area_gt_0.5": round(float((area > 0.5).mean()), 3),
            "share_area_lt_0.02": round(float((area < 0.02).mean()), 3)}


def draw_sheet(entries, path, title, tile=200, cols=5):
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 16) + 20), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    dr.text((4, 4), title, fill=(0, 0, 0))
    for k, (img, yolo, cap, extra) in enumerate(entries):
        im = M.load_rgb(img).resize((tile, tile))
        d = ImageDraw.Draw(im)
        for c, cx, cy, w, h in extra:  # dropped other-lesion boxes: yellow
            d.rectangle([(cx - w / 2) * tile, (cy - h / 2) * tile, (cx + w / 2) * tile, (cy + h / 2) * tile],
                        outline=(255, 230, 0), width=1)
        for c, cx, cy, w, h in yolo:
            d.rectangle([(cx - w / 2) * tile, (cy - h / 2) * tile, (cx + w / 2) * tile, (cy + h / 2) * tile],
                        outline=(0, 255, 0), width=2)
        x, y = (k % cols) * tile, 20 + (k // cols) * (tile + 16)
        sheet.paste(im, (x, y))
        dr.text((x + 2, y + tile + 1), cap[:34], fill=(0, 0, 0))
    sheet.save(path)


def read_yolo_file(p):
    out = []
    if Path(p).exists():
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            t = ln.split()
            if len(t) == 5:
                out.append((int(float(t[0])), *map(float, t[1:])))
    return out


# ----------------------------------------------------------------------------- plan
def seq_key(stem):
    m = re.match(r"^(.*?)(\d+)$", stem)
    return (m.group(1), int(m.group(2))) if m else (stem, None)


def cmd_plan(a):
    base = Path(a.base).resolve()
    work = Path(a.work).resolve()
    if not (base / "manifest.csv").exists():
        die(f"{base} 裡沒有 manifest.csv")
    root = Path(a.seeai_root).resolve()
    if not root.is_dir():
        die(f"找不到 SEE-AI 資料夾 {root}")
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    # ---------- classes
    if a.class_names:
        names, nfile = [s.strip() for s in a.class_names.split(",")], "--class-names"
    else:
        names, nfile = find_class_names(root)
    pairs, problems, skipped = discover(root)
    if not pairs:
        die(f"{root} 底下找不到影像")
    raw_counts = Counter()
    parsed = []
    for img, lab in pairs:
        b = parse_label(lab)
        if b is None:
            problems["label_parse_error"] += 1
            continue
        parsed.append((img, lab, b))
        for c in {x[0] for x in b}:
            raw_counts[c] += 1
    log(f"SEE-AI：{len(pairs)} 張影像；類別名稱來源：{nfile}")
    for c in sorted(raw_counts):
        nm = names[c] if names and c < len(names) else "?"
        log(f"  class {c:2d} {nm:28s} 影像 {raw_counts[c]}")
    if skipped:
        log("略過的資料夾（mask/視覺化等）：" + json.dumps(dict(skipped), ensure_ascii=False))
    if a.bleeding_class is not None:
        bclass = a.bleeding_class
    else:
        if not names:
            die("找不到類別名稱檔；請看上面的 class 編號，用 --bleeding-class N 或 --class-names a,b,c 指定")
        hits = [i for i, n in enumerate(names) if re.search(r"bleed|blood|hemorrh|haemorrh|出血", n, re.I)]
        if len(hits) != 1:
            die(f"出血類別無法唯一判定（候選 {hits}）；請用 --bleeding-class 指定。類別：{names}")
        bclass = hits[0]
    polyp_like = {i for i, n in enumerate(names or []) if re.search(r"polyp", n, re.I)}
    hard_neg = set()
    if a.hard_neg_classes:
        want = [s.strip().lower() for s in a.hard_neg_classes.split(",") if s.strip()]
        hard_neg = {i for i, n in enumerate(names or []) if n.lower() in want}
        if len(hard_neg) != len(want):
            die(f"--hard-neg-classes 有名稱對不到：{want}；類別：{names}")
    cname = lambda c: names[c] if names and c < len(names) else str(c)
    log(f"→ 出血類別 = {bclass}（{cname(bclass)}）；polyp-like = {sorted(polyp_like)}；hard negatives = {sorted(hard_neg)}")

    meta, meta_file, meta_col = find_meta(root, a.meta)
    if meta:
        log(f"病人/影片分組：{meta_file}（欄位 {meta_col}，{len(set(meta.values()))} 組）")
    elif a.group_regex:
        log(f"病人/影片分組：檔名 regex {a.group_regex}")
    else:
        log("[注意] 找不到病人/影片 ID；改用 pHash 近似群 + 連號影格分群（等同 WCEBleedGen 的做法）")

    # ---------- categorise
    items = []
    cat_counter = Counter()
    for img, lab, b in parsed:
        cls = {x[0] for x in b}
        if bclass in cls:
            if cls & polyp_like:
                cat = "bleeding_with_polyp_like"
            else:
                cat = "bleeding"
        elif not cls:
            cat = "normal"
        elif cls & hard_neg and not (cls & polyp_like):
            cat = "hard_negative"
        else:
            cat = "other_lesion_only"
        cat_counter[cat] += 1
        if cat in ("other_lesion_only",):
            continue
        it = M.make_item("seeai", SRC, cat, img, lab, None, None, cat == "bleeding")
        it["key"] = M.safe_name(str(img.relative_to(root).with_suffix("")))
        it["raw"] = b
        if cat == "bleeding":
            it["yolo"], it["bbox_corrections"] = to_yolo([x for x in b if x[0] == bclass])
            it["dropped_classes"] = sorted({cname(x[0]) for x in b if x[0] != bclass})
        else:
            it["yolo"], it["bbox_corrections"], it["dropped_classes"] = [], [], sorted({cname(x[0]) for x in b})
        if cat == "bleeding_with_polyp_like":
            it["exclude"] = "bleeding_with_polyp_like_box"
        vid = None
        if meta:
            vid = meta.get(img.stem)
        elif a.group_regex:
            m = re.search(a.group_regex, str(img.relative_to(root)).replace("\\", "/"))
            vid = m.group(1) if m else None
        it["video"] = vid
        items.append(it)
    log("SEE-AI 分類：" + json.dumps(dict(cat_counter), ensure_ascii=False))

    # pre-sample normals to keep hashing time bounded
    normals = [it for it in items if it["category"] == "normal"]
    n_bleed = sum(1 for it in items if it["category"] == "bleeding")
    pool = int(n_bleed * a.neg_ratio * 3) + 200
    if len(normals) > pool:
        keep = set(id(x) for x in rng.sample(normals, pool))
        items = [it for it in items if it["category"] != "normal" or id(it) in keep]
        log(f"正常影像先隨機抽 {pool}/{len(normals)} 張做雜湊與分群")

    # ---------- base capsule images (dedup reference)
    with open(base / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        base_rows = [r for r in csv.DictReader(f) if r["source"] in CAPSULE_SOURCES]
    refs = []
    for r in base_rows:
        it = M.make_item("base", r["source"], r["annotation_category"], base / r["image"], None, None, None, None)
        it["split"], it["phash"], it["label_rel"] = r["split"], r.get("phash", ""), r["label"]
        refs.append(it)
    all_items = refs + items
    log(f"\n計算雜湊：SEE-AI {len(items)} 張 + 現有膠囊影像 {len(refs)} 張...")
    for i, it in enumerate(all_items):
        if it["role"] == "base" and it["phash"] and not a.rehash_base:
            it["pixel_sha256"] = "base:" + it["src_image"]
            continue
        rgb = M.load_rgb(it["src_image"])
        W, H = rgb.size
        it["width"], it["height"] = W, H
        it["pixel_sha256"] = M.sha256_bytes(np.asarray(rgb).tobytes() + f"{W}x{H}".encode())
        it["phash"] = f"{M.phash64(rgb):016x}"
        if it["role"] == "seeai":
            it["file_sha256"] = M.sha256_file(it["src_image"])
        if (i + 1) % 1000 == 0:
            log(f"  {i + 1}/{len(all_items)}")

    roles = np.array([it["role"] for it in all_items])
    Hs = np.array([int(it["phash"], 16) for it in all_items], dtype=np.uint64)
    T = a.threshold
    near, review = [], defaultdict(list)
    is_base = roles == "base"
    nprng = np.random.default_rng(a.seed)
    for s in range(0, len(all_items), 256):
        e = min(len(all_items), s + 256)
        if is_base[s:e].all():
            continue
        D = M.hamming_block(Hs[s:e], Hs).astype(np.int16)
        ri = np.arange(s, e)[:, None]
        ci = np.arange(len(all_items))[None, :]
        valid = (ci != ri) & ~(is_base[s:e][:, None] & is_base[None, :]) & ((ci > ri) | is_base[None, :])
        rr, cc = np.nonzero(valid & (D <= T))
        near.extend((int(s + r), int(c), int(D[r, c])) for r, c in zip(rr, cc))
        for d in range(max(T + 6, 16) + 1):
            if len(review[d]) >= 24:
                continue
            rr, cc = np.nonzero(valid & (D == d))
            if len(rr):
                pick = nprng.choice(len(rr), size=min(4, len(rr)), replace=False)
                review[d].extend((int(s + rr[k]), int(cc[k])) for k in pick)

    # exact duplicates
    by_px = defaultdict(list)
    for i, it in enumerate(all_items):
        by_px[it["pixel_sha256"]].append(i)

    # ---------- groups
    uf = M.UF(len(all_items))
    idx_seeai = [i for i in range(len(all_items)) if roles[i] == "seeai"]
    for i, j, d in near:
        if roles[i] == "seeai" and roles[j] == "seeai":
            uf.union(i, j)
    for g in by_px.values():
        s = [i for i in g if roles[i] == "seeai"]
        for x in s[1:]:
            uf.union(s[0], x)
            all_items[x].setdefault("exclude", "exact_duplicate_inside_seeai")
    by_vid = defaultdict(list)
    for i in idx_seeai:
        if all_items[i]["video"]:
            by_vid[all_items[i]["video"]].append(i)
    for mem in by_vid.values():
        for x in mem[1:]:
            uf.union(mem[0], x)
    if not by_vid and a.index_block > 0:
        # SEE-AI numbering follows recording order (bleeding comes in runs of consecutive numbers),
        # so whole number blocks are used as pseudo-video groups, and bleeding runs are chained across blocks.
        blk = {}
        bl = []
        for i in idx_seeai:
            pre, n = seq_key(Path(all_items[i]["src_image"]).stem)
            if n is None:
                continue
            k = (pre, n // a.index_block)
            if k in blk:
                uf.union(blk[k], i)
            else:
                blk[k] = i
            if all_items[i]["category"].startswith("bleeding"):
                bl.append((pre, n, i))
        bl.sort()
        for (p1, n1, i1), (p2, n2, i2) in zip(bl, bl[1:]):
            if p1 == p2 and n2 - n1 <= a.bleed_gap:
                uf.union(i1, i2)
    if not by_vid:  # temporal adjacency: consecutive frame numbers with a loose pHash match
        seq = defaultdict(dict)
        for i in idx_seeai:
            p = Path(all_items[i]["src_image"])
            pre, n = seq_key(p.stem)
            if n is not None:
                seq[(str(p.parent), pre)][n] = i
        for d in seq.values():
            for n, i in d.items():
                for k in (1, 2, 3):
                    j = d.get(n + k)
                    if j is not None and bin(int(Hs[i]) ^ int(Hs[j])).count("1") <= a.seq_threshold:
                        uf.union(i, j)
    groups = defaultdict(list)
    for i in idx_seeai:
        groups[uf.find(i)].append(i)
    touch = defaultdict(set)
    for i, j, d in near:
        for x, y in ((i, j), (j, i)):
            if roles[x] == "seeai" and roles[y] == "base":
                ref = all_items[y]
                tag = "ext" if ref["split"] == "test_external" else "base:" + ref["split"]
                touch[uf.find(x)].add(tag)
                all_items[x].setdefault("near_base", []).append(f"{ref['source']}:{ref['split']}:d{d}")

    gl = []
    for n, (r, mem) in enumerate(sorted(groups.items(), key=lambda kv: min(kv[1]))):
        vids = {all_items[i]["video"] for i in mem if all_items[i]["video"]}
        gid = f"seeai:{sorted(vids)[0]}" if len(vids) == 1 else f"seeai_c{n:04d}"
        for i in mem:
            all_items[i]["group_id"] = gid
        nb = sum(1 for i in mem if all_items[i]["category"] == "bleeding" and "exclude" not in all_items[i])
        gl.append({"gid": gid, "root": r, "members": mem, "n_bleed": nb, "touch": sorted(touch[r])})

    # ---------- assign groups: bleeding groups stratified, then normals to hit per-split targets
    tot_b = sum(g["n_bleed"] for g in gl)
    tgt = {"val": tot_b * a.val_fraction, "test": tot_b * a.test_fraction}
    cnt_b = Counter()
    rng.shuffle(gl)
    gl.sort(key=lambda g: 0 if g["touch"] else 1)  # constrained groups first
    for g in gl:
        t = g["touch"]
        if "ext" in t:
            g["decision"] = "exclude:near_duplicate_of_external_test"
        elif "base:test" in t:
            g["decision"] = "exclude:near_duplicate_of_base_test"
        elif "base:train" in t and "base:val" in t:
            g["decision"] = "exclude:near_duplicate_of_base_train_and_val"
        elif "base:train" in t:
            g["decision"] = "train"
        elif "base:val" in t:
            g["decision"] = "val"
        elif g["n_bleed"] == 0:
            g["decision"] = None
        else:
            for s in ("test", "val"):
                if cnt_b[s] + g["n_bleed"] <= tgt[s] + 0.5 * g["n_bleed"] and cnt_b[s] < tgt[s]:
                    g["decision"] = s
                    break
            else:
                g["decision"] = "train"
        if g["decision"] in ("train", "val", "test"):
            cnt_b[g["decision"]] += g["n_bleed"]

    neg_tgt = {s: int(round(cnt_b[s] * a.neg_ratio)) for s in ("train", "val", "test")}
    # normals: free (normal-only) groups go to the split with the fewest candidates relative to its target,
    # then exactly neg_tgt normals are drawn per split from all its groups (at most --max-neg-per-group per group)
    normal_of = lambda g: [i for i in g["members"] if all_items[i]["category"] == "normal" and "exclude" not in all_items[i]]
    cand = defaultdict(list)
    for g in gl:
        if g["decision"] in ("train", "val", "test"):
            cand[g["decision"]].append(g)
    free = [g for g in gl if g["decision"] is None]
    rng.shuffle(free)
    ncand = Counter({s: sum(min(len(normal_of(g)), a.max_neg_per_group) for g in cand[s]) for s in ("train", "val", "test")})
    for g in free:
        s = min(("test", "val", "train"), key=lambda k: ncand[k] / max(neg_tgt[k], 1))
        g["decision"] = s
        cand[s].append(g)
        ncand[s] += min(len(normal_of(g)), a.max_neg_per_group)
    cnt_n = Counter()
    for s in ("train", "val", "test"):
        pool_s = []
        for g in cand[s]:
            ok = normal_of(g)
            rng.shuffle(ok)
            pool_s += ok[:a.max_neg_per_group]
            for i in ok[a.max_neg_per_group:]:
                all_items[i]["exclude"] = "normal_not_sampled"
        rng.shuffle(pool_s)
        for i in pool_s[neg_tgt[s]:]:
            all_items[i]["exclude"] = "normal_not_sampled"
        cnt_n[s] = min(len(pool_s), neg_tgt[s])
    for g in gl:
        for i in g["members"]:
            it = all_items[i]
            if it["category"] == "hard_negative" and g["decision"] in ("val", "test"):
                it.setdefault("exclude", "hard_negative_train_only")
            if "exclude" in it:
                continue
            if g["decision"].startswith("exclude:"):
                it["exclude"] = g["decision"][8:]
            else:
                it["split"] = g["decision"]

    # ---------- box style review
    rev = work / "box_style_review"
    rev.mkdir(exist_ok=True)
    seeai_b = [it for it in items if it["category"] == "bleeding"]
    ref_yolo = defaultdict(list)
    ref_ent = defaultdict(list)
    for it in refs:
        y = read_yolo_file(base / it["label_rel"])
        y = [b for b in y if b[0] == 0]
        if y:
            ref_yolo[it["source"]].append(y)
            ref_ent[it["source"]].append((it["src_image"], y, Path(it["src_image"]).name, []))
    style = {"seeai": box_stats([it["yolo"] for it in seeai_b])}
    for s, ys in ref_yolo.items():
        style[s] = box_stats(ys)
    samp = rng.sample(seeai_b, min(40, len(seeai_b)))
    for k in range(0, len(samp), 20):
        ents = []
        for it in samp[k:k + 20]:
            extra = [(x[0], (x[1] + x[3]) / 2, (x[2] + x[4]) / 2, x[3] - x[1], x[4] - x[2]) for x in it["raw"]
                     if x[0] != bclass]
            ents.append((it["src_image"], it["yolo"], it["key"], extra))
        draw_sheet(ents, rev / f"seeai_bleeding_{k // 20 + 1}.png", "SEE-AI bleeding: green=kept (class 0), yellow=dropped other lesion")
    for s, ents in ref_ent.items():
        draw_sheet(rng.sample(ents, min(10, len(ents))), rev / f"ref_{s}.png", f"existing {s} bleeding boxes")
    big = sorted(seeai_b, key=lambda it: -max([b[3] * b[4] for b in it["yolo"]] or [0]))[:10]
    if big:
        draw_sheet([(it["src_image"], it["yolo"], it["key"], []) for it in big], rev / "seeai_largest_boxes.png",
                   "SEE-AI bleeding with the largest boxes")

    nd = work / "near_dup_review"
    nd.mkdir(exist_ok=True)
    for d in sorted(review):
        pr = review[d][:8]
        if not pr:
            continue
        tile = 150
        sheet = Image.new("RGB", (tile * 2 + 20, (tile + 22) * len(pr)), (255, 255, 255))
        dr = ImageDraw.Draw(sheet)
        for r, (i, j) in enumerate(pr):
            for c, k in enumerate((i, j)):
                sheet.paste(M.load_rgb(all_items[k]["src_image"]).resize((tile, tile)), (c * (tile + 20), r * (tile + 22) + 20))
            dr.text((2, r * (tile + 22) + 4), f"d={d} {all_items[i]['role']}:{Path(all_items[i]['src_image']).name[:22]} | "
                    f"{all_items[j]['role']}:{all_items[j]['source']}:{Path(all_items[j]['src_image']).name[:18]}", fill=(0, 0, 0))
        sheet.save(nd / f"dist_{d:02d}.png")

    # ---------- write
    for it in items:
        it.pop("raw", None)
    plan = {"schema": M.SCHEMA, "kind": "seeai", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "args": {k: str(v) for k, v in vars(a).items() if k != "func"}, "base": str(base),
            "seeai_root": str(root), "class_names": names, "class_names_file": str(nfile),
            "bleeding_class": bclass, "polyp_like_classes": sorted(polyp_like), "hard_negative_classes": sorted(hard_neg),
            "grouping": "metadata:" + str(meta_file) if meta else ("regex" if a.group_regex else
                (f"index_block{a.index_block}+bleed_gap{a.bleed_gap}+phash" if a.index_block else "phash+sequence")),
            "threshold": T, "seed": a.seed, "val_fraction": a.val_fraction, "test_fraction": a.test_fraction,
            "neg_ratio": a.neg_ratio, "items": items}
    (work / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(work / "near_duplicate_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hamming", "image_a", "role_b", "source_b", "split_b", "image_b"])
        for i, j, d in sorted(near, key=lambda x: x[2]):
            w.writerow([d, all_items[i]["src_image"], all_items[j]["role"], all_items[j]["source"],
                        all_items[j].get("split", ""), all_items[j]["src_image"]])
    out = Counter((it["category"], it.get("split") or "EXCLUDED") for it in items)
    excl = Counter(it["exclude"] for it in items if it.get("exclude"))
    sizes = Counter(len(g["members"]) for g in gl)
    near_src = Counter(t.split(":")[0] + ":" + t.split(":")[1] for it in items for t in it.get("near_base", []))
    dims = Counter(f"{it.get('width')}x{it.get('height')}" for it in items)
    report = {"classes": {cname(c): raw_counts[c] for c in sorted(raw_counts)}, "bleeding_class": [bclass, cname(bclass)],
              "categories": dict(cat_counter), "discovery_problems": dict(problems), "image_sizes": dict(dims),
              "groups": len(gl), "group_size_hist": dict(sorted(sizes.items())), "largest_group": max(sizes) if sizes else 0,
              "near_duplicates_with_base_by_source": dict(near_src), "box_style": style,
              "exclusions": dict(excl), "result": {f"{c} / {s}": v for (c, s), v in sorted(out.items())},
              "bleeding_per_split": dict(cnt_b), "normal_per_split": dict(cnt_n)}
    (work / "plan_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    log("\n================ 規劃摘要（請貼回給 Claude） ================")
    log(json.dumps(report, ensure_ascii=False, indent=1))
    log(f"\n輸出：{work}\\plan.json、plan_report.json、box_style_review\\*.png、near_dup_review\\*.png")


# ----------------------------------------------------------------------------- build
def cmd_build(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    base = Path(plan["base"])
    out = Path(a.out).resolve()
    if out.exists():
        die(f"{out} 已存在；請換一個新資料夾名稱（不會覆蓋任何東西）")
    with open(base / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        base_rows = list(csv.DictReader(f))
    for s in M.SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    (out / "source_configs").mkdir()
    rows, how = [], Counter()
    log(f"連結／複製現有資料集 {len(base_rows)} 張...")
    for n, r in enumerate(base_rows):
        how[M.link_or_copy(base / r["image"], out / r["image"], a.copy)] += 1
        shutil.copy2(base / r["label"], out / r["label"])
        rows.append({k: r.get(k, "") for k in M.BASE_COLUMNS + M.EXTRA_COLUMNS})
        if (n + 1) % 5000 == 0:
            log(f"  {n + 1}/{len(base_rows)}")
    n_base = len(rows)
    excluded = []
    for it in plan["items"]:
        if it.get("exclude") or not it.get("split"):
            excluded.append(it)
            continue
        s = it["split"]
        tag = {"bleeding": "bleed", "normal": "normal", "hard_negative": "hardneg"}[it["category"]]
        stem = f"seeai_{tag}_{it['key']}"
        ext = Path(it["src_image"]).suffix.lower()
        img_rel, lab_rel = f"images/{s}/{stem}{ext}", f"labels/{s}/{stem}.txt"
        if (out / img_rel).exists():
            die(f"檔名重複：{img_rel}")
        shutil.copy2(it["src_image"], out / img_rel)
        if M.sha256_file(out / img_rel) != it["file_sha256"]:
            die(f"複製後雜湊不符：{img_rel}")
        txt = M.yolo_text([tuple(b) for b in it["yolo"]])
        (out / lab_rel).write_text(txt, encoding="utf-8", newline="\n")
        nb = len(it["yolo"])
        note = []
        if it.get("dropped_classes") and it["category"] == "bleeding":
            note.append("dropped_other_lesion_boxes:" + "|".join(it["dropped_classes"]))
        if it["category"] == "hard_negative":
            note.append("hard_negative:" + "|".join(it["dropped_classes"]))
        if it.get("near_base"):
            note.append("near_base:" + "|".join(sorted(set(it["near_base"]))[:3]))
        rows.append({
            "source": SRC, "modality": "capsule", "group_id": it.get("group_id", ""),
            "group_type": "video" if plan["grouping"].startswith(("metadata", "regex")) else
                ("index_block" if plan["grouping"].startswith("index_block") else "phash_sequence_cluster"),
            "original_video_id": it.get("video") or "", "sequence_id": "", "patient_id": "",
            "annotation_category": it["category"], "split": s, "image": img_rel, "label": lab_rel,
            "box_count": nb, "bleeding_boxes": nb, "polyp_boxes": 0, "width": it["width"], "height": it["height"],
            "image_sha256": it["file_sha256"], "label_sha256": M.sha256_bytes(txt.encode("utf-8")),
            "source_image": it["src_image"], "source_label": it["src_label"], "archive_crc32": "",
            "bbox_corrections": json.dumps(it["bbox_corrections"], ensure_ascii=False),
            "phash": it["phash"], "merge_note": ";".join(note),
        })
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=M.BASE_COLUMNS + M.EXTRA_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "merge_exclusions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "category", "reason", "group_id", "source_image", "phash"])
        if (base / "merge_exclusions.csv").exists():
            with open(base / "merge_exclusions.csv", encoding="utf-8-sig", newline="") as g:
                rr = list(csv.reader(g))[1:]
            w.writerows(rr)
        for it in excluded:
            w.writerow([SRC, it["category"], it.get("exclude", "no_split"), it.get("group_id", ""), it["src_image"], it.get("phash", "")])

    M.write_yaml(out / "data.yaml", out, "images/train", "images/val", "images/test")
    M.write_yaml(out / "data_test_external.yaml", out, "images/train", "images/val", "images/test_external")
    old_root = M.yaml_path(base / "data.yaml") or M.fwd(base)
    for p in (base / "source_configs").iterdir():
        (out / "source_configs" / p.name).write_text(M.replace_root(p.read_text(encoding="utf-8"), old_root, M.fwd(out)),
                                                     encoding="utf-8")
    # extra relative-path eval sets (data_test1.yaml, list_*.txt, ...) are still valid as-is
    for p in base.iterdir():
        if p.is_file() and (re.match(r"data_.+\.yaml$", p.name) or re.match(r"list_.+\.txt$", p.name)) \
                and p.name != "data_test_external.yaml":
            shutil.copy2(p, out / p.name)
    sc = out / "source_configs"
    lists = defaultdict(list)
    for r in rows[n_base:]:
        lists[r["split"]].append(M.fwd(out / r["image"]))
    for s, ps in lists.items():
        (sc / f"seeai_{s}.txt").write_text("\n".join(ps) + "\n", encoding="utf-8")
    M.write_yaml(sc / "seeai.yaml", out, M.fwd(sc / "seeai_train.txt"), M.fwd(sc / "seeai_val.txt"),
                 M.fwd(sc / ("seeai_test.txt" if "test" in lists else "seeai_val.txt")))

    counts = defaultdict(lambda: defaultdict(M.counts_template))
    for r in rows:
        nb, npo = int(r["bleeding_boxes"]), int(r["polyp_boxes"])
        M.add_count(counts[r["source"]][r["split"]], nb, npo)
        M.add_count(counts["total"][r["split"]], nb, npo)
    counts = {k: dict(v) for k, v in counts.items()}
    for p, q in (("DATASET_README.md", "base_DATASET_README.md"), ("build_report.json", "base_build_report.json"),
                 ("verification_merge.json", "base_verification_merge.json")):
        if (base / p).exists():
            shutil.copy2(base / p, out / q)
    shutil.copy2(a.plan, out / "merge_plan_seeai.json")
    rep_p = Path(a.plan).with_name("plan_report.json")
    pr = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}
    rep = {"schema_version": M.SCHEMA, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "base_dataset": str(base), "class_names": {"0": "bleeding", "1": "polyp"}, "base_files": dict(how),
           "counts": counts, "excluded": len(excluded),
           "exclusion_reasons": dict(Counter(it.get("exclude", "no_split") for it in excluded)),
           "seeai_class_names": plan["class_names"], "seeai_bleeding_class": plan["bleeding_class"],
           "grouping": plan["grouping"], "near_duplicate_threshold": plan["threshold"], "seed": plan["seed"],
           "val_fraction": plan["val_fraction"], "test_fraction": plan["test_fraction"], "neg_ratio": plan["neg_ratio"],
           "plan_report": pr, "merge_script_sha256": M.sha256_file(__file__)}
    (out / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    write_readme(out, base, counts, rep)
    log(f"\n完成：{out}")
    log(f"現有資料：{dict(how)}；新增 SEE-AI {len(rows) - n_base} 張；排除 {len(excluded)} 張")
    log("\n" + tables(counts))
    log("\n下一步：python merge_seeai.py verify --dataset <新資料夾> --full")


def tbl(counts, src):
    lines = ["| 集合 | 影像 | 有出血框 | 有息肉框 | 空標註 | 出血框數 |", "|---|---:|---:|---:|---:|---:|"]
    for s in M.SPLITS:
        c = counts.get(src, {}).get(s)
        if c:
            lines.append(f"| {s} | {c['images']:,} | {c['bleeding_images']:,} | {c['polyp_images']:,} | "
                         f"{c['background_images']:,} | {c['bleeding_boxes']:,} |")
    return "\n".join(lines)


def tables(counts):
    out = ["## 全部", tbl(counts, "total")]
    for src in sorted(k for k in counts if k != "total"):
        out += ["", f"### {src}", tbl(counts, src)]
    return "\n".join(out)


def write_readme(out, base, counts, rep):
    pr = rep.get("plan_report", {})
    text = f"""# 出血與息肉偵測資料集（v3：加入 SEE-AI）

本資料夾由 `merge_seeai.py` 從 `{base}` 建立，該資料夾未被修改；其說明保留為 `base_DATASET_README.md`，限制仍然成立。
類別不變：`0 = bleeding`、`1 = polyp`。

## SEE-AI 處理方式

- 來源：SEE-AI project（九州大學小腸膠囊內視鏡，Kaggle capsuleyolo/kyucapsule），YOLO 格式。
- 只有 SEE-AI 類別 {rep['seeai_bleeding_class']}（{rep['seeai_class_names'][rep['seeai_bleeding_class']] if rep['seeai_class_names'] else '?'}）對映成 class 0；其他病灶框一律捨棄，不併入出血或息肉。
- 只有其他病灶、沒有出血的影像不使用（不是正常影像，當負樣本會把紅色病灶教成背景）。
- 同時有出血與 polyp-like 框的影像排除（息肉會變成未標註的 class 1）。
- 正常影像（沒有任何框）依每個集合出血影像數 × {rep['neg_ratio']} 抽樣，作為膠囊負樣本。
- 分組：{rep['grouping']}；同一組只在同一集合。與現有 test_external 或 Kvasir test 近似的組整組排除，與現有 train/val 近似者跟隨該集合。
- 切分比例（以出血影像計）：val {rep['val_fraction']}、test {rep['test_fraction']}，seed {rep['seed']}。
- Auto-WCEBleedGen 仍只在 `test_external`，未變動。

## 數量

{tables(counts)}

排除 SEE-AI 影像：{rep['excluded']}，原因：{json.dumps(rep['exclusion_reasons'], ensure_ascii=False)}

## 框風格（SEE-AI 對照現有出血框，正規化面積百分位數）

```
{json.dumps(pr.get('box_style', {}), ensure_ascii=False, indent=1)}
```

## 限制（新增）

- `test` 現在包含 SEE-AI，與 v2 的 test 不可直接比較；請用 pipeline 的分來源評估（test__kvasir_capsule 等）比較。
- 若沒有病人/影片 ID，分組靠影像相似度與連號，無法保證病人獨立。
- SEE-AI 與 Kvasir-Capsule 都被 Capsule Vision 2024 等彙整資料集收錄；本資料集沒有收錄這些彙整集，重複只以 pHash 對 Kvasir／WCEBleedGen 檢查。

## 檔案

`data.yaml`、`data_test_external.yaml`、`data_test1.yaml` 等（沿用）、`manifest.csv`、`source_configs/seeai*.{{txt,yaml}}`、
`build_report.json`、`merge_plan_seeai.json`、`merge_exclusions.csv`、`verification_merge.json`。
移到另一台電腦後執行 `python merge_seeai.py relocate --dataset <新路徑>`。
"""
    (out / "DATASET_README.md").write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- verify
def cmd_verify(a):
    root = Path(a.dataset)
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    extra = []
    for r in rows:
        if r["source"] == SRC and r["split"] == "test_external":
            extra.append(f"SEE-AI 出現在 test_external：{r['image']}")
        if r["source"].startswith("auto_") and r["split"] != "test_external":
            extra.append(f"外部測試影像出現在 {r['split']}：{r['image']}")
    try:
        M.cmd_verify(a)
        code = 0
    except SystemExit as e:
        code = e.code or 0
    if extra:
        p = root / "verification_merge.json"
        res = json.loads(p.read_text(encoding="utf-8"))
        res["errors"] += extra[:50]
        res["error_count"] += len(extra)
        res["status"] = "FAIL"
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for e in extra[:10]:
            log("  " + e)
        code = 1
    if code == 0:
        res = json.loads((root / "verification_merge.json").read_text(encoding="utf-8"))
        log("\n" + tables(_with_total(res["counts"])))
    sys.exit(code)


def _with_total(counts):
    tot = defaultdict(M.counts_template)
    for src, d in counts.items():
        for s, c in d.items():
            for k, v in c.items():
                tot[s][k] += v
    counts = dict(counts)
    counts["total"] = dict(tot)
    return counts


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--base", required=True, help="現有資料集資料夾（只讀），例如 gi_bleeding_polyp_wce_20261123_183310")
    p.add_argument("--seeai-root", required=True, help="SEE-AI（kyucapsule）解壓縮資料夾")
    p.add_argument("--work", required=True, help="輸出 plan.json 與報告的資料夾")
    p.add_argument("--bleeding-class", type=int, default=None, help="自動判斷失敗時指定出血類別編號")
    p.add_argument("--class-names", default=None, help="沒有類別名稱檔時，以逗號分隔依序給名稱")
    p.add_argument("--hard-neg-classes", default="", help="（選用）這些類別、且無出血的影像當 train 負樣本，例如 erythema,angiodysplasia")
    p.add_argument("--meta", default=None, help="（選用）含影片/病人 ID 的 CSV")
    p.add_argument("--group-regex", default=None, help="（選用）從相對路徑取影片 ID 的 regex，group(1) 為 ID")
    p.add_argument("--neg-ratio", type=float, default=1.0, help="每個集合的正常影像數 = 出血影像數 × 此值")
    p.add_argument("--max-neg-per-group", type=int, default=5)
    p.add_argument("--threshold", type=int, default=8, help="pHash 漢明距離門檻，預設 8（同 WCEBleedGen）")
    p.add_argument("--index-block", type=int, default=0,
                   help="無影片 ID 時，以檔名編號每 N 張為一組（SEE-AI 建議 200）；0 = 不用")
    p.add_argument("--bleed-gap", type=int, default=50, help="index-block 模式下，出血影像編號差 <= 此值者併為同組")
    p.add_argument("--seq-threshold", type=int, default=16, help="連號影格合併用的較寬 pHash 門檻")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--rehash-base", action="store_true", help="重新計算現有 WCEBleedGen/Auto 影像的 pHash")
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("build")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True, help="新資料集資料夾（必須不存在）")
    p.add_argument("--copy", action="store_true", help="完整複製現有影像，而不是建立硬連結")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("verify")
    p.add_argument("--dataset", required=True)
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("relocate")
    p.add_argument("--dataset", required=True)
    p.set_defaults(func=M.cmd_relocate)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
