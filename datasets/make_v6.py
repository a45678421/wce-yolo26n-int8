# -*- coding: utf-8 -*-
"""v6 前處理資料集：色彩正規化（依來源／膠囊廠牌）＋ CLAHE 對比增強。

以 v4b（gi_bleeding_polyp_wce_seeai_neg10_20261125）為基礎，影像數、標註、切分完全不變，
只把每張影像換成前處理後的版本。因為前處理是「寫進資料集」的，訓練、驗證、QAT 校正、ONNX 比對、
評估全部自動用同一份前處理，不需要改 pipeline.py；部署時對新影像用 `apply` 做同樣的處理即可。

    # 1) 建立 v6 資料集（先 --dry-run 只算各來源色彩統計、輸出幾張前後對照圖）
    python make_v6.py build --src <v4b資料夾> --out <v6資料夾> --dry-run
    python make_v6.py build --src <v4b資料夾> --out <v6資料夾>

    # 2) 部署／新影片：對任意資料夾的影像套用同樣的前處理
    python make_v6.py apply --params <v6資料夾>\\v6_preprocess.json --source wcebleedgen --in <資料夾> --out <資料夾>
    #   新的膠囊廠牌（訓練時沒看過）：加 --fit-source 用該資料夾自己的影像估色彩統計（不需要標註）

前處理（順序固定）：
  1. 色彩正規化：Lab 空間，把該來源（＝同一廠牌／資料集）的 L、a、b 平均與標準差對齊到「參考值」
     （參考值 = 各「膠囊」train 來源統計的平均，每個來源權重相同；大腸鏡來源也被對齊到膠囊色調）。統計只用影像像素、不用標註；
     黑色外框（L < DARK_L）不參與統計也不被改動。標準差比例限制在 [0.67, 1.5]，避免過度拉伸。
     注意：是「每個來源一組參數」，不是每張影像各自正規化，因此大片出血的影像不會被自動「去紅」。
  2. CLAHE：只作用在 L（亮度）通道，clipLimit=2.0、8×8 tiles；色相不變。
需要 opencv-python 與 numpy（5070 的 .venv 已有）。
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SPLITS = ["train", "val", "test", "test_external"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_PARAMS = {"color_norm": True, "clahe": True, "clahe_clip": 2.0, "clahe_tiles": 8, "dark_l": 15,
                  "std_ratio_min": 0.67, "std_ratio_max": 1.5, "jpeg_quality": 95, "stats_max_side": 256}


def log(m=""):
    print(m, flush=True)


def die(m):
    log(f"[錯誤] {m}")
    sys.exit(1)


def fwd(p):
    return str(p).replace("\\", "/")


# --------------------------------------------------------------------------- image io (unicode-safe on Windows)
def imread(p):
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"無法讀取影像：{p}")
    return img


def imwrite(p, img, jpeg_quality=95):
    ext = Path(p).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext if ext in IMG_EXT else ".png", img, params)
    if not ok:
        raise ValueError(f"無法寫入影像：{p}")
    buf.tofile(str(p))


# --------------------------------------------------------------------------- core preprocessing
def lab_stats(bgr, prm):
    """(sum, sumsq, count) of L, a, b over non-dark pixels, after downscaling for speed."""
    h, w = bgr.shape[:2]
    s = min(1.0, prm["stats_max_side"] / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    lab = lab[lab[:, 0] >= prm["dark_l"]]
    return lab.sum(0), (lab ** 2).sum(0), len(lab)


def finish_stats(acc):
    s, ss, n = acc
    if n == 0:
        return None
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-6))
    return {"mean": [float(x) for x in mean], "std": [float(x) for x in std], "pixels": int(n)}


def preprocess_bgr(bgr: np.ndarray, src_stats: dict | None, ref_stats: dict | None, prm: dict) -> np.ndarray:
    """The single v6 preprocessing used for training data AND deployment."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    dark = lab[..., 0] < prm["dark_l"]
    if prm.get("color_norm", True) and src_stats and ref_stats:
        f = lab.astype(np.float32)
        mu_s, sd_s = np.array(src_stats["mean"], np.float32), np.array(src_stats["std"], np.float32)
        mu_r, sd_r = np.array(ref_stats["mean"], np.float32), np.array(ref_stats["std"], np.float32)
        ratio = np.clip(sd_r / sd_s, prm["std_ratio_min"], prm["std_ratio_max"])
        f = (f - mu_s) * ratio + mu_r
        new = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        new[dark] = lab[dark]  # keep the black capsule border untouched
        lab = new
    if prm.get("clahe", True):
        clahe = cv2.createCLAHE(clipLimit=float(prm["clahe_clip"]),
                                tileGridSize=(int(prm["clahe_tiles"]), int(prm["clahe_tiles"])))
        L = clahe.apply(lab[..., 0])
        L[dark] = lab[..., 0][dark]
        lab = lab.copy()
        lab[..., 0] = L
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def load_params(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["params"], d["reference"], d["sources"]


# --------------------------------------------------------------------------- workers (top-level for Windows spawn)
def _stats_worker(args):
    paths, prm = args
    s, ss, n = np.zeros(3), np.zeros(3), 0
    for p in paths:
        try:
            a, b, c = lab_stats(imread(p), prm)
        except Exception:
            continue
        s += a
        ss += b
        n += c
    return s, ss, n


def _proc_worker(args):
    jobs, prm, ref, sources = args
    out = []
    for src_path, dst_path, source in jobs:
        img = preprocess_bgr(imread(src_path), sources.get(source), ref, prm)
        imwrite(dst_path, img, prm["jpeg_quality"])
        out.append((dst_path, hashlib.sha256(Path(dst_path).read_bytes()).hexdigest()))
    return out


def chunks(lst, n):
    k = max(1, (len(lst) + n - 1) // n)
    return [lst[i:i + k] for i in range(0, len(lst), k)]


def compute_stats(paths_by_source, prm, workers):
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for src, paths in sorted(paths_by_source.items()):
            s, ss, n = np.zeros(3), np.zeros(3), 0
            for a, b, c in ex.map(_stats_worker, [(c, prm) for c in chunks(paths, workers * 4)]):
                s += a
                ss += b
                n += c
            st = finish_stats((s, ss, n))
            if st:
                st["images_sampled"] = len(paths)
                res[src] = st
    return res


def reference_from(stats, ref_sources):
    sel = [stats[s] for s in ref_sources if s in stats]
    if not sel:
        die("沒有可用來計算參考色彩的來源")
    mean = np.mean([x["mean"] for x in sel], axis=0)
    std = np.mean([x["std"] for x in sel], axis=0)
    return {"mean": [float(x) for x in mean], "std": [float(x) for x in std], "from_sources": list(ref_sources)}


def stats_table(stats, ref):
    lines = ["| 來源 | 抽樣影像 | L 平均 | a 平均 | b 平均 | L std | a std | b std |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, d in sorted(stats.items()):
        m, sd = d["mean"], d["std"]
        lines.append(f"| {s} | {d.get('images_sampled', '')} | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.1f} | "
                     f"{sd[0]:.1f} | {sd[1]:.1f} | {sd[2]:.1f} |")
    m, sd = ref["mean"], ref["std"]
    lines.append(f"| **參考值** | | {m[0]:.1f} | {m[1]:.1f} | {m[2]:.1f} | {sd[0]:.1f} | {sd[1]:.1f} | {sd[2]:.1f} |")
    return "\n".join(lines) + "\n\n（OpenCV 8-bit Lab：a、b 以 128 為中性；a 越大越紅、b 越大越黃）"


def save_previews(rows, root, out_dir, prm, ref, stats, per_source=4, seed=0):
    """Side-by-side before/after images, a few per source (prefers images with boxes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    n = 0
    for src, sel in sorted(by.items()):
        pos = [r for r in sel if int(r["box_count"]) > 0] or sel
        for r in rng.sample(pos, min(per_source, len(pos))):
            a = imread(root / r["image"])
            b = preprocess_bgr(a, stats.get(src), ref, prm)
            h = 320
            a2 = cv2.resize(a, (round(a.shape[1] * h / a.shape[0]), h))
            b2 = cv2.resize(b, (round(b.shape[1] * h / b.shape[0]), h))
            imwrite(out_dir / f"{src}__{Path(r['image']).stem}.jpg", np.hstack([a2, b2]), 90)
            n += 1
    return n


# --------------------------------------------------------------------------- build
def cmd_build(a):
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if not (src / "manifest.csv").exists():
        die(f"{src} 沒有 manifest.csv")
    if out.exists() and not a.dry_run:
        die(f"{out} 已存在；請換一個新資料夾名稱（不會覆蓋任何東西）")
    prm = dict(DEFAULT_PARAMS)
    prm.update({"color_norm": not a.no_color_norm, "clahe": not a.no_clahe, "clahe_clip": a.clahe_clip,
                "clahe_tiles": a.clahe_tiles, "dark_l": a.dark_l})
    with open(src / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames)
        rows = list(rd)
    log(f"母資料集：{src}（{len(rows):,} 張）")
    log(f"前處理參數：{json.dumps(prm, ensure_ascii=False)}")

    # color stats per source: images of every split of that source (pixels only, no labels)
    rng = random.Random(a.seed)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(str(src / r["image"]))
    sample = {s: rng.sample(p, min(a.stats_images, len(p))) for s, p in by_src.items()}
    log(f"\n計算各來源色彩統計（每來源最多 {a.stats_images} 張）…")
    stats = compute_stats(sample, prm, a.workers)
    train_sources = sorted({r["source"] for r in rows if r["split"] == "train"})
    # deployment target is capsule endoscopy: reference tone = mean of the capsule train sources
    capsule = sorted({r["source"] for r in rows if r["split"] == "train" and r.get("modality", "") == "capsule"})
    ref = reference_from(stats, capsule or train_sources)
    log(stats_table(stats, ref))

    modality = {}
    for r in rows:
        modality.setdefault(r["source"], r.get("modality", ""))
    params_doc = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "parent_dataset": str(src),
                  "params": prm, "reference": ref, "sources": stats, "modality": modality,
                  "note": "preprocess_bgr(bgr, sources[source], reference, params) in make_v6.py"}

    if a.dry_run:
        prev = Path(a.preview_dir).resolve() if a.preview_dir else (Path.cwd() / "v6_preview")
        n = save_previews(rows, src, prev, prm, ref, stats)
        (prev / "v6_preprocess.json").write_text(json.dumps(params_doc, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"\n[dry-run] 沒有建立資料集。前後對照圖 {n} 張（左：原圖、右：v6）：{prev}")
        return

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    (out / "v6_preprocess.json").write_text(json.dumps(params_doc, ensure_ascii=False, indent=1), encoding="utf-8")

    jobs = [(str(src / r["image"]), str(out / r["image"]), r["source"]) for r in rows]
    log(f"\n處理 {len(jobs):,} 張影像（{a.workers} 個程序）…")
    new_sha = {}
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_proc_worker, [(c, prm, ref, stats) for c in chunks(jobs, a.workers * 20)]):
            for p, h in res:
                new_sha[fwd(Path(p).relative_to(out))] = h
            done += len(res)
            log(f"  {done:,}/{len(jobs):,}")
    for r in rows:
        shutil.copy2(src / r["label"], out / r["label"])

    if "orig_image_sha256" not in fields:
        fields.append("orig_image_sha256")
    for r in rows:
        r["orig_image_sha256"] = r.get("image_sha256", "")
        r["image_sha256"] = new_sha[r["image"]]
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # yaml / lists / source_configs: same files, root path replaced
    old_root = None
    m = re.search(r"^path:\s*(.+)$", (src / "data.yaml").read_text(encoding="utf-8"), re.M) \
        if (src / "data.yaml").exists() else None
    old_root = m.group(1).strip().rstrip("/") if m else fwd(src)
    new_root = fwd(out)

    def rr(text):
        for old in {old_root, fwd(src)}:
            text = re.sub(r"(?mi)(^|\s)" + re.escape(old) + r"(?=/|\s|$)", lambda mm: mm.group(1) + new_root, text)
        return text

    for p in src.iterdir():
        if p.is_file() and (p.suffix.lower() in (".yaml", ".txt")):
            (out / p.name).write_text(rr(p.read_text(encoding="utf-8")), encoding="utf-8")
    if (src / "source_configs").is_dir():
        (out / "source_configs").mkdir()
        for p in (src / "source_configs").iterdir():
            if p.is_file():
                (out / "source_configs" / p.name).write_text(rr(p.read_text(encoding="utf-8")), encoding="utf-8")
    for p in src.iterdir():
        if p.is_file() and p.suffix.lower() in (".md", ".json", ".csv") and p.name != "manifest.csv":
            shutil.copy2(p, out / f"parent_{p.name}")
    n_prev = save_previews(rows, src, out / "v6_preview", prm, ref, stats)

    (out / "DATASET_README.md").write_text(
        f"# {out.name}\n\n由 `{src.name}`（v4b）產生，影像數、標註與切分完全相同；每張影像都經過 v6 前處理：\n\n"
        f"1. 色彩正規化（{'開' if prm['color_norm'] else '關'}）：依來源在 Lab 空間對齊平均與標準差到參考值。\n"
        f"2. CLAHE（{'開' if prm['clahe'] else '關'}）：L 通道，clipLimit={prm['clahe_clip']}，{prm['clahe_tiles']}×{prm['clahe_tiles']} tiles。\n\n"
        f"參數與各來源統計：`v6_preprocess.json`；前後對照圖：`v6_preview\\`（左原圖、右 v6）。\n"
        f"部署時必須用 `make_v6.py apply` 做同樣處理。`orig_image_sha256` 是母資料集的影像雜湊。\n\n"
        f"## 各來源色彩統計\n\n{stats_table(stats, ref)}\n", encoding="utf-8")
    log(f"\n完成：{out}（對照圖 {n_prev} 張在 v6_preview\\）")
    log("下一步：python merge_seeai.py verify --dataset <v6資料夾> --full")


# --------------------------------------------------------------------------- apply (deployment / new videos)
def cmd_apply(a):
    prm, ref, sources = load_params(a.params)
    inp, out = Path(a.inp).resolve(), Path(a.out).resolve()
    files = [p for p in sorted(inp.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not files:
        die(f"{inp} 沒有影像")
    if a.fit_source:
        st = compute_stats({"_new": [str(p) for p in files[: a.stats_images]]}, prm, a.workers)["_new"]
        log(f"用資料夾本身估計色彩統計：mean={st['mean']} std={st['std']}")
    else:
        if a.source not in sources:
            die(f"--source 必須是 {sorted(sources)} 之一，或改用 --fit-source")
        st = sources[a.source]
    for p in files:
        d = out / p.relative_to(inp)
        d.parent.mkdir(parents=True, exist_ok=True)
        imwrite(d, preprocess_bgr(imread(p), st, ref, prm), prm["jpeg_quality"])
    log(f"完成 {len(files)} 張 → {out}")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--preview-dir", default="")
    b.add_argument("--no-color-norm", action="store_true", help="消融實驗：只做 CLAHE")
    b.add_argument("--no-clahe", action="store_true", help="消融實驗：只做色彩正規化")
    b.add_argument("--clahe-clip", type=float, default=2.0)
    b.add_argument("--clahe-tiles", type=int, default=8)
    b.add_argument("--dark-l", type=int, default=15)
    b.add_argument("--stats-images", type=int, default=600)
    b.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    b.add_argument("--seed", type=int, default=20261127)
    p = sub.add_parser("apply")
    p.add_argument("--params", required=True, help="v6 資料夾裡的 v6_preprocess.json")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="已知來源名稱（與 manifest 的 source 相同）")
    g.add_argument("--fit-source", action="store_true", help="新廠牌：用該資料夾影像估色彩統計")
    p.add_argument("--stats-images", type=int, default=600)
    p.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"build": cmd_build, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
