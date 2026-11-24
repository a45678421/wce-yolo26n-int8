r"""
真值框 vs 預測框 比對工具（不修改資料集與原本的 viewer）

用法（在有 ultralytics 的 Python 環境執行）：
  # 1) 直接用模型預測再畫圖
  python compare_gt_pred.py --dataset <資料集根目錄> --model <best.pt>
  # 2) 已有預測 txt（yolo predict save_txt=True save_conf=True 產生的 labels 資料夾）
  python compare_gt_pred.py --dataset <資料集根目錄> --pred-dir <...\predict\labels>

常用參數：
  --split test_external            要看的 split（預設 test_external）
  --sources auto_wcebleedgen_test1 auto_wcebleedgen_test2   依 manifest.csv 的 source 篩選
  --conf 0.25 --imgsz 640          預測門檻與輸入尺寸
  --out <輸出資料夾>               預設為本程式旁的 compare_output\<時間>

輸出：
  index.html    圖庫（綠=真值、紅=預測、藍=原始 mask 輪廓），依最差 IoU 排序，可篩來源
  images\*.png  每張圖的疊圖（放大 3 倍）
  per_image.csv 每張圖的真值框、預測框、最佳 IoU
  summary.json  各來源統計：真值框大小分布、Recall@IoU0.5/0.1、排除近全圖框後的 Recall
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import statistics as st
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
NAMES = {0: "bleeding", 1: "polyp"}
SCALE = 3
FULL_FRAME_AREA = 0.8  # 面積佔整張圖 80% 以上視為「近全圖框」


def read_yolo(path: Path, with_conf: bool = False):
    out = []
    if not path or not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:5])
        conf = float(p[5]) if with_conf and len(p) > 5 else None
        out.append({"cls": c, "xyxy": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), "conf": conf})
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def mask_path_from_manifest(row):
    """Auto-WCEBleedGen: <root>\\Lables\\TXT\\X.txt -> <root>\\Annotations\\X.png ；WCEBleedGen: <cat>\\Bounding boxes\\TXT -> <cat>\\Annotations"""
    sl = row.get("source_label") or ""
    if not sl:
        return None
    p = Path(sl)
    root = p.parent.parent.parent
    for d in ("Annotations", "Annotation", "annotations", "annotation"):
        for ext in (".png", ".jpg", ".bmp", ".tif"):
            cand = root / d / (p.stem + ext)
            if cand.is_file():
                return cand
    return None


def predict_all(model_path, images, imgsz, conf, device):
    from ultralytics import YOLO
    model = YOLO(model_path)
    preds = {}
    batch = 32
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        res = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, device=device, verbose=False)
        for p, r in zip(chunk, res):
            items = []
            if r.boxes is not None and len(r.boxes):
                xyxyn = r.boxes.xyxyn.cpu().tolist()
                for b, c, s in zip(xyxyn, r.boxes.cls.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                    items.append({"cls": int(c), "xyxy": tuple(b), "conf": float(s)})
            preds[p.stem] = items
        print(f"  預測 {min(i + batch, len(images))}/{len(images)}", flush=True)
    return preds


def draw(img_path, gt, pred, mask_p, out_path):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    im = im.resize((W * SCALE, H * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(im)
    if mask_p:
        try:
            m = Image.open(mask_p).convert("L").resize(im.size, Image.NEAREST)
            edge = m.point(lambda v: 255 if v > 127 else 0)
            from PIL import ImageFilter
            contour = Image.eval(edge.filter(ImageFilter.FIND_EDGES), lambda v: 255 if v > 0 else 0)
            im.paste((60, 140, 255), mask=contour)
        except Exception:
            pass
    S = lambda b: (b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height)
    for g in gt:
        d.rectangle(S(g["xyxy"]), outline=(0, 230, 0), width=3)
        x1, y1, *_ = S(g["xyxy"])
        d.text((x1 + 3, y1 + 2), f"GT {NAMES.get(g['cls'], g['cls'])}", fill=(0, 255, 0))
    for p in pred:
        d.rectangle(S(p["xyxy"]), outline=(255, 40, 40), width=2)
        x1, _, _, y2 = S(p["xyxy"])
        d.text((x1 + 3, y2 - 12), f"{NAMES.get(p['cls'], p['cls'])} {p['conf']:.2f}" if p["conf"] is not None else "pred", fill=(255, 80, 80))
    im.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model")
    ap.add_argument("--pred-dir")
    ap.add_argument("--split", default="test_external")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out")
    a = ap.parse_args()
    if not a.model and not a.pred_dir:
        ap.error("需要 --model 或 --pred-dir 其中之一")

    root = Path(a.dataset)
    manifest = {}
    mf = root / "manifest.csv"
    if mf.is_file():
        with open(mf, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                manifest[Path(r["image"]).stem] = r
    img_dir = root / "images" / a.split
    lab_dir = root / "labels" / a.split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if a.sources:
        images = [p for p in images if manifest.get(p.stem, {}).get("source") in a.sources]
    if not images:
        raise SystemExit("找不到影像，請檢查 --dataset / --split / --sources")
    print(f"影像 {len(images)} 張：{img_dir}")

    out = Path(a.out) if a.out else HERE / "compare_output" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / "images").mkdir(parents=True, exist_ok=True)

    if a.model:
        preds = predict_all(a.model, images, a.imgsz, a.conf, a.device)
    else:
        pd = Path(a.pred_dir)
        preds = {p.stem: [x for x in read_yolo(pd / f"{p.stem}.txt", True) if x["conf"] is None or x["conf"] >= a.conf] for p in images}

    rows, stats = [], defaultdict(lambda: defaultdict(list))
    for k, p in enumerate(images):
        r = manifest.get(p.stem, {})
        src = r.get("source", "unknown")
        gt = read_yolo(lab_dir / f"{p.stem}.txt")
        pr = preds.get(p.stem, [])
        best = []
        for g in gt:
            same = [iou(g["xyxy"], q["xyxy"]) for q in pr if q["cls"] == g["cls"]]
            b = max(same, default=0.0)
            best.append(b)
            s = stats[src]
            s["gt_area"].append(area(g["xyxy"]))
            s["best_iou"].append(b)
            s["full_frame"].append(area(g["xyxy"]) >= FULL_FRAME_AREA)
        for q in pr:
            stats[src]["pred_area"].append(area(q["xyxy"]))
        stats[src]["n_img"].append(1)
        stats[src]["fp_img"].append(1 if (not gt and pr) else 0)
        mp = mask_path_from_manifest(r)
        draw(p, gt, pr, mp, out / "images" / f"{p.stem}.png")
        rows.append({
            "name": p.stem, "source": src, "n_gt": len(gt), "n_pred": len(pr),
            "min_best_iou": round(min(best), 3) if best else "",
            "max_gt_area": round(max((area(g["xyxy"]) for g in gt), default=0), 3),
            "gt": json.dumps([[round(v, 3) for v in g["xyxy"]] for g in gt]),
            "pred": json.dumps([[round(v, 3) for v in q["xyxy"]] + [round(q["conf"] or 0, 2)] for q in pr]),
            "mask": "yes" if mp else "",
        })
        if (k + 1) % 100 == 0:
            print(f"  畫圖 {k + 1}/{len(images)}", flush=True)

    with open(out / "per_image.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def q(v):
        return [round(x, 3) for x in st.quantiles(v, n=4, method="inclusive")] if len(v) >= 2 else v

    summary = {}
    for src, s in stats.items():
        bi, ff = s["best_iou"], s["full_frame"]
        local = [b for b, f in zip(bi, ff) if not f]
        full = [b for b, f in zip(bi, ff) if f]
        summary[src] = {
            "images": len(s["n_img"]), "gt_boxes": len(bi),
            "gt_area_quartiles": q(s["gt_area"]), "pred_area_quartiles": q(s["pred_area"]),
            "full_frame_gt_boxes(area>=0.8)": sum(ff),
            "recall@0.5": round(sum(b >= 0.5 for b in bi) / len(bi), 3) if bi else None,
            "recall@0.1": round(sum(b >= 0.1 for b in bi) / len(bi), 3) if bi else None,
            "recall@0.5_local_boxes_only": round(sum(b >= 0.5 for b in local) / len(local), 3) if local else None,
            "recall@0.5_full_frame_only": round(sum(b >= 0.5 for b in full) / len(full), 3) if full else None,
            "background_images_with_pred": sum(s["fp_img"]),
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    rows.sort(key=lambda r: (r["min_best_iou"] == "", r["min_best_iou"] if r["min_best_iou"] != "" else 0))
    srcs = sorted({r["source"] for r in rows})
    cards = "\n".join(
        f'<figure data-src="{html.escape(r["source"])}" data-ff="{1 if r["max_gt_area"] >= FULL_FRAME_AREA else 0}">'
        f'<img loading="lazy" src="images/{html.escape(r["name"])}.png">'
        f'<figcaption>{html.escape(r["name"])}<br>GT {r["n_gt"]}・Pred {r["n_pred"]}・最差IoU {r["min_best_iou"]}・GT面積 {r["max_gt_area"]}</figcaption></figure>'
        for r in rows)
    opts = "".join(f'<option>{html.escape(s)}</option>' for s in srcs)
    page = f"""<!doctype html><meta charset="utf-8"><title>GT vs Pred</title>
<style>body{{font-family:sans-serif;background:#111;color:#ddd;margin:16px}}#g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}}
figure{{margin:0;background:#222;padding:6px;border-radius:6px}}img{{width:100%}}figcaption{{font-size:12px}}pre{{background:#222;padding:8px;overflow:auto}}</style>
<h2>真值框 vs 預測框</h2><p><b style="color:#0e0">綠=真值</b>　<b style="color:#f55">紅=預測（conf≥{a.conf}）</b>　<b style="color:#48f">藍=原始 mask 輪廓</b>　依最差 IoU 由低到高排序</p>
<p>來源 <select id="s"><option value="">全部</option>{opts}</select>
<label><input type="checkbox" id="ff"> 只看近全圖真值框（面積≥{FULL_FRAME_AREA}）</label></p>
<details><summary>統計 summary.json</summary><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre></details>
<div id="g">{cards}</div>
<script>const f=()=>{{const s=document.getElementById('s').value,ff=document.getElementById('ff').checked;
document.querySelectorAll('figure').forEach(e=>e.style.display=((!s||e.dataset.src==s)&&(!ff||e.dataset.ff=='1'))?'':'none')}};
document.getElementById('s').onchange=f;document.getElementById('ff').onchange=f;</script>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n完成：{out / 'index.html'}")


if __name__ == "__main__":
    main()
