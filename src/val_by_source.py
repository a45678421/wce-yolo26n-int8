# -*- coding: utf-8 -*-
"""Per-source, per-class validation of one checkpoint (default split: val).

    python val_by_source.py --weights runs\\merged_v1_640\\fp32_silu\\weights\\best.pt
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.path.insert(0, str(HERE))
    from pipeline import Ctx, write_yaml, fwd
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--env", default=str(HERE / "pipeline.env"))
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "test_external"])
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    ctx = Ctx(a.env)
    from ultralytics import YOLO

    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split]
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    out_dir = ctx.rt / f"by_source_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    names = {0: "bleeding", 1: "polyp"}
    lines = []
    for src, sel in sorted(groups.items()):
        lst = out_dir / f"{src}.txt"
        lst.write_text("\n".join(fwd(ctx.dataset / r["image"]) for r in sel) + "\n", encoding="utf-8")
        y = out_dir / f"{src}.yaml"
        write_yaml(y, ctx.dataset, fwd(lst))
        m = model.val(data=str(y), split="test", imgsz=ctx.imgsz, batch=a.batch, device=ctx.device, workers=0,
                      plots=False, verbose=False)
        pos = {int(c): i for i, c in enumerate(list(m.box.ap_class_index))}
        for cid, cname in names.items():
            gt = sum(int(r[f"{cname}_boxes"]) for r in sel)
            if gt == 0:
                continue
            i = pos.get(cid)
            p = 0.0 if i is None else float(m.box.p[i])
            rc = 0.0 if i is None else float(m.box.r[i])
            f1 = 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)
            ap50 = 0.0 if i is None else float(m.box.ap50[i])
            lines.append((src, cname, len(sel), gt, p, rc, f1, ap50))
    print(f"\n{'來源':16s} {'類別':9s} {'影像':>6s} {'框數':>6s} {'P':>7s} {'R':>7s} {'F1':>7s} {'mAP50':>7s}")
    for src, cname, n, gt, p, rc, f1, ap50 in lines:
        print(f"{src:16s} {cname:9s} {n:6d} {gt:6d} {p:7.4f} {rc:7.4f} {f1:7.4f} {ap50:7.4f}")


if __name__ == "__main__":
    main()
