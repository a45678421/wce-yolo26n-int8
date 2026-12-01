# -*- coding: utf-8 -*-
"""Per-class box-level metrics on the TRAIN split (same models/settings as `pipeline.py eval`).

    python eval_train_split.py --env pipeline_v8_polyp.env
    python eval_train_split.py --env pipeline_v8_polyp.env --split val     # 也可用來重跑 val/test

輸出：runs\\<RUN_TAG>\\results\\eval_<split>_per_class.csv 與 .md
P/R 為 Ultralytics 在「全類別平均 F1 最大」的信心門檻下的值（與 eval_all.csv 相同）；F1 由 P、R 計算。
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.path.insert(0, str(HERE))
    import torch
    from ultralytics import YOLO
    from pipeline import Ctx, CLASS_NAMES, build_quant, build_deploy
    from qat_utils import disable_fuse, load_quant_state

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=str(HERE / "pipeline_v8_polyp.env"))
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--models", default="fp32_relu,int8_qat_bn_unfolded,int8_deploy_folded")
    a = ap.parse_args()
    ctx = Ctx(a.env)
    want = set(a.models.split(","))

    makers = []
    if "fp32_relu" in want:
        makers.append(("fp32_relu", lambda: YOLO(str(ctx.ckpt("fp32_relu")))))
    if "int8_qat_bn_unfolded" in want and ctx.ckpt("int8_qat").exists() and ctx.mode == "qat_then_fold":
        def qat_unfolded():
            y, m, _ = build_quant(ctx, fold_first=False)
            load_quant_state(m, ctx.ckpt("int8_qat"), ctx.torch_device())
            y.model = disable_fuse(m.eval())
            return y
        makers.append(("int8_qat_bn_unfolded", qat_unfolded))
    deploy = ctx.runs / "int8_deploy" / "weights" / "best.pt"
    if "int8_deploy_folded" in want and deploy.exists():
        def dep():
            y, m = build_deploy(ctx, deploy)
            y.model = disable_fuse(m)
            return y
        makers.append(("int8_deploy_folded", dep))

    rows = []
    for mname, make in makers:
        y = make()
        m = y.val(data=str(ctx.data_yaml), split=a.split, imgsz=ctx.imgsz, batch=ctx.i("EVAL_BATCH"),
                  device=ctx.device, workers=0, plots=False, verbose=False)
        p, r = float(m.box.mp), float(m.box.mr)
        rows.append({"model": mname, "class": "all", "P": p, "R": r, "F1": f1(p, r),
                     "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)})
        pos = {int(c): i for i, c in enumerate(list(m.box.ap_class_index))}
        for cid, cname in CLASS_NAMES.items():
            i = pos.get(cid)
            if i is None:
                continue
            cp, cr = float(m.box.p[i]), float(m.box.r[i])
            rows.append({"model": mname, "class": cname, "P": cp, "R": cr, "F1": f1(cp, cr),
                         "mAP50": float(m.box.ap50[i]), "mAP50_95": float(m.box.ap[i])})
        print(f"{mname:22s} {a.split}: P={p:.4f} R={r:.4f} mAP50={float(m.box.map50):.4f} mAP50-95={float(m.box.map):.4f}")
        del y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ctx.results.mkdir(parents=True, exist_ok=True)
    out = ctx.results / f"eval_{a.split}_per_class.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = [f"# {ctx.c['RUN_TAG']}：{a.split} 分類別框級指標（imgsz={ctx.imgsz}）", "",
          "| 模型 | 類別 | P | R | F1 | mAP50 | mAP50-95 |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['class']} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
                  f"{r['mAP50']:.4f} | {r['mAP50_95']:.4f} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n已寫入 {out} 與 {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
