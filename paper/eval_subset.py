# -*- coding: utf-8 -*-
"""Box-level per-class metrics on a split with some sources excluded (same models/settings as pipeline eval).

    python eval_subset.py --env pipeline_v8_polyp.env --split test --exclude kvasir_capsule

輸出：runs\\<RUN_TAG>\\results\\eval_<split>_excl_<sources>.csv / .md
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
    from pipeline import Ctx, CLASS_NAMES, build_deploy, write_yaml, fwd
    from qat_utils import disable_fuse

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=str(HERE / "pipeline_v8_polyp.env"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--exclude", default="kvasir_capsule", help="逗號分隔的來源名稱")
    a = ap.parse_args()
    ctx = Ctx(a.env)
    excl = {x.strip() for x in a.exclude.split(",") if x.strip()}

    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split and r["source"] not in excl]
    # test split 的 manifest 只含內部 test；外部測試集（WCEBleedGen 官方 test）不在這裡
    tag = f"eval_{a.split}_excl_{'_'.join(sorted(excl))}"
    out_dir = ctx.rt / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    lst = out_dir / "list.txt"
    lst.write_text("\n".join(fwd(ctx.dataset / r["image"]) for r in rows) + "\n", encoding="utf-8")
    y_path = out_dir / "data.yaml"
    write_yaml(y_path, ctx.dataset, fwd(lst))
    n_b = sum(int(r["bleeding_boxes"]) for r in rows)
    n_p = sum(int(r["polyp_boxes"]) for r in rows)
    srcs = sorted({r["source"] for r in rows})
    print(f"{a.split} 排除 {sorted(excl)}：{len(rows)} 張，出血框 {n_b}、息肉框 {n_p}；來源 {srcs}")

    deploy = ctx.runs / "int8_deploy" / "weights" / "best.pt"

    def dep():
        y, m = build_deploy(ctx, deploy)
        y.model = disable_fuse(m)
        return y

    makers = [("fp32_relu", lambda: YOLO(str(ctx.ckpt("fp32_relu")))), ("int8_deploy_folded", dep)]
    out = []
    for mname, make in makers:
        y = make()
        m = y.val(data=str(y_path), split="test", imgsz=ctx.imgsz, batch=ctx.i("EVAL_BATCH"),
                  device=ctx.device, workers=0, plots=False, verbose=False)
        p, r = float(m.box.mp), float(m.box.mr)
        out.append({"model": mname, "class": "all", "P": p, "R": r, "F1": f1(p, r),
                    "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)})
        pos = {int(c): i for i, c in enumerate(list(m.box.ap_class_index))}
        for cid, cname in CLASS_NAMES.items():
            i = pos.get(cid)
            if i is None:
                continue
            cp, cr = float(m.box.p[i]), float(m.box.r[i])
            out.append({"model": mname, "class": cname, "P": cp, "R": cr, "F1": f1(cp, cr),
                        "mAP50": float(m.box.ap50[i]), "mAP50_95": float(m.box.ap[i])})
        del y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ctx.results.mkdir(parents=True, exist_ok=True)
    csv_path = ctx.results / f"{tag}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    md = [f"# {ctx.c['RUN_TAG']}：{a.split}（排除 {', '.join(sorted(excl))}）分類別框級指標", "",
          f"{len(rows)} 張；出血框 {n_b}、息肉框 {n_p}", "",
          "| 模型 | 類別 | P | R | F1 | mAP50 | mAP50-95 |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in out:
        md.append(f"| {r['model']} | {r['class']} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
                  f"{r['mAP50']:.4f} | {r['mAP50_95']:.4f} |")
    csv_path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n已寫入 {csv_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
