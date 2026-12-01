# -*- coding: utf-8 -*-
"""逐張影像（image-level）評估：每張影像、每一類「有沒有病灶」，算 P / R / F1 / 特異度 / AP / AUROC，
並掃描信心門檻，找出 P ≥ 0.9 時的 R 等操作點。框級評估（pipeline.py eval）照舊保留，這支只是加上去。

    # 一次比較 v4b 與 v6（各自用自己的資料集與 imgsz；結果與比較表都會寫出）
    python eval_image_level.py --env pipeline_v4b_neg10.env --env pipeline_v6.env --env pipeline_v7_800.env --env pipeline_v8_polyp.env --out runs\\compare_v4b_v7_v8

定義
  * 影像的「真值」：該影像有任何一個該類別的框 = 陽性，否則陰性（取自 manifest 的 bleeding_boxes / polyp_boxes）。
  * 影像的「分數」：模型在該影像上該類別所有偵測框中最高的信心值（沒有偵測 = 0）。不做 NMS 以外的任何後處理。
  * 門檻 t：分數 ≥ t 判為陽性。
  * 操作點的門檻一律在 val 上決定，再原封不動套到 test / test_external（論文應報這組）：
      - t_P90：val 上 P ≥ 0.90 時 R 最高的門檻（出血用 val 的膠囊影像、息肉用整個 val 決定）
      - t_F1 ：val 上 F1 最高的門檻
    另外列出「該集合自己」的 R@P≥0.9、最佳 F1，只能當上限參考（偷看了測試集）。
  * 分組：每個 split 都有 全部 / capsule（膠囊）/ colonoscopy（大腸鏡：PolypGen、REAL-Colon）/ 各來源。
    出血只在有出血真值的組報 R；大腸鏡組沒有出血，只報誤報率（FPR）。

輸出（每個 env）：runs\\<RUN_TAG>\\results\\image_level\\
  scores_<model>.csv     每張影像每類的分數（重跑時直接重用；--force 重新推論）
  metrics.csv            所有分組 × 類別 × 模型的指標
  pr_table.csv           門檻 0.01–0.99 的 P / R / F1 / 特異度（可自行畫 P/R 曲線）
  summary.md、pr_*.png   摘要表與 P/R 曲線
比較（--out）：compare.md、pr_compare_*.png，另外把各 run 的框級 eval_all.csv 重點也併進來。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = {0: "bleeding", 1: "polyp"}
CLS_ZH = {"bleeding": "出血", "polyp": "息肉"}
COLONOSCOPY_SOURCES = {"polypgen", "real_colon", "kvasir_seg", "cvc_clinicdb", "polypgen_sf", "polypsset"}
SPLITS = ["val", "test", "test_external"]
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
P_TARGET = 0.90
R_TARGET = 0.90
# which val group chooses each class's threshold
SELECT_GROUP = {"bleeding": "val__capsule", "polyp": "val"}
KEY_GROUPS = ["val", "val__capsule", "test", "test__capsule", "test__colonoscopy", "test_external",
              "val__polypgen", "val__real_colon", "test__polypgen", "test__real_colon",
              "test__kvasir_seg", "test__cvc_clinicdb", "test__polypgen_sf", "test__polypsset"]


def log(m=""):
    print(m, flush=True)


# --------------------------------------------------------------------------- data
def domain_of(r):
    m = (r.get("modality") or "").strip().lower()
    if r["source"] in COLONOSCOPY_SOURCES or m == "colonoscopy":
        return "colonoscopy"
    return "capsule"


def manifest_rows(ctx):
    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] in SPLITS]


def groups_of(rows):
    g = defaultdict(list)
    for i, r in enumerate(rows):
        s = r["split"]
        g[s].append(i)
        g[f"{s}__{domain_of(r)}"].append(i)
        g[f"{s}__{r['source']}"].append(i)
    order = []
    for s in SPLITS:
        for k in [s, f"{s}__capsule", f"{s}__colonoscopy"]:
            if k in g and k not in order:
                order.append(k)
        order += sorted(k for k in g if k.startswith(s + "__") and k not in order)
    return {k: np.array(g[k]) for k in order}


# --------------------------------------------------------------------------- inference
def load_model(ctx, name):
    import torch
    from ultralytics import YOLO
    import pipeline as P
    if name == "fp32_relu":
        ck = ctx.ckpt("fp32_relu")
        if not ck.exists():
            return None
        m = YOLO(str(ck)).model.float()
    elif name == "fp32_silu":
        ck = ctx.ckpt("fp32_silu")
        if not ck.exists():
            return None
        m = YOLO(str(ck)).model.float()
    elif name == "int8_deploy_folded":
        dep = ctx.runs / "int8_deploy" / "weights" / "best.pt"
        if not dep.exists():
            return None
        _, m = P.build_deploy(ctx, dep)
    else:
        raise SystemExit(f"不認得的模型：{name}")
    return m.to(ctx.torch_device()).eval()


def class_scores(out, nc=2):
    """Max confidence per class for each image, from either output layout."""
    import torch
    if isinstance(out, dict):
        out = out.get("one2one", out)
    while isinstance(out, (list, tuple)):
        out = out[0]
    if not torch.is_tensor(out) or out.ndim != 3:
        raise SystemExit(f"無法解析模型輸出：{type(out)} {getattr(out, 'shape', None)}")
    b = out.shape[0]
    res = torch.zeros(b, nc, device=out.device)
    if out.shape[-1] == 6:  # end2end: x1 y1 x2 y2 score class
        sc, cl = out[..., 4], out[..., 5].round().long()
        for c in range(nc):
            res[:, c] = torch.where(cl == c, sc, torch.zeros_like(sc)).amax(1)
    elif out.shape[1] == 4 + nc:  # raw: (B, 4+nc, anchors)
        res = out[:, 4:4 + nc, :].amax(2)
    else:
        raise SystemExit(f"無法解析模型輸出形狀：{tuple(out.shape)}")
    return res.float().cpu().numpy()


def infer_scores(ctx, model, rows, batch):
    import cv2
    import torch
    from qat_utils import letterbox
    dev = ctx.torch_device()
    scores = np.zeros((len(rows), len(CLASSES)), np.float32)
    for s in range(0, len(rows), batch):
        imgs = []
        for r in rows[s:s + batch]:
            bgr = cv2.imdecode(np.fromfile(str(ctx.dataset / r["image"]), np.uint8), cv2.IMREAD_COLOR)
            imgs.append(letterbox(bgr, ctx.imgsz))
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).permute(0, 3, 1, 2).float().div_(255).to(dev)
        with torch.no_grad():
            scores[s:s + len(imgs)] = class_scores(model(x))
        if (s // batch) % 50 == 0:
            log(f"    {min(s + batch, len(rows))}/{len(rows)}")
    return scores


def get_scores(ctx, mname, rows, batch, force):
    out = ctx.results / "image_level" / f"scores_{mname}.csv"
    if out.exists() and not force:
        with open(out, encoding="utf-8-sig", newline="") as f:
            d = {r["image"]: (float(r["bleeding_score"]), float(r["polyp_score"])) for r in csv.DictReader(f)}
        if all(r["image"] in d for r in rows):
            log(f"  重用 {out}")
            return np.array([d[r["image"]] for r in rows], np.float32)
    model = load_model(ctx, mname)
    if model is None:
        return None
    log(f"  推論 {mname}（{len(rows)} 張，imgsz={ctx.imgsz}）")
    sc = infer_scores(ctx, model, rows, batch)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "source", "domain", "bleeding_gt", "polyp_gt", "bleeding_score", "polyp_score"])
        for r, s in zip(rows, sc):
            w.writerow([r["image"], r["split"], r["source"], domain_of(r), int(int(r["bleeding_boxes"]) > 0),
                        int(int(r["polyp_boxes"]) > 0), f"{s[0]:.6f}", f"{s[1]:.6f}"])
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return sc


# --------------------------------------------------------------------------- metrics
def at_threshold(y, s, t):
    pred = s >= t
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if tp else 0.0 if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"P": p, "R": r, "F1": f1, "Spec": spec, "FPR": (1 - spec) if tn + fp else float("nan"),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def sweep(y, s):
    """Exact P/R at every distinct score threshold (descending)."""
    o = np.argsort(-s, kind="stable")
    ss, yy = s[o], y[o]
    tp = np.cumsum(yy)
    fp = np.cumsum(~yy)
    last = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]  # last index of each distinct score
    thr, tp, fp = ss[last], tp[last], fp[last]
    keep = thr > 0  # score 0 = "no detection"; not a usable threshold
    thr, tp, fp = thr[keep], tp[keep], fp[keep]
    npos = int(y.sum())
    p = tp / np.maximum(tp + fp, 1)
    r = tp / max(npos, 1)
    return thr, p, r


def average_precision(y, s):
    if y.sum() == 0:
        return float("nan")
    thr, p, r = sweep(y, s)
    if len(thr) == 0:
        return 0.0
    r_prev = np.r_[0, r[:-1]]
    return float(np.sum((r - r_prev) * p))


def auroc(y, s):
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = np.empty(len(s))
    o = np.argsort(s, kind="mergesort")
    ranks[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def best_points(y, s):
    """On this set itself: best F1, max R with P>=0.9, max P with R>=0.9."""
    res = {"bestF1_t": float("nan"), "bestF1": float("nan"), "bestF1_P": float("nan"), "bestF1_R": float("nan"),
           "R_at_P90": float("nan"), "R_at_P90_t": float("nan"), "P_at_R90": float("nan"), "P_at_R90_t": float("nan")}
    if y.sum() == 0:
        return res
    thr, p, r = sweep(y, s)
    if len(thr) == 0:
        res.update({"bestF1": 0.0, "R_at_P90": 0.0, "P_at_R90": 0.0})
        return res
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    i = int(np.argmax(f1))
    res.update({"bestF1_t": float(thr[i]), "bestF1": float(f1[i]), "bestF1_P": float(p[i]), "bestF1_R": float(r[i])})
    ok = p >= P_TARGET
    if ok.any():
        j = int(np.argmax(np.where(ok, r, -1)))
        res.update({"R_at_P90": float(r[j]), "R_at_P90_t": float(thr[j])})
    else:
        res["R_at_P90"] = 0.0
    ok = r >= R_TARGET
    if ok.any():
        j = int(np.argmax(np.where(ok, p, -1)))
        res.update({"P_at_R90": float(p[j]), "P_at_R90_t": float(thr[j])})
    else:
        res["P_at_R90"] = 0.0
    return res


def select_thresholds(y, s):
    """Thresholds chosen on val: t_P90 (max R s.t. P>=0.9; else best-F1 threshold) and t_F1."""
    b = best_points(y, s)
    t_f1 = b["bestF1_t"] if not math.isnan(b["bestF1_t"]) else 0.25
    t_p90 = b["R_at_P90_t"] if not math.isnan(b["R_at_P90_t"]) else float("nan")
    return {"t_F1": t_f1, "t_P90": t_p90, "val_reached_P90": not math.isnan(t_p90)}


def evaluate_run(ctx, models, batch, force):
    rows = manifest_rows(ctx)
    groups = groups_of(rows)
    gt = np.array([[int(r["bleeding_boxes"]) > 0, int(r["polyp_boxes"]) > 0] for r in rows], bool)
    out = ctx.results / "image_level"
    out.mkdir(parents=True, exist_ok=True)
    metrics, table, curves, thresholds = [], [], {}, {}
    for mname in models:
        sc = get_scores(ctx, mname, rows, batch, force)
        if sc is None:
            log(f"  [略過] {mname}：找不到權重")
            continue
        for ci, cname in CLASSES.items():
            sel = groups.get(SELECT_GROUP[cname], groups["val"])
            th = select_thresholds(gt[sel, ci], sc[sel, ci])
            thresholds[(mname, cname)] = th
            for gname, idx in groups.items():
                y, s = gt[idx, ci], sc[idx, ci]
                npos = int(y.sum())
                row = {"model": mname, "group": gname, "class": cname, "images": len(idx), "positives": npos,
                       "negatives": len(idx) - npos, "AP": average_precision(y, s), "AUROC": auroc(y, s),
                       "t_P90_val": th["t_P90"], "t_F1_val": th["t_F1"]}
                for tag, t in (("P90val", th["t_P90"]), ("F1val", th["t_F1"]), ("t025", 0.25)):
                    m = at_threshold(y, s, t) if not math.isnan(t) else {k: float("nan") for k in
                                                                         ("P", "R", "F1", "Spec", "FPR")}
                    for k in ("P", "R", "F1", "Spec", "FPR"):
                        row[f"{k}@{tag}"] = m[k]
                row.update(best_points(y, s))
                metrics.append(row)
                if npos and (gname in KEY_GROUPS or "__" not in gname):
                    for t in GRID:
                        m = at_threshold(y, s, t)
                        table.append({"model": mname, "group": gname, "class": cname, "threshold": float(t),
                                      **{k: m[k] for k in ("P", "R", "F1", "Spec", "TP", "FP", "FN", "TN")}})
                    if gname in KEY_GROUPS:
                        thr, p, r = sweep(y, s)
                        curves[(mname, gname, cname)] = (r, p)
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "pr_table.csv", table)
    (out / "thresholds_val.json").write_text(json.dumps({f"{m}/{c}": v for (m, c), v in thresholds.items()},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary(ctx, out, metrics, thresholds)
    plot_curves(out, ctx.c["RUN_TAG"], {(ctx.c["RUN_TAG"], *k): v for k, v in curves.items()})
    log(f"  完成：{out / 'summary.md'}")
    return metrics, curves


# --------------------------------------------------------------------------- output
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else
                            ("" if isinstance(v, float) else v)) for k, v in r.items()})


def f4(v):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def summary_lines(metrics, groups_filter, run_label=None):
    head = ("| " + ("run | " if run_label is not None else "") +
            "模型 | 分組 | 影像 | 陽性 | AP | AUROC | P@t_P90 | R@t_P90 | 特異度@t_P90 | P@t_F1 | R@t_F1 | F1@t_F1 | "
            "（自身）R@P≥0.9 | （自身）最佳F1 |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in metrics:
        if not groups_filter(r):
            continue
        if r["positives"] == 0:
            lines.append(("| " + (f"{run_label(r)} | " if run_label else "")) +
                         f"{r['model']} | {r['group']} | {r['images']} | 0 | — | — | — | — | {f4(r['Spec@P90val'])} | — | — | — | — | "
                         f"無此類真值；FPR@t_P90={f4(r['FPR@P90val'])} |")
            continue
        lines.append(("| " + (f"{run_label(r)} | " if run_label else "")) +
                     f"{r['model']} | {r['group']} | {r['images']} | {r['positives']} | {f4(r['AP'])} | {f4(r['AUROC'])} | "
                     f"{f4(r['P@P90val'])} | {f4(r['R@P90val'])} | {f4(r['Spec@P90val'])} | {f4(r['P@F1val'])} | "
                     f"{f4(r['R@F1val'])} | {f4(r['F1@F1val'])} | {f4(r['R_at_P90'])} | {f4(r['bestF1'])} |")
    return lines


def write_summary(ctx, out, metrics, thresholds):
    L = [f"# 逐張影像評估（{ctx.c['RUN_TAG']}，imgsz={ctx.imgsz}）", "",
         "陽性 = 影像有該類框；分數 = 該類最高信心值。t_P90 / t_F1 由 val 決定"
         f"（出血用 `{SELECT_GROUP['bleeding']}`、息肉用 `{SELECT_GROUP['polyp']}`），再套到所有集合。"
         "「（自身）」欄是在該集合自己挑門檻，只能當上限參考。大腸鏡 = PolypGen、REAL-Colon。", "",
         "## val 決定的門檻", "", "| 模型 | 類別 | t_P90 | t_F1 | val 是否達到 P≥0.9 |", "|---|---|---:|---:|---|"]
    for (m, c), t in thresholds.items():
        L.append(f"| {m} | {CLS_ZH[c]} | {f4(t['t_P90'])} | {f4(t['t_F1'])} | {'是' if t['val_reached_P90'] else '否（t_P90 無定義）'} |")
    for cname in CLASSES.values():
        L += ["", f"## {CLS_ZH[cname]}（主要分組）", ""]
        L += summary_lines(metrics, lambda r, c=cname: r["class"] == c and r["group"] in KEY_GROUPS)
        L += ["", f"### {CLS_ZH[cname]}：各來源", ""]
        L += summary_lines(metrics, lambda r, c=cname: r["class"] == c and r["group"] not in KEY_GROUPS
                           and r["group"].count("__") == 1 and not r["group"].endswith(("__capsule", "__colonoscopy")))
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_curves(out, title, curves, fname_prefix="pr"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        log("  （沒有 matplotlib，略過畫圖；pr_table.csv 可自行畫）")
        return
    by = defaultdict(dict)
    for (run, m, g, c), v in curves.items():
        by[(g, c)][f"{run} / {m}"] = v
    for (g, c), lines in sorted(by.items()):
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=130)
        for lab, (r, p) in lines.items():
            ax.plot(r, p, lw=1.6, label=lab)
        ax.axhline(P_TARGET, color="gray", ls="--", lw=0.8)
        ax.axvline(R_TARGET, color="gray", ls=":", lw=0.8)
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("Recall (image-level)")
        ax.set_ylabel("Precision (image-level)")
        ax.set_title(f"{c} / {g}", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / f"{fname_prefix}_{c}_{g}.png")
        plt.close(fig)


def box_level_rows(ctx):
    p = ctx.results / "eval_all.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_compare(out, runs):
    out.mkdir(parents=True, exist_ok=True)
    L = ["# 逐張影像評估：run 比較", "",
         "每個 run 的門檻都由它自己的 val 決定（t_P90 = val 上 P≥0.9 時 R 最高的門檻）。"
         "論文主表建議用 test / test_external 的「P@t_P90、R@t_P90」與 AP；「（自身）」欄只能當上限參考。", ""]
    allcurves = {}
    for cname in CLASSES.values():
        L += [f"## {CLS_ZH[cname]}", ""]
        merged = []
        for tag, (ctx, metrics, curves) in runs.items():
            for r in metrics:
                if r["class"] == cname and r["group"] in KEY_GROUPS:
                    merged.append({**r, "_run": tag})
        merged.sort(key=lambda r: (KEY_GROUPS.index(r["group"]), r["model"], r["_run"]))
        L += summary_lines(merged, lambda r: True, run_label=lambda r: r["_run"])
        L.append("")
    L += ["## 框級（pipeline.py eval 的 eval_all.csv，mAP50）", "",
          "| run | 模型 | 評估集 | P | R | mAP50 | 出血 R | 出血 AP50 | 息肉 R | 息肉 AP50 |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, (ctx, _, curves) in runs.items():
        allcurves.update({(tag, *k): v for k, v in curves.items()})
        for r in box_level_rows(ctx):
            if r["model"] in ("fp32_relu", "int8_deploy_folded"):
                g = lambda k: f4(float(r[k])) if r.get(k, "") not in ("", None) else "—"
                L.append(f"| {tag} | {r['model']} | {r['eval_set']} | {g('precision')} | {g('recall')} | {g('map50')} | "
                         f"{g('bleeding_recall')} | {g('bleeding_ap50')} | {g('polyp_recall')} | {g('polyp_ap50')} |")
    (out / "compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    plot_curves(out, "compare", allcurves, "pr_compare")
    log(f"\n比較表：{out / 'compare.md'}")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", action="append", required=True, help="可重複，例如 v4b 與 v6 各一次")
    ap.add_argument("--models", default="fp32_relu,int8_deploy_folded")
    ap.add_argument("--out", default="", help="多個 run 的比較表輸出資料夾")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="忽略已存的 scores_*.csv，重新推論")
    ap.add_argument("--dataset", default="", help="v10：改用這個資料集的 manifest 評估所有 run（例如用 v10 資料集評估 v8 / v9b，"
                    "才有 test__polypsset 等新分組）。結果寫到 runs\\<RUN_TAG>\\results\\on_<資料集名稱>\\，不覆蓋原本的結果")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import os
    os.chdir(HERE)
    from pipeline import Ctx
    runs = {}
    for env in a.env:
        ctx = Ctx(env)
        if a.dataset:
            ds = Path(a.dataset).resolve()
            if ds != ctx.dataset:
                ctx.dataset, ctx.results = ds, ctx.results / f"on_{ds.name}"
        log(f"\n== {ctx.c['RUN_TAG']}（{ctx.dataset.name}，imgsz={ctx.imgsz}）")
        metrics, curves = evaluate_run(ctx, [m.strip() for m in a.models.split(",") if m.strip()], a.batch, a.force)
        runs[ctx.c["RUN_TAG"]] = (ctx, metrics, curves)
    if a.out or len(runs) > 1:
        out = Path(a.out) if a.out else HERE / "runs" / ("compare__" + "__".join(runs))
        write_compare(out if out.is_absolute() else HERE / out, runs)


if __name__ == "__main__":
    main()
