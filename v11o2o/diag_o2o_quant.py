# -*- coding: utf-8 -*-
"""Why does the INT8 one2one (NMS-free) polyp head collapse when FP32 one2one is fine?  (v11o2o diagnostic)

Runs one run's FP32 / INT8 models on a sample of val images and, for the INT8 deploy model, switches quantization
OFF in parts of the one2one head (everything else stays INT8). If turning off one part brings the polyp AP back,
that part is where the collapse comes from. Also prints, per head conv layer, the weight-quantization error
(per-tensor INT8) and how much of the input activation is clipped, one2many vs one2one side by side.

    python diag_o2o_quant.py --env pipeline_v11.env [--split val] [--max-images 3000] [--out runs\\...\\diag_o2o]

Output: <out>\\diag_o2o.md (+ diag_variants.csv, diag_layers.csv). Default out = runs\\<RUN_TAG>\\results\\diag_o2o.
Image score = max over the head's output (same as eval_image_level.py). Only inference, GPU ~10–25 min.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def log(m=""):
    print(m, flush=True)


def qconvs(module):
    import brevitas.nn as qnn
    return [(n, m) for n, m in module.named_modules() if isinstance(m, qnn.QuantConv2d)]


def head_of(model):
    import o2o_qat
    hs = o2o_qat.detect_heads(model)
    if not hs:
        raise SystemExit("模型沒有 one2one 分支")
    return hs[0]


def set_quant(module, act=None, weight=None):
    """Turn Brevitas input (activation) / weight quantization on (True) or off (False) for every QuantConv2d inside."""
    n = 0
    for _, m in qconvs(module):
        if act is not None:
            m.input_quant.disable_quant = not act
        if weight is not None:
            m.weight_quant.disable_quant = not weight
        n += 1
    return n


def per_channel_copy(module):
    """Replace every QuantConv2d inside by the same layer with PER-CHANNEL INT8 weights (input quant scale kept)."""
    import brevitas.nn as qnn
    from brevitas.quant import Int8ActPerTensorFloat, Int8WeightPerChannelFloat
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, qnn.QuantConv2d):
            q = qnn.QuantConv2d(child.in_channels, child.out_channels, child.kernel_size, stride=child.stride,
                                padding=child.padding, dilation=child.dilation, groups=child.groups,
                                bias=child.bias is not None, weight_quant=Int8WeightPerChannelFloat, weight_bit_width=8,
                                input_quant=Int8ActPerTensorFloat, input_bit_width=8, return_quant_tensor=False)
            sd = {k: v for k, v in child.state_dict().items() if not k.startswith("weight_quant")}
            missing, unexpected = q.load_state_dict(sd, strict=False)
            if unexpected or any(not k.startswith("weight_quant") for k in missing):
                raise RuntimeError(f"per-channel copy failed: missing={missing} unexpected={unexpected}")
            q.to(child.weight.device).eval()
            setattr(module, name, q)
            n += 1
        else:
            n += per_channel_copy(child)
    return n


def sample_rows(ctx, split, max_images, seed):
    import csv as _csv
    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in _csv.DictReader(f) if r["split"] == split]
    if max_images and len(rows) > max_images:
        pos = [r for r in rows if int(r["polyp_boxes"]) > 0]
        oth = [r for r in rows if int(r["polyp_boxes"]) == 0]
        rng = random.Random(seed)
        rng.shuffle(pos)
        rng.shuffle(oth)
        k = min(len(pos), max_images // 2)
        rows = pos[:k] + oth[:max_images - k]
    return rows


def infer(ctx, model, rows, batch, hooks=None):
    import cv2
    import torch
    import eval_image_level as E
    from qat_utils import letterbox
    dev = ctx.torch_device()
    model.to(dev).eval()
    out = np.zeros((len(rows), 2), np.float32)
    for s in range(0, len(rows), batch):
        imgs = [letterbox(cv2.imdecode(np.fromfile(str(ctx.dataset / r["image"]), np.uint8), cv2.IMREAD_COLOR), ctx.imgsz)
                for r in rows[s:s + batch]]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).permute(0, 3, 1, 2).float().div_(255).to(dev)
        with torch.no_grad():
            out[s:s + len(imgs)] = E.class_scores(model(x))
    return out


def layer_stats(ctx, model, rows, batch, n_batches=8):
    """Per head QuantConv2d: weight quant rel. error, input range vs INT8 range, clipped fraction, act quant error."""
    import torch
    h = head_of(model)
    named = {}
    for br, mods in (("o2m", (h.cv2, h.cv3)), ("o2o", (h.one2one_cv2, h.one2one_cv3))):
        for part, mod in zip(("box", "cls"), mods):
            for n, m in qconvs(mod):
                named[m] = (br, f"{part}.{n}")
    scales = {m: float(m.input_quant.scale()) for m in named}
    acc = {m: {"absmax": 0.0, "clip": 0, "n": 0, "err": 0.0, "nrm": 0.0} for m in named}

    def mk(m):
        def hook(mod, inp):
            x = inp[0].detach().float()
            s = scales[mod]
            q = torch.clamp(torch.round(x / s), -128, 127) * s
            a = acc[m]
            a["absmax"] = max(a["absmax"], float(x.abs().max()))
            a["clip"] += int((x.abs() > 127.5 * s).sum())
            a["n"] += x.numel()
            a["err"] += float(((q - x) ** 2).sum())
            a["nrm"] += float((x ** 2).sum())
        return hook

    set_quant(h, act=False)  # read the float input of every head layer (scales stay as calibrated)
    hs = [m.register_forward_pre_hook(mk(m)) for m in named]
    try:
        infer(ctx, model, rows[: n_batches * batch], batch)
    finally:
        for x in hs:
            x.remove()
        set_quant(h, act=True)
    res = []
    for m, (br, n) in named.items():
        with torch.no_grad():
            w = m.weight.detach().float()
            wq = m.quant_weight().value.detach().float() if hasattr(m.quant_weight(), "value") else m.quant_weight()
            werr = float(((wq - w) ** 2).sum() / max((w ** 2).sum(), 1e-12)) ** 0.5
            # how unequal the output channels are: max |w| of the largest channel / median channel
            ch = w.abs().flatten(1).amax(1)
            ratio = float(ch.max() / max(ch.median(), 1e-12))
        a = acc[m]
        res.append({"branch": br, "layer": n, "groups": m.groups, "w_rel_err": werr, "w_ch_max_over_median": ratio,
                    "act_scale": scales[m], "act_absmax": a["absmax"],
                    "act_int8_range": 127.5 * scales[m],
                    "act_clipped_frac": a["clip"] / max(a["n"], 1),
                    "act_rel_err": (a["err"] / max(a["nrm"], 1e-12)) ** 0.5})
    return res


def metrics(y_p, y_b, sc, ref=None):
    import eval_image_level as E
    d = {"polyp_AP": E.average_precision(y_p, sc[:, 1]), "polyp_AUROC": E.auroc(y_p, sc[:, 1]),
         "bleeding_AP": E.average_precision(y_b, sc[:, 0]) if y_b.any() else float("nan"),
         "polyp_pos_median": float(np.median(sc[y_p, 1])) if y_p.any() else float("nan"),
         "polyp_pos_lt0.05": float((sc[y_p, 1] < 0.05).mean()) if y_p.any() else float("nan")}
    if ref is not None and y_p.any():
        d["collapsed_vs_fp32"] = float(((ref[y_p, 1] >= 0.5) & (sc[y_p, 1] < 0.1)).mean())
    return d


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-images", type=int, default=3000, help="0 = 整個 split；預設息肉陽性一半、其他一半")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--quick", action="store_true", help="只跑主要幾組（雲端測試用）")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    os.chdir(HERE)
    import torch
    from ultralytics import YOLO
    import pipeline as P
    import o2o_qat
    import eval_image_level as E
    ctx = P.Ctx(a.env)
    out = Path(a.out) if a.out else ctx.results / "diag_o2o"
    out = out if out.is_absolute() else HERE / out
    out.mkdir(parents=True, exist_ok=True)
    rows = sample_rows(ctx, a.split, a.max_images, a.seed)
    y_p = np.array([int(r["polyp_boxes"]) > 0 for r in rows])
    y_b = np.array([int(r["bleeding_boxes"]) > 0 for r in rows])
    log(f"== {ctx.c['RUN_TAG']}：{a.split} {len(rows)} 張（息肉陽性 {int(y_p.sum())}、出血陽性 {int(y_b.sum())}）")

    deploy = ctx.runs / "int8_deploy" / "weights" / "best.pt"
    if not deploy.exists():
        raise SystemExit(f"找不到 {deploy}")
    variants = []  # (name, description, builder)

    def fp32(head):
        def b():
            m = YOLO(str(ctx.ckpt("fp32_relu"))).model.float()
            o2o_qat.set_head(m, head)
            return m
        return b

    def dep(head, edit=None):
        def b():
            _, m = P.build_deploy(ctx, deploy)
            o2o_qat.set_head(m, head)
            if edit:
                edit(head_of(m))
            return m
        return b

    def qat_unfolded(head):
        def b():
            from qat_utils import load_quant_state
            y, m, _ = P.build_quant(ctx, fold_first=False)
            load_quant_state(m, ctx.ckpt("int8_qat"), ctx.torch_device())
            m.eval()
            o2o_qat.set_head(m, head)
            return m
        return b

    variants += [("fp32_o2m", "FP32 one2many", fp32("one2many")),
                 ("fp32_o2o", "FP32 one2one", fp32("one2one")),
                 ("int8_o2m", "INT8 deploy one2many", dep("one2many")),
                 ("int8_o2o", "INT8 deploy one2one（目前的部署）", dep("one2one"))]
    if ctx.ckpt("int8_qat").exists() and ctx.mode == "qat_then_fold":
        variants.append(("int8_qat_unfolded_o2o", "INT8 QAT（BN 未 fold）one2one → 看 fold 是否造成", qat_unfolded("one2one")))
    variants += [
        ("o2o_head_float", "INT8，只有 one2one 整個 head（box+cls）不量化",
         dep("one2one", lambda h: (set_quant(h.one2one_cv2, False, False), set_quant(h.one2one_cv3, False, False)))),
        ("o2o_cls_float", "INT8，只有 one2one cls head（cv3）不量化",
         dep("one2one", lambda h: set_quant(h.one2one_cv3, False, False))),
        ("o2o_cls_act_float", "INT8，one2one cls head 只關掉『輸入激活』量化（權重仍 INT8）",
         dep("one2one", lambda h: set_quant(h.one2one_cv3, act=False))),
        ("o2o_cls_w_float", "INT8，one2one cls head 只關掉『權重』量化（激活仍 INT8）",
         dep("one2one", lambda h: set_quant(h.one2one_cv3, weight=False))),
        ("o2o_head_per_channel", "INT8，one2one head 權重改 per-channel（激活 scale 不變；FPGA 需每通道倍率）",
         dep("one2one", lambda h: (per_channel_copy(h.one2one_cv2), per_channel_copy(h.one2one_cv3)))),
    ]
    if not a.quick:
        variants += [("o2o_box_float", "INT8，只有 one2one box head（cv2）不量化",
                      dep("one2one", lambda h: set_quant(h.one2one_cv2, False, False)))]
        for d in range(3):
            variants.append((f"o2o_cls_depth{d}_float", f"INT8，one2one cls head 第 {d} 段（三個尺度一起）不量化",
                             dep("one2one", lambda h, d=d: [set_quant(seq[d], False, False) for seq in h.one2one_cv3])))
        for lv in range(3):
            variants.append((f"o2o_cls_P{lv + 3}_float", f"INT8，one2one cls head 只有 P{lv + 3} 尺度不量化",
                             dep("one2one", lambda h, lv=lv: set_quant(h.one2one_cv3[lv], False, False))))
        variants.append(("o2m_cls_into_o2o", "對照：one2one cls head 換成 one2many 的（含量化 scale）；應≈int8_o2m，確認 NMS-free 輸出路徑本身沒問題",
                         dep("one2one", lambda h: h.one2one_cv3.load_state_dict(h.cv3.state_dict()))))

    res, ref = [], None
    for name, desc, build in variants:
        log(f"  {name}：{desc}")
        m = build()
        sc = infer(ctx, m, rows, a.batch)
        if name == "fp32_o2o":
            ref = sc
        d = {"variant": name, "description": desc, **metrics(y_p, y_b, sc, ref)}
        res.append(d)
        log("    " + "  ".join(f"{k}={v:.3f}" for k, v in d.items() if isinstance(v, float)))
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log("  逐層統計（INT8 deploy）")
    _, m = P.build_deploy(ctx, deploy)
    o2o_qat.set_head(m, "one2one")
    layers = layer_stats(ctx, m, rows, a.batch)

    for fn, data in (("diag_variants.csv", res), ("diag_layers.csv", layers)):
        with open(out / fn, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for d in data for k in d)))
            w.writeheader()
            w.writerows(data)

    f3 = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    L = [f"# one2one 量化診斷（{ctx.c['RUN_TAG']}，{a.split} {len(rows)} 張，息肉陽性 {int(y_p.sum())}）", "",
         "影像分數 = 該 head 輸出的最大信心值。除了寫明「不量化」的部分，其餘都是 INT8 部署模型（BN 已 fold）。",
         "collapsed = FP32 one2one ≥ 0.5 但這個版本 < 0.1 的息肉陽性影像比例。", "",
         "| 版本 | 說明 | 息肉 AP | 息肉 AUROC | 出血 AP | 息肉陽性分數中位數 | 陽性 <0.05 | collapsed |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for d in res:
        L.append(f"| {d['variant']} | {d['description']} | {f3(d['polyp_AP'])} | {f3(d['polyp_AUROC'])} | "
                 f"{f3(d['bleeding_AP'])} | {f3(d['polyp_pos_median'])} | {f3(d['polyp_pos_lt0.05'])} | "
                 f"{f3(d.get('collapsed_vs_fp32'))} |")
    L += ["", "## 逐層：權重量化誤差與激活截斷（one2many vs one2one）", "",
          "w_rel_err = ‖Q(w)−w‖/‖w‖（per-tensor INT8）；ch_max/med = 最大通道 |w| / 通道中位數（越大越不適合 per-tensor）；"
          "clipped = 輸入超出 INT8 範圍的比例；act_err = 激活量化相對誤差。", "",
          "| layer | groups | o2m w_err | o2o w_err | o2m ch_max/med | o2o ch_max/med | o2m clipped | o2o clipped | o2m act_err | o2o act_err |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by = {(r["branch"], r["layer"]): r for r in layers}
    for (br, n), r in by.items():
        if br != "o2m":
            continue
        o = by.get(("o2o", n))
        if o is None:
            continue
        L.append(f"| {n} | {r['groups']} | {r['w_rel_err']:.4f} | {o['w_rel_err']:.4f} | {r['w_ch_max_over_median']:.1f} | "
                 f"{o['w_ch_max_over_median']:.1f} | {r['act_clipped_frac']:.2e} | {o['act_clipped_frac']:.2e} | "
                 f"{r['act_rel_err']:.4f} | {o['act_rel_err']:.4f} |")
    (out / "diag_o2o.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"\n寫入 {out / 'diag_o2o.md'}")


if __name__ == "__main__":
    main()
