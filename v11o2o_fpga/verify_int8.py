# -*- coding: utf-8 -*-
"""驗證 Brevitas 部署模型真的是 INT8，並做 FP32 vs INT8 的大小／速度／準確度比較（全部用 CPU，不佔 GPU）。

放在 pipeline.py 同一個資料夾執行：
    python verify_int8.py --env pipeline_v10b.env
輸出：runs\\<RUN_TAG>\\results\\int8_verify\\
    report.md               論文可直接引用的摘要（四個證明 + 大小表 + 速度表 + 準確度表）
    layers.csv              每一層 QuantConv2d 的 bit 寬、整數範圍、scale、整數重算誤差
    fp32_folded.onnx        FP32 ReLU（BN fold 後）同一張圖的 ONNX，用來和 INT8 ONNX 比大小與速度
    int8_weights_packed.npz 真正以 int8 儲存的權重（+ int32 bias + scale），代表 FPGA 上要放的權重量
    verify.json             所有數字

四個證明：
  1. 結構：每一個 Conv 都換成 QuantConv2d，weight 與 input 量化器都是 8-bit（沒有漏掉的 float Conv2d）。
  2. 權重：quant_weight() 除以 scale 後全部是整數，且落在 [-128, 127]；每層不同值 ≤ 256 個。
  3. 激活：一張真實影像推論時，每層輸入經量化後除以 scale 也全是整數且在 8-bit 範圍內。
  4. 純整數重算：用 int8 輸入 × int8 權重（int32 累加）× scale + bias 重算每一層，和 Brevitas 輸出一致
     → 這一層在 FPGA 上可以只用整數乘加完成。
  另外檢查 INT8 ONNX：每個 Conv 的兩個輸入都來自 DequantizeLinear（QDQ），權重是 int8。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def mb(n):
    return n / 1024 / 1024


def fsize(p):
    p = Path(p)
    return p.stat().st_size if p.exists() else None


def qt_parts(q):
    """Brevitas QuantTensor (or old tuple form) -> (value, scale, zero_point, bit_width)."""
    if hasattr(q, "scale") and hasattr(q, "value"):
        return q.value, q.scale, q.zero_point, q.bit_width
    if isinstance(q, tuple) and len(q) >= 4:
        return q[0], q[1], q[2], q[3]
    return None


def fold_weight_quantize(src, dst):
    """INT8 QCDQ ONNX 的權重是 float 常數 → QuantizeLinear → Clip → DequantizeLinear。
    把前兩步預先算掉，權重直接以 int8 常數存（DequantizeLinear 保留），得到真正 int8 權重的 ONNX。"""
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}

    def arr(name):
        if name in inits:
            return nh.to_array(inits[name])
        if name in consts:
            return nh.to_array(consts[name].attribute[0].t)
        return None

    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    drop, new_inits, folded = set(), [], 0
    for n in g.node:
        if n.op_type != "QuantizeLinear":
            continue
        w, sc = arr(n.input[0]), arr(n.input[1])
        zp = arr(n.input[2]) if len(n.input) > 2 else np.zeros((), np.uint8)
        if w is None or sc is None or zp is None or w.dtype.kind != "f":
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
        if sc.ndim == 1 and sc.size > 1:
            shp = [1] * w.ndim
            shp[axis] = -1
            sc, zpb = sc.reshape(shp), zp.reshape(shp)
        else:
            zpb = zp
        info = np.iinfo(zp.dtype)
        q = np.clip(np.rint(w / sc) + zpb.astype(np.int32), info.min, info.max).astype(zp.dtype)
        out, nodes = n.output[0], [n]
        nxt = users.get(out, [])
        if len(nxt) == 1 and nxt[0].op_type == "Clip":
            c = nxt[0]
            lo = arr(c.input[1]) if len(c.input) > 1 and c.input[1] else None
            hi = arr(c.input[2]) if len(c.input) > 2 and c.input[2] else None
            if (len(c.input) > 1 and c.input[1] and lo is None) or (len(c.input) > 2 and c.input[2] and hi is None):
                continue
            q = np.clip(q, lo if lo is not None else info.min, hi if hi is not None else info.max).astype(zp.dtype)
            out, nodes = c.output[0], [n, c]
        new_inits.append(nh.from_array(q, out))
        drop.update(id(x) for x in nodes)
        folded += 1
    keep = [n for n in g.node if id(n) not in drop]
    del g.node[:]
    g.node.extend(keep)
    g.initializer.extend(new_inits)
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    alive = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(alive)
    names = {i.name for i in g.initializer}
    real_inputs = [i for i in g.input if i.name not in names and i.name in used]
    del g.input[:]
    g.input.extend(real_inputs)
    for n in g.node:  # 新版 torch 匯出器會在每個節點附上原始碼位置，佔很多空間
        n.doc_string = ""
        if hasattr(n, "metadata_props"):
            del n.metadata_props[:]
    onnx.save(m, str(dst))
    return folded


def onnx_weight_bytes(path):
    """ONNX 內所有常數（initializer + Constant 節點）的 bytes，依 dtype 分。"""
    import onnx
    from onnx import numpy_helper as nh
    from collections import Counter
    g = onnx.load(str(path)).graph
    c = Counter()
    for t in list(g.initializer) + [n.attribute[0].t for n in g.node if n.op_type == "Constant" and n.attribute and n.attribute[0].t.dims]:
        a = nh.to_array(t)
        c[str(a.dtype)] += a.nbytes
    return dict(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--image", default="", help="用來檢查激活的影像（預設：校正清單第一張）")
    ap.add_argument("--runs", type=int, default=30, help="ONNX Runtime 計時次數")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime 執行緒數，0 = 自動")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--head", choices=["one2many", "one2one"], default="one2many",
                    help="one2one = 只保留 NMS-free 的 one2one 分支（one2many 的卷積整個拿掉），自己匯出 INT8 ONNX，"
                         "結果寫到 results\\int8_verify_o2o\\；之後 export_fpga.py --onnx 指到那裡的 int8_weights_int8.onnx")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    import cv2
    import numpy as np
    import onnx
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import brevitas
    import brevitas.nn as qnn
    os.chdir(HERE)
    import pipeline as P
    from qat_utils import fold_batchnorms, letterbox

    ctx = P.Ctx(a.env)
    ctx.c["DEVICE"] = "cpu"  # 全程 CPU
    ctx.device = "cpu"
    deploy_pt = ctx.runs / "int8_deploy" / "weights" / "best.pt"
    fp32_pt = ctx.ckpt("fp32_relu")
    for p in (deploy_pt, fp32_pt):
        if not p.exists():
            raise SystemExit(f"找不到 {p}")
    o2o = a.head == "one2one"
    out = ctx.results / ("int8_verify_o2o" if o2o else "int8_verify")
    out.mkdir(parents=True, exist_ok=True)
    R = {"run": ctx.c["RUN_TAG"], "imgsz": ctx.imgsz, "brevitas": brevitas.__version__, "torch": torch.__version__,
         "head": a.head}

    # ---------------------------------------------------------------- 模型
    y, model = P.build_deploy(ctx, deploy_pt)
    model.to("cpu").eval()
    if o2o:  # v11o2o: deployment graph = backbone + neck + one2one head only
        import copy as _copy
        import o2o_qat
        ref_e2e = _copy.deepcopy(model)
        o2o_qat.set_head(ref_e2e, "one2one")
        o2o_qat.make_o2o_only(model)
    qconvs = [(n, m) for n, m in model.named_modules() if isinstance(m, qnn.QuantConv2d)]
    float_convs = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and not isinstance(m, qnn.QuantConv2d)]
    bns = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    acts = Counter(type(m).__name__ for m in model.modules() if isinstance(m, (nn.ReLU, nn.SiLU, nn.Sigmoid, nn.Hardswish)))

    # ---------------------------------------------------------------- 影像
    img_path = a.image
    if not img_path:
        try:
            img_path = P.calib_images(ctx)[0]
        except Exception:
            img_path = ""
    bgr = cv2.imread(img_path) if img_path else None
    if bgr is None:
        print("[注意] 讀不到影像，改用隨機雜訊檢查激活")
        x = torch.rand(1, 3, ctx.imgsz, ctx.imgsz)
        img_path = "(random)"
    else:
        x = torch.from_numpy(np.ascontiguousarray(letterbox(bgr, ctx.imgsz))).permute(2, 0, 1)[None].float() / 255
    R["activation_image"] = str(img_path)
    if o2o:  # same image scores as the end2end (top-k) output that eval_image_level.py --head one2one uses
        with torch.no_grad():
            e = ref_e2e(x)
            e = (e[0] if isinstance(e, (list, tuple)) else e)[0]
            o = model(x)
            o = (o[0] if isinstance(o, (list, tuple)) else o)[0]
        nc = o.shape[0] - 4
        s_e2e = [float(e[e[:, 5].round() == c, 4].max()) if (e[:, 5].round() == c).any() else 0.0 for c in range(nc)]
        s_o2o = [float(o[4 + c].max()) for c in range(nc)]
        R["o2o_only_vs_end2end_image_scores"] = {"end2end_topk": s_e2e, "o2o_only_max": s_o2o,
                                                 "max_abs_diff": max(abs(u - v) for u, v in zip(s_e2e, s_o2o)),
                                                 "output_shape": list(o.shape)}
        print(f"  one2one-only 輸出 {tuple(o.shape)}；影像分數 vs end2end top-k：{s_o2o} vs {s_e2e}")
        del ref_e2e

    # ---------------------------------------------------------------- 逐層檢查（hook）
    rows, cap = [], {}

    def make_hooks(name, m):
        def pre(mod, inp):
            cap[name] = {"x": inp[0].detach().clone()}

        def post(mod, inp, outp):
            cap[name]["y"] = (outp.value if hasattr(outp, "value") else outp).detach().clone()  # clone: later in-place ops
        return m.register_forward_pre_hook(pre), m.register_forward_hook(post)

    hooks = []
    for n, m in qconvs:
        hooks += make_hooks(n, m)
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()

    all_ok = True
    w_int8_bytes = bias_int32_bytes = scale_bytes = 0
    packed = {}
    with torch.no_grad():
        for n, m in qconvs:
            r = {"layer": n, "in_ch": m.in_channels, "out_ch": m.out_channels, "k": m.kernel_size[0],
                 "groups": m.groups}
            # --- 權重
            qw = m.quant_weight()
            wv, ws, wz, wb = qt_parts(qw)
            wint = wv / ws
            r["w_bits"] = int(wb)
            r["w_int_err"] = float((wint - wint.round()).abs().max())
            wint = wint.round()
            r["w_min"], r["w_max"] = int(wint.min()), int(wint.max())
            r["w_unique"] = int(wint.unique().numel())
            r["w_zero_point"] = float(wz.abs().max())
            r["w_scale"] = float(ws.flatten()[0]) if ws.numel() == 1 else f"per-channel({ws.numel()})"
            # --- 激活（輸入）
            c = cap.get(n)
            if c is None:
                r["note"] = "此層在推論時沒有被呼叫（例如訓練用分支）"
                rows.append(r)
                continue
            iq = qt_parts(m.input_quant(c["x"]))
            if iq is None:
                r["note"] = "input_quant 未回傳量化張量"
                all_ok = False
                rows.append(r)
                continue
            av, as_, az, ab = iq
            aint = (av / as_) + az
            r["a_bits"] = int(ab)
            r["a_int_err"] = float((aint - aint.round()).abs().max())
            aint = aint.round()
            r["a_min"], r["a_max"] = int(aint.min()), int(aint.max())
            r["a_scale"] = float(as_.flatten()[0])
            # --- 純整數重算：int8 × int8 → int32 累加，最後才乘 scale
            acc = F.conv2d((aint - az).double(), wint.double(), None, m.stride, m.padding, m.dilation, m.groups)
            r["acc_absmax"] = float(acc.abs().max())
            r["acc_fits_int32"] = bool(acc.abs().max() < 2 ** 31)
            yint = acc * (as_.double() * ws.double()).reshape(1, -1, 1, 1) if ws.numel() > 1 else acc * float(as_) * float(ws)
            b = m.bias.double() if m.bias is not None else None
            if b is not None:
                yint = yint + b.reshape(1, -1, 1, 1)
                bq = (b / (float(as_) * float(ws))).round()  # FPGA 常見做法：bias 量化成 int32（scale = sa×sw）
                r["bias_int32_max"] = float(bq.abs().max())
                r["bias_int32_rel_err"] = float(((bq * float(as_) * float(ws) - b).abs().max() / (b.abs().max() + 1e-12)))
            ref = c["y"].double()
            r["int_recompute_max_abs_diff"] = float((yint - ref).abs().max())
            r["out_absmax"] = float(ref.abs().max())
            ok = (r["w_bits"] == 8 and r["a_bits"] == 8 and r["w_int_err"] < 1e-3 and r["a_int_err"] < 1e-3
                  and -128 <= r["w_min"] and r["w_max"] <= 127 and -128 <= r["a_min"] and r["a_max"] <= 255
                  and r["w_unique"] <= 256 and r["int_recompute_max_abs_diff"] <= 1e-3 * max(1.0, r["out_absmax"]))
            r["ok"] = ok
            all_ok &= ok
            rows.append(r)
            # --- 打包成真正的 int8 權重
            key = n.replace(".", "_")
            packed[key + "_w"] = wint.to(torch.int8).numpy()
            packed[key + "_ws"] = ws.float().numpy()
            packed[key + "_as"] = as_.float().reshape(-1).numpy()
            w_int8_bytes += wint.numel()
            scale_bytes += 4 * (ws.numel() + as_.numel())
            if b is not None:
                packed[key + "_b"] = (b / (float(as_) * float(ws))).round().to(torch.int32).numpy()
                bias_int32_bytes += 4 * b.numel()

    keys = list(rows[0].keys()) if rows else []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out / "layers.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "int8_weights_packed.npz", **packed)

    checked = [r for r in rows if "ok" in r]
    R["structure"] = {"quant_conv2d": len(qconvs), "plain_float_conv2d_left": len(float_convs),
                      "batchnorm_left": len(bns), "activations": dict(acts),
                      "weight_bits": sorted({r["w_bits"] for r in rows}),
                      "act_bits": sorted({r["a_bits"] for r in checked})}
    R["weights"] = {"all_integer": all(r["w_int_err"] < 1e-3 for r in rows),
                    "int_range": [min(r["w_min"] for r in rows), max(r["w_max"] for r in rows)],
                    "max_unique_values_per_layer": max(r["w_unique"] for r in rows)}
    R["activations"] = {"layers_checked": len(checked), "all_integer": all(r["a_int_err"] < 1e-3 for r in checked),
                        "int_range": [min(r["a_min"] for r in checked), max(r["a_max"] for r in checked)]}
    R["integer_recompute"] = {"layers_ok": sum(r["ok"] for r in checked), "layers_checked": len(checked),
                              "max_abs_diff": max(r["int_recompute_max_abs_diff"] for r in checked),
                              "max_int32_accumulator": max(r["acc_absmax"] for r in checked),
                              "max_bias_int32_rel_err": max((r.get("bias_int32_rel_err", 0) for r in checked))}
    R["all_layers_pass"] = bool(all_ok and not float_convs and not bns)

    # ---------------------------------------------------------------- 參數量與理論大小
    from ultralytics import YOLO
    fy = YOLO(str(fp32_pt))
    fmodel = fy.model.float().to("cpu").eval()
    fold_batchnorms(fmodel)
    if o2o:
        o2o_qat.make_o2o_only(fmodel)
    n_params_fp32 = sum(p.numel() for p in fmodel.parameters())
    conv_w = sum(m.weight.numel() for m in fmodel.modules() if isinstance(m, nn.Conv2d))
    conv_b = sum(m.bias.numel() for m in fmodel.modules() if isinstance(m, nn.Conv2d) and m.bias is not None)
    other = n_params_fp32 - conv_w - conv_b
    int8_theory = conv_w * 1 + conv_b * 4 + scale_bytes + other * 4
    R["size"] = {
        "params_after_bn_fold": n_params_fp32, "conv_weight_params": conv_w, "conv_bias_params": conv_b,
        "other_params": other,
        "fp32_theory_bytes": n_params_fp32 * 4, "int8_theory_bytes": int8_theory,
        "int8_breakdown_bytes": {"weights_int8": w_int8_bytes, "bias_int32": bias_int32_bytes,
                                 "scales_fp32": scale_bytes, "other_fp32": other * 4},
        "compression_ratio": n_params_fp32 * 4 / int8_theory,
        "file_fp32_relu_best_pt": fsize(fp32_pt), "file_int8_deploy_best_pt": fsize(deploy_pt),
        "file_int8_weights_packed_npz": fsize(out / "int8_weights_packed.npz"),
    }

    # ---------------------------------------------------------------- ONNX
    int8_onnx = ctx.runs / "int8_deploy" / "artifacts" / "post_qat_folded" / "yolo26n_brevitas_w8a8_qcdq_post_qat_folded.onnx"
    fp32_onnx = out / "fp32_folded.onnx"
    if o2o:  # the pipeline's ONNX holds the one2many graph -> export the one2one-only INT8 graph here
        from types import SimpleNamespace
        from brevitas.export import export_onnx_qcdq
        import brevitas.export.onnx.manager as mgr
        mgr.onnx = onnx
        if getattr(mgr, "opt", None) is None:
            mgr.opt = SimpleNamespace(optimize=lambda graph, _passes: graph)
        int8_onnx = out / "yolo26n_brevitas_w8a8_qcdq_o2o.onnx"
        export_onnx_qcdq(model, args=torch.zeros(1, 3, ctx.imgsz, ctx.imgsz), export_path=str(int8_onnx), opset_version=13)
        onnx.checker.check_model(str(int8_onnx))
    ex = torch.zeros(1, 3, ctx.imgsz, ctx.imgsz)
    try:
        if not fp32_onnx.exists():
            torch.onnx.export(fmodel, ex, str(fp32_onnx), opset_version=13, input_names=["images"], dynamo=False)
    except TypeError:
        torch.onnx.export(fmodel, ex, str(fp32_onnx), opset_version=13, input_names=["images"])
    except Exception as e:
        print(f"[注意] FP32 ONNX 匯出失敗：{e}")
    R["size"]["file_fp32_onnx"] = fsize(fp32_onnx)
    R["size"]["file_int8_qcdq_onnx"] = fsize(int8_onnx)

    if int8_onnx.exists():
        g = onnx.load(str(int8_onnx)).graph
        inits = {i.name: i for i in g.initializer}
        prod = {o: nd for nd in g.node for o in nd.output}
        consts = {nd.output[0]: nd for nd in g.node if nd.op_type == "Constant"}
        ops = Counter(nd.op_type for nd in g.node)

        def src(name, skip=("Clip", "Identity", "Cast", "Reshape")):
            nd = prod.get(name)
            while nd is not None and nd.op_type in skip:
                nd = prod.get(nd.input[0])
            return nd

        def int8_source(dq):
            """DequantizeLinear 的輸入是不是 int8 常數（或 QuantizeLinear 的輸出）。"""
            t = dq.input[0]
            nd = src(t)
            if nd is not None and nd.op_type == "QuantizeLinear":
                return "QuantizeLinear"
            init = inits.get(t) or (consts[t].attribute[0].t if t in consts else None)
            if init is not None:
                return onnx.TensorProto.DataType.Name(init.data_type)
            return nd.op_type if nd is not None else "?"

        conv_rows = []
        for nd in g.node:
            if nd.op_type != "Conv":
                continue
            xin, win = src(nd.input[0]), src(nd.input[1])
            conv_rows.append({"x_from_dq": bool(xin is not None and xin.op_type == "DequantizeLinear"),
                              "w_from_dq": bool(win is not None and win.op_type == "DequantizeLinear"),
                              "w_src": int8_source(win) if win is not None and win.op_type == "DequantizeLinear" else "-"})
        zp_types = Counter()
        for nd in g.node:
            if nd.op_type in ("QuantizeLinear", "DequantizeLinear") and len(nd.input) > 2:
                zp = nd.input[2]
                t = inits.get(zp) or (consts[zp].attribute[0].t if zp in consts else None)
                if t is not None:
                    zp_types[onnx.TensorProto.DataType.Name(t.data_type)] += 1
        init_bytes = Counter()
        for i in g.initializer:
            arr = onnx.numpy_helper.to_array(i)
            init_bytes[str(arr.dtype)] += arr.nbytes
        R["onnx_int8"] = {"ops": dict(ops), "conv": len(conv_rows),
                          "conv_x_from_dequantize": sum(r["x_from_dq"] for r in conv_rows),
                          "conv_w_from_dequantize": sum(r["w_from_dq"] for r in conv_rows),
                          "conv_weight_source_types": dict(Counter(r["w_src"] for r in conv_rows)),
                          "zero_point_dtypes": dict(zp_types), "initializer_bytes_by_dtype": dict(init_bytes),
                          "non_conv_float_ops": {k: v for k, v in ops.items() if k not in (
                              "Conv", "QuantizeLinear", "DequantizeLinear", "Clip", "Constant", "Identity")}}
        int8w_onnx = out / "int8_weights_int8.onnx"
        try:
            R["onnx_int8"]["weight_quantize_folded"] = fold_weight_quantize(int8_onnx, int8w_onnx)
            R["size"]["file_int8_onnx_int8_weights"] = fsize(int8w_onnx)
            R["size"]["onnx_const_bytes"] = {"fp32": onnx_weight_bytes(fp32_onnx) if fp32_onnx.exists() else None,
                                             "int8_qcdq": onnx_weight_bytes(int8_onnx),
                                             "int8_int8w": onnx_weight_bytes(int8w_onnx)}
        except Exception as e:
            print(f"[注意] 權重 int8 化 ONNX 失敗：{e}")
    else:
        print(f"[注意] 找不到 INT8 ONNX：{int8_onnx}（先跑 pipeline export）")

    # ---------------------------------------------------------------- 速度（ONNX Runtime CPU）
    if not a.skip_speed and fp32_onnx.exists() and int8_onnx.exists():
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if a.threads:
            so.intra_op_num_threads = a.threads
        xin = x.numpy().astype(np.float32)
        sp, outs = {}, {}
        cands = [("fp32", fp32_onnx), ("int8_qdq", int8_onnx), ("int8_qdq_int8w", out / "int8_weights_int8.onnx")]
        for name, path in cands:
            if not Path(path).exists():
                continue
            s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            feed = {s.get_inputs()[0].name: xin}
            outs[name] = s.run(None, feed)[0]
            for _ in range(5):
                s.run(None, feed)
            ts = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                s.run(None, feed)
                ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            sp[name] = {"median_ms": ts[len(ts) // 2], "p90_ms": ts[int(len(ts) * 0.9) - 1], "runs": a.runs}
            print(f"  ORT CPU {name:9s} median {sp[name]['median_ms']:.1f} ms")
        sp["threads"] = a.threads or "auto"
        if "int8_qdq_int8w" in outs:  # int8 權重版必須和原 INT8 ONNX 輸出一樣
            sp["int8w_vs_qdq_max_abs_diff"] = float(np.abs(outs["int8_qdq_int8w"] - outs["int8_qdq"]).max())
        sp["fp32_vs_int8_max_abs_diff"] = float(np.abs(outs["fp32"] - outs["int8_qdq"]).max())
        R["speed_onnxruntime_cpu"] = sp

    # ---------------------------------------------------------------- 準確度（重用已有結果，不重跑）
    acc = {}
    ev = ctx.results / "eval_all.csv"
    if ev.exists():
        with open(ev, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                want = ("fp32_relu_o2o", "int8_deploy_folded_o2o") if o2o else ("fp32_relu", "int8_deploy_folded")
                if r["model"] in want:
                    acc.setdefault(r["eval_set"], {})[r["model"].replace("_o2o", "")] = {
                        k: r.get(k, "") for k in ("map50", "map50_95", "bleeding_ap50", "polyp_ap50", "precision", "recall")}
    R["accuracy_box_level"] = acc
    il = ctx.results / ("image_level_o2o" if o2o else "image_level") / "summary.md"
    R["image_level_summary"] = str(il) if il.exists() else None

    (out / "verify.json").write_text(json.dumps(R, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_report(out, R)
    print(f"\n結論：{'全部通過，部署模型的每個 Conv 都是 W8A8 整數運算' if R['all_layers_pass'] else '有未通過的層，請看 layers.csv 的 ok 欄'}")
    print(f"報告：{out / 'report.md'}")


def write_report(out, R):
    s, z = R["structure"], R["size"]
    L = [f"# INT8 驗證與 FP32 比較：{R['run']}（imgsz {R['imgsz']}，Brevitas {R['brevitas']}）", "",
         f"**結論：{'通過' if R['all_layers_pass'] else '未通過'}**", "",
         *([f"**偵測頭：one2one（NMS-free）only**。one2many 的卷積已從圖中拿掉；輸出 {R['o2o_only_vs_end2end_image_scores']['output_shape']} = "
            "4 個框座標（xywh，輸入像素）＋各類 sigmoid 分數，圖中沒有 TopK／NMS。影像分數＝各類對所有 anchor 取最大值；"
            f"和 end2end top-k 輸出的差：{R['o2o_only_vs_end2end_image_scores']['max_abs_diff']:.2e}", ""]
           if R.get("head") == "one2one" and R.get("o2o_only_vs_end2end_image_scores") else []),
         "## 1. 是不是真的 INT8", "", "| 檢查 | 結果 |", "|---|---|",
         f"| QuantConv2d 層數 / 殘留 float Conv2d / 殘留 BN | {s['quant_conv2d']} / {s['plain_float_conv2d_left']} / {s['batchnorm_left']} |",
         f"| 權重 bit / 激活 bit | {s['weight_bits']} / {s['act_bits']} |",
         f"| 權重全為整數、範圍、每層最多不同值 | {R['weights']['all_integer']}、{R['weights']['int_range']}、{R['weights']['max_unique_values_per_layer']} |",
         f"| 激活全為整數、範圍（{R['activations']['layers_checked']} 層，實際影像） | {R['activations']['all_integer']}、{R['activations']['int_range']} |",
         f"| 純整數重算一致的層數 | {R['integer_recompute']['layers_ok']} / {R['integer_recompute']['layers_checked']}（最大誤差 {R['integer_recompute']['max_abs_diff']:.2e}） |",
         f"| 最大 int32 累加值 | {R['integer_recompute']['max_int32_accumulator']:.3g}（上限 2.1e9） |",
         f"| bias 量化成 int32 的最大相對誤差 | {R['integer_recompute']['max_bias_int32_rel_err']:.2e} |"]
    o = R.get("onnx_int8")
    if o:
        L += [f"| INT8 ONNX：Conv 輸入來自 DequantizeLinear（激活 / 權重） | {o['conv_x_from_dequantize']}/{o['conv']}、{o['conv_w_from_dequantize']}/{o['conv']} |",
              f"| INT8 ONNX：權重來源型別、zero-point 型別 | {o['conv_weight_source_types']}、{o['zero_point_dtypes']} |",
              f"| INT8 ONNX：QuantizeLinear / DequantizeLinear 個數 | {o['ops'].get('QuantizeLinear', 0)} / {o['ops'].get('DequantizeLinear', 0)} |",
              f"| 仍為浮點的非卷積運算 | {o['non_conv_float_ops']} |"]
    L += ["", "## 2. 模型大小", "", "| 項目 | FP32 | INT8 |", "|---|---:|---:|",
          f"| 參數量（BN fold 後） | {z['params_after_bn_fold']:,} | {z['params_after_bn_fold']:,} |",
          f"| 理論權重大小（MB） | {mb(z['fp32_theory_bytes']):.2f} | {mb(z['int8_theory_bytes']):.2f}（{z['compression_ratio']:.2f}× 小） |"]
    if z.get("file_fp32_onnx") and z.get("file_int8_qcdq_onnx"):
        L.append(f"| ONNX 檔案（MB） | {mb(z['file_fp32_onnx']):.2f} | {mb(z['file_int8_qcdq_onnx']):.2f}（QDQ） |")
    if z.get("file_int8_onnx_int8_weights"):
        L.append(f"| ONNX 權重改存 int8 的檔案（MB） | — | {mb(z['file_int8_onnx_int8_weights']):.2f} |")
    cb = z.get("onnx_const_bytes") or {}
    if cb.get("fp32") and cb.get("int8_int8w"):
        L.append(f"| ONNX 內常數（權重）實際大小（MB） | {mb(sum(cb['fp32'].values())):.2f} {cb['fp32']} | "
                 f"{mb(sum(cb['int8_int8w'].values())):.2f} {cb['int8_int8w']} |")
    L += [f"| PyTorch 檔案（MB） | {mb(z['file_fp32_relu_best_pt']):.2f}（Ultralytics 以 FP16 存） | {mb(z['file_int8_deploy_best_pt']):.2f}（Brevitas 存 float 影子權重＋scale） |",
          f"| 打包 int8 權重 npz（MB，壓縮） | — | {mb(z['file_int8_weights_packed_npz']):.2f} |", "",
          f"INT8 理論大小組成（bytes）：{z['int8_breakdown_bytes']}", ""]
    sp = R.get("speed_onnxruntime_cpu")
    if sp:
        L += ["## 3. 推論速度（ONNX Runtime CPU，batch 1，僅供參考；FPGA 才是目標平台）", "",
              "| 模型 | 中位數 ms | P90 ms |", "|---|---:|---:|",
              f"| FP32 | {sp['fp32']['median_ms']:.1f} | {sp['fp32']['p90_ms']:.1f} |",
              f"| INT8 QDQ | {sp['int8_qdq']['median_ms']:.1f} | {sp['int8_qdq']['p90_ms']:.1f} |"]
        if "int8_qdq_int8w" in sp:
            L.append(f"| INT8 QDQ（權重 int8） | {sp['int8_qdq_int8w']['median_ms']:.1f} | {sp['int8_qdq_int8w']['p90_ms']:.1f} |")
        L += ["", f"輸出差異：INT8 權重版 vs 原 INT8 ONNX = {sp.get('int8w_vs_qdq_max_abs_diff', '—')}；FP32 vs INT8 = {sp['fp32_vs_int8_max_abs_diff']:.4g}", ""]
    if R["accuracy_box_level"]:
        L += ["## 4. 準確度（來自既有 eval_all.csv，沒有重跑）", "",
              "| 資料集 | 模型 | mAP50 | mAP50-95 | 出血 AP50 | 息肉 AP50 |", "|---|---|---:|---:|---:|---:|"]
        for es, d in R["accuracy_box_level"].items():
            for mname, v in d.items():
                f = lambda k: f"{float(v[k]):.3f}" if v.get(k) not in ("", None) else "—"
                L.append(f"| {es} | {mname} | {f('map50')} | {f('map50_95')} | {f('bleeding_ap50')} | {f('polyp_ap50')} |")
        L.append("")
    if R.get("image_level_summary"):
        L += [f"影像層級（AP、R@P90）請直接引用：{R['image_level_summary']}", ""]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
