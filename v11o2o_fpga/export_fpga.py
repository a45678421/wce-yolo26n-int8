# -*- coding: utf-8 -*-
"""把 INT8 部署模型匯出成 Verilog 用的權重檔與 testbench golden 資料（只用 CPU，需要 onnx、onnxruntime、numpy、opencv）。

輸入：verify_int8.py 產生的 int8_weights_int8.onnx（權重已是 int8 的 QDQ ONNX）。
    python export_fpga.py --onnx runs\\<RUN_TAG>\\results\\int8_verify\\int8_weights_int8.onnx --image <一張影像>

輸出（預設在 ONNX 旁邊的 fpga_export\\）：
  layers.json            每個卷積層的描述：形狀、stride/pad/group、輸入 scale、權重 scale、int32 bias、
                         輸出接到哪些量化點（consumers）、每個 consumer 的再量化倍率 M 與定點 (m, n)
  graph.json             整張圖的簡化網表（依執行順序），標出每個量化點、非卷積運算與浮點區段
  weights\\Lxxx_w.mem     int8 權重，一行一個 byte（2 位 hex，二補數），順序 [out][in/group][ky][kx]
  weights\\Lxxx_b.mem     int32 bias，一行一個（8 位 hex，二補數）
  weights\\Lxxx_w.bin / _b.bin   同上的二進位版（int8 / little-endian int32）
  golden\\input_float.npy  前處理後的輸入（1×3×H×W，0–1，RGB）
  golden\\Qxxx.bin        每個量化點的 int8 張量（NCHW，就是對應卷積層的 int8 輸入）
  golden\\Lxxx_acc.bin    每個卷積層的 int32 累加結果（還沒加 bias）
  golden\\out_*.npy       模型最後的浮點輸出（給後處理對照）
  加 --mem 會另外輸出 golden 的 .mem（$readmemh 用；800×800 時檔案很大）
  summary.md             模塊清單需要的統計，以及「硬體公式」逐層自我檢查的結果

硬體公式（每個 conv → ReLU → 下一個量化點）：
  acc  = Σ x_int8 · w_int8                      （int32）
  y    = max(acc + b_int32, 0)                  （ReLU；沒有 ReLU 的層略過 max）
  q    = clamp(round_half_even(y · M), -128, 127)，M = s_in · s_w / s_next
  定點：q ≈ clamp((y · m + 2^(n-1)) >> n, -128, 127)，M ≈ m / 2^n
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path

PASS_OPS = {"Relu", "Identity", "Reshape", "Split", "Concat", "MaxPool", "Resize", "Slice", "Unsqueeze", "Squeeze",
            "Flatten"}
EXACT_OPS = {"Relu", "Identity", "Reshape", "Split", "Concat", "MaxPool", "Resize", "Slice", "Unsqueeze", "Squeeze",
             "Flatten"}  # Q(op(x)) == op(Q(x))：可以在產生端先再量化


def fixed_point(M, bits=31):
    """M ≈ m / 2^n，m 落在 [2^(bits-1), 2^bits)。"""
    if M <= 0:
        return 0, 0
    e = math.floor(math.log2(M))
    n = (bits - 1) - e
    m = round(M * 2 ** n)
    if m >= 2 ** bits:
        m //= 2
        n -= 1
    return int(m), int(n)


def hex_lines(arr, width):
    import numpy as np
    a = arr.reshape(-1).astype(np.int64) & ((1 << (4 * width)) - 1)
    return "\n".join(f"{v:0{width}x}" for v in a.tolist()) + "\n"


def int_conv(xq, w, stride, pads, group):
    """精確的整數卷積（int8 輸入 × int8 權重 → int64），用 float64 矩陣乘法（整數在 2^53 內都精確）。"""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    t, l, b, r = pads[0], pads[1], pads[2], pads[3]
    x = np.pad(xq[0].astype(np.float64), ((0, 0), (t, b), (l, r)))
    O, Ig, kh, kw = w.shape
    sh, sw = stride
    win = sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::sh, ::sw]  # C, Ho, Wo, kh, kw
    C, Ho, Wo = win.shape[:3]
    wf = w.astype(np.float64)
    if group == 1:
        y = np.einsum("chwij,ocij->ohw", win, wf, optimize=True)
    elif group == C and Ig == 1:
        y = np.einsum("chwij,cij->chw", win, wf[:, 0] if O == C else wf.reshape(C, -1, kh, kw)[:, 0], optimize=True)
        if O != C:
            raise SystemExit("不支援 depth multiplier > 1")
    else:
        outs, og = [], O // group
        for gi in range(group):
            outs.append(np.einsum("chwij,ocij->ohw", win[gi * Ig:(gi + 1) * Ig], wf[gi * og:(gi + 1) * og], optimize=True))
        y = np.concatenate(outs, 0)
    return np.rint(y)[None].astype(np.int64)


def letterbox(bgr, size):
    import cv2
    h, w = bgr.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pw, ph = size - nw, size - nh
    img = cv2.copyMakeBorder(img, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", default="", help="預設：verify.json 記錄的那張影像")
    ap.add_argument("--out", default="")
    ap.add_argument("--mem", action="store_true", help="golden 也輸出 .mem 文字檔")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh, helper

    src = Path(a.onnx).resolve()
    out = Path(a.out) if a.out else src.parent / "fpga_export"
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "golden").mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(src))
    g = model.graph
    inits = {i.name: nh.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            inits[n.output[0]] = nh.to_array(n.attribute[0].t)
    prod = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    graph_outputs = {o.name for o in g.output}
    in_shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    imgsz = in_shape[-1]

    def skip_back(t, ops=("Clip", "Identity", "Cast")):
        n = prod.get(t)
        while n is not None and n.op_type in ops:
            t = n.input[0]
            n = prod.get(t)
        return t, n

    # ------------------------------------------------------------------ 量化點（QuantizeLinear）
    qnodes = [n for n in g.node if n.op_type == "QuantizeLinear"]
    qid = {n.output[0]: i for i, n in enumerate(qnodes)}
    qinfo = []
    for i, n in enumerate(qnodes):
        qinfo.append({"id": f"Q{i:03d}", "scale": float(inits[n.input[1]].reshape(-1)[0]),
                      "zero_point": int(inits[n.input[2]].reshape(-1)[0]) if len(n.input) > 2 else 0,
                      "input": n.input[0], "output": n.output[0]})

    def q_of_dq(dq):
        """DequantizeLinear 的輸入回溯到 QuantizeLinear 的輸出名。"""
        t, n = skip_back(dq.input[0])
        return t if t in qid else None

    # ------------------------------------------------------------------ 卷積層
    convs = [n for n in g.node if n.op_type == "Conv"]
    cid = {n.output[0]: i for i, n in enumerate(convs)}
    layers = []
    for i, n in enumerate(convs):
        att = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        _, dqx = skip_back(n.input[0])
        _, dqw = skip_back(n.input[1])
        if dqx is None or dqx.op_type != "DequantizeLinear" or dqw is None or dqw.op_type != "DequantizeLinear":
            raise SystemExit(f"Conv {n.name} 的輸入不是 DequantizeLinear，請用 int8_weights_int8.onnx")
        sx = float(inits[dqx.input[1]].reshape(-1)[0])
        sw_arr = inits[dqw.input[1]].reshape(-1)
        w = inits.get(dqw.input[0])
        if w is None or w.dtype != np.int8:
            raise SystemExit(f"Conv {n.name} 的權重不是 int8 常數，請用 verify_int8.py 產生的 int8_weights_int8.onnx")
        if sw_arr.size != 1:
            raise SystemExit("偵測到 per-channel 權重 scale，本腳本假設 per-tensor")
        sw = float(sw_arr[0])
        bias = inits.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        b_int = np.zeros(w.shape[0], np.int64) if bias is None else np.rint(bias.astype(np.float64) / (sx * sw)).astype(np.int64)
        b_err = 0.0 if bias is None else float(np.abs(b_int * sx * sw - bias).max())
        L = {"idx": i, "id": f"L{i:03d}", "onnx_node": n.name, "out_ch": int(w.shape[0]), "in_ch_per_group": int(w.shape[1]),
             "kernel": [int(w.shape[2]), int(w.shape[3])], "stride": att.get("strides", [1, 1]),
             "pads": att.get("pads", [0, 0, 0, 0]), "group": int(att.get("group", 1)),
             "depthwise": int(att.get("group", 1)) > 1, "input_q": qinfo[qid[q_of_dq(dqx)]]["id"] if q_of_dq(dqx) in qid else None,
             "s_in": sx, "s_w": sw, "bias_scale": sx * sw, "bias_int32_max_abs": int(np.abs(b_int).max()),
             "bias_round_max_abs_err": b_err, "w_min": int(w.min()), "w_max": int(w.max()), "weights": int(w.size)}
        # 往下游找：經過哪些運算到達哪些量化點
        cons, seen, dq = [], set(), deque([(n.output[0], [])])
        while dq:
            t, path = dq.popleft()
            if t in graph_outputs:
                cons.append({"to": "graph_output", "tensor": t, "path": path, "kind": "float_output"})
            for u in users.get(t, []):
                key = (u.name, t)
                if key in seen:
                    continue
                seen.add(key)
                if u.op_type == "QuantizeLinear":
                    q = qinfo[qid[u.output[0]]]
                    ops = set(path)
                    kind = ("direct" if ops <= {"Relu", "Identity"} else
                            "exact_requant_at_producer" if ops <= EXACT_OPS else
                            "residual_add" if ops <= EXACT_OPS | {"Add"} else "float_section")
                    M = sx * sw / q["scale"]
                    m31, n31 = fixed_point(M, 31)
                    m16, n16 = fixed_point(M, 16)
                    cons.append({"to": q["id"], "path": path, "kind": kind, "s_next": q["scale"], "M": M,
                                 "m31": m31, "n31": n31, "m16": m16, "n16": n16})
                elif u.op_type in ("DequantizeLinear", "Conv"):
                    continue
                else:
                    for o in u.output:
                        dq.append((o, path + [u.op_type]))
        L["relu"] = any(c["path"][:1] == ["Relu"] for c in cons)
        L["consumers"] = cons
        layers.append(L)
        (out / "weights" / f"{L['id']}_w.mem").write_text(hex_lines(w, 2), encoding="ascii")
        (out / "weights" / f"{L['id']}_b.mem").write_text(hex_lines(b_int, 8), encoding="ascii")
        w.astype(np.int8).tofile(out / "weights" / f"{L['id']}_w.bin")
        b_int.astype("<i4").tofile(out / "weights" / f"{L['id']}_b.bin")

    # ------------------------------------------------------------------ 圖的簡化網表
    nodes = []
    for n in g.node:
        if n.op_type in ("Constant", "DequantizeLinear", "Clip"):
            continue
        e = {"op": n.op_type, "name": n.name, "in": [x for x in n.input if x and x not in inits],
             "out": list(n.output)}
        if n.op_type == "Conv":
            e["layer"] = layers[cid[n.output[0]]]["id"]
            e["in"] = [layers[cid[n.output[0]]]["input_q"]]
        if n.op_type == "QuantizeLinear":
            e["q"] = qinfo[qid[n.output[0]]]["id"]
            e["scale"] = qinfo[qid[n.output[0]]]["scale"]
        if n.op_type not in ("Conv", "QuantizeLinear"):
            e["attrs"] = {x.name: (helper.get_attribute_value(x) if x.type != onnx.AttributeProto.TENSOR else "tensor")
                          for x in n.attribute}
            e["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in e["attrs"].items()}
        nodes.append(e)
    (out / "graph.json").write_text(json.dumps({"input_shape": in_shape, "quant_points": qinfo, "nodes": nodes},
                                               ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # ------------------------------------------------------------------ golden（ONNX Runtime）
    img = a.image
    if not img:
        vj = src.parent / "verify.json"
        if vj.exists():
            img = json.loads(vj.read_text(encoding="utf-8")).get("activation_image", "")
    bgr = cv2.imread(img) if img else None
    if bgr is None:
        raise SystemExit(f"讀不到影像：{img!r}，請用 --image 指定")
    x = (np.ascontiguousarray(letterbox(bgr, imgsz)).transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    np.save(out / "golden" / "input_float.npy", x)

    m2 = onnx.load(str(src))
    have = {o.name for o in m2.graph.output}
    extra = [q["output"] for q in qinfo] + [c.output[0] for c in convs]
    for t in extra:
        if t not in have:
            el = onnx.TensorProto.INT8 if t in qid else onnx.TensorProto.FLOAT
            m2.graph.output.append(helper.make_tensor_value_info(t, el, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # 中間張量不被融合掉
    sess = ort.InferenceSession(m2.SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    res = dict(zip(names, sess.run(None, {sess.get_inputs()[0].name: x})))
    for o in g.output:
        np.save(out / "golden" / f"out_{o.name.replace(':', '_').replace('/', '_')}.npy", res[o.name])
    for q in qinfo:
        t = res[q["output"]].astype(np.int8)
        q["shape"] = list(t.shape)
        t.tofile(out / "golden" / f"{q['id']}.bin")
        if a.mem:
            (out / "golden" / f"{q['id']}.mem").write_text(hex_lines(t, 2), encoding="ascii")

    # ------------------------------------------------------------------ 逐層自我檢查：硬體公式 vs ONNX
    chk = []
    for L, n in zip(layers, convs):
        y = res[n.output[0]].astype(np.float64)
        b_f = inits[n.input[2]].astype(np.float64).reshape(1, -1, 1, 1) if len(n.input) > 2 and n.input[2] else 0.0
        xq = res[qinfo[int(L["input_q"][1:])]["output"]]
        w8 = inits[skip_back(n.input[1])[1].input[0]]
        acc = int_conv(xq, w8, L["stride"], L["pads"], L["group"])  # 精確整數累加
        if acc.shape != y.shape:
            raise SystemExit(f"{L['id']} 整數卷積形狀 {acc.shape} 與 ONNX {y.shape} 不符")
        # ONNX（float32）輸出換算回累加值，和精確整數比：差距只來自 float32 捨入
        L["acc_vs_onnx_rel_err"] = float(np.abs((y - b_f) / L["bias_scale"] - acc).max() / max(1, np.abs(acc).max()))
        L["acc_int_err"] = L["acc_vs_onnx_rel_err"]
        L["acc_max_abs"] = int(np.abs(acc).max())
        L["out_shape"] = list(y.shape)
        acc.astype("<i4").tofile(out / "golden" / f"{L['id']}_acc.bin")
        if a.mem:
            (out / "golden" / f"{L['id']}_acc.mem").write_text(hex_lines(acc, 8), encoding="ascii")
        b_i = np.array(0) if isinstance(b_f, float) else np.rint(b_f / L["bias_scale"]).astype(np.int64)
        for c in L["consumers"]:
            if c.get("kind") != "direct":
                continue
            ref = res[qnodes[int(c["to"][1:])].output[0]].astype(np.int64)
            v = acc + b_i
            if "Relu" in c["path"]:
                v = np.maximum(v, 0)
            q_float = np.clip(np.rint(v * c["M"]), -128, 127)
            q_fix = np.clip((v * c["m31"] + (1 << (c["n31"] - 1))) >> c["n31"], -128, 127) if c["n31"] > 0 else np.clip(v * c["m31"], -128, 127)
            c["check_mismatch_float_M"] = int((q_float != ref).sum())
            c["check_mismatch_fixed_m31"] = int((q_fix != ref).sum())
            c["check_max_diff_fixed_m31"] = int(np.abs(q_fix - ref).max())
            c["check_elems"] = int(ref.size)
            chk.append(c)
    (out / "layers.json").write_text(json.dumps(layers, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # ------------------------------------------------------------------ 摘要
    ops = Counter(n.op_type for n in g.node if n.op_type not in ("Constant", "QuantizeLinear", "DequantizeLinear", "Clip"))
    kinds = Counter(c["kind"] for L in layers for c in L["consumers"])
    convk = Counter((f"{L['kernel'][0]}x{L['kernel'][1]}", f"s{L['stride'][0]}", "dw" if L["depthwise"] else "std") for L in layers)
    tot = sum(c["check_elems"] for c in chk) or 1
    mm_f = sum(c["check_mismatch_float_M"] for c in chk)
    mm_x = sum(c["check_mismatch_fixed_m31"] for c in chk)
    md = max((c["check_max_diff_fixed_m31"] for c in chk), default=0)
    Ms = [c["M"] for L in layers for c in L["consumers"] if "M" in c]
    S = [f"# FPGA 匯出摘要（輸入 {in_shape}）", "",
         f"- 卷積層 {len(layers)}，量化點 {len(qinfo)}，權重 {sum(L['weights'] for L in layers):,} bytes（int8）",
         f"- 卷積種類：" + "、".join(f"{k[0]} {k[1]} {k[2]} ×{v}" for k, v in sorted(convk.items())),
         f"- 最大 int32 累加：{max(L['acc_max_abs'] for L in layers):,}；最大 int32 bias：{max(L['bias_int32_max_abs'] for L in layers):,}",
         f"- 精確整數累加 vs ONNX 浮點輸出：最大相對差 {max(L['acc_vs_onnx_rel_err'] for L in layers):.2e}（float32 捨入等級即正常）",
         f"- bias 超出 int32 的層：{[L['id'] for L in layers if L['bias_int32_max_abs'] > 2**31 - 1] or '無'}",
         f"- 整數累加和 ONNX 相對差 > 1e-4 的層：{[L['id'] for L in layers if L['acc_vs_onnx_rel_err'] > 1e-4] or '無'}",
         f"- 再量化倍率 M 範圍：{min(Ms):.3e} – {max(Ms):.3e}" if Ms else "- 沒有再量化點",
         f"- 卷積輸出到下一個量化點的路徑：{dict(kinds)}",
         "  - direct：conv→(ReLU)→Q，用上面的公式",
         "  - exact_requant_at_producer：中間只有 Split/Concat/MaxPool/Resize，可先在產生端再量化，結果完全一樣",
         "  - residual_add：中間有 Add，兩個輸入要先對齊 scale 再相加（需要殘差加法模塊）",
         "  - float_section：中間有 MatMul/Softmax/Mul 等浮點運算（注意力或偵測頭）",
         f"- 硬體公式自我檢查（direct 路徑，{len(chk)} 條，{tot:,} 個元素）：浮點 M 不一致 {mm_f}（{mm_f / tot:.2e}），"
         f"定點 m31 不一致 {mm_x}（{mm_x / tot:.2e}，最大差 {md} LSB）",
         "", "## 非卷積運算", "", "| 運算 | 個數 |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in ops.most_common() if k != "Conv"]
    (out / "summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))
    print(f"\n輸出：{out}")


if __name__ == "__main__":
    main()
