# -*- coding: utf-8 -*-
"""YOLO26n bleeding/polyp pipeline on the merged dataset: FP32 SiLU baseline, FP32 ReLU, W8A8 QAT,
BN folding, Q/DQ ONNX export and one unified evaluation.

    python pipeline.py all      --env pipeline.env      # every stage, skipping finished ones
    python pipeline.py <stage>  --env pipeline.env      # one stage
stages: check, data, fp32_silu, fp32_relu, qat, fold, export, eval
Add --force to rerun a finished stage.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["check", "data", "fp32_silu", "fp32_relu", "qat", "fold", "export", "eval"]
CLASS_NAMES = {0: "bleeding", 1: "polyp"}

DEFAULTS = {
    "DATASET": "",
    "PRETRAINED": "yolo26n.pt",
    "RUN_TAG": "merged_v1",
    "IMGSZ": "640",
    "DEVICE": "0",
    "WORKERS": "4",
    "SEED": "42",
    "RUN_SILU_BASELINE": "true",
    "BLEED_OVERSAMPLE": "1",  # v10c: >1 repeats train images that have a bleeding box (train list file)
    # FP32 (SiLU baseline and ReLU use identical settings)
    "FP32_EPOCHS": "150", "FP32_BATCH": "32", "FP32_PATIENCE": "25",
    "FP32_OPTIMIZER": "auto", "FP32_LR0": "0.001", "FP32_COS_LR": "false",
    # augmentation (shared by every training stage)
    "HSV_H": "0.0", "HSV_S": "0.5", "HSV_V": "0.3", "DEGREES": "0.0", "TRANSLATE": "0.1", "SCALE": "0.5",
    "FLIPLR": "0.5", "FLIPUD": "0.0", "MOSAIC": "0.0", "MIXUP": "0.0", "COPY_PASTE": "0.0", "ERASING": "0.4",
    # quantization
    "QAT_MODE": "qat_then_fold",  # qat_then_fold (BN kept during QAT) | fold_then_qat (QAT on the deploy graph)
    "CALIB_IMAGES": "1024", "CALIB_BATCH": "4",
    "QAT_EPOCHS": "30", "QAT_BATCH": "16", "QAT_PATIENCE": "10", "QAT_LR0": "0.00001", "QAT_WEIGHT_DECAY": "0.0005",
    "POSTFOLD_EPOCHS": "5", "POSTFOLD_LR0": "0.000001",
    # v9: reuse the FP32 checkpoints of another RUN_TAG (skip FP32 training); empty = train FP32 in this run
    "FP32_FROM_RUN": "",
    # v9: QAT/post-fold-only augmentation, e.g. QAT_MOSAIC=0.0; empty = same as the FP32 key (MOSAIC, ...)
    "QAT_HSV_H": "", "QAT_HSV_S": "", "QAT_HSV_V": "", "QAT_DEGREES": "", "QAT_TRANSLATE": "", "QAT_SCALE": "",
    "QAT_FLIPLR": "", "QAT_FLIPUD": "", "QAT_MOSAIC": "", "QAT_MIXUP": "", "QAT_COPY_PASTE": "", "QAT_ERASING": "",
    # v9: after post-fold fine-tuning keep whichever of (folded, no fine-tune) / (fine-tuned) has the higher val fitness
    "POSTFOLD_KEEP_BEST": "false",
    # v10: style_aug.py (cross-hospital image-quality augmentation + box-level polyp copy-paste); off by default
    "STYLE_AUG": "false", "STYLE_BLUR_P": "0.15", "STYLE_JPEG_P": "0.25", "STYLE_JPEG_QMIN": "40",
    "STYLE_GAMMA_P": "0.3", "STYLE_GAIN_P": "0.3", "STYLE_GAIN": "0.08", "STYLE_NOISE_P": "0.10", "STYLE_NOISE_MAX": "8",
    "POLYP_PASTE_P": "0.0", "POLYP_PASTE_MIN_AREA": "0.004", "POLYP_PASTE_MAX_AREA": "0.08",
    "EVAL_BATCH": "16", "ONNX_PARITY_IMAGES": "16",
}


# --------------------------------------------------------------------------- config
def parse_env(path: Path) -> dict:
    cfg = dict(DEFAULTS)
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if not sep:
            raise ValueError(f"設定檔格式錯誤：{raw}")
        cfg[k.strip()] = v.split(" #")[0].strip()
    return cfg


class Ctx:
    def __init__(self, env_path: str):
        self.env_path = Path(env_path).resolve()
        c = parse_env(self.env_path)
        self.c = c
        base = self.env_path.parent

        def p(v):
            q = Path(v)
            return q if q.is_absolute() else (base / q).resolve()

        if not c["DATASET"]:
            raise SystemExit("pipeline.env 沒有設定 DATASET")
        self.dataset = p(c["DATASET"])
        pre = c["PRETRAINED"]
        self.pretrained = str(p(pre)) if (os.sep in pre or "/" in pre or (base / pre).exists()) else pre
        self.runs = HERE / "runs" / c["RUN_TAG"]
        self.rt = self.runs / "_runtime"
        self.results = self.runs / "results"
        self.imgsz = int(c["IMGSZ"])
        self.device = c["DEVICE"]
        self.workers = int(c["WORKERS"])
        self.seed = int(c["SEED"])
        self.mode = c["QAT_MODE"]
        if self.mode not in ("qat_then_fold", "fold_then_qat"):
            raise SystemExit("QAT_MODE 必須是 qat_then_fold 或 fold_then_qat")
        if self.imgsz % 32:
            raise SystemExit("IMGSZ 必須是 32 的倍數")

    def b(self, k):
        return self.c[k].lower() in ("1", "true", "yes")

    def f(self, k):
        return float(self.c[k])

    def i(self, k):
        return int(self.c[k])

    @property
    def data_yaml(self):
        return self.rt / "data.yaml"

    def ckpt(self, run):
        src = self.c.get("FP32_FROM_RUN", "")
        if src and run in ("fp32_relu", "fp32_silu"):
            return HERE / "runs" / src / run / "weights" / "best.pt"
        return self.runs / run / "weights" / "best.pt"

    def qat_aug(self):
        a = self.aug()
        for k in a:
            v = self.c.get("QAT_" + k.upper(), "")
            if v != "":
                a[k] = float(v)
        return a

    def aug(self):
        return {"hsv_h": self.f("HSV_H"), "hsv_s": self.f("HSV_S"), "hsv_v": self.f("HSV_V"),
                "degrees": self.f("DEGREES"), "translate": self.f("TRANSLATE"), "scale": self.f("SCALE"),
                "fliplr": self.f("FLIPLR"), "flipud": self.f("FLIPUD"), "mosaic": self.f("MOSAIC"),
                "mixup": self.f("MIXUP"), "copy_paste": self.f("COPY_PASTE"), "erasing": self.f("ERASING")}

    def torch_device(self):
        import torch
        return torch.device(f"cuda:{self.device}" if self.device not in ("cpu", "") and torch.cuda.is_available()
                            else "cpu")


def done_marker(ctx, stage):
    return ctx.runs / f"{stage}.done.json"


def mark_done(ctx, stage, info):
    ctx.runs.mkdir(parents=True, exist_ok=True)
    info = {"stage": stage, "finished": dt.datetime.now().isoformat(timespec="seconds"), **info}
    done_marker(ctx, stage).write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))


def fwd(p):
    return str(p).replace("\\", "/")


def write_yaml(path: Path, root: Path, test: str, val: str = "images/val", train: str = "images/train"):
    path.write_text(f"path: {fwd(root)}\ntrain: {train}\nval: {val}\ntest: {test}\n"
                    "names:\n  0: bleeding\n  1: polyp\nnc: 2\n", encoding="utf-8")


# --------------------------------------------------------------------------- stages
def st_check(ctx: Ctx):
    import torch
    import ultralytics
    import brevitas
    import torch.nn as nn
    from ultralytics import YOLO
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "brevitas": brevitas.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    elif ctx.device != "cpu":
        raise SystemExit("找不到 CUDA GPU。請確認 PyTorch 是 CUDA 版（RTX 50 系列需要 cu128 以上）。")
    if not (ctx.dataset / "manifest.csv").exists():
        raise SystemExit(f"資料集不存在或缺 manifest.csv：{ctx.dataset}")
    for s in ("train", "val", "test", "test_external"):
        if not (ctx.dataset / "images" / s).is_dir():
            raise SystemExit(f"資料集缺 images/{s}")
    m = YOLO(ctx.pretrained)
    yaml_name = str(getattr(m.model, "yaml", {}).get("yaml_file", ""))
    info.update({"pretrained": ctx.pretrained, "pretrained_yaml": yaml_name,
                 "silu_layers": sum(isinstance(x, nn.SiLU) for x in m.model.modules()),
                 "imgsz": ctx.imgsz, "qat_mode": ctx.mode})
    if "26" not in yaml_name:
        print(f"[警告] 預訓練權重看起來不是 YOLO26（yaml={yaml_name}）")
    # Training rebuilds the network from its yaml; an Ultralytics version without YOLO26 support can still
    # unpickle yolo26n.pt but fails here (e.g. "SPPF.__init__() takes from 3 to 4 positional arguments").
    from ultralytics.nn.tasks import DetectionModel
    try:
        DetectionModel(copy.deepcopy(m.model.yaml), nc=2, verbose=False)
    except Exception as e:
        raise SystemExit(f"這個 Ultralytics（{ultralytics.__version__}）無法依 YOLO26 的 yaml 建立模型：{e}\n"
                         "請改用支援 YOLO26 的 Ultralytics（8.4 以上）環境，見操作流程.md。")
    amp_ref = HERE.parent / "yolo11n.pt"
    if amp_ref.exists() and not (HERE / "yolo11n.pt").exists():
        shutil.copy2(amp_ref, HERE / "yolo11n.pt")  # Ultralytics AMP self-check uses it; avoids a download
    mark_done(ctx, "check", info)


def st_data(ctx: Ctx):
    from qat_utils import stratified_calibration_list
    ctx.rt.mkdir(parents=True, exist_ok=True)
    (ctx.rt / "lists").mkdir(exist_ok=True)
    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows[:50]:
        if not (ctx.dataset / r["image"]).exists():
            raise SystemExit(f"manifest 裡的影像不存在：{r['image']}（資料集是否完整複製？）")
    # v10c: BLEED_OVERSAMPLE=k lists every train image with a bleeding box k times (others once) in a train list
    k = max(1, ctx.i("BLEED_OVERSAMPLE"))
    train_entry, oversample = "images/train", {}
    if k > 1:
        tr = [r for r in rows if r["split"] == "train"]
        bl = [r for r in tr if int(r["bleeding_boxes"]) > 0]
        lst = ctx.rt / "lists" / "train_oversampled.txt"
        lines = [fwd(ctx.dataset / r["image"]) for r in tr] + [fwd(ctx.dataset / r["image"]) for r in bl] * (k - 1)
        lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        train_entry = fwd(lst)
        oversample = {"bleed_oversample": k, "train_images": len(tr), "bleeding_images": len(bl), "train_list_entries": len(lines),
                      "bleeding_share_before": round(len(bl) / max(1, len(tr)), 4),
                      "bleeding_share_after": round(len(bl) * k / max(1, len(lines)), 4)}
        print(f"[data] 出血過採樣 ×{k}：train 清單 {len(tr)} → {len(lines)} 筆，出血影像比例 "
              f"{oversample['bleeding_share_before']:.1%} → {oversample['bleeding_share_after']:.1%}")
    write_yaml(ctx.data_yaml, ctx.dataset, "images/test", train=train_entry)
    write_yaml(ctx.rt / "data_test_external.yaml", ctx.dataset, "images/test_external")

    def stats(sel):
        c = Counter()
        for r in sel:
            c["images"] += 1
            c["bleeding_boxes"] += int(r["bleeding_boxes"])
            c["polyp_boxes"] += int(r["polyp_boxes"])
        return dict(c)

    sets = {
        "val": {"yaml": str(ctx.data_yaml), "split": "val", **stats([r for r in rows if r["split"] == "val"])},
        "test": {"yaml": str(ctx.data_yaml), "split": "test", **stats([r for r in rows if r["split"] == "test"])},
        "test_external": {"yaml": str(ctx.rt / "data_test_external.yaml"), "split": "test",
                          **stats([r for r in rows if r["split"] == "test_external"])},
    }
    groups = defaultdict(list)
    for r in rows:
        if r["split"] in ("test", "test_external"):
            groups[f"{r['split']}__{r['source']}"].append(r)
    for name, sel in sorted(groups.items()):
        lst = ctx.rt / "lists" / f"{name}.txt"
        lst.write_text("\n".join(fwd(ctx.dataset / r["image"]) for r in sel) + "\n", encoding="utf-8")
        y = ctx.rt / f"{name}.yaml"
        write_yaml(y, ctx.dataset, fwd(lst))
        sets[name] = {"yaml": str(y), "split": "test", **stats(sel)}
    (ctx.rt / "eval_sets.json").write_text(json.dumps(sets, ensure_ascii=False, indent=2), encoding="utf-8")
    calib = stratified_calibration_list(ctx.dataset, ctx.i("CALIB_IMAGES"), ctx.seed)
    (ctx.rt / "calibration_images.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1), encoding="utf-8")
    mark_done(ctx, "data", {"eval_sets": {k: {kk: v[kk] for kk in v if kk not in ("yaml",)} for k, v in sets.items()},
                            "calibration_by_source": dict(Counter(x["source"] for x in calib)),
                            "calibration_with_boxes": sum(1 for x in calib if x["box_count"] > 0), **oversample})


def train_overrides(ctx: Ctx, name, epochs, batch, patience, optimizer, lr0, extra=None):
    o = {"data": str(ctx.data_yaml), "epochs": epochs, "batch": batch, "imgsz": ctx.imgsz, "patience": patience,
         "device": ctx.device, "workers": ctx.workers, "seed": ctx.seed, "deterministic": True,
         "project": str(ctx.runs), "name": name, "exist_ok": True, "optimizer": optimizer, "lr0": lr0,
         "cos_lr": ctx.b("FP32_COS_LR"), "plots": True, "val": True, **ctx.aug()}
    o.update(extra or {})
    return o


def resume_point(ctx: Ctx, run: str):
    """last.pt of an interrupted run, or None. A finished run (no more epochs) returns None."""
    last = ctx.runs / run / "weights" / "last.pt"
    if not last.exists():
        return None
    import torch
    ck = torch.load(last, map_location="cpu", weights_only=False)
    epoch, epochs = ck.get("epoch", -1), int(ck.get("train_args", {}).get("epochs", 0))
    if epoch is None or epoch < 0 or epoch + 1 >= epochs:
        return None
    print(f"== 從中斷處續訓：{last}（已完成 {epoch + 1}/{epochs} epochs）")
    return last


def reuse_fp32(ctx: Ctx, stage: str) -> bool:
    """FP32_FROM_RUN set: do not train, just check the other run's checkpoint and mark the stage done."""
    src = ctx.c.get("FP32_FROM_RUN", "")
    if not src:
        return False
    ck = ctx.ckpt(stage)
    if stage == "fp32_silu" and not ck.exists():
        mark_done(ctx, stage, {"skipped": True, "fp32_from_run": src})
        return True
    if not ck.exists():
        raise SystemExit(f"FP32_FROM_RUN={src}，但找不到 {ck}")
    mark_done(ctx, stage, {"checkpoint": ck, "reused_from_run": src})
    return True


def st_fp32_silu(ctx: Ctx):
    if reuse_fp32(ctx, "fp32_silu"):
        return
    if not ctx.b("RUN_SILU_BASELINE"):
        mark_done(ctx, "fp32_silu", {"skipped": True})
        return
    from ultralytics import YOLO
    last = resume_point(ctx, "fp32_silu")
    if last:
        YOLO(str(last)).train(resume=True)
    else:
        m = YOLO(ctx.pretrained)
        o = train_overrides(ctx, "fp32_silu", ctx.i("FP32_EPOCHS"), ctx.i("FP32_BATCH"), ctx.i("FP32_PATIENCE"),
                            ctx.c["FP32_OPTIMIZER"], ctx.f("FP32_LR0"))
        o.pop("data")
        m.train(data=str(ctx.data_yaml), **o)
    if not ctx.ckpt("fp32_silu").exists():
        raise SystemExit("SiLU 訓練沒有產生 best.pt")
    mark_done(ctx, "fp32_silu", {"checkpoint": ctx.ckpt("fp32_silu")})


def st_fp32_relu(ctx: Ctx):
    import torch.nn as nn
    from ultralytics import YOLO
    from qat_utils import make_trainers
    if reuse_fp32(ctx, "fp32_relu"):
        return
    ReLUTrainer, _ = make_trainers()
    o = train_overrides(ctx, "fp32_relu", ctx.i("FP32_EPOCHS"), ctx.i("FP32_BATCH"), ctx.i("FP32_PATIENCE"),
                        ctx.c["FP32_OPTIMIZER"], ctx.f("FP32_LR0"), {"model": ctx.pretrained, "amp": True})
    last = resume_point(ctx, "fp32_relu")
    t = ReLUTrainer(overrides={"resume": str(last)} if last else o)
    t.train()
    best = ctx.ckpt("fp32_relu")
    if not best.exists():
        raise SystemExit("ReLU 訓練沒有產生 best.pt")
    chk = YOLO(str(best))
    silu = sum(isinstance(x, nn.SiLU) for x in chk.model.modules())
    if silu:
        raise SystemExit(f"best.pt 仍含 {silu} 個 SiLU")
    nc = getattr(chk.model, "nc", None)
    if nc != 2:
        raise SystemExit(f"best.pt 類別數是 {nc}，不是 2")
    mark_done(ctx, "fp32_relu", {"checkpoint": best, "relu_layers_replaced": ReLUTrainer.relu_layers})


def build_quant(ctx: Ctx, fold_first: bool):
    """ReLU FP32 checkpoint -> (optional BN fold) -> QuantConv2d. Returns (YOLO wrapper, nn.Module)."""
    import torch.nn as nn
    from ultralytics import YOLO
    from qat_utils import fold_batchnorms, replace_convolutions
    relu = ctx.ckpt("fp32_relu")
    if not relu.exists():
        raise SystemExit("找不到 fp32_relu 的 best.pt，請先跑 fp32_relu")
    y = YOLO(str(relu))
    if any(isinstance(x, nn.SiLU) for x in y.model.modules()):
        raise SystemExit("ReLU checkpoint 內仍有 SiLU")
    model = y.model
    folded = 0
    if fold_first:
        model.eval()
        folded = fold_batchnorms(model)
    converted = replace_convolutions(model)
    return y, model, {"bn_folded_before_quant": folded, "quant_conv2d": converted}


def calib_images(ctx: Ctx):
    data = json.loads((ctx.rt / "calibration_images.json").read_text(encoding="utf-8"))
    return [d["image"] for d in data]


def quick_val(ctx: Ctx, module, split="val"):
    from ultralytics import YOLO
    from qat_utils import disable_fuse
    y = YOLO(str(ctx.ckpt("fp32_relu")))
    y.model = disable_fuse(copy.deepcopy(module))
    m = y.val(data=str(ctx.data_yaml), split=split, imgsz=ctx.imgsz, batch=ctx.i("EVAL_BATCH"), device=ctx.device,
              workers=0, plots=False, verbose=False)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "map50": float(m.box.map50),
            "map50_95": float(m.box.map)}


def run_quant_training(ctx: Ctx, y, model, name, epochs, lr0):
    from qat_utils import make_trainers
    _, QuantTrainer = make_trainers()
    QuantTrainer.fixed_model = model
    o = train_overrides(ctx, name, epochs, ctx.i("QAT_BATCH"), ctx.i("QAT_PATIENCE"), "AdamW", lr0,
                        {"model": str(ctx.ckpt("fp32_relu")), "pretrained": False, "amp": False,
                         "weight_decay": ctx.f("QAT_WEIGHT_DECAY"),
                         "warmup_epochs": 0.0, "cos_lr": False, **ctx.qat_aug()})
    t = QuantTrainer(overrides=o, _callbacks=y.callbacks)
    t.model = model
    t.train()
    best = ctx.ckpt(name)
    if not best.exists():
        last = ctx.runs / name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"{name} 沒有產生權重")
        shutil.copy2(last, best)
    return best


def st_qat(ctx: Ctx):
    from qat_utils import calibrate
    dev = ctx.torch_device()
    y, model, info = build_quant(ctx, fold_first=(ctx.mode == "fold_then_qat"))
    cal = calibrate(model, calib_images(ctx), dev, ctx.imgsz, ctx.i("CALIB_BATCH"))
    pre = quick_val(ctx, model)
    print("INT8 calibrated (before QAT) val:", pre)
    best = run_quant_training(ctx, y, model, "int8_qat", ctx.i("QAT_EPOCHS"), ctx.f("QAT_LR0"))
    mark_done(ctx, "qat", {"checkpoint": best, "mode": ctx.mode, "calibration": cal,
                           "val_int8_calibrated_before_qat": pre, **info})


def build_deploy(ctx: Ctx, state_path: Path):
    """Deploy graph = ReLU -> BN folded -> QuantConv2d, then load a deploy (folded) state."""
    from qat_utils import load_quant_state
    y, model, info = build_quant(ctx, fold_first=True)
    load_quant_state(model, state_path, ctx.torch_device())
    model.eval()
    return y, model


def st_fold(ctx: Ctx):
    from qat_utils import fold_batchnorms, load_quant_state, save_quant_state
    dev = ctx.torch_device()
    qat_best = ctx.ckpt("int8_qat")
    if not qat_best.exists():
        raise SystemExit("找不到 int8_qat 的 best.pt，請先跑 qat")
    y, model, info = build_quant(ctx, fold_first=(ctx.mode == "fold_then_qat"))
    load_quant_state(model, qat_best, dev)
    model.to(dev).eval()
    res = {"mode": ctx.mode}
    if ctx.mode == "qat_then_fold":
        res["val_int8_qat_bn_unfolded"] = quick_val(ctx, model)
        res["bn_folded_after_qat"] = fold_batchnorms(model)
        res["val_int8_folded_no_finetune"] = quick_val(ctx, model)
        print("folded (no fine-tune) val:", res["val_int8_folded_no_finetune"])
    out_dir = ctx.runs / "int8_deploy" / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy = out_dir / "best.pt"
    if ctx.mode == "qat_then_fold" and ctx.i("POSTFOLD_EPOCHS") > 0:
        if ctx.b("POSTFOLD_KEEP_BEST"):  # snapshot of the folded model before fine-tuning changes it in place
            nofit = out_dir / "folded_no_finetune.pt"
            save_quant_state(model, nofit, {"source": str(qat_best)})
        ft = run_quant_training(ctx, y, model, "int8_postfold_ft", ctx.i("POSTFOLD_EPOCHS"), ctx.f("POSTFOLD_LR0"))
        shutil.copy2(ft, deploy)
        res["postfold_finetune"] = str(ft)
        if ctx.b("POSTFOLD_KEEP_BEST"):
            def fit(m):
                return 0.1 * m["map50"] + 0.9 * m["map50_95"]
            _, dm = build_deploy(ctx, deploy)
            v_ft, v_no = quick_val(ctx, dm), res["val_int8_folded_no_finetune"]
            res["val_int8_postfold_ft"] = v_ft
            if fit(v_no) > fit(v_ft):
                shutil.copy2(nofit, deploy)
                res["deploy_choice"] = "folded_no_finetune"
            else:
                res["deploy_choice"] = "postfold_finetune"
            print("deploy choice:", res["deploy_choice"])
    else:
        save_quant_state(model, deploy, {"source": str(qat_best)})
    _, dm = build_deploy(ctx, deploy)
    res["val_int8_deploy"] = quick_val(ctx, dm)
    mark_done(ctx, "fold", {"deploy_checkpoint": deploy, **res})


def st_export(ctx: Ctx):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from types import SimpleNamespace
    from brevitas.export import export_onnx_qcdq
    from qat_utils import letterbox
    import cv2
    _, model = build_deploy(ctx, ctx.runs / "int8_deploy" / "weights" / "best.pt")
    model.to("cpu").eval()
    art = ctx.runs / "int8_deploy" / "artifacts" / "post_qat_folded"
    art.mkdir(parents=True, exist_ok=True)
    onnx_path = art / "yolo26n_brevitas_w8a8_qcdq_post_qat_folded.onnx"
    import brevitas.export.onnx.manager as mgr
    mgr.onnx = onnx
    if getattr(mgr, "opt", None) is None:
        mgr.opt = SimpleNamespace(optimize=lambda graph, _passes: graph)
    example = torch.zeros(1, 3, ctx.imgsz, ctx.imgsz)
    export_onnx_qcdq(model, args=example, export_path=str(onnx_path), opset_version=13)
    onnx.checker.check_model(str(onnx_path))
    counts = Counter(n.op_type for n in onnx.load(str(onnx_path)).graph.node)
    if counts.get("BatchNormalization", 0):
        raise SystemExit("匯出的 ONNX 仍含 BatchNormalization")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    score_diffs, top1_box_diffs = [], []
    for p in calib_images(ctx)[: ctx.i("ONNX_PARITY_IMAGES")]:
        x = torch.from_numpy(np.ascontiguousarray(letterbox(cv2.imread(p), ctx.imgsz))).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            t = model(x)
        t = (t[0] if isinstance(t, (list, tuple)) else t).detach().cpu().numpy()
        o = sess.run(None, {in_name: x.numpy()})[0]
        if t.shape != o.shape:
            raise SystemExit(f"ONNX 輸出形狀不符：torch {t.shape} vs onnx {o.shape}")
        if t.ndim == 3 and t.shape[-1] == 6:  # end2end output: x1 y1 x2 y2 score class
            score_diffs.append(float(np.abs(np.sort(t[0, :, 4]) - np.sort(o[0, :, 4])).max()))
            top1_box_diffs.append(float(np.abs(t[0, t[0, :, 4].argmax(), :4] - o[0, o[0, :, 4].argmax(), :4]).max()))
        else:
            score_diffs.append(float(np.abs(t - o).max()))
    parity = {"images": len(score_diffs),
              "max_score_abs_diff": max(score_diffs) if score_diffs else None,
              "max_top1_box_abs_diff_px": max(top1_box_diffs) if top1_box_diffs else None}
    if parity["max_score_abs_diff"] is not None and parity["max_score_abs_diff"] > 0.05:
        print(f"[警告] ONNX 與 PyTorch 的分數差異偏大：{parity}")
    handoff_env = ctx.runs / "int8_deploy" / ".env.handoff"
    handoff_env.write_text(f"YOLO_DATA={ctx.data_yaml}\nQAT_PROJECT={ctx.runs}\nQAT_RUN_NAME=int8_deploy\n"
                           f"QAT_IMGSZ={ctx.imgsz}\n", encoding="utf-8")
    mark_done(ctx, "export", {"onnx": onnx_path, "operator_counts": dict(counts),
                              "onnx_vs_pytorch_parity": parity,
                              "handoff_env": handoff_env})


def st_eval(ctx: Ctx):
    import torch
    from ultralytics import YOLO
    from qat_utils import disable_fuse, load_quant_state
    sets = json.loads((ctx.rt / "eval_sets.json").read_text(encoding="utf-8"))
    models = []
    if ctx.ckpt("fp32_silu").exists():
        models.append(("fp32_silu", lambda: YOLO(str(ctx.ckpt("fp32_silu")))))
    models.append(("fp32_relu", lambda: YOLO(str(ctx.ckpt("fp32_relu")))))
    if ctx.ckpt("int8_qat").exists() and ctx.mode == "qat_then_fold":
        def qat_unfolded():
            y, m, _ = build_quant(ctx, fold_first=False)
            load_quant_state(m, ctx.ckpt("int8_qat"), ctx.torch_device())
            y.model = disable_fuse(m.eval())
            return y
        models.append(("int8_qat_bn_unfolded", qat_unfolded))
    deploy = ctx.runs / "int8_deploy" / "weights" / "best.pt"
    if deploy.exists():
        def dep():
            y, m = build_deploy(ctx, deploy)
            y.model = disable_fuse(m)
            return y
        models.append(("int8_deploy_folded", dep))

    rows = []
    for mname, make in models:
        for sname, s in sets.items():
            y = make()
            m = y.val(data=s["yaml"], split=s["split"], imgsz=ctx.imgsz, batch=ctx.i("EVAL_BATCH"),
                      device=ctx.device, workers=0, plots=False, verbose=False)
            p, r = float(m.box.mp), float(m.box.mr)
            row = {"model": mname, "eval_set": sname, "images": s.get("images", 0),
                   "bleeding_boxes": s.get("bleeding_boxes", 0), "polyp_boxes": s.get("polyp_boxes", 0),
                   "precision": p, "recall": r, "f1": 0.0 if p + r == 0 else 2 * p * r / (p + r),
                   "map50": float(m.box.map50), "map50_95": float(m.box.map)}
            pos = {int(c): i for i, c in enumerate(list(m.box.ap_class_index))}
            for cid, cname in CLASS_NAMES.items():
                has_gt = s.get(f"{cname}_boxes", 0) > 0  # no ground truth -> not reported ("—"), not 0
                i = pos.get(cid)  # missing although GT exists = nothing detected -> 0
                for key, arr in (("precision", "p"), ("recall", "r"), ("ap50", "ap50"), ("ap50_95", "ap")):
                    row[f"{cname}_{key}"] = "" if not has_gt else (0.0 if i is None else float(getattr(m.box, arr)[i]))
            rows.append(row)
            print(f"{mname:22s} {sname:38s} P={p:.4f} R={r:.4f} mAP50={row['map50']:.4f} mAP50-95={row['map50_95']:.4f}")
            del y
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    ctx.results.mkdir(parents=True, exist_ok=True)
    with open(ctx.results / "eval_all.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_summary(ctx, rows)
    mark_done(ctx, "eval", {"csv": ctx.results / "eval_all.csv", "summary": ctx.results / "summary.md",
                            "models": [m for m, _ in models]})


def write_summary(ctx: Ctx, rows):
    def fmt(v):
        return "—" if v == "" else f"{v:.4f}"

    lines = [f"# 評估結果（{ctx.c['RUN_TAG']}，imgsz={ctx.imgsz}，QAT_MODE={ctx.mode}）", "",
             "Precision／Recall 為 Ultralytics 在最大 F1 信心門檻下的值；「—」代表該集合沒有這一類的真值，不是 0。", ""]
    for sname in dict.fromkeys(r["eval_set"] for r in rows):
        sel = [r for r in rows if r["eval_set"] == sname]
        s0 = sel[0]
        lines += [f"## {sname}（{s0['images']} 張；出血框 {s0['bleeding_boxes']}、息肉框 {s0['polyp_boxes']}）", "",
                  "| 模型 | P | R | F1 | mAP50 | mAP50-95 | 出血 R | 出血 AP50 | 息肉 R | 息肉 AP50 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sel:
            lines.append(f"| {r['model']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['map50']:.4f} | "
                         f"{r['map50_95']:.4f} | {fmt(r['bleeding_recall'])} | {fmt(r['bleeding_ap50'])} | "
                         f"{fmt(r['polyp_recall'])} | {fmt(r['polyp_ap50'])} |")
        lines.append("")
    (ctx.results / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- driver
def run_all(ctx: Ctx, force: bool, start: str | None, stop: str | None):
    logs = ctx.runs / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    order = STAGES[STAGES.index(start) if start else 0: STAGES.index(stop) + 1 if stop else None]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    for stage in order:
        if done_marker(ctx, stage).exists() and not force:
            print(f"== {stage}: 已完成，略過（--force 可重跑）")
            continue
        done_marker(ctx, stage).unlink(missing_ok=True)  # forced rerun: the stage process must not skip
        print(f"\n== {stage}: 開始 {dt.datetime.now():%H:%M:%S}  log: {logs / (stage + '.log')}")
        t0 = time.time()
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), stage, "--env", str(ctx.env_path)]
        with open(logs / f"{stage}.log", "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(HERE), env=env,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
            rc = proc.wait()
        if rc != 0:
            print(f"\n!! {stage} 失敗（exit {rc}），請看 {logs / (stage + '.log')}。修正後再執行同一個指令會從這一步繼續。")
            sys.exit(rc)
        print(f"== {stage}: 完成，耗時 {(time.time() - t0) / 60:.1f} 分鐘")
    print(f"\n全部完成。結果：{ctx.results / 'summary.md'}")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--env", default=str(HERE / "pipeline.env"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--to", dest="stop", choices=STAGES)
    a = ap.parse_args()
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    ctx = Ctx(a.env)
    if a.stage == "all":
        run_all(ctx, a.force, a.start, a.stop)
        return
    if done_marker(ctx, a.stage).exists() and not a.force:
        print(f"{a.stage} 已完成；要重跑請加 --force")
        return
    ctx.runs.mkdir(parents=True, exist_ok=True)
    if a.stage in ("fp32_silu", "fp32_relu", "qat", "fold"):
        if ctx.b("STYLE_AUG") or float(ctx.c["POLYP_PASTE_P"]) > 0:
            import style_aug  # v10; needs style_aug.py next to pipeline.py
            style_aug.install(ctx.c)
    globals()["st_" + a.stage](ctx)


if __name__ == "__main__":
    main()
