# -*- coding: utf-8 -*-
"""Model surgery, calibration and trainer helpers for the YOLO26n ReLU / Brevitas W8A8 pipeline.

Fixes compared with ..\\brevitas_yolo_qat.py
  1. Calibration images are a stratified random sample of the TRAIN split (per source, positive/negative),
     not the first N file names; preprocessing is the same square letterbox (pad 114) used for deployment.
  2. Activation-quant scales are collected until Brevitas finishes its statistics window
     (collect_stats_steps, 300 by default) for BOTH the training-mode path and the inference path, so the
     YOLO26 one2one (NMS-free) head is calibrated too. Every scale is checked before training / saving / export.
  3. Loading a QAT checkpoint fails loudly if trained scales are missing, instead of silently keeping
     Brevitas's placeholder scale (the old run had 24 missing one2one input-quant scales).
  4. Quantized models are evaluated with Ultralytics' Conv+BN fusing disabled: AutoBackend.fuse() would
     otherwise replace QuantConv2d with plain float Conv2d and the "INT8" metrics would really be FP32.
  5. Calibration freezes BatchNorm running statistics.
"""
from __future__ import annotations

import csv
import random
import types
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

import brevitas.nn as qnn
from brevitas.quant import Int8ActPerTensorFloat, Int8WeightPerTensorFloat

DEFAULT_COLLECT_STEPS = 300


# --------------------------------------------------------------------------- surgery
def count_modules(module: nn.Module, cls) -> int:
    return sum(1 for m in module.modules() if isinstance(m, cls))


def replace_silu_with_relu(module: nn.Module) -> int:
    converted = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.ReLU(inplace=False))
            converted += 1
        else:
            converted += replace_silu_with_relu(child)
    return converted


def replace_convolutions(module: nn.Module) -> int:
    """Every Conv2d -> Brevitas QuantConv2d, symmetric per-tensor INT8 weights and INT8 input activations."""
    converted = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and not isinstance(child, qnn.QuantConv2d):
            q = qnn.QuantConv2d(
                child.in_channels, child.out_channels, child.kernel_size,
                stride=child.stride, padding=child.padding, dilation=child.dilation, groups=child.groups,
                bias=child.bias is not None, padding_mode=child.padding_mode,
                weight_quant=Int8WeightPerTensorFloat, weight_bit_width=8,
                input_quant=Int8ActPerTensorFloat, input_bit_width=8,
                return_quant_tensor=False,
            )
            q.weight.data.copy_(child.weight.detach())
            if child.bias is not None:
                q.bias.data.copy_(child.bias.detach())
            q.to(child.weight.device)
            setattr(module, name, q)
            converted += 1
        else:
            converted += replace_convolutions(child)
    return converted


@torch.no_grad()
def fold_batchnorms(module: nn.Module) -> int:
    """Fold Ultralytics Conv(conv, bn) pairs. Works for nn.Conv2d and Brevitas QuantConv2d."""
    folded = 0
    for child in module.modules():
        conv = getattr(child, "conv", None)
        bn = getattr(child, "bn", None)
        if not isinstance(conv, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d):
            continue
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        conv.weight.copy_(conv.weight * scale.reshape(-1, 1, 1, 1))
        conv.bias = nn.Parameter((bias - bn.running_mean) * scale + bn.bias)
        child.bn = nn.Identity()
        folded += 1
    return folded


def disable_fuse(model: nn.Module) -> nn.Module:
    """Stop Ultralytics AutoBackend from Conv+BN fusing (it would turn QuantConv2d back into float Conv2d)."""
    model.fuse = types.MethodType(lambda self, verbose=True: self, model)
    return model


# --------------------------------------------------------------------------- act-quant bookkeeping
def act_quant_modules(model: nn.Module):
    for name, m in model.named_modules():
        if isinstance(m, qnn.QuantConv2d):
            yield name, m


def collect_steps_needed(model: nn.Module) -> int:
    steps = [int(getattr(m, "collect_stats_steps")) for m in model.modules()
             if hasattr(m, "collect_stats_steps") and hasattr(m, "counter")]
    return (max(steps) if steps else DEFAULT_COLLECT_STEPS) + 2


def uninitialized_act_scales(model: nn.Module) -> list[str]:
    """Names of runtime-stats scaling modules that have not finished collecting statistics."""
    bad = []
    found = False
    for name, m in model.named_modules():
        if hasattr(m, "collect_stats_steps") and hasattr(m, "counter"):
            found = True
            if int(m.counter) <= int(m.collect_stats_steps):
                bad.append(name)
    if not found:  # fallback for other Brevitas versions: look for the saved value key
        keys = set(model.state_dict().keys())
        for name, _ in act_quant_modules(model):
            if not any(k.startswith(name + ".input_quant") and k.endswith("scaling_impl.value") for k in keys):
                bad.append(name + ".input_quant")
    return bad


# --------------------------------------------------------------------------- calibration
def letterbox(bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pw, ph = size - nw, size - nh
    img = cv2.copyMakeBorder(img, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def stratified_calibration_list(dataset_root: Path, total: int, seed: int) -> list[dict]:
    """Equal share per source; inside a source, half images with boxes and half without (when available)."""
    with open(dataset_root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    by = defaultdict(lambda: {"pos": [], "neg": []})
    for r in rows:
        by[r["source"]]["pos" if int(r["box_count"]) > 0 else "neg"].append(r)
    rng = random.Random(seed)
    sources = sorted(by)
    per_src = max(1, total // len(sources))
    picked = []
    for s in sources:
        pos, neg = by[s]["pos"][:], by[s]["neg"][:]
        rng.shuffle(pos)
        rng.shuffle(neg)
        want_pos = min(len(pos), per_src // 2) if pos else 0
        want_neg = min(len(neg), per_src - want_pos)
        want_pos = min(len(pos), per_src - want_neg)
        picked += pos[:want_pos] + neg[:want_neg]
    rng.shuffle(picked)
    return [{"source": r["source"], "image": str(dataset_root / r["image"]), "box_count": int(r["box_count"])}
            for r in picked]


def _set_calibration_mode(model: nn.Module, path: str) -> None:
    if path == "train":
        model.train()
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
                m.eval()
    else:  # inference path (YOLO26 end2end / one2one head); only the quant proxies collect stats
        model.eval()
        for _, m in act_quant_modules(model):
            m.input_quant.train()


@torch.no_grad()
def calibrate(model: nn.Module, images: list[str], device: torch.device, imgsz: int, batch: int,
              log=print) -> dict:
    """Run enough batches on both paths for Brevitas runtime statistics to finish, then verify."""
    if not images:
        raise ValueError("No calibration images.")
    steps = collect_steps_needed(model)
    cache: dict[str, torch.Tensor] = {}

    def load(p):
        if p not in cache:
            bgr = cv2.imread(p)
            if bgr is None:
                raise RuntimeError(f"Cannot read calibration image: {p}")
            cache[p] = torch.from_numpy(np.ascontiguousarray(letterbox(bgr, imgsz))).permute(2, 0, 1)
        return cache[p]

    was_training = model.training
    model.to(device)
    used = 0
    for path in ("train", "eval"):
        _set_calibration_mode(model, path)
        k = 0
        for step in range(steps):
            idx = [(k + i) % len(images) for i in range(batch)]
            k += batch
            x = torch.stack([load(images[i]) for i in idx]).to(device=device, dtype=torch.float32) / 255.0
            model(x)
            used = max(used, min(k, len(images)))
        log(f"  calibration path={path}: {steps} batches x {batch}")
    model.train(was_training)
    if not was_training:
        model.eval()
    bad = uninitialized_act_scales(model)
    if bad:
        raise RuntimeError(f"{len(bad)} activation-quant scales are still uninitialized, e.g. {bad[:3]}")
    return {"steps_per_path": steps, "batch": batch, "unique_images": used}


# --------------------------------------------------------------------------- checkpoints
def save_quant_state(model: nn.Module, path: Path, extra: dict | None = None) -> None:
    bad = uninitialized_act_scales(model)
    if bad:
        raise RuntimeError(f"Refusing to save: {len(bad)} uninitialized activation scales, e.g. {bad[:3]}")
    payload = {"model_state_dict": model.state_dict()}
    payload.update(extra or {})
    torch.save(payload, path)


def load_quant_state(model: nn.Module, path: Path, device) -> dict:
    payload = torch.load(path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(payload["model_state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in {path}: {unexpected[:5]}")
    if missing:
        raise RuntimeError(
            f"{len(missing)} keys missing in {path}, e.g. {missing[:3]}. "
            "This checkpoint was saved with uninitialized activation scales; rerun the QAT stage.")
    bad = uninitialized_act_scales(model)
    if bad:
        raise RuntimeError(f"Activation scales not restored after loading {path}: {bad[:3]}")
    return payload


# --------------------------------------------------------------------------- trainers
def make_trainers():
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class ReLUTrainer(DetectionTrainer):
        """Standard Ultralytics model build (nc taken from the dataset, pretrained weights transferred,
        detection head re-initialised for 2 classes), then every SiLU replaced by ReLU before training."""
        relu_layers = 0

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            type(self).relu_layers = replace_silu_with_relu(model)
            if type(self).relu_layers == 0:
                raise RuntimeError("No SiLU found to replace")
            return model

    class FixedModelTrainer(DetectionTrainer):
        """Train an already-built nn.Module."""
        fixed_model: nn.Module | None = None

        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.fixed_model is None:
                raise RuntimeError("fixed_model was not assigned")
            return self.fixed_model

    class QuantTrainer(FixedModelTrainer):
        """Brevitas modules are not picklable: save tensor state only; final eval is done by the pipeline."""

        def save_model(self):
            # Save the EMA weights: they are what Ultralytics validated to compute fitness.
            model = self.ema.ema if getattr(self, "ema", None) is not None else self.model
            payload = {"epoch": self.epoch, "best_fitness": self.best_fitness,
                       "train_args": {k: str(v) for k, v in vars(self.args).items()},
                       "metrics": self.metrics}
            save_quant_state(model, self.last, payload)
            if self.best_fitness == self.fitness:
                save_quant_state(model, self.best, payload)

        def final_eval(self):
            return None

    return ReLUTrainer, QuantTrainer
