# -*- coding: utf-8 -*-
"""v11o2o: QAT / post-fold fine-tuning that targets the YOLO26 one2one (NMS-free) head.

pipeline.py uses this when any of the QAT_* one2one keys below is set; with the defaults nothing changes
(every earlier .env gives the same training as before).

  QAT_VAL_HEAD=one2one    validation during QAT / post-fold (-> best.pt, early stopping, POSTFOLD_KEEP_BEST) uses the
                          one2one head (Detect.end2end=True, no NMS) instead of one2many + NMS
  QAT_O2M_GAIN / QAT_O2O_GAIN
                          fixed loss weights. Ultralytics' E2ELoss restarts its schedule in every new training
                          (o2m 0.8 -> 0.1, o2o 0.2 -> 0.9 over the epochs), so the 30-epoch QAT began again at
                          o2o = 0.2 and early-stopped at ~0.45. Empty = keep Ultralytics' schedule.
  QAT_O2O_DETACH=false    let the one2one loss reach the backbone/neck. YOLO26 detaches the one2one head's input
                          during training, so the shared (quantized) features only ever adapt to the one2many head.
                          NOTE: with AdamW a loss weight alone barely changes the one2one head (Adam normalizes the
                          gradient size per parameter), so QAT_O2O_GAIN only matters together with this switch.
  QAT_O2O_LR_MULT=10      learning-rate multiplier for the one2one head parameters (one2one_cv2 / one2one_cv3)
"""
from __future__ import annotations

import inspect
import textwrap

import torch.nn as nn


def settings(c: dict) -> dict:
    def fl(k):
        v = str(c.get(k, "")).strip()
        return float(v) if v else None

    s = {"val_head": (c.get("QAT_VAL_HEAD", "") or "one2many").strip().lower(),
         "o2m_gain": fl("QAT_O2M_GAIN"), "o2o_gain": fl("QAT_O2O_GAIN"),
         "o2o_detach": str(c.get("QAT_O2O_DETACH", "true")).strip().lower() not in ("0", "false", "no"),
         "o2o_lr_mult": fl("QAT_O2O_LR_MULT") or 1.0}
    if s["val_head"] not in ("one2many", "one2one"):
        raise SystemExit("QAT_VAL_HEAD 必須是 one2many 或 one2one")
    if (s["o2m_gain"] is None) != (s["o2o_gain"] is None):
        raise SystemExit("QAT_O2M_GAIN 和 QAT_O2O_GAIN 要一起設定（或都留空）")
    return s


def active(s: dict) -> bool:
    return (s["val_head"] == "one2one" or s["o2m_gain"] is not None or not s["o2o_detach"]
            or s["o2o_lr_mult"] != 1.0)


def detect_heads(model: nn.Module):
    return [m for m in model.modules() if getattr(m, "one2one_cv2", None) is not None and hasattr(m, "cv2")]


def set_head(model: nn.Module, head: str) -> int:
    """Same switch as eval_image_level.set_head: Detect.end2end=True -> one2one branch, top-k output."""
    hs = detect_heads(model)
    if head == "one2one" and not hs:
        raise SystemExit("模型沒有 one2one（NMS-free）分支")
    for h in hs:
        h.end2end = head == "one2one"
    return len(hs)


def nms_override(head: str) -> dict:
    """Validator argument that selects the head in this Ultralytics version (nms=False -> NMS-free head)."""
    if head != "one2one":
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return {"nms": False} if "nms" in DEFAULT_CFG_DICT else {}


# --------------------------------------------------------------------------- one2one input detach switch
_PATCHED = False
_DETACH_LINE = "x_detach = [xi.detach() for xi in x] if self.training else x"


def patch_detect_detach() -> bool:
    """Make Detect.forward honour a per-instance flag `o2o_detach` (default True = Ultralytics behaviour)."""
    global _PATCHED
    if _PATCHED:
        return True
    from ultralytics.nn.modules import head as H
    src = textwrap.dedent(inspect.getsource(H.Detect.forward))
    if _DETACH_LINE not in src:
        print("[o2o_qat][警告] 這個 Ultralytics 版本的 Detect.forward 找不到 one2one detach 那一行，QAT_O2O_DETACH=false 無效")
        return False
    src = src.replace(_DETACH_LINE, "x_detach = [xi.detach() for xi in x] if (self.training and "
                                    "getattr(self, 'o2o_detach', True)) else x")
    ns: dict = {}
    exec(compile(src, H.__file__, "exec"), H.__dict__, ns)
    H.Detect.forward = ns["forward"]
    _PATCHED = True
    return True


# --------------------------------------------------------------------------- trainer
def wrap_trainer(QuantTrainer, s: dict):
    """Subclass of qat_utils' QuantTrainer with the one2one settings applied."""
    from ultralytics.utils.torch_utils import unwrap_model

    class O2OQuantTrainer(QuantTrainer):
        cfg = s

        def _setup_train(self, *a, **k):
            r = super()._setup_train(*a, **k)
            m = unwrap_model(self.model)
            if not self.cfg["o2o_detach"]:
                if patch_detect_detach():
                    for h in detect_heads(m):
                        h.o2o_detach = False
                    print("[o2o_qat] one2one loss 會回傳到 backbone/neck（QAT_O2O_DETACH=false）")
            if self.cfg["o2m_gain"] is not None:
                crit = m.init_criterion()
                if hasattr(crit, "o2m") and hasattr(crit, "o2o"):
                    crit.o2m, crit.o2o = self.cfg["o2m_gain"], self.cfg["o2o_gain"]
                    crit.update = lambda: None  # keep the gains fixed (Ultralytics calls this every epoch)
                    m.criterion = crit
                    print(f"[o2o_qat] loss = {crit.o2m} × one2many + {crit.o2o} × one2one（固定）")
                else:
                    print(f"[o2o_qat][警告] {type(crit).__name__} 沒有 o2m/o2o 權重，QAT_O2M_GAIN/QAT_O2O_GAIN 無效")
            return r

        def build_optimizer(self, model, *a, **k):
            opt = super().build_optimizer(model, *a, **k)
            mult = self.cfg["o2o_lr_mult"]
            if mult == 1.0:
                return opt
            ids = set()
            for h in detect_heads(unwrap_model(model)):
                for sub in (h.one2one_cv2, h.one2one_cv3):
                    ids |= {id(p) for p in sub.parameters()}
            moved = 0
            for g in list(opt.param_groups):
                keep = [p for p in g["params"] if id(p) not in ids]
                mine = [p for p in g["params"] if id(p) in ids]
                if not mine:
                    continue
                g["params"] = keep
                ng = {k2: v for k2, v in g.items() if k2 != "params"}
                ng["lr"] = g["lr"] * mult
                ng["params"] = mine
                opt.add_param_group(ng)
                moved += len(mine)
            opt.param_groups[:] = [g for g in opt.param_groups if g["params"]]
            print(f"[o2o_qat] one2one head {moved} 個參數 lr × {mult:g}")
            return opt

        def validate(self):
            ema = getattr(getattr(self, "ema", None), "ema", None)
            if ema is not None:
                set_head(ema, self.cfg["val_head"])
            r = super().validate()
            if ema is not None and not getattr(self, "_o2o_logged", False):
                self._o2o_logged = True
                used = "one2one" if any(h.end2end for h in detect_heads(ema)) else "one2many"
                print(f"[o2o_qat] 這次 val 實際用的 head：{used}（設定 {self.cfg['val_head']}）")
                if used != self.cfg["val_head"]:
                    raise RuntimeError("val head 跟設定不一致，請把 log 傳給 Claude")
            return r

    return O2OQuantTrainer


# --------------------------------------------------------------------------- deployment graph with ONLY the one2one head
def make_o2o_only(model: nn.Module, export: bool = True) -> int:
    """Keep only the one2one (NMS-free) branch: one2one_cv2/cv3 take the place of cv2/cv3 and the one2many convs are
    dropped. Output = (B, 4 + nc, anchors): decoded boxes (xywh, input pixels) + sigmoid class scores of the one2one
    head, no TopK / NMS in the graph. Image score of a class = max over anchors (identical to the max of the
    end2end top-k output). export=True -> forward returns the tensor only (no raw prediction dict)."""
    hs = detect_heads(model)
    if not hs:
        raise SystemExit("模型沒有 one2one（NMS-free）分支")
    for h in hs:
        box, cls = h.one2one_cv2, h.one2one_cv3
        h.one2one_cv2 = None
        h.one2one_cv3 = None
        h.cv2, h.cv3 = box, cls
        h.end2end = False
        h.export = export
    return len(hs)
