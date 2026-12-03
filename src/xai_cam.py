# -*- coding: utf-8 -*-
"""XAI 解釋熱力圖（Grad-CAM / HiResCAM / EigenCAM）＋ 量化指標，給 YOLO26n（FP32 ReLU 與 Brevitas INT8）用。

和 pipeline.py、qat_utils.py 放在同一個資料夾，讀同一個 .env，自動找到該 run 的權重與資料集。

    # 最常用：v4b 的 INT8 部署模型，看 test 上「漏掉的息肉」模型在看哪裡，並和 FP32 並排比較
    python xai_cam.py --env .\\pipeline_v4b_neg10.env --pick fn --cls polyp --n 30

    # 隨機抽 test / test_external 的出血與息肉陽性影像（每個 split、每類 20 張，依來源平均抽）
    python xai_cam.py --env .\\pipeline_v4b_neg10.env --pick random --n 20

    # 任意影像（資料夾或清單檔，例如新的膠囊影片截圖；沒有真值就只畫熱力圖）
    python xai_cam.py --env .\\pipeline_v4b_neg10.env --images D:\\some\\frames --name demo_frames

方法
  * 2026-12-03 修正：影像分數改用 end2end 偵測輸出（和 eval_image_level.py 相同）；梯度目標改為在 Detect 的輸入特徵上
    重算 one2one 類別 logit（不再退回 one2many 分支）。舊版 INT8 部署模型的息肉分數約 0.01、CAM≈0 就是這個問題。
    xai_metrics.csv 的 target_score_gap = CAM 目標 logit 與 end2end 分數的差，正常應 ≈0。
  * Grad-CAM（gradcam）：類別專屬。目標 = 該類別在 one2one（NMS-free，部署用）分支上，信心 ≥ --conf 的所有
    anchor 的 logit 總和；若該類別沒有任何偵測，就用信心最高的那一個 anchor（= 解釋「模型最接近認為有病灶的位置」，
    用來看漏判）。梯度對 Detect 的三個輸入特徵圖（P3/P4/P5，stride 8/16/32）計算，三層結果放大到原圖後相加。
  * HiResCAM（hirescam）：同上，但用逐點 梯度×特徵 取代通道平均權重，對偵測模型通常比 Grad-CAM 更貼近框。
  * EigenCAM（eigencam）：不需梯度、不分類別，取特徵圖第一主成分；看模型整體「注意力」。
  * --per-box：另外對每個偵測框（最多 --max-boxes 個）各畫一張只針對該框的 Grad-CAM。
  INT8 模型的梯度透過 Brevitas 的 STE 回傳；FP32 與 INT8 用同樣的影像，可以直接比較量化後注意力有沒有偏掉。

量化指標（寫在 xai_metrics.csv、xai_summary.md；論文可用）
  * energy_in_gt：熱力圖能量落在該類別真值框內的比例（0–1）。和 gt_area_frac（框面積佔畫面比例）比，
    energy_in_gt / gt_area_frac > 1 代表比隨機更集中在病灶上。
  * pointing_hit：熱力圖最大值是否落在真值框內（Pointing game，框外擴 --point-tol 像素容許）。
  * fp32_vs_int8_corr：同一張影像、同一方法與類別，FP32 與 INT8 熱力圖的 Pearson 相關（量化對解釋的影響）。

輸出：runs\\<RUN_TAG>\\results\\xai\\<name>\\
  panels\\<split>\\<cls>_<pick>\\*.jpg   每張影像一張圖：列 = 模型，欄 = 原圖＋框 | 各方法×各類別熱力圖
  boxes\\...                             --per-box 時每個偵測框各一張
  xai_metrics.csv、xai_summary.md、index.html（瀏覽用，所有面板圖排成一頁）
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = {0: "bleeding", 1: "polyp"}
CLS_ID = {v: k for k, v in CLASSES.items()}
COLONOSCOPY_SOURCES = {"polypgen", "real_colon"}
SPLITS = ["val", "test", "test_external"]
MODELS = ["fp32_relu", "fp32_silu", "int8_qat_bn_unfolded", "int8_deploy_folded"]
METHODS = ["gradcam", "hirescam", "eigencam"]
CLASS_AWARE = {"gradcam", "hirescam"}
# BGR
GT_COLOR = (0, 220, 0)
PRED_COLOR = {0: (40, 40, 255), 1: (255, 160, 0)}
EXTRA_RECTS: list = []  # --mask-rects：額外要塗掉的矩形（原圖比例座標 x1,y1,x2,y2）
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def log(m=""):
    print(m, flush=True)


# --------------------------------------------------------------------------- data
def domain_of(r):
    m = (r.get("modality") or "").strip().lower()
    if r.get("source") in COLONOSCOPY_SOURCES or m == "colonoscopy":
        return "colonoscopy"
    return "capsule"


def read_bgr(path: Path):
    import cv2
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise RuntimeError(f"讀不到影像：{path}")
    return img


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img.with_suffix(".txt")


def read_gt(img: Path, w: int, h: int):
    """YOLO txt -> list of (cls, x1, y1, x2, y2) in original pixels."""
    lp = label_path(img)
    out = []
    if not lp.exists():
        return out
    for line in lp.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
        out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def manifest_rows(ctx, splits):
    with open(ctx.dataset / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] in splits]


def explicit_rows(spec: str, dataset: Path):
    p = Path(spec)
    if p.is_dir():
        files = sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT)
    elif p.is_file():
        files = []
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line:
                q = Path(line)
                files.append(q if q.is_absolute() else dataset / q)
    else:
        raise SystemExit(f"--images 找不到：{spec}")
    rows = []
    for q in files:
        rows.append({"image": str(q), "split": "custom", "source": q.parent.name, "bleeding_boxes": "",
                     "polyp_boxes": "", "_abs": str(q)})
    return rows


def img_path(ctx, r) -> Path:
    return Path(r["_abs"]) if r.get("_abs") else ctx.dataset / r["image"]


def has_cls(r, cname):
    v = r.get(f"{cname}_boxes", "")
    return v != "" and int(v) > 0


# --------------------------------------------------------------------------- model
def load_model(ctx, name):
    import torch.nn as nn  # noqa: F401
    from ultralytics import YOLO
    import pipeline as P
    from qat_utils import load_quant_state
    if name in ("fp32_relu", "fp32_silu"):
        ck = ctx.ckpt(name)
        if not ck.exists():
            return None
        m = YOLO(str(ck)).model.float()
    elif name == "int8_qat_bn_unfolded":
        ck = ctx.ckpt("int8_qat")
        if not ck.exists() or ctx.mode != "qat_then_fold":
            return None
        _, m, _ = P.build_quant(ctx, fold_first=False)
        load_quant_state(m, ck, ctx.torch_device())
    elif name == "int8_deploy_folded":
        dep = ctx.runs / "int8_deploy" / "weights" / "best.pt"
        if not dep.exists():
            return None
        _, m = P.build_deploy(ctx, dep)
    else:
        raise SystemExit(f"不認得的模型：{name}（可用：{', '.join(MODELS)}）")
    m = m.to(ctx.torch_device()).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def find_detect(model):
    det = None
    for mod in model.modules():
        if hasattr(mod, "nc") and hasattr(mod, "stride") and (hasattr(mod, "cv3") or hasattr(mod, "one2one_cv3")):
            det = mod
    if det is None:
        raise SystemExit("找不到 Detect head")
    return det


def letterbox_params(h, w, size):
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    return s, (size - nw) // 2, (size - nh) // 2, nw, nh


def split_output(out):
    """Model output -> (y_end2end (B,N,6) or None, raw preds dict or None)."""
    import torch
    y, raw = out, None
    if isinstance(out, (list, tuple)) and len(out) == 2 and isinstance(out[1], dict):
        y, raw = out
    elif isinstance(out, dict):
        raw = out
        y = None
    while isinstance(y, (list, tuple)):
        y = y[0]
    if y is not None and not (torch.is_tensor(y) and y.ndim == 3):
        y = None
    return y, raw


def raw_logits(raw, branch, nc):
    """(1, nc, A) class logits from the raw prediction dict of a given branch."""
    import torch
    if raw is None:
        return None
    d = raw.get(branch, raw if "scores" in raw else None)
    if d is None:
        return None
    if isinstance(d, dict) and torch.is_tensor(d.get("scores")):
        return d["scores"]
    if isinstance(d, (list, tuple)) and d and torch.is_tensor(d[0]) and d[0].ndim == 4:  # older per-level layout
        b = d[0].shape[0]
        return torch.cat([t.view(b, t.shape[1], -1)[:, -nc:] for t in d], -1)
    return None


def detections(y, conf, nc):
    """End2end output (1,N,6) -> list of (cls, score, x1,y1,x2,y2) in letterbox pixels."""
    if y is None:
        return []
    if y.shape[-1] != 6:  # raw (1, 4+nc, A) non-end2end: take per-anchor max, simple NMS
        import torch
        import torchvision
        p = y[0].detach()
        boxes_xywh, sc = p[:4].T, p[4:4 + nc].T
        s, c = sc.max(1)
        keep = s >= conf
        if not keep.any():
            return []
        b = boxes_xywh[keep]
        b = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        s, c = s[keep], c[keep]
        k = torchvision.ops.batched_nms(b, s, c, 0.6)[:100]
        return [(int(c[i]), float(s[i]), *map(float, b[i])) for i in k]
    d = y[0].detach().float().cpu().numpy()
    return [(int(round(r[5])), float(r[4]), *map(float, r[:4])) for r in d if r[4] >= conf]


class CamEngine:
    """Hooks the Detect inputs (P3/P4/P5) and computes CAMs for one image at a time."""

    def __init__(self, model, imgsz, device):
        self.model, self.imgsz, self.device = model, imgsz, device
        self.det = find_detect(model)
        self.nc = int(self.det.nc)
        self.acts, self.grads = [], []
        self.branch = "one2one" if getattr(self.det, "one2one_cv3", None) is not None else "one2many"
        self.warned = False
        self.warned_gap = False
        self.det.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module, args):
        feats = args[0]
        self.acts = list(feats)
        self.grads = [None] * len(feats)
        for i, t in enumerate(feats):
            if t.requires_grad:
                t.register_hook(self._make_grad_hook(i))

    def _make_grad_hook(self, i):
        def hook(g):
            self.grads[i] = g
        return hook

    def forward(self, x):
        import torch
        x = x.clone().requires_grad_(True)  # guarantees an autograd graph even when every weight is frozen
        with torch.enable_grad():
            out = self.model(x)
        y, raw = split_output(out)
        return y, raw

    def o2o_logits(self):
        """(1, nc, A) one2one (deployed, NMS-free) class logits recomputed on the hooked Detect inputs.

        Detect.forward may run the one2one head on detached features (and some ultralytics versions always do),
        so its own output has no gradient. Re-running only one2one_cv3 on the same feature tensors gives the
        exact logits the end2end detections come from, with a gradient path back to P3/P4/P5."""
        import torch
        cls = getattr(self.det, "one2one_cv3", None)
        if cls is None or not self.acts:
            return None
        b = self.acts[0].shape[0]
        with torch.enable_grad():
            return torch.cat([cls[i](self.acts[i]).view(b, self.nc, -1) for i in range(len(self.acts))], -1)

    def logits(self, raw):
        lg = raw_logits(raw, self.branch, self.nc)
        if lg is None and self.branch == "one2one":
            lg = raw_logits(raw, "one2many", self.nc)
        if lg is None:
            raise SystemExit("無法從模型輸出取得各 anchor 的類別 logit（ultralytics 版本差異？請回報錯誤訊息）")
        return lg

    def grad_cams(self, target, methods):
        """Backprop `target` (scalar) and return {method: (H,W) cam at imgsz} for gradient methods."""
        import torch
        for i in range(len(self.grads)):
            self.grads[i] = None
        self.model.zero_grad(set_to_none=True)
        target.backward(retain_graph=True)
        ok = [g is not None and float(g.abs().sum()) > 0 for g in self.grads]
        res = {}
        for m in methods:
            acc = torch.zeros(self.imgsz, self.imgsz, device=target.device)
            for a, g, good in zip(self.acts, self.grads, ok):
                if not good:
                    continue
                a0, g0 = a.detach()[0].float(), g[0].float()
                if m == "gradcam":
                    cam = (g0.mean((1, 2))[:, None, None] * a0).sum(0)
                else:  # hirescam
                    cam = (g0 * a0).sum(0)
                cam = torch.relu(cam)
                acc += torch.nn.functional.interpolate(cam[None, None], size=(self.imgsz, self.imgsz),
                                                       mode="bilinear", align_corners=False)[0, 0]
            res[m] = acc.cpu().numpy()
        return res, any(ok)

    def eigen_cam(self):
        import torch
        acc = np.zeros((self.imgsz, self.imgsz), np.float32)
        for a in self.acts:
            a0 = a.detach()[0].float()
            c, h, w = a0.shape
            flat = a0.reshape(c, -1).T
            flat = flat - flat.mean(0, keepdim=True)
            try:
                _, _, vt = torch.linalg.svd(flat, full_matrices=False)
            except Exception:
                continue
            proj = (flat @ vt[0]).reshape(h, w)
            if proj.max() < -proj.min():
                proj = -proj
            proj = torch.relu(proj)
            if proj.max() > 0:
                proj = proj / proj.max()
            acc += torch.nn.functional.interpolate(proj[None, None], size=(self.imgsz, self.imgsz),
                                                   mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return acc / max(1, len(self.acts))


def run_image(engine, bgr, methods, classes, conf, per_box, max_boxes):
    """Returns dict with detections and cams (letterbox space)."""
    import torch
    from qat_utils import letterbox
    x = torch.from_numpy(np.ascontiguousarray(letterbox(bgr, engine.imgsz))).permute(2, 0, 1)[None]
    x = x.float().div_(255).to(engine.device)
    y, raw = engine.forward(x)
    nc = engine.nc
    dets = detections(y, conf, nc)
    lg = engine.o2o_logits() if engine.branch == "one2one" else None
    if lg is None:  # model without a one2one head (non-end2end) -> raw branch logits
        lg = engine.logits(raw)
    lg = lg[0]  # (nc, A)
    prob = lg.sigmoid()
    e2e = y is not None and y.shape[-1] == 6
    out = {"dets": dets, "cams": {}, "score": {}, "score_gap": {}, "box_cams": []}
    gmethods = [m for m in methods if m in CLASS_AWARE]
    for cname in classes:
        c = CLS_ID[cname]
        p = prob[c]
        pmax = float(p.detach().max())
        if e2e:  # image score = same definition as eval_image_level.py (max end2end confidence of this class)
            yc = y[0].detach()
            sel_c = yc[:, 5].round() == c
            sc = float(yc[sel_c, 4].max()) if bool(sel_c.any()) else 0.0
            out["score_gap"][cname] = abs(sc - pmax) if bool(sel_c.any()) else 0.0
        else:
            sc = pmax
            out["score_gap"][cname] = 0.0
        out["score"][cname] = sc
        if out["score_gap"][cname] > 0.02 and not engine.warned_gap:
            log(f"  ! {cname}：CAM 目標 logit（max {pmax:.3f}）和 end2end 偵測分數（{sc:.3f}）不一致，請回報")
            engine.warned_gap = True
        if not gmethods:
            continue
        sel = p >= conf
        if not bool(sel.any()):
            sel = torch.zeros_like(sel)
            sel[int(p.argmax())] = True
        target = lg[c][sel].sum()
        cams, ok = engine.grad_cams(target, gmethods)
        if not ok and not engine.warned:
            log(f"  ! {cname}：CAM 目標沒有梯度回到特徵圖（熱力圖會是 0），請回報")
            engine.warned = True
        for m, cam in cams.items():
            out["cams"][(m, cname)] = cam
    if "eigencam" in methods:
        out["cams"][("eigencam", "all")] = engine.eigen_cam()
    if per_box and gmethods and dets:
        m0 = gmethods[0]
        for d in sorted(dets, key=lambda d: -d[1])[:max_boxes]:
            c, s = d[0], d[1]
            a = int((prob[c] - s).abs().argmin())  # the anchor that produced this end2end detection
            cams, _ = engine.grad_cams(lg[c, a], [m0])
            out["box_cams"].append((d, m0, cams[m0]))
    engine.model.zero_grad(set_to_none=True)
    engine.acts, engine.grads = [], []
    return out


# --------------------------------------------------------------------------- geometry / metrics
def to_original(cam, h, w, imgsz):
    import cv2
    s, px, py, nw, nh = letterbox_params(h, w, imgsz)
    crop = cam[py:py + nh, px:px + nw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def det_to_original(d, h, w, imgsz):
    s, px, py, _, _ = letterbox_params(h, w, imgsz)
    c, sc, x1, y1, x2, y2 = d
    f = lambda v, p, lim: float(np.clip((v - p) / s, 0, lim))  # noqa: E731
    return c, sc, f(x1, px, w), f(y1, py, h), f(x2, px, w), f(y2, py, h)


def norm01(cam):
    mx = float(cam.max()) if cam.size else 0.0
    return cam / mx if mx > 0 else np.zeros_like(cam)


def box_mask(boxes, h, w, tol=0):
    m = np.zeros((h, w), bool)
    for (_, x1, y1, x2, y2) in boxes:
        a, b = max(0, int(math.floor(x1)) - tol), max(0, int(math.floor(y1)) - tol)
        c, d = min(w, int(math.ceil(x2)) + tol), min(h, int(math.ceil(y2)) + tol)
        m[b:d, a:c] = True
    return m


def cam_metrics(cam, gt_boxes, tol):
    h, w = cam.shape
    if not gt_boxes:
        return {}
    m = box_mask(gt_boxes, h, w)
    tot = float(cam.sum())
    area = float(m.mean())
    e = float(cam[m].sum() / tot) if tot > 0 else 0.0
    iy, ix = np.unravel_index(int(cam.argmax()), cam.shape)
    hit = bool(box_mask(gt_boxes, h, w, tol)[iy, ix]) if tot > 0 else False
    return {"energy_in_gt": e, "gt_area_frac": area, "energy_ratio": (e / area) if area > 0 else "",
            "pointing_hit": int(hit)}


def fov_mask(bgr, thr=20, erode_frac=0.01):
    """有效視野（膠囊的圓形／八角形影像區）遮罩。回傳 (bool mask, 是否偵測到黑框)。
    亮度 > thr 的像素 → 開運算（4% 邊長）去掉文字 → 取最大連通區 → 凸包填滿（洞、暗色病灶也算在內）→ 內縮 erode_frac。
    浮水印文字、角落灰色 UI 方塊是另外的小連通區，所以會落在遮罩外。"""
    import cv2
    h, w = bgr.shape[:2]
    full = np.ones((h, w), bool)
    v = bgr.max(2)
    m = (v > thr).astype(np.uint8)
    k = max(5, int(min(h, w) * 0.04) | 1)  # 開運算核夠大才能去掉貼著視野邊緣的粗體浮水印字
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return full, False
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.2 * h * w:
        return full, False
    comp = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    fov = np.zeros((h, w), np.uint8)
    cv2.fillPoly(fov, [hull], 1)
    e = int(round(min(h, w) * erode_frac))
    if e > 0:
        fov = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    fov = fov.astype(bool)
    found = fov.mean() <= 0.97  # > 0.97 = 沒有黑框的全畫面影像
    if not found:
        fov = full.copy()
    for (x1, y1, x2, y2) in EXTRA_RECTS:  # 例如壓在視野內的浮水印字
        fov[int(y1 * h):int(math.ceil(y2 * h)), int(x1 * w):int(math.ceil(x2 * w))] = False
        found = True
    return fov, found


def apply_mask(bgr, fov, fill):
    """fill: mean = 視野外全部填視野內平均色（黑框＋浮水印都消失）；black = 視野外全部填 0（只去掉浮水印／UI，保留黑框）；
    gray = 填 114（letterbox 的灰）。"""
    out = bgr.copy()
    if fov.all():
        return out
    if fill == "mean":
        col = bgr[fov].reshape(-1, 3).mean(0)
    elif fill == "black":
        col = np.zeros(3)
    elif fill == "gray":
        col = np.full(3, 114.0)
    else:
        raise SystemExit(f"不認得的遮罩填色：{fill}（mean / black / gray）")
    out[~fov] = np.round(col).astype(np.uint8)
    return out


def outside_energy(cam, fov):
    tot = float(cam.sum())
    return float(cam[~fov].sum() / tot) if tot > 0 and not fov.all() else 0.0


def pearson(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- drawing
def overlay(bgr, cam01, alpha=0.45):
    import cv2
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam01, 0, 1)), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, heat, alpha, 0)


def draw_boxes(img, gt, dets, thick):
    import cv2
    for (c, x1, y1, x2, y2) in gt:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GT_COLOR, thick)
    for (c, s, x1, y1, x2, y2) in dets:
        col = PRED_COLOR.get(c, (255, 255, 255))
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, thick)
        put_label(img, f"{CLASSES.get(c, c)} {s:.2f}", int(x1), max(12, int(y1) - 4), col)
    return img


def put_label(img, text, x, y, col, scale=None):
    import cv2
    scale = scale or max(0.45, img.shape[1] / 900)
    th = max(1, int(round(scale * 2)))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def title_bar(text, width, h=30):
    import cv2
    bar = np.full((h, width, 3), 255, np.uint8)
    scale = 0.5 if width >= 300 else 0.4
    cv2.putText(bar, text[: int(width / (9 * scale / 0.5))], (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (20, 20, 20), 1, cv2.LINE_AA)
    return bar


def make_panel(bgr_disp, model_rows, columns, gt_disp, header):
    """model_rows: list of (model, dets_disp, {col_key: cam01_disp}, {col_key: score})."""
    import cv2
    H, W = bgr_disp.shape[:2]
    thick = max(1, int(round(W / 320)))
    rows = []
    for mname, dets, cams, scores in model_rows:
        tiles = [np.vstack([title_bar(f"{mname} | input  GT=green", W),
                            draw_boxes(bgr_disp.copy(), gt_disp, dets, thick)])]
        for key in columns:
            m, cname = key
            if key not in cams:
                tile = np.full((H, W, 3), 200, np.uint8)
            else:
                tile = draw_boxes(overlay(bgr_disp, cams[key]), gt_disp, [], thick)
            sc = scores.get(cname)
            label = f"{m} {cname}" + (f"  max={sc:.2f}" if sc is not None else "")
            tiles.append(np.vstack([title_bar(label, W), tile]))
        rows.append(np.hstack(tiles))
    sep = np.full((4, rows[0].shape[1], 3), 255, np.uint8)
    body = np.vstack([r if i == 0 else np.vstack([sep, r]) for i, r in enumerate(rows)])
    return np.vstack([title_bar(header, body.shape[1], 34), body])


def imwrite(path: Path, img):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(str(path))


# --------------------------------------------------------------------------- selection
def quick_scores(engine, ctx, rows, batch=16):
    """Image-level max confidence per class (same definition as eval_image_level.py)."""
    import torch
    from qat_utils import letterbox
    sc = np.zeros((len(rows), len(CLASSES)), np.float32)
    for s in range(0, len(rows), batch):
        imgs = [letterbox(read_bgr(img_path(ctx, r)), ctx.imgsz) for r in rows[s:s + batch]]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).permute(0, 3, 1, 2).float().div_(255)
        with torch.no_grad():
            y, raw = split_output(engine.model(x.to(engine.device)))
        if y is not None and y.shape[-1] == 6:
            for c in CLASSES:
                sc[s:s + len(imgs), c] = torch.where(y[..., 5].round() == c, y[..., 4],
                                                     torch.zeros_like(y[..., 4])).amax(1).cpu().numpy()
        else:
            lg = engine.logits(raw)
            sc[s:s + len(imgs)] = lg.sigmoid().amax(2).float().cpu().numpy()
        if (s // batch) % 50 == 0:
            log(f"    選圖用推論 {min(s + batch, len(rows))}/{len(rows)}")
    return sc


def cached_scores(ctx, mname, rows):
    p = ctx.results / "image_level" / f"scores_{mname}.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8-sig", newline="") as f:
        d = {r["image"]: (float(r["bleeding_score"]), float(r["polyp_score"])) for r in csv.DictReader(f)}
    if not all(r["image"] in d for r in rows):
        return None
    log(f"  選圖分數重用 {p}")
    return np.array([d[r["image"]] for r in rows], np.float32)


def round_robin(rows, n, rng):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out, keys = [], sorted(by)
    while len(out) < n and any(by[k] for k in keys):
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def select(rows, scores, split, cname, pick, n, conf, rng):
    c = CLS_ID[cname]
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    pos = [i for i in idx if has_cls(rows[i], cname)]
    neg = [i for i in idx if not has_cls(rows[i], cname)]
    n = n if n > 0 else 10 ** 9
    if pick == "random":
        return round_robin([rows[i] for i in pos], n, rng)
    if pick == "all":
        return [rows[i] for i in pos][:n]
    if pick == "tp":
        cand = [i for i in pos if scores[i, c] >= conf]
        return round_robin([rows[i] for i in cand], n, rng)
    if pick == "fn":
        cand = sorted((i for i in pos if scores[i, c] < conf), key=lambda i: scores[i, c])
        return [rows[i] for i in cand][:n]
    if pick == "fp":
        cand = sorted((i for i in neg if scores[i, c] >= conf), key=lambda i: -scores[i, c])
        return [rows[i] for i in cand][:n]
    raise SystemExit(f"不認得的 --pick：{pick}")


# --------------------------------------------------------------------------- mask test
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def infer_batch(engine, bgrs, imgsz, conf):
    """No-grad inference -> list of (class max scores [nc], detections in original pixels)."""
    import torch
    from qat_utils import letterbox
    x = torch.from_numpy(np.ascontiguousarray(np.stack([letterbox(b, imgsz) for b in bgrs]))).permute(0, 3, 1, 2)
    x = x.float().div_(255).to(engine.device)
    with torch.no_grad():
        y, raw = split_output(engine.model(x))
    engine.acts, engine.grads = [], []
    lg = engine.logits(raw).sigmoid().float()
    res = []
    for i, b in enumerate(bgrs):
        h, w = b.shape[:2]
        sc = lg[i].amax(1).cpu().numpy()
        yi = y[i:i + 1] if y is not None else None
        if yi is not None and yi.shape[-1] == 6:  # same definition as eval_image_level (end2end output)
            for c in range(engine.nc):
                sel = yi[0, :, 5].round() == c
                sc[c] = float(yi[0, sel, 4].max()) if bool(sel.any()) else 0.0
        dets = [det_to_original(d, h, w, imgsz) for d in detections(yi, conf, engine.nc)]
        res.append((sc, dets))
    return res


def gt_found(gt, dets, c, conf, thr=0.5):
    g = [b[1:] for b in gt if b[0] == c]
    d = [x[2:] for x in dets if x[0] == c and x[1] >= conf]
    return sum(1 for b in g if any(iou(b, q) >= thr for q in d)), len(g)


def run_mask_test(ctx, engines, models, jobs, fills, conf, out: Path, n_preview, display, batch=8):
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    uniq = {}
    for r, sp, cname, pick in jobs:
        uniq.setdefault(r["image"], (r, []))[1].append((cname, pick))
    items = list(uniq.values())
    log(f"  遮罩測試：{len(items)} 張影像 × {len(models)} 模型 × (原圖 + {len(fills)} 種遮罩)")
    rows, previews = [], 0
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        data = []
        for r, picks in chunk:
            p = img_path(ctx, r)
            bgr = read_bgr(p)
            h, w = bgr.shape[:2]
            fov, found = fov_mask(bgr)
            data.append((r, picks, p, bgr, read_gt(p, w, h), fov, found,
                         {f: apply_mask(bgr, fov, f) for f in fills}))
        results = {}
        for mname in models:
            eng = engines[mname]
            results[(mname, "orig")] = infer_batch(eng, [d[3] for d in data], ctx.imgsz, conf)
            for f in fills:
                results[(mname, f)] = infer_batch(eng, [d[7][f] for d in data], ctx.imgsz, conf)
        for j, (r, picks, p, bgr, gt, fov, found, masked) in enumerate(data):
            for mname in models:
                so, do = results[(mname, "orig")][j]
                for f in fills:
                    sm, dm = results[(mname, f)][j]
                    for cname, pick in picks:
                        classes = [cname] if cname else list(CLS_ID)
                        for cn in classes:
                            c = CLS_ID[cn]
                            fo, ng = gt_found(gt, do, c, conf)
                            fm, _ = gt_found(gt, dm, c, conf)
                            rows.append({"image": r["image"], "split": r["split"], "source": r.get("source", ""),
                                         "domain": domain_of(r), "pick": pick, "model": mname, "fill": f,
                                         "class": cn, "border_found": int(found),
                                         "fov_area_frac": f"{fov.mean():.4f}", "gt_boxes": ng,
                                         "score_orig": f"{so[c]:.4f}", "score_masked": f"{sm[c]:.4f}",
                                         "delta": f"{sm[c] - so[c]:.4f}",
                                         "pos_orig": int(so[c] >= conf), "pos_masked": int(sm[c] >= conf),
                                         "gt_found_orig": fo, "gt_found_masked": fm,
                                         "other_score_orig": f"{so[1 - c]:.4f}",
                                         "other_score_masked": f"{sm[1 - c]:.4f}"})
            if previews < n_preview:
                previews += 1
                h, w = bgr.shape[:2]
                ds = display / w
                dw, dh = display, max(1, int(round(h * ds)))
                tiles = []
                for key, img in [("orig", bgr)] + [(f, masked[f]) for f in fills]:
                    t = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
                    if key == "orig" and found:
                        cnts, _ = cv2.findContours(cv2.resize(fov.astype(np.uint8), (dw, dh),
                                                              interpolation=cv2.INTER_NEAREST),
                                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(t, cnts, -1, (0, 255, 255), 2)
                    txt = []
                    for mname in models:
                        sc = results[(mname, key)][j][0]
                        txt.append(f"{mname[:4]} B{sc[0]:.2f} P{sc[1]:.2f}")
                    gd = [(g[0], g[1] * ds, g[2] * ds, g[3] * ds, g[4] * ds) for g in gt]
                    t = draw_boxes(t, gd, [], max(1, int(round(dw / 320))))
                    tiles.append(np.vstack([title_bar(f"{key} | " + "  ".join(txt), dw), t]))
                head = title_bar(f"{r['split']} | {r.get('source', '')} | {p.name}", dw * len(tiles), 34)
                imwrite(out / "previews" / f"{previews:03d}_{p.stem}.jpg", np.vstack([head, np.hstack(tiles)]))
        log(f"    {min(s + batch, len(items))}/{len(items)}")
    write_csv(out / "mask_test.csv", rows)
    summarize_mask(rows, out, conf, fills, models)
    return rows


def summarize_mask(rows, out: Path, conf, fills, models):
    g = defaultdict(list)
    for r in rows:
        for grp in (r["split"], f"{r['split']}__{r['domain']}"):
            g[(r["model"], r["class"], r["fill"], grp)].append(r)
    L = ["# 遮罩邊框測試（黑框／浮水印塗掉前後的分數變化）", "",
         f"- 門檻 conf = {conf}；遮罩：" + "、".join({'mean': 'mean＝視野外全部填視野內平均色（黑框與浮水印都消失）',
                                                   'black': 'black＝視野外全部填黑（只去掉浮水印與 UI 方塊，黑框保留）',
                                                   'gray': 'gray＝視野外填 114 灰'}[f] for f in fills),
         "- 分數 = 該類別在影像上最高的偵測信心（同 eval_image_level）。Δ = 遮罩後 − 原圖。",
         "- 翻轉率 = 原圖判陽性（≥ conf）的影像中，遮罩後掉到門檻以下的比例。框召回 = 真值框被 IoU≥0.5 的同類偵測找到的比例。",
         "- 判讀：Δ 接近 0、翻轉率很低 → 熱力圖邊緣熱點是 CAM 方法的假象（例如 Grad-CAM 的通道平均權重＋零填補邊界），"
         "模型實際沒有靠邊框；Δ 明顯為負、翻轉率高 → 模型確實在用邊框／浮水印當捷徑。"
         "black 與 mean 的差別可以再分出是「浮水印」還是「黑框本身」造成的。", "",
         "| 模型 | 類別 | 遮罩 | 分組 | 影像數 | 有黑框 | 原圖分數 | 遮罩後 | 平均 Δ | Δ 中位數 | Δ<−0.1 | 翻轉率 | 框召回 原→遮罩 |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k in sorted(g):
        rs = g[k]
        so = np.array([float(r["score_orig"]) for r in rs])
        sm = np.array([float(r["score_masked"]) for r in rs])
        d = sm - so
        po = np.array([r["pos_orig"] for r in rs]) == 1
        pm = np.array([r["pos_masked"] for r in rs]) == 1
        flip = f"{(po & ~pm).sum()}/{po.sum()} = {((po & ~pm).sum() / po.sum()):.1%}" if po.sum() else "—"
        ng = sum(r["gt_boxes"] for r in rs)
        fo = sum(r["gt_found_orig"] for r in rs)
        fm = sum(r["gt_found_masked"] for r in rs)
        rec = f"{fo / ng:.3f} → {fm / ng:.3f}" if ng else "—"
        bf = np.mean([r["border_found"] for r in rs])
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(rs)} | {bf:.0%} | {so.mean():.3f} | {sm.mean():.3f} | "
                 f"{d.mean():+.3f} | {np.median(d):+.3f} | {(d < -0.1).mean():.1%} | {flip} | {rec} |")
    (out / "mask_test_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- report
def summarize(metrics, corr_rows, out: Path, meta):
    groups = defaultdict(list)
    for r in metrics:
        if r.get("energy_in_gt", "") == "":
            continue
        for g in (r["split"], f"{r['split']}__{r['domain']}"):
            groups[(r["model"], r["method"], r["class"], g)].append(r)
    lines = [f"# XAI 熱力圖摘要（{meta['run_tag']}）", "",
             f"- 產生時間：{meta['time']}；模型：{', '.join(meta['models'])}；方法：{', '.join(meta['methods'])}",
             f"- 選圖：pick={meta['pick']}、cls={', '.join(meta['classes'])}、split={', '.join(meta['splits'])}、"
             f"n={meta['n']}、conf={meta['conf']}；CAM 梯度分支：{meta['branch']}",
             "- energy_in_gt：熱力圖能量在真值框內的比例；ratio = energy_in_gt ÷ 框面積比例（>1 表示比隨機集中）；"
             "pointing：最大值落在框內的比例。只統計「該類別有真值框」的影像，EigenCAM 不分類別，以影像上所有真值框計算。",
             "", "| 模型 | 方法 | 類別 | 分組 | 影像數 | energy_in_gt | ratio（中位數） | pointing |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for k in sorted(groups):
        rs = groups[k]
        e = np.mean([float(r["energy_in_gt"]) for r in rs])
        rat = [float(r["energy_ratio"]) for r in rs if r["energy_ratio"] != ""]
        pt = np.mean([int(r["pointing_hit"]) for r in rs])
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(rs)} | {e:.3f} | "
                     f"{(np.median(rat) if rat else float('nan')):.2f} | {pt:.3f} |")
    og = defaultdict(list)
    for r in metrics:
        if r.get("energy_outside_fov", "") != "" and r.get("border_found") == 1:
            og[(r["model"], r["method"], r["class"], r["split"])].append(float(r["energy_outside_fov"]))
    if og:
        lines += ["", "## 熱力圖落在有效視野外（黑框、浮水印）的能量比例", "",
                  "只統計偵測到黑框的影像。比例高代表該方法的熱點常跑到邊框；要分辨是方法假象還是模型捷徑，"
                  "請再跑 --mask-test 看分數是否真的下降。", "",
                  "| 模型 | 方法 | 類別 | split | 影像數 | 平均 | 中位數 | >0.3 的比例 |", "|---|---|---|---|---:|---:|---:|---:|"]
        for k in sorted(og):
            v = np.array(og[k])
            lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {v.mean():.3f} | {np.median(v):.3f} | "
                         f"{(v > 0.3).mean():.1%} |")
    if corr_rows:
        cg = defaultdict(list)
        for r in corr_rows:
            if not math.isnan(r["corr"]):
                cg[(r["pair"], r["method"], r["class"], r["split"])].append(r["corr"])
        lines += ["", "## FP32 與 INT8 熱力圖相似度（Pearson r，同一張影像）", "",
                  "| 比較 | 方法 | 類別 | split | 影像數 | 平均 r | 最低 r |", "|---|---|---|---|---:|---:|---:|"]
        for k in sorted(cg):
            v = cg[k]
            lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {np.mean(v):.3f} | {np.min(v):.3f} |")
    (out / "xai_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_index(out: Path, panels, meta):
    items = []
    for p, cap in panels:
        rel = p.relative_to(out).as_posix()
        items.append(f'<figure><a href="{html.escape(rel)}" target="_blank"><img loading="lazy" '
                     f'src="{html.escape(rel)}"></a><figcaption>{html.escape(cap)}</figcaption></figure>')
    doc = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>XAI {html.escape(meta['run_tag'])}</title>
<style>body{{font-family:sans-serif;margin:16px;background:#fafafa}}figure{{margin:0 0 24px}}
img{{max-width:100%;border:1px solid #ccc}}figcaption{{font-size:14px;color:#333}}</style>
<h2>XAI 熱力圖：{html.escape(meta['run_tag'])}（{html.escape(meta['name'])}）</h2>
<p>綠框＝真值；紅框＝出血預測；藍框＝息肉預測；熱力圖紅色＝對該類別分數貢獻最大。摘要見 xai_summary.md。</p>
{''.join(items)}</html>"""
    (out / "index.html").write_text(doc, encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- main
def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--models", default="fp32_relu,int8_deploy_folded",
                    help=f"逗號分隔：{', '.join(MODELS)}；第一個模型負責選圖（pick=tp/fn/fp）")
    ap.add_argument("--methods", default="gradcam,eigencam", help=f"逗號分隔：{', '.join(METHODS)}")
    ap.add_argument("--cls", default="bleeding,polyp", help="要解釋的類別")
    ap.add_argument("--split", default="test,test_external", help="val / test / test_external（逗號分隔）")
    ap.add_argument("--pick", default="random", choices=["random", "tp", "fn", "fp", "all"],
                    help="random=隨機陽性；tp=偵測到的陽性；fn=漏掉的陽性（分數最低優先）；"
                         "fp=誤報的陰性（分數最高優先）；all=全部陽性")
    ap.add_argument("--n", type=int, default=20, help="每個 split×類別最多幾張（0 = 不限）")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="偵測／判陽性門檻；可改成 eval_image_level summary.md 裡 val 決定的 t_P90 或 t_F1")
    ap.add_argument("--images", default="", help="改用任意影像：資料夾或清單檔（每行一個路徑）")
    ap.add_argument("--per-box", action="store_true", help="另外為每個偵測框各畫一張 Grad-CAM")
    ap.add_argument("--max-boxes", type=int, default=5)
    ap.add_argument("--point-tol", type=int, default=15, help="Pointing game 的框外容許像素（原圖座標）")
    ap.add_argument("--display", type=int, default=480, help="面板中每格的寬度（像素）")
    ap.add_argument("--save-npy", action="store_true", help="另存原圖大小的熱力圖 .npz（自己畫圖或算指標用）")
    ap.add_argument("--name", default="", help="輸出子資料夾名稱（預設自動依 pick/cls 命名）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-test", action="store_true",
                    help="遮罩邊框測試：只推論（不畫 CAM），比較黑框／浮水印塗掉前後每張影像的分數")
    ap.add_argument("--mask-fill", default="mean,black", help="遮罩測試的填色（逗號分隔）：mean / black / gray")
    ap.add_argument("--mask-preview", type=int, default=24, help="遮罩測試輸出幾張前後對照圖")
    ap.add_argument("--mask-input", default="none", choices=["none", "mean", "black", "gray"],
                    help="畫 CAM 時先把輸入影像的黑框／浮水印塗掉（看熱點是否跟著消失）")
    ap.add_argument("--mask-rects", default="",
                    help="額外塗掉的矩形，原圖比例座標 x1,y1,x2,y2，多個用分號隔開；例如 PillCam 左下角浮水印 "
                         "\"0,0.9,0.42,1\"（套用到所有影像，用在浮水印壓進視野內時）")
    a = ap.parse_args()
    for spec in [t for t in a.mask_rects.split(";") if t.strip()]:
        v = [float(t) for t in spec.split(",")]
        if len(v) != 4:
            raise SystemExit(f"--mask-rects 格式錯誤：{spec}")
        EXTRA_RECTS.append(tuple(v))

    sys.path.insert(0, str(HERE))
    import os
    os.chdir(HERE)
    import cv2
    import torch
    from pipeline import Ctx

    ctx = Ctx(a.env)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    classes = [c.strip() for c in a.cls.split(",") if c.strip()]
    splits = [s.strip() for s in a.split.split(",") if s.strip()]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"不認得的方法：{m}")
    for c in classes:
        if c not in CLS_ID:
            raise SystemExit(f"不認得的類別：{c}")
    rng = random.Random(a.seed)
    name = a.name or ((f"masktest_{a.pick}_{'-'.join(classes)}" if a.mask_test else
                       f"{a.pick}_{'-'.join(classes)}" + (f"_mask{a.mask_input}" if a.mask_input != "none" else ""))
                      if not a.images else ("masktest_custom" if a.mask_test else "custom"))
    out = ctx.results / "xai" / name
    out.mkdir(parents=True, exist_ok=True)
    dev = ctx.torch_device()
    log(f"== XAI {ctx.c['RUN_TAG']}（{ctx.dataset.name}，imgsz={ctx.imgsz}，device={dev}）→ {out}")

    # ---- pick images (with the first model) ----
    engines = {}

    def engine(mname):
        if mname not in engines:
            m = load_model(ctx, mname)
            if m is None:
                log(f"  ! 找不到 {mname} 的權重，略過")
                engines[mname] = None
            else:
                engines[mname] = CamEngine(m, ctx.imgsz, dev)
        return engines[mname]

    models = [m for m in models if engine(m) is not None]
    if not models:
        raise SystemExit("沒有任何可用的模型權重")

    jobs = []  # (row, split, cname-or-None, pick label)
    if a.images:
        rows = explicit_rows(a.images, ctx.dataset)
        jobs = [(r, "custom", None, "custom") for r in (rows[:a.n] if a.n > 0 else rows)]
    else:
        rows = manifest_rows(ctx, splits)
        scores = None
        if a.pick in ("tp", "fn", "fp"):
            scores = cached_scores(ctx, models[0], rows)
            if scores is None:
                log(f"  沒有可重用的 scores_{models[0]}.csv，先用 {models[0]} 推論 {len(rows)} 張選圖")
                scores = quick_scores(engines[models[0]], ctx, rows)
        for sp in splits:
            for cname in classes:
                sel = select(rows, scores, sp, cname, a.pick, a.n, a.conf, rng)
                log(f"  {sp} / {cname} / {a.pick}：{len(sel)} 張")
                jobs += [(r, sp, cname, a.pick) for r in sel]
    if not jobs:
        raise SystemExit("沒有選到任何影像（換 --pick / --split / --conf 試試）")

    if a.mask_test:
        fills = [f.strip() for f in a.mask_fill.split(",") if f.strip()]
        run_mask_test(ctx, engines, models, jobs, fills, a.conf, out, a.mask_preview, a.display)
        (out / "xai_args.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"\n完成：{out / 'mask_test_summary.md'}\n  每張明細：{out / 'mask_test.csv'}\n  對照圖：{out / 'previews'}")
        return

    # ---- run ----
    columns = [(m, c) for m in methods if m in CLASS_AWARE for c in classes]
    if "eigencam" in methods:
        columns.append(("eigencam", "all"))
    metrics, corr_rows, panels = [], [], []
    for k, (r, sp, cname, pick) in enumerate(jobs, 1):
        p = img_path(ctx, r)
        bgr = read_bgr(p)
        h, w = bgr.shape[:2]
        gt = read_gt(p, w, h)
        fov, border = fov_mask(bgr)
        if a.mask_input != "none":
            bgr = apply_mask(bgr, fov, a.mask_input)
        ds = a.display / w
        dw, dh = a.display, max(1, int(round(h * ds)))
        disp = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        gt_disp = [(c, x1 * ds, y1 * ds, x2 * ds, y2 * ds) for (c, x1, y1, x2, y2) in gt]
        model_rows, cams_by_model, npz = [], {}, {}
        for mname in models:
            res = run_image(engines[mname], bgr, methods, classes, a.conf, a.per_box, a.max_boxes)
            dets = [det_to_original(d, h, w, ctx.imgsz) for d in res["dets"]]
            dets_disp = [(c, s, x1 * ds, y1 * ds, x2 * ds, y2 * ds) for (c, s, x1, y1, x2, y2) in dets]
            cams_disp, cams_orig = {}, {}
            for key, cam in res["cams"].items():
                co = norm01(to_original(cam, h, w, ctx.imgsz))
                cams_orig[key] = co
                cams_disp[key] = cv2.resize(co, (dw, dh), interpolation=cv2.INTER_AREA)
                if a.save_npy:
                    npz[f"{mname}__{key[0]}__{key[1]}"] = co.astype(np.float16)
                m, kc = key
                gt_c = gt if kc == "all" else [g for g in gt if g[0] == CLS_ID[kc]]
                row = {"image": r["image"], "split": r["split"], "source": r.get("source", ""),
                       "domain": domain_of(r), "pick": pick, "picked_for": cname or "", "model": mname,
                       "method": m, "class": kc, "gt_boxes": len(gt_c),
                       "image_score": "" if kc == "all" else f"{res['score'][kc]:.4f}",
                       "target_score_gap": "" if kc == "all" else f"{res['score_gap'][kc]:.4f}",
                       "detections": sum(1 for d in dets if kc == "all" or d[0] == CLS_ID[kc]),
                       "energy_in_gt": "", "gt_area_frac": "", "energy_ratio": "", "pointing_hit": "",
                       "mask_input": a.mask_input, "border_found": int(border),
                       "energy_outside_fov": f"{outside_energy(co, fov):.4f}" if border else ""}
                row.update(cam_metrics(co, gt_c, a.point_tol))
                metrics.append(row)
            cams_by_model[mname] = cams_orig
            model_rows.append((mname, dets_disp, cams_disp, res["score"]))
            for i, (d, m0, cam) in enumerate(res["box_cams"]):
                dd = det_to_original(d, h, w, ctx.imgsz)
                co = cv2.resize(norm01(to_original(cam, h, w, ctx.imgsz)), (dw, dh))
                dd_disp = [(dd[0], dd[1], dd[2] * ds, dd[3] * ds, dd[4] * ds, dd[5] * ds)]
                tile = draw_boxes(overlay(disp, co), gt_disp, dd_disp, max(1, int(round(dw / 320))))
                tile = np.vstack([title_bar(f"{mname} {m0} box#{i + 1} {CLASSES[dd[0]]} {dd[1]:.2f}", dw), tile])
                imwrite(out / "boxes" / sp / f"{p.stem}__{mname}__box{i + 1}.jpg", tile)
        # fp32 vs int8 similarity
        fps = [m for m in models if m.startswith("fp32")]
        qs = [m for m in models if m.startswith("int8")]
        for f_ in fps:
            for q in qs:
                for key in cams_by_model[f_]:
                    if key in cams_by_model[q]:
                        corr_rows.append({"image": r["image"], "split": r["split"], "pair": f"{f_} vs {q}",
                                          "method": key[0], "class": key[1],
                                          "corr": pearson(cams_by_model[f_][key], cams_by_model[q][key])})
        tag = cname or "custom"
        header = f"{r['split']} | {r.get('source', '')} | {p.name} | pick={pick} ({tag})"
        panel = make_panel(disp, model_rows, columns, gt_disp, header)
        pp = out / "panels" / sp / f"{tag}_{pick}" / f"{k:04d}_{p.stem}.jpg"
        imwrite(pp, panel)
        panels.append((pp, header))
        if a.save_npy:
            pp.with_suffix(".npz").parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pp.with_suffix(".npz"), **npz)
        if k % 10 == 0 or k == len(jobs):
            log(f"  {k}/{len(jobs)}")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    branch = ",".join(sorted({e.branch for e in engines.values() if e is not None}))
    meta = {"run_tag": ctx.c["RUN_TAG"], "name": name, "time": dt.datetime.now().isoformat(timespec="seconds"),
            "models": models, "methods": methods, "classes": classes, "splits": splits if not a.images else ["custom"],
            "pick": a.pick if not a.images else "custom", "n": a.n, "conf": a.conf, "branch": branch}
    write_csv(out / "xai_metrics.csv", metrics)
    write_csv(out / "xai_fp32_vs_int8.csv", [{**r, "corr": f"{r['corr']:.4f}"} for r in corr_rows])
    summarize(metrics, corr_rows, out, meta)
    write_index(out, panels, meta)
    (out / "xai_args.json").write_text(json.dumps({**vars(a), **meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n完成：{len(jobs)} 張 → {out}\n  瀏覽：{out / 'index.html'}\n  摘要：{out / 'xai_summary.md'}")


if __name__ == "__main__":
    main()
