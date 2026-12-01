# -*- coding: utf-8 -*-
"""v10：跨醫院「畫面風格」擴增＋息肉框級 copy-paste，掛進 Ultralytics 的訓練資料流程。

pipeline.py 在每個階段開始前呼叫 install(cfg)（cfg = env 設定）。做法是包住 ultralytics.data.dataset.v8_transforms，
在它回傳的 Compose 裡、Albumentations 之後（mosaic / 透視變換之後、RandomHSV 之前）插入兩個步驟：

  PolypCopyPaste（POLYP_PASTE_P）
      只對大腸鏡訓練影像（檔名開頭 pg_ / real_ / kvasir_seg__ / cvc_clinicdb__ / polypgen_sf__ / polypsset__，
      且畫面中沒有出血框）。從 train 的大腸鏡息肉框裡隨機挑一個，連同四周 20% 邊界裁下，隨機縮放到畫面面積
      POLYP_PASTE_MIN_AREA～POLYP_PASTE_MAX_AREA（對數均勻），以羽化橢圓遮罩貼到不與既有框重疊、不在黑邊或灰色
      填充區的位置，並把顏色往貼上處的背景平均值拉一半（Lab），新增一個 polyp 框。Ultralytics 內建的 copy_paste
      需要分割多邊形，我們的標註只有框，所以內建的那個沒有作用，才自己寫。
  StyleAug（STYLE_AUG=true）
      模擬不同醫院／內視鏡主機的畫質：高斯或動態模糊、JPEG 重新壓縮、gamma 與對比、RGB 各通道增益（色溫）、
      高斯雜訊。只改像素，不動框；色相不轉（出血靠紅色）。

兩個類別都定義在本模組最上層，Windows DataLoader 的 spawn 子程序可以直接 import / pickle。
任何一步出錯都會原樣回傳影像（只在第一次出錯時印警告），不會讓訓練中斷。
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

COLON_PREFIXES = ("pg_", "real_", "kvasir_seg__", "cvc_clinicdb__", "polypgen_sf__", "polypsset__")
_WARNED = set()


def _warn(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[style_aug] 警告：{msg}", flush=True)


def is_colon(path) -> bool:
    return Path(str(path)).name.lower().startswith(COLON_PREFIXES)


# --------------------------------------------------------------------------- pixel-level style
class StyleAug:
    def __init__(self, blur_p=0.15, jpeg_p=0.25, jpeg_qmin=40, gamma_p=0.3, gain_p=0.3, gain=0.08,
                 noise_p=0.10, noise_max=8.0):
        self.blur_p, self.jpeg_p, self.jpeg_qmin = blur_p, jpeg_p, int(jpeg_qmin)
        self.gamma_p, self.gain_p, self.gain = gamma_p, gain_p, gain
        self.noise_p, self.noise_max = noise_p, noise_max

    def __call__(self, labels):
        try:
            img = labels["img"]
            if random.random() < self.blur_p:
                if random.random() < 0.5:
                    k = random.choice((3, 5, 7))
                    img = cv2.GaussianBlur(img, (k, k), 0)
                else:
                    k = random.choice((5, 7, 9))
                    ker = np.zeros((k, k), np.float32)
                    ker[k // 2, :] = 1.0 / k
                    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1.0)
                    ker = cv2.warpAffine(ker, M, (k, k))
                    ker /= max(ker.sum(), 1e-6)
                    img = cv2.filter2D(img, -1, ker)
            if random.random() < self.gamma_p:
                g = math.exp(random.uniform(math.log(0.7), math.log(1.4)))
                c = random.uniform(0.75, 1.25)
                lut = np.clip(((np.arange(256) / 255.0) ** g - 0.5) * c * 255 + 127.5, 0, 255).astype(np.uint8)
                img = cv2.LUT(img, lut)
            if random.random() < self.gain_p:
                gains = np.array([random.uniform(1 - self.gain, 1 + self.gain) for _ in range(3)], np.float32)
                img = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
            if random.random() < self.noise_p:
                s = random.uniform(2.0, self.noise_max)
                img = np.clip(img.astype(np.float32) + np.random.normal(0, s, img.shape), 0, 255).astype(np.uint8)
            if random.random() < self.jpeg_p:
                q = random.randint(self.jpeg_qmin, 95)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
                if ok:
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            labels["img"] = np.ascontiguousarray(img)
        except Exception as e:  # never break training
            _warn("style", f"StyleAug 失敗，這張不做：{e}")
        return labels


# --------------------------------------------------------------------------- box-level polyp copy-paste
class PolypCopyPaste:
    def __init__(self, bank, p=0.3, min_area=0.004, max_area=0.08, margin=0.2):
        self.bank = bank  # list of (image path, cx, cy, w, h) normalized, colonoscopy polyps from train
        self.p, self.min_area, self.max_area, self.margin = p, min_area, max_area, margin

    @staticmethod
    def build_bank(dataset, min_area=0.003):
        bank = []
        for lb in getattr(dataset, "labels", []):
            f = lb.get("im_file", "")
            if not is_colon(f):
                continue
            cls = np.asarray(lb.get("cls", [])).reshape(-1)
            bb = np.asarray(lb.get("bboxes", [])).reshape(-1, 4)
            for c, b in zip(cls, bb):
                if int(c) == 1 and b[2] * b[3] >= min_area:
                    bank.append((f, *map(float, b)))
        return bank

    def _crop(self):
        f, cx, cy, w, h = random.choice(self.bank)
        src = cv2.imread(f)
        if src is None:
            return None
        H, W = src.shape[:2]
        bw, bh = w * W, h * H
        mx, my = bw * self.margin, bh * self.margin
        x1, y1 = int(max(0, cx * W - bw / 2 - mx)), int(max(0, cy * H - bh / 2 - my))
        x2, y2 = int(min(W, cx * W + bw / 2 + mx)), int(min(H, cy * H + bh / 2 + my))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = src[y1:y2, x1:x2]
        inner = (cx * W - bw / 2 - x1, cy * H - bh / 2 - y1, cx * W + bw / 2 - x1, cy * H + bh / 2 - y1)
        return crop, inner

    def __call__(self, labels):
        if not self.bank or random.random() >= self.p:
            return labels
        try:
            if not is_colon(labels.get("im_file", "")):
                return labels
            cls = np.asarray(labels["cls"]).reshape(-1)
            if (cls == 0).any():  # bleeding present -> capsule content in this mosaic
                return labels
            img = labels["img"]
            H, W = img.shape[:2]
            ins = labels["instances"]
            ins.convert_bbox(format="xyxy")
            ins.denormalize(W, H)
            boxes = ins.bboxes.copy()
            got = self._crop()
            if got is None:
                return labels
            crop, (ix1, iy1, ix2, iy2) = got
            ch, cw = crop.shape[:2]
            area = math.exp(random.uniform(math.log(self.min_area), math.log(self.max_area))) * W * H
            s = math.sqrt(area / max(1.0, (ix2 - ix1) * (iy2 - iy1)))
            nw, nh = max(8, int(cw * s)), max(8, int(ch * s))
            if nw >= W * 0.6 or nh >= H * 0.6:
                return labels
            crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            if random.random() < 0.5:
                crop = crop[:, ::-1]
            if random.random() < 0.5:
                crop = crop[::-1]
            bx1, by1, bx2, by2 = ix1 * s, iy1 * s, ix2 * s, iy2 * s
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for _ in range(15):
                x0, y0 = random.randint(0, W - nw), random.randint(0, H - nh)
                nb = np.array([x0 + bx1, y0 + by1, x0 + bx2, y0 + by2], np.float32)
                if len(boxes):
                    ox = np.maximum(0, np.minimum(boxes[:, 2], nb[2]) - np.maximum(boxes[:, 0], nb[0]))
                    oy = np.maximum(0, np.minimum(boxes[:, 3], nb[3]) - np.maximum(boxes[:, 1], nb[1]))
                    if (ox * oy).max() > 0:
                        continue
                patch = gray[y0:y0 + nh, x0:x0 + nw]
                if patch.mean() < 35 or patch.std() < 6 or (np.abs(patch.astype(np.int16) - 114) <= 2).mean() > 0.3:
                    continue  # black FOV border or letterbox / mosaic gray fill
                break
            else:
                return labels
            # feathered ellipse alpha
            a = np.zeros((nh, nw), np.float32)
            cv2.ellipse(a, (nw // 2, nh // 2), (max(2, nw // 2 - 1), max(2, nh // 2 - 1)), 0, 0, 360, 1.0, -1)
            k = max(3, int(min(nw, nh) * 0.15) | 1)
            a = cv2.GaussianBlur(a, (k, k), 0)[..., None]
            # pull colour halfway toward the local background (Lab mean)
            bg = img[y0:y0 + nh, x0:x0 + nw]
            lab_c = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_b = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_c += 0.5 * (lab_b.reshape(-1, 3).mean(0) - lab_c.reshape(-1, 3).mean(0))
            crop = cv2.cvtColor(np.clip(lab_c, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
            out = img.copy()
            out[y0:y0 + nh, x0:x0 + nw] = (a * crop + (1 - a) * bg).astype(np.uint8)
            new_boxes = np.concatenate([boxes, nb[None]], 0).astype(np.float32)
            labels["img"] = out
            labels["cls"] = np.concatenate([np.asarray(labels["cls"]).reshape(-1, 1),
                                            np.array([[1]], dtype=np.asarray(labels["cls"]).dtype)], 0)
            labels["instances"] = type(ins)(new_boxes, segments=ins.segments, keypoints=ins.keypoints,
                                            bbox_format="xyxy", normalized=False)
        except Exception as e:
            _warn("paste", f"PolypCopyPaste 失敗，這張不貼：{e}")
        return labels


# --------------------------------------------------------------------------- install hook
def install(cfg: dict):
    """cfg = pipeline env dict. Call once per stage process before any trainer is built."""
    def f(k, d):
        v = str(cfg.get(k, "")).strip()
        return float(v) if v else d

    style_on = str(cfg.get("STYLE_AUG", "false")).lower() in ("1", "true", "yes")
    paste_p = f("POLYP_PASTE_P", 0.0)
    if not style_on and paste_p <= 0:
        return
    import ultralytics.data.dataset as uds
    from ultralytics.data import augment as uaug

    if getattr(uds.v8_transforms, "_v10_wrapped", False):
        return
    orig = uds.v8_transforms
    style = StyleAug(blur_p=f("STYLE_BLUR_P", 0.15), jpeg_p=f("STYLE_JPEG_P", 0.25), jpeg_qmin=f("STYLE_JPEG_QMIN", 40),
                     gamma_p=f("STYLE_GAMMA_P", 0.3), gain_p=f("STYLE_GAIN_P", 0.3), gain=f("STYLE_GAIN", 0.08),
                     noise_p=f("STYLE_NOISE_P", 0.10), noise_max=f("STYLE_NOISE_MAX", 8.0)) if style_on else None
    cache = {}

    def wrapped(dataset, *args, **kwargs):
        comp = orig(dataset, *args, **kwargs)
        extra = []
        if paste_p > 0:
            key = id(dataset)
            if key not in cache:
                cache[key] = PolypCopyPaste.build_bank(dataset)
                print(f"[style_aug] 息肉 copy-paste 素材：{len(cache[key])} 個大腸鏡息肉框（p={paste_p}）", flush=True)
            extra.append(PolypCopyPaste(cache[key], p=paste_p, min_area=f("POLYP_PASTE_MIN_AREA", 0.004),
                                        max_area=f("POLYP_PASTE_MAX_AREA", 0.08)))
        if style is not None:
            extra.append(style)
        ts = comp.transforms
        idx = next((i + 1 for i, t in enumerate(ts) if isinstance(t, uaug.Albumentations)), None)
        if idx is None:
            idx = next((i for i, t in enumerate(ts) if isinstance(t, uaug.RandomHSV)), len(ts))
        ts[idx:idx] = extra
        return comp

    wrapped._v10_wrapped = True
    uds.v8_transforms = wrapped
    print(f"[style_aug] 已啟用：STYLE_AUG={style_on}  POLYP_PASTE_P={paste_p}", flush=True)
