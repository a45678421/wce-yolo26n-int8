r"""v1–v9 各版本結果比較：讀 runs\<RUN_TAG>\results\ 的評估檔，輸出比較表與折線圖。

找不到的版本或檔案會自動跳過，並在畫面與 versions_table.md 列出。

用法（在 yolo26n_merged_pipeline 資料夾）：
    python compare_versions.py                          # 預設讀 .\runs，輸出到 .\runs\compare_versions
    python compare_versions.py --runs D:\...\runs --out D:\...\compare
    python compare_versions.py --map v5=merged_v5_clean_640_mosaic_rerun   # 指定某版的 run 資料夾名稱

讀取的檔案（每版有哪個用哪個）：
    results\eval_all.csv               框級指標（優先）
    results\summary.md                 框級指標（沒有 eval_all.csv 時才用）
    results\image_level\summary.md     逐張影像指標（AP、R@t_P90）
需要：matplotlib、numpy（pipeline 環境已有）。
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# ---------------------------------------------------------------- 版本定義
# (標籤, 候選 RUN_TAG, x 軸短說明, 相對前一版的改動)
VERSIONS = [
    ("v1", ["merged_v1_640"], "基準", "合併膠囊出血（Kvasir-Capsule、WCEBleedGen）與大腸鏡息肉（PolypGen、REAL-Colon）；mosaic 關閉"),
    ("v2", ["merged_v2_640_mosaic"], "mosaic", "開啟 mosaic、訓練延長到 200 epochs"),
    ("v3", ["merged_v3_seeai_640_mosaic"], "+SEE-AI", "加入 SEE-AI 出血資料"),
    ("v4a", ["merged_v4a_nonneg_640_mosaic"], "無陰性", "train 移除全部陰性影像"),
    ("v4b", ["merged_v4b_neg10_640_mosaic"], "陰性 10%", "train 每個來源只保留約 10% 陰性"),
    ("v5", ["merged_v5_clean_640_mosaic"], "清理", "v4b 再移除品質較差的 train 影像"),
    ("v6", ["merged_v6_clahe_cn_hsv_640"], "色彩前處理", "v4b＋離線色彩正規化＋CLAHE，HSV 擾動加大"),
    ("v7", ["merged_v7_neg10_800_flipud"], "800＋上下翻轉", "回到 v4b 影像；imgsz 800、上下翻轉"),
    ("v8", ["merged_v8_polyp_800_flipud"], "+Kvasir-SEG/CVC", "v7 設定＋Kvasir-SEG、CVC-ClinicDB"),
    ("v9", ["merged_v9_v8fp32_qatlr1e6"], "QAT lr 1e-6", "沿用 v8 FP32；QAT lr 1e-6、關 mosaic、fold 後保留較佳"),
    ("v9b", ["merged_v9_v7fp32_qatlr1e6"], "v7 FP32＋v9 QAT", "（選用）v9 的 QAT 設定套在 v7 的 FP32"),
]
INT8_PREF = ["int8_deploy_folded", "int8_deploy", "int8_qat_bn_unfolded", "int8_qat"]
METRICS = ["precision", "recall", "f1", "map50", "map50_95",
           "bleeding_precision", "bleeding_recall", "bleeding_ap50", "bleeding_ap50_95",
           "polyp_precision", "polyp_recall", "polyp_ap50", "polyp_ap50_95"]
COL = {"val": "#E07B24", "test": "#2F6DB5", "test_external": "#1B7F5B"}


def setup_font():
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft JhengHei", "Microsoft YaHei", "DFKai-SB", "SimHei", "Noto Sans CJK TC",
                 "Noto Sans CJK JP", "WenQuanYi Zen Hei"]:
        if name in have:
            break
    else:
        name = None
        print("[注意] 找不到中文字型，圖上的中文可能顯示成方塊")
    plt.rcParams.update({"font.family": ([name] if name else []) + ["DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})


def fnum(v):
    try:
        x = float(str(v).strip())
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- 讀檔
def find_run(runs: Path, label, tags, override):
    for t in ([override] if override else []) + tags:
        if (runs / t).is_dir():
            return runs / t
    if override:
        return None
    # 名稱不完全相同時，找 merged_<label>_* 中最新且有 results 的
    cands = [p for p in runs.glob(f"merged_{label}_*") if (p / "results").is_dir()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def kind_of(model):
    m = model.strip()
    if m == "fp32_relu":
        return "fp32"
    return "int8" if m.startswith("int8") else None


def pick_int8(models):
    for p in INT8_PREF:
        if p in models:
            return p
    xs = sorted(m for m in models if m.startswith("int8_deploy")) or sorted(m for m in models if m.startswith("int8"))
    return xs[0] if xs else None


def read_eval_csv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    models = {r["model"].strip() for r in rows}
    use = {"fp32_relu": "fp32"}
    i8 = pick_int8(models)
    if i8:
        use[i8] = "int8"
    out = []
    for r in rows:
        k = use.get(r["model"].strip())
        if not k:
            continue
        for m in METRICS:
            v = fnum(r.get(m))
            if v is not None:
                out.append((k, r["model"].strip(), r["eval_set"].strip(), m, v))
        if fnum(r.get("images")) is not None:
            out.append((k, r["model"].strip(), r["eval_set"].strip(), "images", fnum(r["images"])))
    return out


def read_summary_md(path):
    """沒有 eval_all.csv 時用：## <set>（...） 下面的 | 模型 | P | R | F1 | mAP50 | mAP50-95 | 出血 R | 出血 AP50 | 息肉 R | 息肉 AP50 |"""
    keys = {"P": "precision", "R": "recall", "F1": "f1", "mAP50": "map50", "mAP50-95": "map50_95",
            "出血 R": "bleeding_recall", "出血 AP50": "bleeding_ap50", "息肉 R": "polyp_recall", "息肉 AP50": "polyp_ap50"}
    raw, cur, head = [], None, None
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        m = re.match(r"^##\s+([^\s（(]+)", line)
        if m:
            cur, head = m.group(1), None
            continue
        if not line.startswith("|") or cur is None:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] in ("模型", "model"):
            head = cells
            continue
        if head is None or set(cells[0]) <= set("-: "):
            continue
        raw.append((cur, dict(zip(head, cells))))
    i8 = pick_int8({d.get("模型", d.get("model", "")) for _, d in raw})
    out = []
    for s, d in raw:
        name = d.get("模型", d.get("model", ""))
        k = "fp32" if name == "fp32_relu" else ("int8" if name == i8 else None)
        if not k:
            continue
        for h, m in keys.items():
            v = fnum(d.get(h))
            if v is not None:
                out.append((k, name, s, m, v))
    return out


def read_image_level(path):
    """results\\image_level\\summary.md：## 出血 / ## 息肉 下的 | 模型 | 分組 | 影像 | 陽性 | AP | AUROC | P@t_P90 | R@t_P90 | ..."""
    want = {"AP": "AP", "AUROC": "AUROC", "P@t_P90": "P@t_P90", "R@t_P90": "R@t_P90", "F1@t_F1": "F1@t_F1"}
    raw, cls, head = [], None, None
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line.startswith("## "):
            cls = "bleeding" if "出血" in line else ("polyp" if "息肉" in line else None)
            head = None
            continue
        if cls is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("模型", "model"):
            head = cells
            continue
        if head is None or "分組" not in head or set(cells[0]) <= set("-: "):
            continue
        raw.append((cls, dict(zip(head, cells))))
    i8 = pick_int8({d["模型"] for _, d in raw})
    out = []
    for cls, d in raw:
        k = "fp32" if d["模型"] == "fp32_relu" else ("int8" if d["模型"] == i8 else None)
        if not k:
            continue
        for h, m in want.items():
            v = fnum(d.get(h))
            if v is not None:
                out.append((k, d["模型"], d["分組"], f"img_{cls}_{m}", v))
    return out


# ---------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None, help="預設 <runs>\\compare_versions")
    ap.add_argument("--map", action="append", default=[], help="版本=RUN_TAG，可重複")
    a = ap.parse_args()
    runs = Path(a.runs).resolve()
    out = Path(a.out) if a.out else runs / "compare_versions"
    out.mkdir(parents=True, exist_ok=True)
    over = dict(x.split("=", 1) for x in a.map)
    setup_font()
    if not runs.is_dir():
        sys.exit(f"找不到 runs 資料夾：{runs}")

    data, found, missing, notes = [], [], [], {}
    for label, tags, short, change in VERSIONS:
        d = find_run(runs, label, tags, over.get(label))
        if d is None:
            missing.append((label, "找不到 run 資料夾（" + " / ".join([over.get(label)] if over.get(label) else tags) + "）"))
            continue
        res, got, src = d / "results", [], []
        if (res / "eval_all.csv").exists():
            got += read_eval_csv(res / "eval_all.csv"); src.append("eval_all.csv")
        elif (res / "summary.md").exists():
            got += read_summary_md(res / "summary.md"); src.append("summary.md")
        if (res / "image_level" / "summary.md").exists():
            got += read_image_level(res / "image_level" / "summary.md"); src.append("image_level")
        if not got:
            missing.append((label, f"{d.name} 沒有 results\\eval_all.csv / summary.md（可能還沒跑完 eval）"))
            continue
        i8 = {r[1] for r in got if r[0] == "int8"}
        found.append(label)
        notes[label] = (d.name, ", ".join(src), ", ".join(sorted(i8)) or "—")
        data += [(label, d.name) + r for r in got]
        print(f"[讀到] {label:4s} {d.name}  （{', '.join(src)}；INT8 模型：{notes[label][2]}）")
    for label, why in missing:
        print(f"[略過] {label:4s} {why}")
    if not found:
        sys.exit("一個版本都沒有讀到，請確認 --runs 路徑。")

    with open(out / "versions_long.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "run", "kind", "model", "eval_set", "metric", "value"])
        w.writerows(data)

    V = found
    x = np.arange(len(V))
    meta = {v[0]: v for v in VERSIONS}
    xt = [f"{v}\n{meta[v][2]}" for v in V]

    def get(ver, kind, s, m):
        for r in data:
            if r[0] == ver and r[2] == kind and r[4] == s and r[5] == m:
                return r[6]
        return None

    def series(kind, s, m):
        return [get(v, kind, s, m) for v in V]

    def line(ax, ys, color, label, ls="-", mk="o", dy=6):
        xs = [xi for xi, y in zip(x, ys) if y is not None]
        yv = [y for y in ys if y is not None]
        if not yv:
            return False
        ax.plot(xs, yv, ls=ls, marker=mk, color=color, label=label, lw=2, ms=6)
        for xi, yi in zip(xs, yv):
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center",
                        va="bottom" if dy > 0 else "top", fontsize=7, color=color)
        return True

    def finish(ax, title, ylabel=None):
        ax.set_xticks(x, xt, fontsize=8)
        ax.set_xlim(-0.5, len(V) - 0.5)
        ax.margins(y=.12)
        ax.set_title(title, fontsize=10)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3, frameon=False)

    W = max(9, 1.15 * len(V) + 3)
    made = []

    # 1) 整體框級 mAP50
    fig, axs = plt.subplots(1, 2, figsize=(W * 1.6, 4.4), sharey=True)
    for ax, kind, t in [(axs[0], "int8", "(a) INT8 部署"), (axs[1], "fp32", "(b) FP32")]:
        for (s, c), dy in zip(COL.items(), [6, -8, 6]):
            line(ax, series(kind, s, "map50"), c, s, dy=dy)
        finish(ax, t, "框級 mAP50" if kind == "int8" else None)
    fig.suptitle("各版本框級整體 mAP50（v3 起 test 加入 SEE-AI、v8 起加入 Kvasir-SEG/CVC，整體 test 跨版本組成不同）", fontsize=10)
    plt.tight_layout(); plt.savefig(out / "versions_overall_map50.png", dpi=200); plt.close(); made.append("versions_overall_map50.png")

    # 2) 分類別 AP50（INT8；用各版本組成相同的子集）
    fig, axs = plt.subplots(1, 2, figsize=(W * 1.6, 4.6), sharey=True)
    ok = [line(axs[0], series("int8", "val", "bleeding_ap50"), "#C0392B", "val 出血", dy=-8),
          line(axs[0], series("int8", "test__seeai", "bleeding_ap50"), "#E07B24", "test SEE-AI", "--", "s"),
          line(axs[0], series("int8", "test_external", "bleeding_ap50"), "#8E44AD", "test_external", ":", "^")]
    line(axs[1], series("int8", "val", "polyp_ap50"), "#2F6DB5", "val 息肉", dy=-8)
    line(axs[1], series("int8", "test__real_colon", "polyp_ap50"), "#1B7F5B", "test REAL-Colon", "--", "s")
    line(axs[1], series("int8", "test__polypgen", "polyp_ap50"), "#7A7A7A", "test PolypGen", ":", "^")
    finish(axs[0], "(a) 出血", "框級 AP50（INT8 部署）"); finish(axs[1], "(b) 息肉")
    axs[0].set_ylim(0, 1)
    fig.suptitle("各版本分類別框級 AP50（INT8 部署）", fontsize=10.5)
    plt.tight_layout(); plt.savefig(out / "versions_per_class_ap50.png", dpi=200); plt.close(); made.append("versions_per_class_ap50.png")

    # 3) 量化損失：val mAP50 FP32 vs INT8
    f32, i8 = series("fp32", "val", "map50"), series("int8", "val", "map50")
    if any(v is not None for v in f32 + i8):
        fig, ax = plt.subplots(figsize=(W, 4.2))
        bw = .38
        for off, ys, c, lab in [(-bw / 2, f32, "#7A7A7A", "FP32"), (bw / 2, i8, "#2F6DB5", "INT8 部署")]:
            xs = [xi + off for xi, y in zip(x, ys) if y is not None]
            yv = [y for y in ys if y is not None]
            b = ax.bar(xs, yv, bw, color=c, label=lab)
            for r in b:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + .005, f"{r.get_height():.3f}", ha="center", fontsize=7)
        for xi, a_, b_ in zip(x, f32, i8):
            if a_ is not None and b_ is not None:
                ax.text(xi, max(a_, b_) + .04, f"Δ {b_ - a_:+.3f}", ha="center", fontsize=8,
                        color="#C0392B" if b_ < a_ else "#1B7F5B")
        lo = min(v for v in f32 + i8 if v is not None)
        ax.set_ylim(max(0, lo - .15), max(v for v in f32 + i8 if v is not None) + .09)
        finish(ax, "val 框級 mAP50：FP32 vs. INT8 部署（Δ = INT8 − FP32）", "mAP50")
        plt.tight_layout(); plt.savefig(out / "versions_quant_gap.png", dpi=200); plt.close(); made.append("versions_quant_gap.png")

    # 4) 熱力圖：INT8 mAP50，版本 × 評估集
    sets = []
    for r in data:
        if r[2] == "int8" and r[5] == "map50" and r[4] not in sets:
            sets.append(r[4])
    order = ["val", "test", "test_external"]
    sets = [s for s in order if s in sets] + sorted(s for s in sets if s not in order)
    M = np.array([[np.nan if get(v, "int8", s, "map50") is None else get(v, "int8", s, "map50") for v in V] for s in sets])
    if M.size:
        fig, ax = plt.subplots(figsize=(W * 1.1, .42 * len(sets) + 1.6))
        ax.grid(False)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(sets)):
            for j in range(len(V)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                            color="white" if M[i, j] > .6 else "black")
        ax.set_xticks(range(len(V)), V); ax.set_yticks(range(len(sets)), sets, fontsize=8)
        ax.set_title("INT8 部署框級 mAP50（空白 = 該版本沒有這個評估集）", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=.025)
        plt.tight_layout(); plt.savefig(out / "versions_heatmap_int8_map50.png", dpi=200); plt.close(); made.append("versions_heatmap_int8_map50.png")

    # 5) 逐張影像（有 image_level 的版本才有）
    if any(r[5].startswith("img_") for r in data):
        fig, axs = plt.subplots(1, 2, figsize=(W * 1.6, 4.6))
        line(axs[0], series("int8", "test__capsule", "img_bleeding_AP"), "#C0392B", "AP test（膠囊）", dy=-8)
        line(axs[0], series("int8", "test_external", "img_bleeding_AP"), "#8E44AD", "AP test_external", "--", "s")
        line(axs[0], series("int8", "test__capsule", "img_bleeding_R@t_P90"), "#E07B24", "R@t_P90 test（膠囊）", "-", "D")
        line(axs[0], series("int8", "test_external", "img_bleeding_R@t_P90"), "#B9770E", "R@t_P90 test_external", "--", "^")
        line(axs[1], series("int8", "val", "img_polyp_AP"), "#2F6DB5", "AP val", dy=-8)
        line(axs[1], series("int8", "test__real_colon", "img_polyp_AP"), "#1B7F5B", "AP test REAL-Colon", "--", "s")
        line(axs[1], series("int8", "test__polypgen", "img_polyp_AP"), "#7A7A7A", "AP test PolypGen", ":", "^")
        finish(axs[0], "(a) 出血（逐張影像，INT8 部署）"); finish(axs[1], "(b) 息肉（逐張影像，INT8 部署）")
        plt.tight_layout(); plt.savefig(out / "versions_image_level.png", dpi=200); plt.close(); made.append("versions_image_level.png")

    # 表格
    def f(v):
        return "—" if v is None else f"{v:.3f}"
    L = ["# 各版本比較（v1–v9）", "",
         "框級指標為 INT8 部署模型（括號內為 FP32）；逐張影像為 INT8 部署。「—」= 該版本沒有這個結果。", "",
         "| 版本 | 改動 | val mAP50 | test mAP50 | test_ext mAP50 | val 出血 AP50 | val 息肉 AP50 | test_ext 出血 AP50 | 逐張 出血 AP（test_ext） | 逐張 出血 R@t_P90（test_ext） |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in V:
        g = lambda s, m: f"{f(get(v, 'int8', s, m))}（{f(get(v, 'fp32', s, m))}）"
        L.append(f"| {v} | {meta[v][3]} | {g('val', 'map50')} | {g('test', 'map50')} | {g('test_external', 'map50')} | "
                 f"{g('val', 'bleeding_ap50')} | {g('val', 'polyp_ap50')} | {g('test_external', 'bleeding_ap50')} | "
                 f"{f(get(v, 'int8', 'test_external', 'img_bleeding_AP'))} | {f(get(v, 'int8', 'test_external', 'img_bleeding_R@t_P90'))} |")
    L += ["", "注意：整體 test 的組成跨版本不同（v3 起加入 SEE-AI、v8 起加入 Kvasir-SEG／CVC-ClinicDB），"
          "跨版本比較請以 val、test_external 與各來源子集（test__seeai、test__real_colon、test__polypgen）為主。", "",
          "## 讀取來源", "", "| 版本 | run 資料夾 | 讀到的檔案 | INT8 模型 |", "|---|---|---|---|"]
    L += [f"| {v} | {notes[v][0]} | {notes[v][1]} | {notes[v][2]} |" for v in V]
    if missing:
        L += ["", "## 略過的版本", ""] + [f"- {lab}：{why}" for lab, why in missing]
    L += ["", "## 輸出圖", ""] + [f"- {m}" for m in made]
    (out / "versions_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n完成：{out}")
    for m in ["versions_table.md", "versions_long.csv"] + made:
        print("  ", m)


if __name__ == "__main__":
    main()
