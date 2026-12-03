# WCE YOLO26n INT8：膠囊內視鏡出血／息肉偵測

論文實驗程式：YOLO26n 在合併資料集（WCEBleedGen、SEE-AI、Kvasir-SEG、CVC-ClinicDB、PolypGen、PolypsSet…）上訓練，
FP32 SiLU 對照 → FP32 ReLU → Brevitas W8A8 QAT → BN folding → Q/DQ ONNX 匯出 → 統一評估，另有影像層級評估與 XAI（Grad-CAM）。

這個 repo **只放程式、設定（.env）、PowerShell 腳本和說明文件**。資料集、權重（.pt/.onnx）、`runs/`、Word／PPT、圖片都不進 git（見 `.gitignore`）。

## 資料夾結構

```
src/            共用程式（最新版）；放到同一個工作資料夾執行
  pipeline.py           主流程：check → data → fp32_silu → fp32_relu → qat → fold → export → eval
  qat_utils.py          Brevitas QAT 工具
  run_pipeline.ps1      Windows 包裝：.\run_pipeline.ps1 -EnvFile .\pipeline_v10c.env
  style_aug.py          v10 跨醫院畫質擴增＋息肉 copy-paste（pipeline.py 會 import）
  eval_image_level.py   影像層級評估（多個 run 比較）
  polyp_recall_by_size.py  依息肉大小算 recall
  xai_cam.py            Grad-CAM（2026-12-03 修正版：INT8 分數取 end2end 輸出）
  val_by_source.py、check_polyp_split.py
configs/        每個實驗一個 .env（pipeline_v2.env … pipeline_v10c.env），RUN_TAG 決定 runs\ 底下的資料夾
datasets/       建資料集的腳本：merge_wcebleedgen.py、merge_seeai.py、make_nonneg.py、make_v5/v6/v8/v10.py
scripts/        5070 夜間執行腳本（run_v10*_night.ps1）與 export_tools.ps1
docs/           各版本的執行步驟（v1_操作流程、v3 … v10、xai）
paper/          論文用的統計、比較、畫圖與產生 Word 的腳本（figures/、figures_v10/）
eval_subsets/   WCE test2 局部子集的 yaml 與清單
tools/          YOLO-label-viewer 的 GT／預測比對外掛
```

## 版本與 tag

程式的演進照時間一版一個 commit（commit 日期 = 原始檔案的修改時間），所以每個實驗都能回到當時的程式：

| tag | 內容 |
|---|---|
| `v8` | v1–v8 共用的 pipeline.py ＋ v8 資料集與設定 |
| `v9` | pipeline.py 加入 FP32_FROM_RUN、QAT 專用擴增、POSTFOLD_KEEP_BEST |
| `v9b` | v9 程式 ＋ `configs/pipeline_v9b_mosaic.env`（Word 稿的主模型） |
| `v10b` | v10 程式（style_aug、PolypGen 單張、PolypsSet）＋ `configs/pipeline_v10b.env` |
| `v10c` | pipeline.py 加入 BLEED_OVERSAMPLE ＋ `configs/pipeline_v10c.env` |


**tag 還沒在 GitHub 上**（雲端這邊沒有推 tag 的權限）。第一次 clone 後，在 clone 下來的資料夾執行一次下面幾行就會建立並上傳（只動 git，不影響正在跑的訓練）：

```powershell
git tag -a v8   8079e76f1766 -m "v8"
git tag -a v9   82a1075f7cf0 -m "v9"
git tag -a v9b  b163770aa85e -m "v9b"
git tag -a v10b bb5c64dd703c -m "v10b"
git tag -a v10c fddaddd7f0ad -m "v10c"
git push --tags
```

說明：
- 新參數都有「關閉」的預設值（例如 `BLEED_OVERSAMPLE=1`、`STYLE_AUG=false`、`FP32_FROM_RUN=` 空白），所以**最新的 `src/pipeline.py` 搭配舊的 .env 結果與當時相同**；要逐字重現當時的程式，再用 tag。
- `v10b` 的 pipeline.py 沒有留存原檔，是把 v10c 版的 BLEED_OVERSAMPLE 相關段落移除後還原的（v10c 只改了那幾段）。5070 工作資料夾裡的 `pipeline_before_v10c.py` 才是原檔，之後有空可以比對一下。
- `v1–v8` 都用同一份 pipeline.py，差別只在資料集與 .env，所以只打了 `v8` 一個 tag；看 `git log` 可以找到每一版的 commit。

## 在 5070 上第一次 clone

> **v10c 正在 5070 上跑時：不要動 `yolo26n_merged_pipeline` 工作資料夾，也不要把檔案複製進去。** pipeline.py 每個階段都會重新讀取，中途覆蓋會改變後面的階段。clone 到別的資料夾不會有影響。

在 PowerShell（任何資料夾都可以）：

```powershell
cd D:\
git clone https://github.com/a45678421/wce-yolo26n-int8.git
cd wce-yolo26n-int8
git log --oneline --decorate   # 看所有版本與 tag
```

repo 是私人的，第一次 clone 時 Git for Windows 會跳出 GitHub 登入視窗，用瀏覽器登入即可。

## 之後更新（pull）

```powershell
cd D:\wce-yolo26n-int8
git pull
```

## 執行某一版

`run_pipeline.ps1` 和夜間腳本預期 pipeline.py、.env 在同一個資料夾，所以先把 repo「攤平」匯出到一個新資料夾：

```powershell
cd D:\wce-yolo26n-int8
git checkout v9b                       # 要最新版就 git checkout main
powershell -ExecutionPolicy Bypass -File scripts\export_tools.ps1 -Dest D:\Downloads\wce_tools_v9b
git checkout main                      # 切回最新版
```

`export_tools.ps1` 會把 `src\`、`configs\`、`scripts\` 的檔案複製到目的資料夾，並寫一個 `GIT_VERSION.txt` 記錄版本；
目的資料夾裡如果已經有 `runs\`（也就是正在用的工作資料夾）會拒絕覆蓋，除非加 `-Force`。
之後照 `docs\` 裡對應版本的執行步驟，把需要的檔案放進 `yolo26n_merged_pipeline` 工作資料夾執行（工作資料夾裡的 `.venv_y26`、`yolo26n.pt`、`runs\` 都不在 git 裡）。

## 修改程式後上傳

```powershell
cd D:\wce-yolo26n-int8
git add -A
git commit -m "說明這次改了什麼"
git push
# 新實驗定版時打 tag
git tag -a v10d -m "v10d: ..." ; git push --tags
```
