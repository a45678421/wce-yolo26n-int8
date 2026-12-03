# XAI 解釋熱力圖：`xai_cam.py`

> **2026-12-03 修正（請用新版 xai_cam.py）**
> 舊版在 one2one 分支沒有梯度時，會改用 one2many 分支算影像分數和 CAM 目標。INT8 部署模型的 one2many 息肉分數只有約 0.01（正式偵測約 0.75），
> 這最可能就是息肉 INT8 熱力圖接近 0 的原因（v9b、v10b 第四章的「INT8 CAM≈0」），不是模型本身；5070 上重跑時看 target_score_gap 確認。
> 新版：影像分數改用 end2end 偵測輸出（和 eval_image_level.py 相同）；梯度目標改為在 Detect 輸入特徵上重算 one2one 類別 logit。
> xai_metrics.csv 多一欄 `target_score_gap`（CAM 目標和偵測分數的差，正常應 ≈0）。舊版保留為 xai_cam_before_fix.py。

新增一支和 `eval_image_level.py` 同類型的工具：讀同一個 `.env`，自動找到該 run 的 FP32／INT8 權重與資料集，產生**解釋型熱力圖**，並算出可寫進論文的**量化指標**。`pipeline.py`、`qat_utils.py` 都不用改。

## 放置

把 `xai_tools\xai_cam.py` 放到
`D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline\`
（必須和 `pipeline.py`、`qat_utils.py` 在同一個資料夾）。不需要安裝新套件（只用 torch、ultralytics、brevitas、opencv、numpy）。

## 提供的方法

| 方法 | 參數 | 說明 | 適合用在 |
|---|---|---|---|
| Grad-CAM | `gradcam` | 類別專屬；梯度從 one2one（NMS-free、部署用）分支回傳到 Detect 的三個輸入特徵圖 P3/P4/P5，三層相加 | 論文主圖：「模型判斷出血／息肉時在看哪裡」 |
| HiResCAM | `hirescam` | 同上，但逐點 梯度×特徵，通常比 Grad-CAM 更貼近框、更忠實 | 小病灶、框很小的息肉 |
| EigenCAM | `eigencam` | 不需梯度、不分類別，特徵圖第一主成分 | 看整體注意力（例如有沒有被黑邊、反光、文字吸走） |
| 單框 Grad-CAM | `--per-box` | 每個偵測框各畫一張，只解釋那一個框 | 解釋單一誤報或某個框 |

- 該類別在影像上沒有任何偵測時，Grad-CAM 改解釋「分數最高的那個位置」，所以**漏判（FN）也看得到模型當時注意哪裡**。
- INT8 模型的梯度透過 Brevitas 的 STE 回傳；同一張影像 FP32 與 INT8 並排，可以直接看量化有沒有讓注意力偏掉。

## 選圖方式（`--pick`）

| pick | 選哪些影像 |
|---|---|
| `random`（預設） | 該類別的陽性影像，依來源平均抽 |
| `tp` | 偵測到的陽性（分數 ≥ `--conf`） |
| `fn` | **漏掉的陽性**，分數最低的優先 |
| `fp` | **誤報的陰性**，分數最高的優先 |
| `all` | 全部陽性（`--n 0` 不限張數） |

`tp/fn/fp` 用 `--models` 的第一個模型判斷；若該 run 已跑過 `eval_image_level.py`，會直接重用 `results\image_level\scores_<model>.csv`，否則先推論一次。`--conf` 建議填 `eval_image_level` 的 `summary.md` 裡 val 決定的 `t_P90` 或 `t_F1`，和論文的操作點一致。

## 執行（PowerShell）

```powershell
$P  = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline'
$Py = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\.venv\Scripts\python.exe'
#   若平常用的是 yolo26n_merged_pipeline\.venv_y26，就把 $Py 換成那個 python.exe
Set-Location $P

# 1) 先小量試跑：v4b，FP32 與 INT8 並排，test / test_external 每類 5 張
& $Py xai_cam.py --env .\pipeline_v4b_neg10.env --n 5 --name try

# 2) 息肉漏判分析（息肉要加強，最有用的一組）：漏掉的息肉，加 HiResCAM
& $Py xai_cam.py --env .\pipeline_v4b_neg10.env --pick fn --cls polyp --n 30 --methods gradcam,hirescam,eigencam

# 3) 息肉誤報、出血誤報
& $Py xai_cam.py --env .\pipeline_v4b_neg10.env --pick fp --n 20

# 4) 論文用的量化指標：全部陽性只算指標（面板圖仍會輸出，張數多時會花一些時間）
& $Py xai_cam.py --env .\pipeline_v4b_neg10.env --pick all --n 0 --split test,test_external --name all_test

# 5) 任意影像（資料夾或清單檔；沒有標註就只畫熱力圖）
& $Py xai_cam.py --env .\pipeline_v4b_neg10.env --images D:\某個資料夾 --n 0 --name demo
```

v6 或之後的新 run 只要把 `--env` 換成該 run 的 `.env`（例如 `.\pipeline_v6.env`）。

其他常用參數：
- `--models fp32_relu,int8_qat_bn_unfolded,int8_deploy_folded`：三個模型都畫（預設 FP32 ReLU 與 INT8 部署）
- `--split val`：改看 val
- `--per-box --max-boxes 5`：每個偵測框各一張
- `--save-npy`：另存原圖大小的熱力圖（.npz），可自己畫論文圖
- `--display 640`：面板每格寬度

## 輸出

`runs\<RUN_TAG>\results\xai\<name>\`（`<name>` 預設是 `<pick>_<類別>`）

| 檔案 | 內容 |
|---|---|
| `index.html` | 用瀏覽器打開，所有面板圖排成一頁 |
| `panels\<split>\<類別>_<pick>\*.jpg` | 每張影像一張：**每列一個模型**；欄 = 原圖＋框、各方法×各類別熱力圖、EigenCAM。綠框＝真值，紅框＝出血預測，藍框＝息肉預測；標題列的 `max=` 是該類別的影像分數 |
| `boxes\...` | `--per-box` 的單框熱力圖 |
| `xai_metrics.csv` | 每張影像 × 模型 × 方法 × 類別的指標 |
| `xai_fp32_vs_int8.csv` | 每張影像 FP32 與 INT8 熱力圖的 Pearson 相關 |
| `xai_summary.md` | 依 split 與 膠囊／大腸鏡 分組的摘要表 |

指標定義（論文可直接引用）：
- **energy_in_gt**（energy-based pointing game）：熱力圖總能量落在該類別真值框內的比例。
- **ratio** = energy_in_gt ÷ 真值框面積比例；> 1 表示比隨機更集中在病灶上（框大小不同的影像也能比較）。
- **pointing**（pointing game）：熱力圖最大值落在真值框內（容許框外 15 像素，`--point-tol` 可改）的比例。
- **FP32 vs INT8 r**：量化前後解釋是否一致；r 接近 1 代表量化沒有改變模型依據的區域。

## 怎麼讀、怎麼用在「息肉要加強」

- 漏判息肉（`--pick fn --cls polyp`）如果熱力圖**落在息肉上但分數低**：模型看對位置但信心不足 → 比較像解析度、閾值或類別不平衡問題（可配合 imgsz 800/960 那個實驗）。
- 如果熱力圖**落在反光、器械、黑邊或腸壁皺褶**：模型學到的特徵不對 → 需要更多該情境的息肉樣本或負樣本。
- PolypGen 的 val／test 落差很大，可以用 `--split val,test --cls polyp` 比較兩邊熱力圖是否位置一致，佐證是「不同中心」的分布差異。
- 出血若誤報集中在某種顏色區（例如暗褐色腸液、膽汁），熱力圖會直接顯示出來，可作為論文中的失敗案例分析。

## 注意

- 需要梯度，所以比推論慢、每次只跑一張；GPU 記憶體約多 1–2 GB。張數多時先用 `--n` 控制。
- 熱力圖是「模型依據」的近似，不是因果證明；論文中建議同時報 Grad-CAM（或 HiResCAM）與量化指標，並註明 CAM 計算在 P3/P4/P5（stride 8/16/32）三層。
- 已在雲端用隨機權重的 YOLO26n（ReLU、2 類）與 Brevitas INT8 部署圖驗證流程（Grad-CAM／HiResCAM／EigenCAM、單框、FN 選圖、任意影像都能跑），ultralytics 8.4.220、brevitas 0.13.4。若你的 ultralytics 版本的 one2one 分支會切斷梯度，程式會自動改用 one2many 分支並在畫面與 summary 註明。

---

# 新增（11/30）：遮罩邊框測試，用來分辨「CAM 方法的邊緣假象」和「模型抄捷徑看邊框」

起因是 Grad-CAM 和 EigenCAM 的熱點常常落在周邊的深色區（黑色視野框、PillCam 浮水印），HiResCAM 卻沒有這個現象。只看熱力圖分不出是哪一種原因，所以加了三個功能：

1. **`--mask-test`（主要）**：不畫 CAM，只做推論。每張影像會自動找出有效視野（圓形或八角形），把視野外的區域塗掉，然後用 FP32 和 INT8 各推論一次，比較遮罩前後的分數。
   - `mean`：視野外全部填上視野內的平均色，黑框和浮水印都會消失
   - `black`：視野外全部填黑，只去掉浮水印和角落的灰色 UI 方塊，黑框本身保留
   - 輸出 `mask_test_summary.md`，依 split 與 膠囊／大腸鏡 分組列出：原圖分數、遮罩後分數、平均 Δ、Δ 中位數、Δ < −0.1 的比例、**翻轉率**（原本 ≥ 門檻的影像，遮罩後掉到門檻以下的比例）、真值框召回（遮罩前 → 遮罩後）。另外還有每張影像的明細 `mask_test.csv`，以及前後對照圖 `previews\`（原圖上的黃線是偵測到的視野）。
2. **熱力圖新指標 `energy_outside_fov`**：一般的 CAM 模式會自動計算熱力圖能量有多少比例落在視野外，摘要裡多一張表。
3. **`--mask-input mean|black`**：先把輸入影像遮罩掉再畫 CAM，可以看邊框熱點會不會跟著消失。

判讀方式：
- 分數幾乎不變（Δ ≈ 0）、翻轉率接近 0，就代表熱點是**方法的假象**。Grad-CAM 用通道平均當權重，卷積的零填補又會讓邊界有很強的響應，邊緣熱點常見就是這個原因。論文裡可以用這組數據說明為什麼改用 HiResCAM。
- 分數明顯下降、翻轉率高，就代表模型**確實靠邊框或浮水印做判斷（捷徑）**。這時可以比較 `black` 和 `mean`：只有 `mean` 會讓分數掉，表示模型依賴的是黑框本身；`black` 也會掉，表示是浮水印或 UI 方塊造成的。
- `mean` 會產生訓練時從沒看過的影像，所以少量下降（例如 0.02～0.05）是正常的分布偏移，要看的是大量、系統性的下降。

如果浮水印壓進視野內（例如 PillCam 左下角的 SB3 字樣），自動遮罩只能塗掉視野外的部分。這時可以加上 `--mask-rects "0,0.9,0.42,1"`，用原圖比例座標再多塗掉一個矩形，多個矩形用分號分隔。這個設定會套用到所有影像，請先看 `previews\` 確認範圍是否合適。

## 直接貼上的 PowerShell（v7，imgsz 800）

```powershell
$P  = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\yolo26n_merged_pipeline'
$Py = 'D:\kvasir-capsule-labeled-images\labelled_images\quantization\brevitas_int8_kvasir\.venv\Scripts\python.exe'
#   若平常用的是 yolo26n_merged_pipeline\.venv_y26，就把 $Py 換成那個 python.exe
Set-Location $P

# 1) 遮罩測試：所有 TP（test + test_external，出血與息肉），FP32 與 INT8，mean 與 black 兩種遮罩
#    --conf 建議換成 eval_image_level summary.md 裡 val 決定的 t_P90（沒有的話先用 0.25）
& $Py xai_cam.py --env .\pipeline_v7_800.env --mask-test --pick tp --n 0 --conf 0.25

# 2) 同樣的測試做在全部陽性上（包含漏判的），看遮罩會不會讓原本漏掉的反而偵測到
& $Py xai_cam.py --env .\pipeline_v7_800.env --mask-test --pick all --n 0 --conf 0.25

# 3) 誤報影像：如果誤報是被邊框騙出來的，遮罩後分數應該會大幅下降
& $Py xai_cam.py --env .\pipeline_v7_800.env --mask-test --pick fp --n 0 --conf 0.25

# 4) 熱力圖對照：同一批 TP 原圖和遮罩後各畫一次（會用同一個 seed 抽到同樣的影像），三種方法都畫
& $Py xai_cam.py --env .\pipeline_v7_800.env --pick tp --n 20 --methods gradcam,hirescam,eigencam
& $Py xai_cam.py --env .\pipeline_v7_800.env --pick tp --n 20 --methods gradcam,hirescam,eigencam --mask-input mean

# （選用）浮水印壓進視野時，加一個矩形一起塗掉後再跑一次 1)
& $Py xai_cam.py --env .\pipeline_v7_800.env --mask-test --pick tp --n 0 --conf 0.25 --mask-rects "0,0.9,0.42,1" --name masktest_tp_rects
```

結果位置：`runs\<v7 的 RUN_TAG>\results\xai\`
- `masktest_tp_bleeding-polyp\mask_test_summary.md`：主要看這個表
- `masktest_tp_bleeding-polyp\previews\`：先打開幾張，確認黃線（自動偵測的視野）有正確貼合影像區
- `tp_bleeding-polyp\` 和 `tp_bleeding-polyp_maskmean\`：熱力圖前後對照，兩邊的 `xai_summary.md` 都有「落在有效視野外的能量比例」表

遮罩測試只做推論，速度和 `eval_image_level.py` 差不多；第 4 步要算梯度，比較慢。
