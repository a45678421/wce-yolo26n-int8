const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,Table,TableRow,TableCell,WidthType,ShadingType,AlignmentType,ImageRun,HeadingLevel,BorderStyle,LevelFormat,PageBreak,Footer,PageNumber}=require('docx');
const F={ascii:'Times New Roman',hAnsi:'Times New Roman',eastAsia:'標楷體',cs:'Times New Roman'};
const W=9026;
const t=(s,o={})=>new TextRun({text:s,font:F,...o});
const P=(s,o={})=>new Paragraph({children:Array.isArray(s)?s:[t(s)],spacing:{after:120,line:360},alignment:AlignmentType.JUSTIFIED,...o});
const B=(label,s)=>P([t(label,{bold:true}),t(s)]);
const H1=s=>new Paragraph({heading:HeadingLevel.HEADING_1,children:[t(s)]});
const H2=s=>new Paragraph({heading:HeadingLevel.HEADING_2,children:[t(s)]});
const CAP=s=>new Paragraph({children:[t(s,{bold:true,size:20})],alignment:AlignmentType.CENTER,spacing:{before:60,after:180},keepNext:false});
const TCAP=s=>new Paragraph({children:[t(s,{bold:true,size:20})],alignment:AlignmentType.CENTER,spacing:{before:180,after:60},keepNext:true});
const NOTE=s=>new Paragraph({children:[t(s,{size:18,color:'444444'})],spacing:{after:60,line:280}});
const bul=s=>new Paragraph({numbering:{reference:'b',level:0},children:Array.isArray(s)?s:[t(s)],spacing:{after:60,line:340}});
function IMG(f,wpx){const {w,h}=JSON.parse(fs.readFileSync('fig/sizes.json'))[f];const hh=Math.round(wpx*h/w);
 return new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:120},children:[new ImageRun({type:f.endsWith('.png')?'png':'jpg',data:fs.readFileSync('fig/'+f),transformation:{width:wpx,height:hh}})]});}
const bd={style:BorderStyle.SINGLE,size:4,color:'999999'};
function TBL(head,rows,widths,opt={}){
 const sum=widths.reduce((a,b)=>a+b,0);widths=widths.map(x=>Math.floor(x*W/sum));widths[widths.length-1]+=W-widths.reduce((a,b)=>a+b,0);
 const cell=(s,i,hd,bold)=>new TableCell({width:{size:widths[i],type:WidthType.DXA},borders:{top:bd,bottom:bd,left:bd,right:bd},
   shading:hd?{type:ShadingType.CLEAR,fill:'DCE6F2',color:'auto'}:undefined,margins:{top:40,bottom:40,left:80,right:80},
   children:[new Paragraph({alignment:i<(opt.left??1)?AlignmentType.LEFT:AlignmentType.CENTER,children:[t(String(s),{size:18,bold:hd||bold})]})]});
 return new Table({width:{size:W,type:WidthType.DXA},columnWidths:widths,rows:[new TableRow({tableHeader:true,children:head.map((h,i)=>cell(h,i,true))}),
   ...rows.map(r=>new TableRow({cantSplit:true,children:r.map((c,i)=>{const b=typeof c==='object'&&c!==null;return cell(b?c.v:c,i,false,b&&c.b)})}))]});}
const bold=v=>({v,b:true});
const E=[];
// title
E.push(new Paragraph({heading:HeadingLevel.TITLE,children:[t('實驗結果：出血與息肉偵測（主模型 v10b）')]}));
E.push(P([t('模型：',{bold:true}),t('YOLO26n（SiLU→ReLU），輸入 800×800；量化流程為 Brevitas W8A8 QAT（qat_then_fold：QAT 時保留 BN → BN 折疊 → 部署圖微調 5 epochs）。主模型為 v10b：在 v9b 的資料上加入兩個公開大腸鏡息肉資料集（PolypsSet、PolypGen 單張影像），以新的跨醫院風格擴增重新訓練 FP32，QAT 沿用 v9b 的設定（學習率 1e-6、保留 mosaic）。本文「INT8 部署」皆指 v10b 的 INT8 部署模型；v9b 與更早版本只在 3.5–3.7 節作為比較。')]));
E.push(P([t('資料：',{bold:true}),t('v4b 合併資料集（膠囊出血：Kvasir-Capsule、SEE-AI、WCEBleedGen；大腸鏡息肉：PolypGen 序列、REAL-Colon）、Kvasir-SEG、CVC-ClinicDB，加上 v10 新增的 PolypsSet 與 PolypGen 單張影像（C1–C5 進 train，C6 只當測試）。train 18,180 張；驗證集與 v8／v9b 完全相同，4,977 張（出血框 500、息肉框 1,457）；內部測試集 3,742 張（出血框 128、息肉框 2,321；不含 Kvasir-Capsule 測試子集，原因見附錄 A）；外部測試集 WCEBleedGen 官方 Test 1＋Test 2 共 549 張（出血框 376）。資料集結構與採用比例詳見第一章。')]));
E.push(P([t('指標說明：',{bold:true}),t('Precision／Recall 為 Ultralytics 在「各類別平均 F1 最大」的信心門檻下的值；分類別 F1 = 2PR/(P+R)，由同一門檻下的分類別 P、R 計算。「—」代表該集合沒有這一類的真值，不是 0。')]));
// ===== 一、資料集 =====
E.push(H1('一、資料集結構與採用比例'));
E.push(H2('1.1 資料來源與用途'));
E.push(P('本研究合併九個公開資料集，訓練單一模型同時偵測兩類病灶：膠囊內視鏡（WCE）影像的出血（類別 0，bleeding）與大腸鏡影像的息肉（類別 1，polyp）。每個來源只提供其中一類標註；另以 WCEBleedGen 官方測試集作為不參與訓練與選模的外部測試集。表 1 整理各來源的影像類型、採用規則與切分方式。'));
E.push(TCAP('表 1　資料來源、類別與採用方式'));
E.push(TBL(['來源','影像類型','類別','採用方式','切分依據'],[
 ['Kvasir-Capsule','膠囊內視鏡','出血','出血標註影格＋陰性影格','依影片（episode）'],
 ['WCEBleedGen（training set）','膠囊內視鏡','出血','官方訓練集出血與非出血影像全收；只放 train／val','依影像'],
 ['SEE-AI','膠囊內視鏡','出血','出血影像 787 張扣除重複與含類息肉病灶後 777 張全收；正常影像 1:1 抽樣 777 張；只有其他病灶的 11,519 張不採用','推定分組 74 組（檔名順序＋pHash）'],
 ['REAL-Colon','大腸鏡','息肉','含息肉影格與無息肉影格抽樣（13 支影片，中心 001–003）','依影片'],
 ['PolypGen（序列）','大腸鏡','息肉','sequenceData 的陽性與陰性序列','依序列'],
 ['PolypGen（單張，v10 新增）','大腸鏡','息肉','6 個醫學中心的單張影像（data_C1–C6），分割遮罩轉為框','依中心：C1–C5 → train，C6 → test'],
 ['PolypsSet（v10 新增）','大腸鏡','息肉','155 段大腸鏡序列、VOC 框；作者 train 隨機抽 6,000 張；作者 val＋test 的 39 段序列每段平均取 60 張','依序列（沿用作者切分）'],
 ['Kvasir-SEG','大腸鏡','息肉','1,000 張全收，分割遮罩轉為框','依影像，85% train／15% test'],
 ['CVC-ClinicDB','大腸鏡','息肉','612 張全收，分割遮罩轉為框','依畫面變化切成 25 段，以段為單位 85%／15%'],
 ['WCEBleedGen 官方 Test 1／Test 2','膠囊內視鏡','出血','只作外部測試（test_external）','—'],
],[2.1,1.1,0.7,3.6,2.2],{left:5}));
E.push(NOTE('註：同一影片、序列或分組的影像只會出現在同一個切分中，避免相鄰影格同時出現在訓練與測試造成資訊洩漏。SEE-AI 沒有病人或影片編號，分組為依檔名順序與影像相似度推定，不保證病人獨立。PolypGen 單張影像沒有病人編號，C1–C5 可能與 PolypGen 序列測試集出自同一批病人，因此跨中心結果以 C6 與 PolypsSet 為主（見 1.4 節）。'));

E.push(H2('1.2 切分與各來源數量'));
E.push(P('資料集共 27,484 張影像：train 18,180 張、val 4,977 張、內部 test 3,778 張（主文結果排除 Kvasir-Capsule 的 36 張後為 3,742 張，見附錄 A），外部 test 549 張。大腸鏡影像占 train 的 87.5%，膠囊影像占 12.5%（表 2、圖 1）。v10 新增的 PolypsSet 與 PolypGen 單張影像只進 train 與 test，不進 val，因此 val 與 v8／v9b 完全相同，各版本的驗證集結果可以直接比較。'));
E.push(TCAP('表 2　各來源的影像數與切分比例'));
E.push(TBL(['來源','train','val','test','外部 test','合計','train : val : test（%）','陽性影像 train／val／test','框數 train／val／test'],[
 ['REAL-Colon（息肉）','5,792','3,681','1,002','—','10,475','55 : 35 : 10','5,213／1,227／334','5,811／1,227／334'],
 ['PolypGen 序列（息肉）','1,552','619','684','—','2,855','54 : 22 : 24','1,397／170／143','1,459／230／143'],
 ['PolypGen 單張（息肉）','1,219','—','61','—','1,280','95 : 0 : 5','1,219／—／61','1,354／—／73'],
 ['PolypsSet（息肉）','6,000','—','1,481','—','7,481','80 : 0 : 20','6,000／—／1,481','6,000／—／1,481'],
 ['Kvasir-SEG（息肉）','850','—','150','—','1,000','85 : 0 : 15','850／—／150','899／—／166'],
 ['CVC-ClinicDB（息肉）','488','—','124','—','612','80 : 0 : 20','488／—／124','522／—／124'],
 ['WCEBleedGen（出血）','1,212','369','—','—','1,581','77 : 23 : 0','1,091／194／—','2,087／336／—'],
 ['SEE-AI（出血）','596','242','240','—','1,078','55 : 22 : 22','536／121／120','574／142／128'],
 ['Kvasir-Capsule（出血）','471','66','36','—','573','82 : 12 : 6','424／22／12','424／22／12'],
 ['WCEBleedGen 官方 Test 1','—','—','—','42','42','—','42','54'],
 ['WCEBleedGen 官方 Test 2','—','—','—','507','507','—','283','322'],
 [bold('合計'),bold('18,180'),bold('4,977'),bold('3,778'),bold('549'),bold('27,484'),'','',bold('19,130／1,957／2,461')],
],[1.9,0.75,0.65,0.65,0.7,0.8,1.15,1.75,1.75],{left:1}));
E.push(NOTE('註：v8 來源的數字由 manifest.csv 逐張統計（dataset_stats.py）；PolypsSet 與 PolypGen 單張的數字來自 make_v10.py 的建置報告與訓練記錄（train 18,180 張、陰性 962 張）。PolypGen 單張 train 的框數（1,354）由 v10b 資料集的 manifest.csv 統計。PolypGen 單張與 PolypsSet 影像全部含息肉，沒有陰性影像。test_external 的框數只有出血框（Test 1：54、Test 2：322）。Kvasir-Capsule 的 36 張 test 在主文結果中排除（附錄 A）。'));
E.push(IMG('d1_source_split.png',600));E.push(CAP('圖 1　各來源的影像數與切分（虛線上方為大腸鏡息肉，下方為膠囊出血）'));

E.push(H2('1.3 陰性影像採用比例與類別組成'));
E.push(P('原始合併資料（v3）的 train 有 20,050 張，其中 11,389 張（56.8%）沒有任何病灶。v4b 起，train 在每個來源內只保留約 10% 的陰性影像（陰性張數 = 陽性張數 × 1/9，並分散到不同分組抽樣），train 陰性由 11,389 張降為 962 張；val 與 test 則保留全部陰性影像，讓驗證與測試能反映誤報。v10 新增的兩個來源只有陽性影像，因此 train 的陰性比例由 8.8% 降為 5.3%，val 與內部 test 分別為 65.2% 與 35.5%（表 3、圖 3）。內部 test 的陰性比例比 v9b（60.4%）低，是因為新增的 1,542 張測試影像全為陽性。'));
E.push(P('類別上，train 以息肉為主（陽性影像 15,167 張，占 83.4%），出血陽性 2,051 張（11.3%）（圖 2）。v10 新增的 7,219 張全為大腸鏡息肉，出血資料不變（出血框 3,085 個：WCEBleedGen 2,087、SEE-AI 574、Kvasir-Capsule 424），所以出血在 train 中的比例由 18.7% 降為 11.3%。這個比例變化與 3.7 節觀察到的出血 Recall 下降有關。'));
E.push(IMG('d2_train_comp.png',620));E.push(CAP('圖 2　訓練集組成：(a) 依來源，(b) 依類別'));
E.push(TCAP('表 3　各切分的類別組成'));
E.push(TBL(['切分','影像','出血陽性','息肉陽性','陰性','陰性比例','出血框','息肉框'],[
 ['train','18,180','2,051','15,167','962','5.3%','3,085','16,045'],
 ['val','4,977','337','1,397','3,243','65.2%','500','1,457'],
 ['test（內部，含 Kvasir-Capsule）','3,778','132','2,293','1,353','35.8%','140','2,321'],
 [bold('test（內部，主文使用）'),bold('3,742'),bold('120'),bold('2,293'),bold('1,329'),bold('35.5%'),bold('128'),bold('2,321')],
 ['test_external','549','325','0','224','40.8%','376','0'],
],[2.6,0.9,0.9,0.9,0.8,0.9,0.8,0.8]));
E.push(NOTE('註：陰性指沒有任何出血或息肉框的影像。train 息肉框 = 8,691（v8 來源）＋6,000（PolypsSet）＋1,354（PolypGen 單張）= 16,045。'));
E.push(IMG('d3_split_class.png',580));E.push(CAP('圖 3　各切分的類別組成比例（括號內為影像數）'));

E.push(H2('1.4 v10 新增資料與跨醫院風格擴增'));
E.push(P('v9b 的息肉在訓練集幾乎完全擬合（mAP50 0.97），但驗證集只有約 0.42，PolypGen 測試序列的逐張影像 AP 只有 0.29；INT8 與 FP32 在驗證集只差約 0.02，代表息肉的瓶頸在跨醫學中心的泛化，而不是量化。v8 加入的 Kvasir-SEG、CVC-ClinicDB 多為近距離大息肉，對 PolypGen 與 REAL-Colon 都沒有幫助。v10 因此同時做兩件事：增加醫學中心與內視鏡設備的多樣性，以及讓模型不依賴畫質與色調。'));
E.push(bul([t('PolypGen 單張影像：',{bold:true}),t('v1–v9 只用了 PolypGen 的 sequenceData；6 個醫學中心的單張影像（data_C1–C6，附分割遮罩）先前沒有用到。v10 把遮罩轉為框，C1–C5 進 train，C6 整個中心保留為測試（test__polypgen_sf，61 張、73 個框），作為訓練時沒見過的中心。')]));
E.push(bul([t('PolypsSet（Li et al., 2021）：',{bold:true}),t('155 段大腸鏡序列、37,899 張，原本就有框，來源包括 KUMC 80 支影片、CVC-ColonDB、GLRC 與 MICCAI 2017。作者的 train（28,773 張）隨機抽 6,000 張進 train；作者的 val＋test 共 39 段序列，每段平均取 60 張進 test（test__polypsset，1,481 張）。')]));
E.push(bul([t('防洩漏：',{bold:true}),t('每張新影像都計算 64-bit dHash。要進 train 的影像只要與既有 val／test／test_external 任一張的漢明距離 ≤ 4 就排除（PolypsSet train 排除 842 張，另有 450 張沒有框）；要進 test 的影像只要與任何 train 近似也排除（PolypsSet test 排除 710 張）。PolypsSet 的 MICCAI 2017 序列與 CVC-ClinicDB 來自同一家醫院，這一步會把可能重疊的影格排除。v8 的影像、標註與切分完全不動。')]));
E.push(P('擴增方面，v10 在 Ultralytics 原有擴增（mosaic、左右與上下翻轉、HSV 飽和度 0.6／亮度 0.4、隨機擦除）之外，新增 mixup 0.1，並在 Albumentations 之後插入兩個自訂步驟（style_aug.py）：'));
E.push(bul([t('畫質與色調擾動（StyleAug）：',{bold:true}),t('高斯／動態模糊（p = 0.15）、JPEG 壓縮（p = 0.25，品質 40–95）、gamma 與對比（p = 0.3）、感測器雜訊（p = 0.10，σ ≤ 8）；RGB 色溫偏移在 v10 為 p = 0.3，v10b 關閉（p = 0），以避免改變出血的紅色判斷。擴增不轉色相。')]));
E.push(bul([t('息肉 copy-paste：',{bold:true}),t('以 p = 0.3 從 train 的大腸鏡息肉框中隨機挑一個（v10b 素材 15,774 個框），連同 20% 邊界裁下，縮放到畫面面積 0.4–8% 後以羽化橢圓遮罩、Lab 色彩對齊貼到另一張大腸鏡影像上，並新增對應的框。含出血框或非大腸鏡的影像不貼，避免把息肉貼到膠囊影像上。')]));
E.push(P('v10 只加入 PolypsSet（當時 PolypGen 單張影像不在訓練電腦上），v10b 再加入 PolypGen 單張並關閉色溫偏移；兩者的比較見 3.7 節。'));

E.push(H1('二、訓練結果'));
E.push(H2('2.1 訓練過程'));
E.push(IMG('x_results.png',600));E.push(CAP('圖 4　v10b FP32 ReLU 模型訓練曲線（Ultralytics results.png）。上排為訓練損失與驗證集 Precision／Recall，下排為驗證損失與 mAP50、mAP50-95；共 162 epochs，最佳 epoch 122'));
E.push(P('FP32 ReLU 模型從 COCO 預訓練權重開始訓練，上限 200 epochs，在第 162 epoch 因驗證集 fitness 連續 40 個 epoch 未再進步而提前停止，取第 122 epoch 為最佳權重（val mAP50 0.547、mAP50-95 0.339）。v9b 的 FP32（即 v8 的 FP32）在第 78 epoch 達到最佳（0.513、0.307），v10b 的訓練資料多了 66% 且擴增較強，收斂需要的 epoch 也較多。'));
E.push(bul([t('訓練損失：',{bold:true}),t('box 與 cls 訓練損失在整個訓練過程中持續平滑下降（box 1.85→1.03、cls 6.17→0.82），沒有發散或震盪。訓練損失的終點比 v9b 高，反映新的模糊、壓縮、雜訊與 copy-paste 擴增讓訓練影像更難。')]));
E.push(bul([t('驗證損失：',{bold:true}),t('val box loss 在約第 55 epoch 降到最低（0.81），之後在 0.83–0.86 之間小幅波動，沒有像 v9b 那樣明顯回升；val cls loss 持續下降到約 2.2。框定位的過擬合比 v9b 輕微。')]));
E.push(bul([t('驗證指標：',{bold:true}),t('mAP50 在約第 60 epoch 達到 0.53，之後緩慢上升到 0.54–0.55 並持平；mAP50-95 在第 80 epoch 後穩定在 0.335–0.339。Recall 在 0.48–0.52 之間，比 v9b 的約 0.45 高。')]));
E.push(H2('2.2 量化流程各階段'));
E.push(TCAP('表 4　訓練與量化各階段在驗證集上的表現（v10b）'));
E.push(TBL(['階段','訓練 epochs','Precision','Recall','mAP50','mAP50-95'],[
 ['FP32 ReLU（最佳 epoch 122）','162','0.643','0.502','0.547','0.339'],
 ['INT8 校正後、QAT 前（PTQ）','—','0.685','0.475','0.540','0.330'],
 ['INT8 QAT（BN 未折疊，最佳 epoch 15）','25','0.670','0.494','0.548','0.335'],
 ['BN 折疊後、未微調','—','0.619','0.487','0.526','0.320'],
 [bold('INT8 部署（BN 折疊＋微調）'),'5','0.651','0.492',bold('0.540'),bold('0.331')]],[34,13,13,13,13,14]));
E.push(IMG('f2_quant_stages.png',520));E.push(CAP('圖 5　量化流程各階段的驗證集 mAP50 與 mAP50-95（v10b）'));
E.push(P('從 FP32 到 INT8 部署模型，驗證集 mAP50 下降 0.007（0.547→0.540），mAP50-95 下降 0.008（0.339→0.331），量化損失比 v9b（−0.019）小。PTQ 校正後的 mAP50 已達 0.540；QAT（學習率 1e-6，30 epochs、patience 10，第 25 epoch 停止，最佳為第 15 epoch）拉到 0.548，與 FP32 相當；BN 折疊後降到 0.526，經部署圖微調 5 epochs 後回到 0.540。QAT 第 21 epoch 起 Ultralytics 依 close_mosaic 設定關閉 mosaic，mAP50 隨即由約 0.543 掉到 0.51，與 3.6 節「QAT 時關閉 mosaic 會使 BN 統計量偏離」的觀察一致，best.pt 選在關閉 mosaic 之前。'));
E.push(H2('2.3 驗證集分類別結果'));
const ROWS={val:[['FP32（ReLU）','All','0.643','0.502','0.564','0.547','0.339'],['','出血','0.666','0.502','0.573','0.570','0.314'],['','息肉','0.620','0.502','0.555','0.524','0.364'],['INT8 部署','All','0.651','0.492','0.561','0.540','0.331'],['','出血','0.675','0.512','0.582','0.580','0.314'],['','息肉','0.627','0.473','0.539','0.501','0.347']],
 test:[['FP32（ReLU）','出血（SEE-AI）','0.760','0.618','0.682','0.715','0.451'],['','息肉（大腸鏡全部）','0.841','0.724','0.778','0.809','0.559'],['INT8 部署','出血（SEE-AI）','0.710','0.656','0.682','0.703','0.445'],['','息肉（大腸鏡全部）','0.860','0.732','0.790','0.813','0.550']]};
const HD=['模型','類別','Precision','Recall','F1','mAP50','mAP50-95'],WD=[22,12,13,13,13,13,14];
E.push(TCAP('表 5　驗證集分類別框級結果（v10b）'));E.push(TBL(HD,ROWS.val,WD,{left:2}));
E.push(IMG('f3_val_per_class.png',620));E.push(CAP('圖 6　驗證集分類別框級結果（FP32 vs. INT8 部署）'));
E.push(P('與 v9b 相比，v10b 的驗證集提升主要來自息肉：INT8 息肉 AP50 由 0.417 升到 0.501、Recall 由 0.359 升到 0.473、mAP50-95 由 0.286 升到 0.347；出血 AP50 由 0.572 升到 0.580，大致持平。v10b 的量化損失也集中在息肉（mAP50 0.524→0.501、Recall 0.502→0.473），出血在 INT8 後反而略高（0.570→0.580）。'));
E.push(H2('2.4 訓練集分類別結果與泛化差距'));
E.push(TCAP('表 5b　訓練集（train split，18,180 張）分類別框級結果（v10b）'));
E.push(TBL(HD,[['FP32（ReLU）','All','0.842','0.777','0.808','0.825','0.586'],['','出血','0.729','0.605','0.661','0.676','0.405'],['','息肉','0.954','0.950','0.952','0.975','0.767'],['INT8 部署','All','0.848','0.783','0.814','0.831','0.586'],['','出血','0.734','0.615','0.669','0.684','0.406'],['','息肉','0.963','0.951','0.957','0.979','0.766']],WD,{left:2}));
E.push(NOTE('註：訓練集以與驗證集相同的方式評估（imgsz 800、不做資料擴增；eval_train_split.py）。'));
E.push(IMG('f3b_train_val_test.png',620));E.push(CAP('圖 6b　train／val／test 分類別框級 mAP50 對照（v10b；test 出血為 SEE-AI，息肉為大腸鏡 test 全部）'));
E.push(P('訓練集整體 mAP50 為 0.825、mAP50-95 為 0.586，明顯高於驗證集（0.547、0.339）。息肉在訓練集仍幾乎完全擬合（mAP50 0.975、Recall 0.950），驗證集為 0.524，差距 0.45；v9b 的差距是 0.53（0.973 vs. 0.444）。v10b 的訓練集分數與 v9b 相近，但驗證集息肉提升了 0.08，泛化差距因此縮小，這是增加醫學中心多樣性與跨醫院擴增的效果。差距仍然很大的原因與 v9b 相同：(1) 驗證集的息肉只來自 PolypGen 序列與 REAL-Colon，而訓練集有大量 PolypsSet、Kvasir-SEG、CVC-ClinicDB 等較容易的影像；(2) REAL-Colon 為連續影片影格，模型容易記住特定影片的外觀；(3) REAL-Colon 與 PolypGen 序列有大量小息肉，小息肉仍是模型的弱點（圖 10）。'));
E.push(P('出血的訓練集 mAP50 只有 0.676、Recall 0.605，與驗證集（0.570）差距較小，代表模型連訓練資料的出血框都無法完全擬合；v9b 的訓練集出血為 0.715，v10b 略低，與出血在訓練集中的比例由 18.7% 降為 11.3% 一致。出血的逐張影像 AP 仍有 0.92–0.96（表 9），模型判斷「影像有沒有出血」並不困難，困難在框的位置與範圍：出血多為邊界模糊、形狀不規則的區域，不同資料集的框標註粒度也不一致，在 IoU 0.5 的框級評估下容易被判為錯誤。'));
E.push(P('INT8 部署模型在訓練集上與 FP32 幾乎相同，甚至略高（All mAP50 0.825→0.831），表示量化造成的損失主要出現在泛化到新資料時（驗證集息肉 mAP50 0.524→0.501），而不是模型容量不足以擬合訓練資料。'));
E.push(H1('三、測試結果'));
E.push(H2('3.1 內部測試集'));
E.push(TCAP('表 6　內部測試集分類別框級結果（v10b；出血為 SEE-AI 240 張，息肉為大腸鏡 test 全部）'));E.push(TBL(HD,ROWS.test,WD,{left:2}));
E.push(NOTE('註：v10 的 test 多了 PolypsSet（1,481 張）與 PolypGen C6（61 張），全部為息肉陽性影像，「All」與先前版本已不能比較，因此本表分類別列出。排除 Kvasir-Capsule 後，test 的膠囊影像只剩 SEE-AI，出血列即為 SEE-AI 的結果；息肉列為 test 全部 3,778 張上的息肉 AP（含 Kvasir-Capsule 36 張，對息肉只會貢獻誤報，影響可忽略）。各來源細分見表 8。'));
E.push(IMG('f4_test_per_class.png',560));E.push(CAP('圖 7　內部測試集分類別框級結果（FP32 vs. INT8 部署）'));
E.push(P('INT8 部署模型在 SEE-AI 出血 mAP50 為 0.703、F1 0.682，與 FP32（0.715、0.682）相近，也與 v9b（0.714）相近。息肉在整個大腸鏡 test 上 mAP50 為 0.813、F1 0.790，但這個數字有一大部分來自 PolypsSet、Kvasir-SEG 與 CVC-ClinicDB 等較容易的來源；跨中心的困難來源（REAL-Colon、PolypGen 序列）要看表 8。'));
E.push(H2('3.2 外部測試集'));
E.push(TCAP('表 7　外部測試集（WCEBleedGen，只有出血一類）框級結果（v10b）'));
E.push(TBL(['模型','類別','Precision','Recall','F1','mAP50','mAP50-95'],[['FP32（ReLU）','All／出血','0.816','0.579','0.677','0.646','0.469'],['INT8 部署','All／出血','0.881','0.554','0.680','0.650','0.469']],WD,{left:2}));
E.push(P('在未參與訓練的外部測試集上，INT8 模型出血 mAP50 為 0.650、mAP50-95 0.469，與 FP32（0.646、0.469）一致，略高於 v9b（0.639、0.463）。v10 新增的資料全是大腸鏡息肉，外部膠囊出血的框級表現沒有因此下降。'));
E.push(H2('3.3 依資料來源細分'));
E.push(IMG('f5_per_source.png',560));E.push(CAP('圖 8　測試集依資料來源的框級 mAP50（虛線上方為出血，下方為息肉）'));
E.push(TCAP('表 8　測試集依資料來源細分（框級，每個來源只含一個類別；v10b）'));
const src=[['SEE-AI','出血','240／128','0.760 / 0.710','0.618 / 0.656','0.682 / 0.682','0.715 / 0.703','0.451 / 0.445'],
['WCEBleedGen T1（外部）','出血','42／54','0.529 / 0.428','0.315 / 0.333','0.395 / 0.375','0.332 / 0.367','0.162 / 0.162'],
['WCEBleedGen T2（外部）','出血','507／322','0.865 / 0.895','0.618 / 0.607','0.721 / 0.723','0.693 / 0.693','0.517 / 0.516'],
['REAL-Colon','息肉','1,002／334','0.814 / 0.825','0.354 / 0.377','0.494 / 0.518','0.443 / 0.439','0.302 / 0.296'],
['PolypGen 序列 ‡','息肉','684／143','0.365 / 0.355','0.329 / 0.301','0.346 / 0.326','0.204 / 0.205','0.096 / 0.087'],
['PolypGen C6（新中心）','息肉','61／73','0.975 / 0.928','0.753 / 0.767','0.850 / 0.840','0.871 / 0.851','0.678 / 0.668'],
['PolypsSet ◇','息肉','1,481／1,481','0.864 / 0.912','0.852 / 0.828','0.858 / 0.868','0.914 / 0.916','0.620 / 0.610'],
['Kvasir-SEG ※','息肉','150／166','0.954 / 0.925','0.867 / 0.910','0.909 / 0.917','0.944 / 0.951','0.753 / 0.749'],
['CVC-ClinicDB ※','息肉','124／124','0.937 / 0.954','0.935 / 0.887','0.936 / 0.919','0.984 / 0.972','0.732 / 0.728']];
E.push(TBL(['來源','類別','影像／框','P','R','F1','mAP50','mAP50-95'],src,[19,7,12,12,12,12,12,12],{left:1}));
E.push(NOTE('註：每格為「FP32 / INT8 部署」。‡ PolypGen 序列 test 只含 2 段陽性序列（143 張陽性、541 張陰性），息肉明顯比 train 小（面積中位數 3.5% vs. 7.6%）。◇ PolypsSet 的 test 來自作者 val／test 序列，但與 train 同屬一個資料集、成像條件相近，且有 710 張與 train 近似的影格已被排除，結果偏樂觀，只能當參考。※ Kvasir-SEG、CVC-ClinicDB 為與訓練集同一資料集切出的 held-out，多為近距離大息肉，也只能當參考。PolypGen C6 是 train 沒有出現過的醫學中心，是較乾淨的跨中心結果，但只有 61 張。'));
E.push(P('與 v9b 相比，INT8 框級 mAP50 在 PolypGen 序列由 0.067 升到 0.205、REAL-Colon 由 0.467 降到 0.439，SEE-AI 由 0.714 降到 0.703、外部 Test 2 由 0.683 升到 0.693。框級 mAP50 在 REAL-Colon 稍降，但逐張影像 AP 由 0.700 升到 0.728（表 9），代表 v10b 對「影像中有沒有息肉」判斷較好，框的位置與大小則沒有更準。'));
E.push(H2('3.4 逐張影像判讀'));
E.push(P('逐張影像判讀較接近臨床篩檢用法：一張影像只要該類最高信心 ≥ 門檻即判為陽性。t_P90 為驗證集上 Precision ≥ 0.9 時 Recall 最高的門檻（v10b INT8：出血 0.338、息肉 0.532），t_F1 為驗證集上 F1 最大的門檻。'));
E.push(TCAP('表 9　INT8 部署模型逐張影像判讀結果（v10b；門檻由驗證集決定）'));
E.push(TBL(['類別','測試集','影像／陽性','AP','AUROC','P@t_P90','R@t_P90','F1@t_F1'],[
 ['出血','test（SEE-AI）','240／120','0.919','0.917','0.867','0.758','0.840'],['出血','test_external','549／325','0.957','0.934','0.939','0.760','0.875'],
 ['息肉','test（大腸鏡全部）','3,502／2,293','0.968','0.933','0.983','0.717','0.882'],['息肉','REAL-Colon','1,002／334','0.728','0.796','0.852','0.395','0.617'],['息肉','PolypGen 序列','684／143','0.491','0.815','0.625','0.070','0.372'],
 ['息肉','PolypGen C6 *','61／61','—','—','1.000','0.885','0.975'],['息肉','PolypsSet *','1,481／1,481','—','—','1.000','0.805','0.957']],[8,20,15,10,10,12,12,12],{left:2}));
E.push(NOTE('註：* 全部為陽性影像，沒有陰性，AP、AUROC 無意義，Precision 必為 1，只看 Recall。「大腸鏡全部」包含 PolypsSet、Kvasir-SEG、CVC-ClinicDB 等陽性比例高的來源，AP 偏高，不能與 v9b 表 9 的 0.801 直接比較。'));
E.push(IMG('f6_image_level.png',600));E.push(CAP('圖 9　INT8 部署模型（v10b）逐張影像判讀的 AP、Precision 與 Recall'));
E.push(P('v10b 在外部膠囊出血測試集的影像層級 AP 為 0.957，在高精確度門檻下 Precision 0.939、Recall 0.760，與 v9b（AP 0.951、Recall 0.763）相當。內部 SEE-AI 出血則比 v9b 差：AP 0.955→0.919，Recall@t_P90 0.883→0.758，Precision 0.906→0.867（原因見 3.7 節）。息肉的跨中心結果都比 v9b 好：REAL-Colon AP 0.700→0.728，PolypGen 序列 AP 0.287→0.491，PolypGen C6 的 Recall@t_P90 0.705→0.885。不過 PolypGen 序列在高精確度門檻下的 Recall 仍只有 0.07，兩段陽性序列的息肉多數分數仍偏低。'));
E.push(IMG('f8_polyp_size.png',480));E.push(CAP('圖 10　息肉召回率與息肉大小的關係（INT8 部署，test；實線 v10b，點線 v9b）'));
E.push(P('依息肉大小分析，REAL-Colon 的召回率仍隨息肉變大而上升（R@t_F1：面積 <0.5% 為 0.29，1–3% 為 0.69），小息肉仍是主要瓶頸；v10b 在高精確度門檻下，最小一組（<0.5%）的 Recall 由 0 升到 0.09。PolypGen 序列在各尺寸都比 v9b 高，≥10% 的大息肉 R@t_F1 由 0.31 升到 0.55，但 3% 以下仍低於 0.16，推測除了小物件外，也受到該中心成像條件的影響。'));

E.push(H2('3.5 各版本演進與比較'));
E.push(P('本研究共進行十一個版本的實驗（v1–v10b）。各版本只改變一到兩個因素，以釐清每項改動的效果。所有版本皆使用 YOLO26n（ReLU）與相同的 W8A8 QAT 流程（qat_then_fold）。val、test、test_external 的影像與切分從 v3 起固定（v8、v10、v10b 只在 train／test 加入新資料集，val 不變），因此 v3 之後的 val、test_external 與各來源子集可以直接比較。表 10 與圖 11–13 由各版本的評估檔整理而成（compare_versions.py）。'));
E.push(TCAP('表 10　各版本的改動與結果（INT8 部署，框級 mAP50）'));
E.push(TBL(['版本','相對前一版的改動','imgsz','val','test','test_ext','結論'],[
 ['v1','合併膠囊出血（Kvasir-Capsule、WCEBleedGen）與大腸鏡息肉（PolypGen、REAL-Colon）；mosaic 關閉','640','—','—','—','基準（無評估檔）'],
 ['v2','開啟 mosaic、訓練延長到 200 epochs','640','0.469†','0.177†','0.158','外部出血極差'],
 ['v3','加入 SEE-AI 出血資料','640','0.489','0.509','0.623','外部出血大幅提升'],
 ['v4a','train 移除全部陰性影像（20,050→8,661 張）','640','0.465','0.438','0.643','val／test 下降，不採用'],
 [bold('v4b'),'train 每個來源只保留約 10% 陰性（9,623 張）','640','0.486','0.476',bold('0.660'),'外部出血最佳'],
 ['v5','v4b 再移除品質較差的 train 影像','640','0.474','0.450','0.616','全面下降，不採用'],
 ['v6','v4b 影像加離線色彩正規化（Lab）＋CLAHE，HSV 擾動加大','640','0.453','0.435','0.600','全面下降，不採用'],
 [bold('v7'),'回到 v4b 原始影像；輸入放大到 800，加上下翻轉','800',bold('0.504'),'0.481','0.630','val 最佳'],
 [bold('v8'),'v7 設定＋Kvasir-SEG、CVC-ClinicDB（85% train／15% test）','800','0.498','0.602*','0.642','可比較子集與 v7 相近'],
 ['v9','沿用 v8 的 FP32；QAT lr 1e-5→1e-6、QAT 關閉 mosaic、fold 後保留較佳權重','800','0.475','0.611*','0.636','關閉 mosaic 使量化損失變大'],
 ['v9b','沿用 v8 的 FP32；QAT lr 1e-5→1e-6，保留 mosaic','800','0.494','0.612*','0.639','前一版主模型（見 3.6）'],
 ['v10','v9b 資料＋PolypsSet；重訓 FP32，加風格擴增、息肉 copy-paste、mixup','800','0.527','0.732*','0.651','息肉跨中心改善（見 3.7）'],
 [bold('v10b'),'v10＋PolypGen 單張（C1–C5）；關閉色溫偏移','800',bold('0.540'),'0.721*','0.650','本文主模型（見 3.7）']],[6,40,7,9,9,10,19],{left:2}));
E.push(NOTE('註：v1 的 run 沒有評估檔，只列改動。† v1／v2 使用舊切分（val 4,735 張、test 1,722 張，不含 SEE-AI），不能和 v3 之後直接比較；test_external 各版本相同（549 張）。* v8、v9、v9b 的 test 含新加入資料集的 held-out（Kvasir-SEG、CVC-ClinicDB），v10、v10b 再加入 PolypsSet 與 PolypGen C6，整體 test 不能和其他版本直接比較。圖 11–13 只畫到 v9b，v10、v10b 與 v9b 的比較見 3.7 節。為了讓各版本一致，本表與圖 11–13 的 test 仍包含 Kvasir-Capsule 測試子集（排除後 v8 為 0.640、v9b 為 0.648，見表 6）。'));
E.push(IMG('vv_overall.png',600));E.push(CAP('圖 11　各版本框級結果：(a) INT8 部署整體 mAP50，(b) 驗證集 FP32 與 INT8 部署的 mAP50 及量化損失'));
E.push(P('外部測試集變化最大的是 v2→v3：加入 SEE-AI 後，外部出血 mAP50 由 0.158 升到 0.623，顯示 Kvasir-Capsule 與 WCEBleedGen 不足以讓模型泛化到不同醫學中心的膠囊影像。v4a 把 train 陰性全部移除後 val／test 下降（0.489→0.465、0.509→0.438），v4b 保留約 10% 陰性則取得各版本中最高的外部出血 mAP50（0.660）。v5 的資料清理與 v6 的色彩前處理都讓 val、test、外部測試同時下降，因此皆不採用。'));
E.push(IMG('vv_per_class.png',600));E.push(CAP('圖 12　各版本分類別框級 AP50（INT8 部署）：(a) 出血，(b) 息肉。test SEE-AI 自 v3 起才有'));
E.push(P('v7 把輸入放大到 800 並加入上下翻轉後，驗證集 mAP50 達到各版本最高（0.504），出血 AP50 由 0.574 升到 0.587，膠囊測試集在高精確度門檻下的逐張影像 Recall 由 0.788 升到 0.826（圖 13）。v8 加入 Kvasir-SEG 與 CVC-ClinicDB 後，整體 test 由 0.481 升到 0.602，但上升主要來自這兩個資料集的 held-out；在各版本相同的子集上，v8 與 v7 相近（REAL-Colon 0.427→0.453、PolypGen 0.101→0.066、SEE-AI 0.713→0.704、外部出血 0.630→0.642）。'));
E.push(P('v9 與 v9b 沿用 v8 的 FP32 權重，只調整 QAT 設定：v9 降低學習率並關閉 mosaic，INT8 部署的 val mAP50 降到 0.475，量化損失擴大到 −0.038；v9b 只降低學習率、保留 mosaic，val 回到 0.494，與 v8 相近（詳見 3.6 節）。各版本的量化損失多在 −0.006 至 −0.024 之間（圖 11b），以 v7 最小。'));
E.push(P('息肉方面，驗證集 AP50 在各版本間都落在 0.37–0.43，PolypGen 測試子集始終低於 0.11，v1–v9b 的息肉跨醫學中心泛化都沒有實質改善。v7 與 v8 在出血上表現最好且彼此相當；v9b 沿用 v8 的 FP32，只改 QAT 設定。v10、v10b 改從息肉資料多樣性與擴增著手，驗證集 mAP50 升到 0.527、0.540，為各版本最高，詳見 3.7 節。'));
E.push(IMG('v3_versions_image_level.png',620));E.push(CAP('圖 13　各版本逐張影像判讀（INT8 部署；只有 v4b、v6、v7、v8 有逐張影像評估）：(a) 出血 AP 與 Recall@t_P90，(b) 息肉 AP'));
E.push(H2('3.6 QAT 設定消融（v8／v9／v9b）'));
E.push(P('v8 的 INT8 部署模型與 FP32 在驗證集相差 0.015 mAP50。為了確認這個量化損失能否靠調整 QAT 補回，v9 與 v9b 都沿用 v8 的 FP32 權重（val mAP50 0.513），只改 QAT 與 BN 折疊後微調的設定，校正後的起點相同（0.494）。v9 同時把 QAT 學習率降為 1/10 並關閉 mosaic；v9b 只降學習率、保留 mosaic，用來分開兩個因素的影響（表 11、圖 14）。'));
E.push(TCAP('表 11　QAT 設定與各量化階段的驗證集 mAP50'));
E.push(TBL(['版本','QAT lr','QAT mosaic','折疊後微調','校正後','QAT 後','BN 折疊','部署','量化損失'],[
 ['v8','1e-5','開','lr 1e-6，5 epochs','0.494',bold('0.507'),bold('0.501'),bold('0.498'),bold('−0.015')],
 ['v9','1e-6','關','lr 1e-7，3 epochs，保留較佳','0.494','0.482','0.473','0.475','−0.038'],
 ['v9b','1e-6','開','lr 1e-6，5 epochs，保留較佳','0.494','0.504','0.480','0.494','−0.019'],
],[0.7,0.7,0.9,2.2,0.8,0.8,0.8,0.8,0.9],{left:1}));
E.push(NOTE('註：三個版本的 FP32 權重相同（v8，val mAP50 0.513）；量化損失 = 部署 − FP32。「QAT 後」為 BN 未折疊時的驗證集結果；best.pt 依 val fitness（0.1×mAP50 + 0.9×mAP50-95）挑選。'));
E.push(IMG('vq_qat_ablation.png',620));E.push(CAP('圖 14　QAT 消融：(a) QAT 過程的驗證集 mAP50（BN 未折疊），(b) 各量化階段的驗證集 mAP50（虛線為 FP32）'));
E.push(P('關閉 mosaic 是 v9 變差的主因。v9 在 QAT 第一個 epoch 就由 0.494 掉到 0.475，整個 QAT 期間都在 0.47–0.48，最後部署 0.475；只差在保留 mosaic 的 v9b 則穩定在 0.499–0.510，與 v8 相當。推測原因是 QAT 時 BN 尚未折疊，訓練影像的分布改變會直接改變 BN 的統計量，FP32 是在 mosaic 影像上訓練的，QAT 換成非 mosaic 影像反而讓 BN 統計量偏離。學習率本身的影響較小：v9b（1e-6）的 QAT 曲線比 v8（1e-5）平穩，但 BN 折疊時掉得較多（0.504→0.480），經過折疊後微調才回到 0.494，最終與 v8（0.498）相近。'));
E.push(TCAP('表 12　v8 與 v9b 的 INT8 部署模型比較'));
E.push(TBL(['指標','評估集','v8','v9b'],[
 ['框級 mAP50','val','0.498','0.494'],
 ['','test（含 Kvasir-Capsule）','0.602','0.612'],
 ['','test（排除 Kvasir-Capsule）','0.640',bold('0.648')],
 ['','test_external','0.642','0.639'],
 ['','test SEE-AI（出血 AP50）','0.704','0.714'],
 ['','test REAL-Colon（息肉 AP50）','0.453','0.467'],
 ['','test PolypGen（息肉 AP50）','0.066','0.067'],
 ['逐張影像 出血 R@t_P90（P）','val（膠囊）','0.786（0.901）',bold('0.819（0.905）')],
 ['','test（膠囊，含 Kvasir-Capsule）','0.811（0.922）',bold('0.848（0.896）')],
 ['','test_external','0.714（0.935）',bold('0.763（0.932）')],
 ['逐張影像 出血 AP','test（膠囊，含 Kvasir-Capsule）／test_external','0.942／0.950','0.937／0.951'],
 ['逐張影像 息肉 AP','val／test','0.689／0.792','0.702／0.797'],
],[2.4,2.6,1.6,1.6],{left:2}));
E.push(NOTE('註：t_P90 為各模型在 val 上 Precision ≥ 0.9 時 Recall 最高的門檻，由各自的 val 決定後套用到測試集。表 12 的 test 膠囊子集包含 Kvasir-Capsule，以與各版本的評估一致；排除後 v9b 為 R@t_P90 0.883（P 0.906）、AP 0.955。'));
E.push(P('v9b 與 v8 的框級結果在 ±0.01 以內，差異不大；逐張影像判讀上，v9b 在相近的 Precision 下出血 Recall 較高（val 膠囊 0.786→0.819、test 膠囊 0.811→0.848、外部 0.714→0.763），息肉 AP 也略高（val 0.689→0.702）。由於 FP32 權重相同，這些差異只來自量化流程。綜合來看，QAT 的瓶頸不在學習率，而在訓練時的資料擴增是否與 FP32 一致；v10 與 v10b 因此沿用 v9b 的 QAT 設定（學習率 1e-6、保留 mosaic）。'));
E.push(H2('3.7 增加息肉資料多樣性與跨醫院擴增（v9b／v10／v10b）'));
E.push(P('3.5 節顯示息肉跨醫學中心的泛化在 v1–v9b 都沒有實質改善，因此 v10 改從資料與擴增著手（1.4 節）：v10 加入 PolypsSet 並使用新的風格擴增與息肉 copy-paste；v10b 再加入 PolypGen 單張影像（C1–C5），並把 RGB 色溫偏移關閉。兩者都重新訓練 FP32，QAT 沿用 v9b 的設定。三個模型的驗證集相同，各自以自己的 val 決定逐張影像門檻；為了公平比較，v9b 也在 v10b 資料集上重新評估，才有 PolypGen C6 的結果（表 13、圖 15）。'));
E.push(TCAP('表 13　v9b、v10、v10b 的 INT8 部署模型比較'));
E.push(TBL(['指標','評估集','v9b','v10','v10b'],[
 ['框級 mAP50','val（全部）','0.494','0.527',bold('0.540')],
 ['','val 息肉 AP50','0.417','0.491',bold('0.501')],
 ['','val 出血 AP50','0.572','0.562',bold('0.580')],
 ['','test REAL-Colon（息肉）',bold('0.467'),'0.442','0.439'],
 ['','test PolypGen 序列（息肉）','0.067',bold('0.207'),'0.205'],
 ['','test SEE-AI（出血）','0.714',bold('0.723'),'0.703'],
 ['','test_external（出血）','0.639',bold('0.651'),'0.650'],
 ['逐張影像 息肉 AP','val','0.702','0.752',bold('0.779')],
 ['','val REAL-Colon','0.682','0.726',bold('0.757')],
 ['','test REAL-Colon','0.700','0.705',bold('0.728')],
 ['','test PolypGen 序列','0.287','0.437',bold('0.491')],
 ['逐張影像 息肉 R@t_P90','test PolypGen C6（61 張，全陽性）','0.705','0.852',bold('0.885')],
 ['逐張影像 出血 R@t_P90（P）','val（膠囊）',bold('0.819（0.905）'),'0.777（0.913）','0.715（0.903）'],
 ['','test SEE-AI',bold('0.883（0.906）'),'0.783（0.922）','0.758（0.867）'],
 ['','test_external','0.763（0.932）','0.720（0.932）',bold('0.760（0.939）')],
 ['逐張影像 出血 AP','test SEE-AI／test_external','0.955／0.951','0.947／0.944','0.919／0.957'],
 ['大腸鏡誤判為出血（FPR@t_P90）','test 大腸鏡 3,502 張','0.013','0.000','0.000'],
],[2.6,2.8,1.4,1.4,1.4],{left:2}));
E.push(NOTE('註：v9b 的 FP32 為 v8；v10、v10b 的 FP32 在各自的資料集上重新訓練。t_P90 由各模型自己的 val 決定。PolypGen C6 只有陽性影像，只比較 Recall。PolypsSet test 與 train 同資料集，不列入比較（v9b 0.306、v10 0.806、v10b 0.805，僅供參考）。'));
E.push(IMG('v10_compare.png',620));E.push(CAP('圖 15　v9b、v10、v10b 的 INT8 部署模型比較：(a) 息肉逐張影像 AP（C6 為 R@t_P90），(b) 出血逐張影像 R@t_P90'));
E.push(P('息肉在所有跨中心指標上都依 v9b → v10 → v10b 的順序穩定上升：驗證集逐張影像 AP 0.702→0.752→0.779，REAL-Colon 測試 0.700→0.705→0.728，PolypGen 序列測試 0.287→0.437→0.491，訓練時沒見過的 PolypGen C6 中心 Recall 0.705→0.852→0.885。框級驗證集 mAP50 也由 0.494 升到 0.540，量化損失由 −0.019 縮小到 −0.007（表 4）。v10 只加入 PolypsSet 與新擴增就帶來大部分的改善，v10b 加入 PolypGen 其他 5 個中心後再進一步提升，顯示增加醫學中心的多樣性是有效的。另外，v9b 在 test 的大腸鏡影像有 1.3% 被誤判為出血，v10 與 v10b 降為 0。'));
E.push(P('代價是膠囊出血在高精確度門檻下的 Recall：驗證集膠囊由 0.819 降到 0.715，內部 SEE-AI 測試由 0.883 降到 0.758；外部 WCEBleedGen 測試則維持（0.763→0.760），出血 AP 也維持在 0.94–0.96，框級出血 AP50 沒有下降（val 0.572→0.580、外部 0.639→0.650）。也就是說，v10b 對出血的排序能力沒有變差，但出血的信心分數分布改變，在 P ≥ 0.9 的門檻下能找回的出血影像變少。v10b 關閉色溫偏移後，出血 Recall 沒有回到 v9b 的水準，因此色溫擴增不是主因；較可能的原因是 train 中出血的比例由 18.7% 稀釋到 11.3%，以及 mixup 把膠囊與大腸鏡影像混合，改變了出血的分數分布。'));
E.push(P('綜合來看，息肉跨中心泛化是 v1–v9b 的主要限制，而 v10b 是第一個在 PolypGen、REAL-Colon 與新中心 C6 上同時改善的版本；外部膠囊出血的表現與 v9b 相當。因此本文以 v10b 作為主模型，並將內部膠囊出血 Recall 下降列為限制。下一步（v10c）預計關閉 mixup 並對出血影像過採樣，嘗試在保留息肉改善的同時找回出血 Recall。'));

// 3 XAI
E.push(H1('四、可解釋性（XAI）結果'));
E.push(H2('4.1 方法'));
E.push(P('以 HiResCAM 為主要的熱力圖方法，並以 Grad-CAM 與 EigenCAM 作為對照。三種方法都對 YOLO26n 的 one-to-one 偵測分支計算，FP32 與 INT8 部署模型（v10b）使用同一批影像。每類從 test／test_external 中依來源平均選取 30 張被 FP32 正確偵測（TP，conf ≥ 0.25）的影像（出血 test 抽到的 30 張中有 5 張屬於 Kvasir-Capsule 測試子集，依附錄 A 排除後為 25 張；息肉 30 張平均來自 REAL-Colon、PolypGen 序列、PolypGen C6、PolypsSet、Kvasir-SEG、CVC-ClinicDB 六個來源），並以三個指標量化熱力圖與真值框的對齊程度：'));
E.push(bul([t('energy_in_gt：',{bold:true}),t('熱力圖總能量落在真值框內的比例。')]));
E.push(bul([t('ratio：',{bold:true}),t('energy_in_gt ÷ 真值框佔影像面積的比例；大於 1 表示熱點比隨機分布更集中在病灶上（取中位數）。')]));
E.push(bul([t('pointing game：',{bold:true}),t('熱力圖最大值落在真值框內（容許 15 px）的影像比例。EigenCAM 不區分類別，以影像上全部真值框計算。')]));
E.push(NOTE('註：INT8 部署模型的息肉 XAI 有一項工具上的不一致，見 4.5 節；本章的 INT8 息肉數字只供參考，結論以 FP32 與 INT8 出血為主。'));
E.push(H2('4.2 熱力圖定位'));
E.push(IMG('x_bleed.jpg',600));E.push(CAP('圖 16　出血 TP 範例（SEE-AI）。上排 FP32（出血分數 0.53）、下排 INT8 部署（0.37）；由左至右為輸入（綠框為真值）、出血與息肉的 Grad-CAM、HiResCAM，以及 EigenCAM。HiResCAM 集中在出血處，兩個模型的 energy_in_gt 為 0.95 與 0.93。'));
E.push(TCAP('表 14　熱力圖定位指標（v10b；TP 影像，出血 test 25 張，其餘 30 張；格內為 FP32 / INT8 部署）'));
E.push(TBL(['類別／測試集','方法','energy_in_gt','ratio（中位數）','pointing'],[
 ['出血／test',bold('HiResCAM'),bold('0.864 / 0.878'),bold('1.84 / 1.84'),bold('0.920 / 0.920')],['','Grad-CAM','0.350 / 0.307','0.60 / 0.60','0.240 / 0.320'],['','EigenCAM','0.317 / 0.313','0.66 / 0.67','0.040 / 0.080'],
 ['出血／test_external',bold('HiResCAM'),bold('0.825 / 0.835'),bold('2.01 / 2.85'),bold('0.900 / 0.900')],['','Grad-CAM','0.443 / 0.443','1.00 / 0.99','0.400 / 0.400'],['','EigenCAM','0.422 / 0.419','0.95 / 0.95','0.500 / 0.500'],
 ['息肉／test',bold('HiResCAM'),bold('0.906 / 0.768*'),bold('13.38 / 8.56*'),bold('0.967 / 0.800*')],['','Grad-CAM','0.335 / 0.116*','1.57 / 1.13*','0.300 / 0.067*'],['','EigenCAM','0.087 / 0.083','0.76 / 0.77','0.067 / 0.067']],[22,16,21,20,21],{left:2}));
E.push(NOTE('註：* INT8 息肉受 4.5 節所述的工具不一致影響。只看 INT8 在 XAI 工具中分數也 ≥ 0.25 的 19 張時，HiResCAM 的 energy_in_gt 為 0.885 / 0.908、pointing 為 0.947 / 0.947（FP32 / INT8），兩者相同。息肉的 ratio 很高，是因為 PolypsSet、PolypGen C6 等來源的息肉框只佔影像很小的面積。'));
E.push(IMG('f9_xai_localization.png',620));E.push(CAP('圖 17　三種 CAM 方法的 pointing game 與框內能量比例（長條為 FP32，◆ 為 INT8 部署）'));
E.push(P('HiResCAM 與真值框的對齊程度在三種方法中仍然最好。對膠囊出血，HiResCAM 在內部測試集有 86% 的能量落在真值框內、pointing 為 0.92；外部測試集為 0.83 與 0.90；INT8 部署模型與 FP32 幾乎相同（0.88、0.92；0.84、0.90）。對大腸鏡息肉，FP32 的 HiResCAM 有 91% 能量落在框內，pointing 0.97。Grad-CAM 與 EigenCAM 的 pointing 在出血內部測試集只有 0.04–0.32，息肉只有 0.07–0.30。與 v9b 相比（出血 test HiResCAM 0.945／0.955、息肉 0.914／0.933），v10b 的息肉定位相近，出血內部測試集略低；兩版抽到的影像不同（v10b 的息肉樣本依來源平均抽取），差異應視為抽樣變動範圍內。'));
E.push(H2('4.3 Grad-CAM 與 EigenCAM 的邊框假象'));
E.push(IMG('f10_xai_out_fov.png',520));E.push(CAP('圖 18　熱力圖落在有效視野外（黑框、浮水印）的能量比例（只統計有黑框的影像）'));
E.push(TCAP('表 15　熱力圖落在有效視野外的能量比例（v10b；平均，括號內為比例 > 0.3 的影像占比）'));
E.push(TBL(['類別／測試集','方法','FP32','INT8 部署'],[
 ['出血／test',bold('HiResCAM'),bold('0.002（0%）'),bold('0.002（0%）')],['','Grad-CAM','0.667（96.0%）','0.716（100%）'],['','EigenCAM','0.605（100%）','0.598（100%）'],
 ['出血／test_external',bold('HiResCAM'),bold('0.000（0%）'),bold('0.000（0%）')],['','Grad-CAM','0.523（70.0%）','0.494（70.0%）'],['','EigenCAM','0.100（0%）','0.109（0%）'],
 ['息肉／test',bold('HiResCAM'),bold('0.006（0%）'),bold('0.006（0%）')],['','Grad-CAM','0.550（64.3%）','0.644（78.6%）'],['','EigenCAM','0.266（42.9%）','0.300（42.9%）']],[26,20,27,27],{left:2}));
E.push(P('與 v9b 相同，Grad-CAM 的熱力圖平均有 49–72% 的能量落在有效視野外，64–100% 的影像超過 0.3；EigenCAM 在內部膠囊測試集的每一張影像都超過 0.3。HiResCAM 在所有組別落在視野外的能量都不超過 0.6%。Grad-CAM 以通道平均梯度作為權重，會把高激活但與分類無關的邊界區域一起放大；HiResCAM 逐元素相乘梯度與激活，較能反映模型實際使用的空間位置。v10b 加入的模糊、壓縮與雜訊擴增沒有改變這個現象，表示邊框熱點來自 CAM 方法本身，而非特定模型。'));
E.push(H2('4.4 遮罩邊框測試'));
E.push(P('遮罩方式有兩種：black 將視野外全部填黑（移除浮水印與 UI 文字，黑框保留）；mean 將視野外填入視野內平均色（黑框與浮水印都移除）。分數為該類別在影像上的最高信心，翻轉率為原本 ≥ 0.25、遮罩後掉到 0.25 以下的比例。TP 為 FP32 在 test／test_external 正確偵測的全部影像（排除 Kvasir-Capsule），FP 為全部誤報影像。'));
E.push(IMG('x_mask.jpg',560));E.push(CAP('圖 19　遮罩範例（出血 TP，SEE-AI）：原圖、mean 遮罩、black 遮罩。FP32 出血分數 0.53 → 0.36（mean）／0.51（black）；INT8 0.37 → 0.36／0.36'));
E.push(IMG('f12_mask_test.png',620));E.push(CAP('圖 20　遮罩前後的平均最高信心分數（FP32）：(a) TP 影像，(b) FP 影像'));
E.push(TCAP('表 16　遮罩邊框測試：TP 影像（v10b）'));
E.push(TBL(['類別／測試集','模型','遮罩','原圖→遮罩後分數','平均 Δ','翻轉率','框召回 原→遮罩'],[
 ['出血／test（98 張）','FP32','black','0.698→0.686','−0.012','1.0%','0.790→0.810'],['','FP32','mean','0.698→0.442','−0.256','32.7%','0.790→0.657'],['','INT8','black','0.675→0.672','−0.003','0.0%','0.790→0.819'],['','INT8','mean','0.675→0.501','−0.174','24.0%','0.790→0.676'],
 ['出血／test_external（250 張）','FP32','black','0.705→0.692','−0.013','5.3%','0.797→0.790'],['','FP32','mean','0.705→0.448','−0.258','35.9%','0.797→0.590'],['','INT8','black','0.757→0.743','−0.014','0.8%','0.801→0.786'],['','INT8','mean','0.757→0.551','−0.206','25.3%','0.801→0.653'],
 ['息肉／test（1,847 張）','FP32','black','0.758→0.731','−0.027','4.7%','0.917→0.877'],['','FP32','mean','0.758→0.738','−0.020','3.6%','0.917→0.885']],[24,9,9,17,11,11,19],{left:1}));
E.push(TCAP('表 17　遮罩邊框測試：FP 影像（模型誤報；v10b）'));
E.push(TBL(['類別／測試集','模型','遮罩','原圖→遮罩後分數','平均 Δ','翻轉率'],[
 ['出血／test（10 張）','FP32','black','0.432→0.395','−0.037','22.2%'],['','FP32','mean','0.432→0.133','−0.299','88.9%'],['','INT8','mean','0.485→0.218','−0.267','66.7%'],
 ['出血／test_external（13 張）','FP32','black','0.456→0.391','−0.065','16.7%'],['','FP32','mean','0.456→0.148','−0.308','83.3%'],['','INT8','mean','0.557→0.231','−0.326','69.2%'],
 ['息肉／test（82 張）','FP32','black','0.443→0.412','−0.030','10.8%'],['','FP32','mean','0.443→0.364','−0.079','24.6%']],[28,11,11,22,14,14],{left:1}));
E.push(NOTE('註：INT8 息肉的遮罩測試受 4.5 節所述的工具不一致影響（XAI 工具中 REAL-Colon TP 影像的 INT8 息肉分數中位數只有 0.015，正式評估為 0.757），因此不列出。'));
E.push(P('只把浮水印與 UI 文字塗黑、保留黑框時（black），出血與息肉的 TP 分數平均變化都在 0.03 以內，翻轉率 ≤ 5.3%，框召回幾乎不變，表示模型沒有利用浮水印或文字資訊。息肉在連黑框一起換成平均色（mean）後分數仍幾乎不變（Δ −0.020，翻轉率 3.6%），顯示息肉偵測不依賴邊框。'));
E.push(P('出血在 mean 遮罩下 TP 分數平均下降 0.17–0.26，框召回由約 0.79–0.80 降到 0.59–0.68；同一遮罩下出血 FP 的分數也一起下降 0.27–0.33，翻轉率 67–89%。TP 與 FP 同步下降，表示模型對出血的判斷依賴紅色病灶與周圍組織、黑框之間的色彩對比；把黑框換成平均色改變了整張影像的色彩分布（訓練時所有膠囊影像都有黑框），屬於輸入分布偏移，而非與標籤相關的捷徑。與 v9b 相比（TP 分數下降 0.31–0.46、翻轉率 35–60%），v10b 對 mean 遮罩的敏感度明顯降低（翻轉率 24–36%），推測與 v10 加入的模糊、gamma、雜訊等擴增讓模型對整體色調變化較穩健有關。'));
E.push(H2('4.5 量化對熱力圖的影響'));
E.push(IMG('f11_xai_pearson.png',520));E.push(CAP('圖 21　FP32 與 INT8 部署模型熱力圖的 Pearson r（長條為平均，橫線為最低值；息肉另列 INT8 分數 ≥ 0.25 的 19 張）'));
E.push(TCAP('表 18　FP32 與 INT8 部署模型（v10b）熱力圖相似度（同一張影像的 Pearson r，平均／最低）'));
E.push(TBL(['類別／測試集','HiResCAM','Grad-CAM','EigenCAM'],[['出血／test（25）','0.865 / 0.369','0.880 / 0.209','0.943 / 0.820'],['出血／test_external（30）','0.766 / 0.110','0.854 / 0.111','0.933 / 0.261'],['息肉／test（30）*','0.675 / −0.003','0.594 / −0.043','0.755 / −0.262'],['息肉／test，INT8 分數 ≥ 0.25（19）','0.855 / 0.386','0.807 / 0.011','0.808 / −0.262']],[34,22,22,22],{left:1}));
E.push(IMG('x_polyp.jpg',600));E.push(CAP('圖 22　息肉 TP 範例（REAL-Colon）。兩個模型都偵測到息肉（FP32 0.79、INT8 0.75，見左欄框上的分數），但 XAI 工具計算 INT8 熱力圖時使用的息肉分數只有 0.01，熱力圖因此幾乎為零（max = 0.01）。'));
E.push(P('出血的 FP32 與 INT8 熱力圖高度相似：HiResCAM 平均 Pearson r 為 0.77–0.87，Grad-CAM 0.85–0.88，EigenCAM 0.93–0.94；內部測試集 HiResCAM 的最低 r 由 v9b 的接近 0 提升到 0.37，INT8 的出血定位指標也與 FP32 相同（表 14）。'));
E.push(P('息肉則出現一項 XAI 工具上的不一致：INT8 部署模型的正式偵測輸出（end-to-end 輸出，也就是第三章評估所用的分數）在這些影像上正常（圖 22 的 0.75），但 xai_cam.py 用來計算影像分數與回傳梯度的 one-to-one 原始類別 logit，在部分影像上只有 0.01 左右。30 張息肉 TP 中有 11 張如此，REAL-Colon 的 5 張全部受影響；遮罩測試中 REAL-Colon 有 140／194 張的 INT8 息肉分數與正式評估相差 0.2 以上，出血則幾乎沒有（2／353）。只看不受影響的 19 張時，INT8 與 FP32 的 HiResCAM 平均 r 為 0.86，定位指標相同（energy_in_gt 0.91 vs. 0.89、pointing 皆為 0.95）。因此表 14 中 INT8 息肉指標下降與表 18 息肉的低相關，主要來自工具取分數的方式，而不是 INT8 模型實際看的位置改變。v9b 版本中「INT8 偵測成立但 CAM 幾乎為零」的現象（前一版圖 21）很可能也是同一原因。'));
E.push(H2('4.6 限制與未來工作'));
E.push(P('遮罩測試顯示出血偵測對視野外區域的色彩仍然敏感，但 v10b 的敏感度已比 v9b 低。這在固定膠囊裝置的實際部署中影響有限，但若換用不同視野形狀或邊框顏色的裝置，可能造成效能下降；未來可在訓練時加入隨機邊框擴增（隨機改變視野外區域的顏色、形狀與大小）。INT8 息肉的 XAI 需要先修正 xai_cam.py，讓影像分數與梯度目標改用與 end-to-end 輸出一致的分數後重跑。此外，XAI 定量分析每組只用 25–30 張 TP 影像，結論應視為定性佐證。'));
E.push(H1('附錄 A　Kvasir-Capsule 測試子集'));
E.push(P('Kvasir-Capsule 的測試子集共 36 張影像，其中 12 張陽性影像全部來自同一支影片的連續影格（1208–1219），實際上只對應一個出血病灶；其餘 24 張陰性影像也來自同一支影片。該影片的標註類別為陳舊血（Blood – hematin），而 Kvasir-Capsule 的訓練與驗證影像皆為鮮血（Blood – fresh）。此外，該子集的真值框只框出面積約 0.8–2.6%（中位數 1.6%）的點狀血跡，與本研究其他出血資料以區域為單位的標註方式不同。由於獨立病灶數僅有一個、類別定義與訓練資料不一致，且標註粒度不同，該子集無法提供具代表性的評估，因此本文主要結果的內部測試集不包含此子集。測試集不參與訓練與模型選擇，排除此子集不影響模型本身，Kvasir-Capsule 的訓練與驗證影像仍保留。'));
E.push(TCAP('表 A1　Kvasir-Capsule 測試子集結果（v10b；36 張；出血框 12）'));
E.push(TBL(['模型','P','R','F1','mAP50','mAP50-95','逐張影像 AP'],[['FP32（ReLU）','0.004','0.083','0.008','0.000','0.000','0.785'],['INT8 部署','0.002','0.083','0.005','0.001','0.000','0.851']],[24,12,12,12,13,13,14],{left:1}));
E.push(IMG('x_kc.png',380));E.push(CAP('圖 A1　Kvasir-Capsule 測試子集範例（影格 1212）。綠框為真值（小塊陳舊血），紅框為 v9b FP32（= v8）預測（conf 0.1 以上）：模型給出 0.47 的出血信心，但預測框涵蓋大部分影像，與真值框的 IoU 僅 0.015。'));
E.push(P('以 v9b（FP32 = v8）逐張檢視時，FP32 模型對 12 張陽性影像中的 8 張給出 0.38–0.51 的出血信心（INT8 部署模型有 6 張在 0.34–0.51），但預測框涵蓋大範圍區域（預測框面積中位數 15.8%），與小型真值框的 IoU 皆低於 0.05，因此框級 Recall@IoU0.5 為 0、mAP50 接近 0。v10b 在此子集的框級結果同樣接近 0（表 A1），逐張影像 AP 為 0.79（INT8 0.85）。24 張陰性影像中有 7 張出現低信心誤報（多為 0.12–0.21 的泡沫影像）。這表示模型能察覺該病灶的存在，失敗主要來自類別定義與標註粒度的差異。'));
E.push(TCAP('表 A2　排除前後的內部測試集比較（v10b，膠囊出血）'));
E.push(TBL(['指標','模型','含 Kvasir-Capsule（276 張）','排除後（SEE-AI 240 張）'],[
 ['框級出血 AP50','FP32','0.643','0.715'],['','INT8 部署','0.628','0.703'],
 ['逐張影像 AP（膠囊出血）','FP32','0.937','0.951'],['','INT8 部署','0.911','0.919'],
 ['逐張影像 R@t_P90（膠囊出血）','FP32','0.780','0.817'],['','INT8 部署','0.735','0.758']],[34,22,22,22],{left:2}));
const doc=new Document({
 styles:{default:{document:{run:{font:F,size:24}}},
  paragraphStyles:[
   {id:'Title',name:'Title',basedOn:'Normal',run:{font:F,size:36,bold:true},paragraph:{alignment:AlignmentType.CENTER,spacing:{before:0,after:240},keepNext:true}},
   {id:'Heading1',name:'Heading 1',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:F,size:30,bold:true},paragraph:{spacing:{before:300,after:160},keepNext:true,outlineLevel:0}},
   {id:'Heading2',name:'Heading 2',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:F,size:26,bold:true},paragraph:{spacing:{before:220,after:120},keepNext:true,outlineLevel:1}}]},
 numbering:{config:[{reference:'b',levels:[{level:0,format:LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:560,hanging:280}}}}]}]},
 sections:[{properties:{page:{size:{width:11906,height:16838},margin:{top:1440,bottom:1440,left:1440,right:1440}}},
  footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],size:18})]})]})},
  children:E}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('v10_1_results.docx',b);console.log('ok')});
