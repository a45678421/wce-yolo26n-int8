import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
for f in fm.findSystemFonts():
    if 'wqy' in f.lower() or 'zenhei' in f.lower(): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':['WenQuanYi Zen Hei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'grid.linestyle':'-','axes.axisbelow':True})
B='/mnt/user-data/uploads/v8/merged_v8_polyp_800_flipud/'
O='fig/'
C1,C2='#2F6DB5','#E07B24'
def save(n): plt.tight_layout(); plt.savefig(O+n,dpi=200); plt.close()
def lab(ax,bars,fmt='{:.3f}',fs=7.5):
    for b in bars:
        h=b.get_height(); ax.text(b.get_x()+b.get_width()/2,h+0.01,fmt.format(h),ha='center',va='bottom',fontsize=fs)
# 1 training curve
rows=[{k.strip():v for k,v in r.items()} for r in csv.DictReader(open(B+'fp32_relu/results.csv'))]
ep=[int(r['epoch']) for r in rows]
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
ax[0].plot(ep,[float(r['train/box_loss']) for r in rows],label='train box loss',color=C1)
ax[0].plot(ep,[float(r['val/box_loss']) for r in rows],label='val box loss',color=C1,ls='--')
ax[0].plot(ep,[float(r['train/cls_loss']) for r in rows],label='train cls loss',color=C2)
ax[0].plot(ep,[float(r['val/cls_loss']) for r in rows],label='val cls loss',color=C2,ls='--')
ax[0].set_xlabel('Epoch');ax[0].set_ylabel('Loss');ax[0].set_title('(a) 損失曲線');ax[0].legend(fontsize=8);ax[0].set_ylim(0,6)
for k,c,l in [('metrics/precision(B)','#7A7A7A','Precision'),('metrics/recall(B)','#9C5FB5','Recall'),('metrics/mAP50(B)',C1,'mAP50'),('metrics/mAP50-95(B)',C2,'mAP50-95')]:
    ax[1].plot(ep,[float(r[k]) for r in rows],label=l,color=c)
ax[1].axvline(78,color='k',ls=':',lw=1);ax[1].text(79,0.78,'最佳 epoch 78',fontsize=8)
ax[1].set_xlabel('Epoch');ax[1].set_ylabel('val 指標');ax[1].set_title('(b) 驗證集指標');ax[1].legend(fontsize=8,loc='lower right');ax[1].set_ylim(0,0.85)
save('f1_train_curve.png')
# 2 quant stages
st=['FP32\nReLU','INT8\nPTQ 校正','INT8 QAT\n(BN 未折疊)','BN 折疊\n未微調','INT8 部署\n(折疊+微調)']
m50=[0.513,0.494,0.504,0.480,0.494]; m95=[0.307,0.297,0.302,0.287,0.298]
x=np.arange(5);w=.36
fig,ax=plt.subplots(figsize=(8,3.6))
lab(ax,ax.bar(x-w/2,m50,w,label='mAP50',color=C1));lab(ax,ax.bar(x+w/2,m95,w,label='mAP50-95',color=C2))
ax.set_xticks(x,st);ax.set_ylim(0,0.62);ax.set_ylabel('val');ax.legend(ncol=2,loc='upper right');ax.set_title('量化流程各階段在驗證集上的表現（v9b）')
save('f2_quant_stages.png')
# 3 per-class bars per split
ev=list(csv.DictReader(open(B+'results/eval_all.csv',encoding='utf-8-sig')))
V9='/mnt/user-data/uploads/v9/merged_v9b_v8fp32_qatlr1e6_mosaic/results/eval_all.csv'
ev=[r for r in ev if r['model']!='int8_deploy_folded']+[r for r in csv.DictReader(open(V9,encoding='utf-8-sig')) if r['model']=='int8_deploy_folded']
NEW={'fp32_relu':dict(precision=.7930,recall=.5734,map50=.6500,map50_95=.4464,bleeding_precision=.7774,bleeding_recall=.6016,bleeding_ap50=.7053,bleeding_ap50_95=.4586,polyp_precision=.8086,polyp_recall=.5453,polyp_ap50=.5947,polyp_ap50_95=.4342),
'int8_deploy_folded':dict(precision=.8394,recall=.5577,map50=.6483,map50_95=.4395,bleeding_precision=.8092,bleeding_recall=.5964,bleeding_ap50=.7146,bleeding_ap50_95=.4548,polyp_precision=.8697,polyp_recall=.5189,polyp_ap50=.5820,polyp_ap50_95=.4243)}
for r in ev:
    if r['eval_set']=='test' and r['model'] in NEW: r.update({k:str(v) for k,v in NEW[r['model']].items()})
def get(m,es): return [r for r in ev if r['model']==m and r['eval_set']==es][0]
def cls_vals(r,c,k):
    if c=='all': return {'P':float(r['precision']),'R':float(r['recall']),'mAP50':float(r['map50']),'mAP50-95':float(r['map50_95'])}[k]
    p=r[f'{c}_precision']
    if p=='': return np.nan
    return {'P':float(p),'R':float(r[f'{c}_recall']),'mAP50':float(r[f'{c}_ap50']),'mAP50-95':float(r[f'{c}_ap50_95'])}[k]
def f1(p,r): return 2*p*r/(p+r)
for es,title,fn in [('val','驗證集（val）','f3_val_per_class.png'),('test','內部測試集（test）','f4_test_per_class.png')]:
    fig,axs=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
    for ax,(c,cn) in zip(axs,[('all','All'),('bleeding','出血 bleeding'),('polyp','息肉 polyp')]):
        mets=['P','R','F1','mAP50','mAP50-95'];x=np.arange(5)
        for j,(m,col,ml) in enumerate([('fp32_relu',C1,'FP32'),('int8_deploy_folded',C2,'INT8 部署')]):
            r=get(m,es); v=[cls_vals(r,c,k) if k!='F1' else f1(cls_vals(r,c,'P'),cls_vals(r,c,'R')) for k in mets]
            lab(ax,ax.bar(x+(j-.5)*.38,v,.38,color=col,label=ml),'{:.2f}',6.5)
        ax.set_xticks(x,mets,fontsize=8.5);ax.set_title(cn);ax.set_ylim(0,1)
    axs[0].legend(fontsize=8,loc='upper right');fig.suptitle(title+' 框級結果',fontsize=11)
    save(fn)
# 5 per source mAP50
src=[('test_external__auto_wcebleedgen_test2','WCEBleedGen T2（外部）','出血'),('test_external__auto_wcebleedgen_test1','WCEBleedGen T1（外部）','出血'),('test__seeai','SEE-AI','出血'),
     ('test__cvc_clinicdb','CVC-ClinicDB※','息肉'),('test__kvasir_seg','Kvasir-SEG※','息肉'),('test__real_colon','REAL-Colon','息肉'),('test__polypgen','PolypGen‡','息肉')]
fig,ax=plt.subplots(figsize=(8,4.2));y=np.arange(len(src))[::-1];h=.38
for j,(m,col,ml) in enumerate([('fp32_relu',C1,'FP32'),('int8_deploy_folded',C2,'INT8 部署')]):
    v=[float(get(m,s)['map50']) for s,_,_ in src]
    bs=ax.barh(y+(.5-j)*h,v,h,color=col,label=ml)
    for b,val in zip(bs,v): ax.text(val+0.01,b.get_y()+b.get_height()/2,f'{val:.3f}',va='center',fontsize=7.5)
ax.set_yticks(y,[f'{n}（{c}）' for _,n,c in src]);ax.set_xlim(0,1.1);ax.set_xlabel('mAP50');ax.legend(loc='lower right')
ax.axhline(3.5,color='gray',lw=.8,ls='--');ax.set_title('測試集依資料來源的框級 mAP50')
save('f5_per_source.png')
# 6 image-level
fig,ax=plt.subplots(figsize=(9,3.6))
groups=['出血 test\n(膠囊)','出血\ntest_external','息肉 test\n(全部大腸鏡)','息肉\nREAL-Colon','息肉\nPolypGen']
AP=[0.955,0.951,0.801,0.700,0.287];P=[0.906,0.932,0.947,0.871,0.750];R=[0.883,0.763,0.502,0.383,0.042]
x=np.arange(5);w=.26
for j,(v,col,l) in enumerate([(AP,'#4A4A4A','AP'),(P,C1,'Precision@t_P90'),(R,C2,'Recall@t_P90')]):
    lab(ax,ax.bar(x+(j-1)*w,v,w,color=col,label=l),'{:.2f}',7)
ax.set_xticks(x,groups);ax.set_ylim(0,1.12);ax.legend(ncol=3,fontsize=8,loc='upper right');ax.set_title('INT8 部署模型（v9b）逐張影像判讀（門檻由 val 決定）')
save('f6_image_level.png')
# 7 v7 vs v8
fig,ax=plt.subplots(figsize=(7.5,3.4))
sub=['test（全部）','REAL-Colon','PolypGen','SEE-AI（出血）','test_external（出血）'];v7=[0.481,0.427,0.101,0.713,0.630];v8=[0.602,0.453,0.066,0.704,0.642]
x=np.arange(5);w=.38
lab(ax,ax.bar(x-w/2,v7,w,color='#9AA5B1',label='v7'));lab(ax,ax.bar(x+w/2,v8,w,color=C2,label='v8'))
ax.set_xticks(x,sub,fontsize=8.5);ax.set_ylim(0,0.85);ax.set_ylabel('mAP50');ax.legend();ax.set_title('v7 與 v8 對照（INT8 部署，框級 mAP50）')
save('f7_v7_v8.png')
# 8 polyp recall by size (v8, real_colon test)
fig,ax=plt.subplots(figsize=(7,3.3))
sz=['<0.5%','0.5–1%','1–3%','3–10%'];rc=[0.200,0.514,0.665,0.694];rp=[0.000,0.189,0.471,0.542]
pg=[0.000,0.000,0.053,0.000];sz5=sz+['≥10%'];pg+= [0.294]
ax.plot(sz,rc,'o-',color=C1,label='REAL-Colon R@t_F1');ax.plot(sz,rp,'s--',color=C1,alpha=.6,label='REAL-Colon R@t_P90')
ax.plot(sz5,pg,'^-',color=C2,label='PolypGen R@t_F1')
ax.set_xlabel('息肉面積 / 影像面積');ax.set_ylabel('影像層級 Recall');ax.set_ylim(0,0.85);ax.legend(fontsize=8);ax.set_title('息肉召回率與息肉大小（INT8 部署，test）')
save('f8_polyp_size.png')
# XAI
meth=['HiResCAM','Grad-CAM','EigenCAM'];MC=['#1B7F5B','#9AA5B1','#C9B26B']
grp=['出血 test','出血 test_external','息肉 test']
pt={'fp32':{'HiResCAM':[.955,.933,.933],'Grad-CAM':[.273,.400,.267],'EigenCAM':[.136,.500,.067]},
    'int8':{'HiResCAM':[.909,.933,.900],'Grad-CAM':[.182,.467,.133],'EigenCAM':[.091,.500,.067]}}
en={'fp32':{'HiResCAM':[.945,.877,.914],'Grad-CAM':[.287,.471,.274],'EigenCAM':[.293,.403,.145]},
    'int8':{'HiResCAM':[.911,.879,.852],'Grad-CAM':[.274,.501,.213],'EigenCAM':[.284,.407,.144]}}
fig,axs=plt.subplots(1,2,figsize=(11,3.6),sharey=True)
x=np.arange(3);w=.26
for ax,(d,t) in zip(axs,[(pt,'(a) Pointing game'),(en,'(b) energy_in_gt（框內能量比例）')]):
    for j,mm in enumerate(meth):
        lab(ax,ax.bar(x+(j-1)*w,d['fp32'][mm],w,color=MC[j],label=mm),'{:.2f}',7)
        ax.scatter(x+(j-1)*w,d['int8'][mm],marker='D',color='k',s=14,zorder=3,label='INT8 部署' if j==0 else None)
    ax.set_xticks(x,grp);ax.set_ylim(0,1.1);ax.set_title(t)
axs[0].legend(fontsize=8,loc='upper left');fig.suptitle('熱力圖定位指標（長條 = FP32，◆ = INT8 部署；出血 test 22 張、其餘 30 張 TP）',fontsize=10.5)
save('f9_xai_localization.png')
fov={'HiResCAM':[.014,.004,.002],'Grad-CAM':[.758,.535,.605],'EigenCAM':[.705,.197,.360]}
fovi={'HiResCAM':[.012,.004,.001],'Grad-CAM':[.732,.504,.600],'EigenCAM':[.730,.203,.366]}
fig,ax=plt.subplots(figsize=(8,3.4))
for j,mm in enumerate(meth):
    lab(ax,ax.bar(x+(j-1)*w,fov[mm],w,color=MC[j],label=mm),'{:.3f}',7)
    ax.scatter(x+(j-1)*w,fovi[mm],marker='D',color='k',s=14,zorder=3,label='INT8 部署' if j==0 else None)
ax.set_xticks(x,grp);ax.set_ylim(0,0.8);ax.set_ylabel('視野外能量比例（平均）');ax.legend(fontsize=8,ncol=2);ax.set_title('熱力圖落在有效視野外（黑框、浮水印）的能量比例')
save('f10_xai_out_fov.png')
fig,ax=plt.subplots(figsize=(8,3.4))
r={'HiResCAM':[.850,.762,.754],'Grad-CAM':[.899,.899,.770],'EigenCAM':[.982,.953,.918]}
rmin={'HiResCAM':[-.005,-.013,-.003],'Grad-CAM':[.097,.264,-.088],'EigenCAM':[.767,.360,.228]}
for j,mm in enumerate(meth):
    bs=lab(ax,ax.bar(x+(j-1)*w,r[mm],w,color=MC[j],label=mm),'{:.2f}',7)
    ax.scatter(x+(j-1)*w,rmin[mm],marker='_',color='k',s=120,zorder=3,label='最低 r' if j==0 else None)
ax.set_xticks(x,grp);ax.set_ylim(-0.15,1.25);ax.set_ylabel('Pearson r');ax.legend(fontsize=8,ncol=4,loc='upper center');ax.set_title('FP32 與 INT8 部署模型熱力圖相似度（平均 r，— = 最低 r）')
save('f11_xai_pearson.png')
# mask test
fig,axs=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
cats=['出血 test','出血 ext','息肉 test']
tp={'原圖':[.695,.752,.824],'black':[.693,.745,.815],'mean':[.261,.440,.816]}
fp={'原圖':[.475,.389,.471],'black':[.478,.388,.431],'mean':[.106,.094,.379]}
cols={'原圖':'#4A4A4A','black':'#8C8C8C','mean':'#B5651D'}
for ax,(d,t) in zip(axs,[(tp,'(a) TP 影像（有病灶）'),(fp,'(b) FP 影像（誤報）')]):
    for j,k in enumerate(['原圖','black','mean']):
        lab(ax,ax.bar(x+(j-1)*w,d[k],w,color=cols[k],label={'原圖':'原圖','black':'black（去浮水印）','mean':'mean（去黑框）'}[k]),'{:.2f}',7)
    ax.set_xticks(x,cats);ax.set_ylim(0,1);ax.set_title(t)
axs[0].set_ylabel('平均最高信心分數');axs[0].legend(fontsize=8,loc='upper left')
fig.suptitle('遮罩邊框測試（FP32）：出血的 TP 與 FP 在 mean 遮罩下一起下降，息肉 TP 不受影響',fontsize=10.5)
save('f12_mask_test.png')
print('done')
