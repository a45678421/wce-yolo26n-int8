exec(open('figs.py').read().split('# 1 training curve')[0])
# f3b
cls=['出血 bleeding','息肉 polyp']
d={'FP32':{'train':[.676,.975],'val':[.570,.524],'test':[.715,.809]},'INT8 部署（v10b）':{'train':[.684,.979],'val':[.580,.501],'test':[.703,.813]}}
cols={'train':'#2F6DB5','val':'#E07B24','test':'#7A7A7A'}
fig,axs=plt.subplots(1,2,figsize=(10,3.6),sharey=True);x=np.arange(2);w=.26
for ax,m in zip(axs,d):
    for j,s in enumerate(['train','val','test']): lab(ax,ax.bar(x+(j-1)*w,d[m][s],w,color=cols[s],label=s),'{:.3f}',7)
    ax.set_xticks(x,cls);ax.set_ylim(0,1.08);ax.set_title(m)
axs[0].set_ylabel('框級 mAP50');axs[0].legend(ncol=3,fontsize=8,loc='upper left')
fig.suptitle('train / val / test 框級 mAP50 對照（test：出血 = SEE-AI，息肉 = 大腸鏡 test 全部）',fontsize=10.5)
save('f3b_train_val_test.png')
meth=['HiResCAM','Grad-CAM','EigenCAM'];MC=['#1B7F5B','#9AA5B1','#C9B26B']
grp=['出血 test','出血 test_external','息肉 test'];x=np.arange(3);w=.26
pt={'fp32':{'HiResCAM':[.920,.900,.967],'Grad-CAM':[.240,.400,.300],'EigenCAM':[.040,.500,.067]},'int8':{'HiResCAM':[.920,.900,.800],'Grad-CAM':[.320,.400,.067],'EigenCAM':[.080,.500,.067]}}
en={'fp32':{'HiResCAM':[.864,.825,.906],'Grad-CAM':[.350,.443,.335],'EigenCAM':[.317,.422,.087]},'int8':{'HiResCAM':[.878,.835,.768],'Grad-CAM':[.307,.443,.116],'EigenCAM':[.313,.419,.083]}}
fig,axs=plt.subplots(1,2,figsize=(11,3.6),sharey=True)
for ax,(dd,t) in zip(axs,[(pt,'(a) Pointing game'),(en,'(b) energy_in_gt（框內能量比例）')]):
    for j,mm in enumerate(meth):
        lab(ax,ax.bar(x+(j-1)*w,dd['fp32'][mm],w,color=MC[j],label=mm),'{:.2f}',7)
        ax.scatter(x+(j-1)*w,dd['int8'][mm],marker='D',color='k',s=14,zorder=3,label='INT8 部署' if j==0 else None)
    ax.set_xticks(x,grp);ax.set_ylim(0,1.1);ax.set_title(t)
axs[0].legend(fontsize=8,loc='upper left');fig.suptitle('熱力圖定位指標（v10b；長條 = FP32，◆ = INT8 部署；出血 test 25 張、其餘 30 張 TP；INT8 息肉見 4.5 節）',fontsize=10)
save('f9_xai_localization.png')
fov={'HiResCAM':[.002,.000,.006],'Grad-CAM':[.667,.523,.550],'EigenCAM':[.605,.100,.266]}
fovi={'HiResCAM':[.002,.000,.006],'Grad-CAM':[.716,.494,.644],'EigenCAM':[.598,.109,.300]}
fig,ax=plt.subplots(figsize=(8,3.4))
for j,mm in enumerate(meth):
    lab(ax,ax.bar(x+(j-1)*w,fov[mm],w,color=MC[j],label=mm),'{:.3f}',7)
    ax.scatter(x+(j-1)*w,fovi[mm],marker='D',color='k',s=14,zorder=3,label='INT8 部署' if j==0 else None)
ax.set_xticks(x,grp);ax.set_ylim(0,0.85);ax.set_ylabel('視野外能量比例（平均）');ax.legend(fontsize=8,ncol=2);ax.set_title('熱力圖落在有效視野外（黑框、浮水印）的能量比例（v10b）')
save('f10_xai_out_fov.png')
g4=['出血 test','出血 test_external','息肉 test','息肉 test\n(INT8≥0.25)'];x4=np.arange(4)
r={'HiResCAM':[.865,.766,.675,.855],'Grad-CAM':[.880,.854,.594,.807],'EigenCAM':[.943,.933,.755,.808]}
rmin={'HiResCAM':[.369,.110,-.003,.386],'Grad-CAM':[.209,.111,-.043,.011],'EigenCAM':[.820,.261,-.262,-.262]}
fig,ax=plt.subplots(figsize=(9,3.5))
for j,mm in enumerate(meth):
    lab(ax,ax.bar(x4+(j-1)*w,r[mm],w,color=MC[j],label=mm),'{:.2f}',7)
    ax.scatter(x4+(j-1)*w,rmin[mm],marker='_',color='k',s=120,zorder=3,label='最低 r' if j==0 else None)
ax.set_xticks(x4,g4);ax.set_ylim(-0.35,1.25);ax.set_ylabel('Pearson r');ax.legend(fontsize=8,ncol=4,loc='upper center');ax.set_title('FP32 與 INT8 部署模型熱力圖相似度（v10b；平均 r，— = 最低 r）')
save('f11_xai_pearson.png')
fig,axs=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
cats=['出血 test','出血 ext','息肉 test']
tp={'原圖':[.698,.705,.758],'black':[.686,.692,.731],'mean':[.442,.448,.738]}
fp={'原圖':[.432,.456,.443],'black':[.395,.391,.412],'mean':[.133,.148,.364]}
cl={'原圖':'#4A4A4A','black':'#8C8C8C','mean':'#B5651D'}
for ax,(dd,t) in zip(axs,[(tp,'(a) TP 影像（有病灶）'),(fp,'(b) FP 影像（誤報）')]):
    for j,k in enumerate(['原圖','black','mean']):
        lab(ax,ax.bar(x+(j-1)*w,dd[k],w,color=cl[k],label={'原圖':'原圖','black':'black（去浮水印）','mean':'mean（去黑框）'}[k]),'{:.2f}',7)
    ax.set_xticks(x,cats);ax.set_ylim(0,1);ax.set_title(t)
axs[0].set_ylabel('平均最高信心分數');axs[0].legend(fontsize=8,loc='upper left')
fig.suptitle('遮罩邊框測試（v10b FP32）：出血的 TP 與 FP 在 mean 遮罩下一起下降，息肉 TP 不受影響',fontsize=10.5)
save('f12_mask_test.png')
print('ok')
