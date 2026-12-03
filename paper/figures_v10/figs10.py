exec(open('figs.py').read().split('# 1 training curve')[0])
import csv
B='/mnt/user-data/uploads/v10/merged_v10b_pgsf_nogain_800/'
ev=list(csv.DictReader(open(B+'results/eval_all.csv',encoding='utf-8-sig')))
def get(m,es): return [r for r in ev if r['model']==m and r['eval_set']==es][0]
def f1(p,r): return 2*p*r/(p+r)
# ---------- dataset figs ----------
S=[('REAL-Colon',5792,3681,1002,0),('PolypGen（序列）',1552,619,684,0),('PolypGen 單張\n（C1–C5／C6）',1219,0,61,0),('PolypsSet',6000,0,1481,0),('Kvasir-SEG',850,0,150,0),('CVC-ClinicDB',488,0,124,0),
   ('WCEBleedGen',1212,369,0,0),('SEE-AI',596,242,240,0),('Kvasir-Capsule',471,66,36,0),('WCEBleedGen 官方\nTest 1＋2',0,0,0,549)]
cols=['#2F6DB5','#E07B24','#3A9E6F','#9C5FB5']; labs=['train','val','test（內部）','test_external']
fig,ax=plt.subplots(figsize=(8.6,5.0))
y=np.arange(len(S))[::-1]; left=np.zeros(len(S))
for j in range(4):
    v=np.array([s[j+1] for s in S]); ax.barh(y,v,left=left,color=cols[j],label=labs[j],height=.62)
    for yi,l,vi in zip(y,left,v):
        if vi>=400: ax.text(l+vi/2,yi,f'{vi:,}',ha='center',va='center',color='white',fontsize=7.5)
    left+=v
for yi,tot in zip(y,left): ax.text(tot+80,yi,f'{int(tot):,}',va='center',fontsize=8)
ax.set_yticks(y);ax.set_yticklabels([s[0] for s in S],fontsize=9);ax.set_xlabel('影像數')
ax.axhline(3.5,color='#888',ls='--',lw=.8)
ax.text(11200,6.0,'大腸鏡（息肉）',fontsize=8.5,color='#444',ha='right');ax.text(11200,2.2,'膠囊內視鏡（出血）',fontsize=8.5,color='#444',ha='right')
ax.set_xlim(0,11400);ax.grid(axis='y',visible=False)
ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.11),fontsize=8.5,frameon=False)
save('d1_source_split.png')
fig,ax=plt.subplots(1,2,figsize=(9.8,3.5))
tr=[(s[0].replace('\n',''),s[1]) for s in S if s[1]>0]
pal=['#1F4E8C','#2F6DB5','#4F86C6','#6E9BD6','#A9C4EA','#CFE0F5','#B5461A','#E07B24','#F2B27A']
w,_=ax[0].pie([v for _,v in tr],colors=pal,startangle=90,counterclock=False,wedgeprops=dict(width=.42,edgecolor='white'))
tot=sum(v for _,v in tr)
ax[0].legend(w,[f'{n}　{v:,}（{v/tot:.1%}）' for n,v in tr],loc='center left',bbox_to_anchor=(.92,.5),fontsize=7.5,frameon=False)
ax[0].text(0,0,f'train\n{tot:,} 張',ha='center',va='center',fontsize=9.5);ax[0].set_title('(a) 依來源',fontsize=10)
cl=[('出血陽性',2051,'#C0392B'),('息肉陽性',15167,'#2F6DB5'),('陰性（無病灶）',962,'#9A9A9A')]
w,_=ax[1].pie([c[1] for c in cl],colors=[c[2] for c in cl],startangle=90,counterclock=False,wedgeprops=dict(width=.42,edgecolor='white'))
ax[1].legend(w,[f'{n}　{v:,}（{v/tot:.1%}）' for n,v,_ in cl],loc='center left',bbox_to_anchor=(.92,.5),fontsize=8,frameon=False)
ax[1].text(0,0,f'train\n{tot:,} 張',ha='center',va='center',fontsize=9.5);ax[1].set_title('(b) 依類別',fontsize=10)
plt.tight_layout(); plt.subplots_adjust(wspace=1.3); plt.savefig(O+'d2_train_comp.png',dpi=200,bbox_inches='tight'); plt.close()
sp=[('train',2051,15167,962),('val',337,1397,3243),('test（內部，\n不含 KC）',120,2293,1329),('test_external',325,0,224)]
fig,ax=plt.subplots(figsize=(8.2,3.0))
y=np.arange(len(sp))[::-1]; left=np.zeros(len(sp))
for j,(n,c) in enumerate([('出血陽性','#C0392B'),('息肉陽性','#2F6DB5'),('陰性','#9A9A9A')]):
    v=np.array([s[j+1] for s in sp]); tt=np.array([sum(s[1:]) for s in sp]); fr=v/tt
    ax.barh(y,fr,left=left,color=c,label=n,height=.6)
    for yi,l,f_,vi in zip(y,left,fr,v):
        if f_>=.045: ax.text(l+f_/2,yi,f'{f_:.0%}\n({vi:,})',ha='center',va='center',color='white',fontsize=7.2)
    left+=fr
ax.set_yticks(y);ax.set_yticklabels([f'{s[0]}\n{sum(s[1:]):,} 張' for s in sp],fontsize=8.5)
ax.set_xlim(0,1);ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0));ax.grid(axis='y',visible=False)
ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=8.5,frameon=False)
save('d3_split_class.png')
# ---------- quant stages ----------
st=['FP32\nReLU','INT8\nPTQ 校正','INT8 QAT\n(BN 未折疊)','BN 折疊\n未微調','INT8 部署\n(折疊+微調)']
m50=[0.547,0.540,0.548,0.526,0.540]; m95=[0.339,0.330,0.335,0.320,0.331]
x=np.arange(5);w=.36
fig,ax=plt.subplots(figsize=(8,3.6))
lab(ax,ax.bar(x-w/2,m50,w,label='mAP50',color=C1));lab(ax,ax.bar(x+w/2,m95,w,label='mAP50-95',color=C2))
ax.set_xticks(x,st);ax.set_ylim(0,0.68);ax.set_ylabel('val');ax.legend(ncol=2,loc='upper right');ax.set_title('量化流程各階段在驗證集上的表現（v10b）')
save('f2_quant_stages.png')
# ---------- per class ----------
def vals(r,c):
    if c=='all': p,rr,m,m2=r['precision'],r['recall'],r['map50'],r['map50_95']
    else: p,rr,m,m2=r[c+'_precision'],r[c+'_recall'],r[c+'_ap50'],r[c+'_ap50_95']
    p,rr,m,m2=map(float,(p,rr,m,m2)); return [p,rr,f1(p,rr),m,m2]
def pc(panels,title,fn):
    fig,axs=plt.subplots(1,len(panels),figsize=(3.7*len(panels),3.4),sharey=True)
    for ax,(es,c,cn) in zip(axs,panels):
        mets=['P','R','F1','mAP50','mAP50-95'];x=np.arange(5)
        for j,(m,col,ml) in enumerate([('fp32_relu',C1,'FP32'),('int8_deploy_folded',C2,'INT8 部署')]):
            lab(ax,ax.bar(x+(j-.5)*.38,vals(get(m,es),c),.38,color=col,label=ml),'{:.2f}',6.5)
        ax.set_xticks(x,mets,fontsize=8.5);ax.set_title(cn,fontsize=10);ax.set_ylim(0,1.05)
    axs[0].legend(fontsize=8,loc='upper right');fig.suptitle(title,fontsize=11);save(fn)
pc([('val','all','All'),('val','bleeding','出血 bleeding'),('val','polyp','息肉 polyp')],'驗證集（val）框級結果','f3_val_per_class.png')
pc([('test__seeai','bleeding','出血（SEE-AI，240 張）'),('test','polyp','息肉（大腸鏡 test 全部）')],'內部測試集（test）框級結果','f4_test_per_class.png')
# ---------- per source ----------
src=[('test_external__auto_wcebleedgen_test2','WCEBleedGen T2（外部）','出血'),('test_external__auto_wcebleedgen_test1','WCEBleedGen T1（外部）','出血'),('test__seeai','SEE-AI','出血'),
     ('test__cvc_clinicdb','CVC-ClinicDB※','息肉'),('test__kvasir_seg','Kvasir-SEG※','息肉'),('test__polypsset','PolypsSet','息肉'),('test__polypgen_sf','PolypGen C6','息肉'),('test__real_colon','REAL-Colon','息肉'),('test__polypgen','PolypGen 序列‡','息肉')]
fig,ax=plt.subplots(figsize=(8,5.0));y=np.arange(len(src))[::-1];h=.38
for j,(m,col,ml) in enumerate([('fp32_relu',C1,'FP32'),('int8_deploy_folded',C2,'INT8 部署')]):
    v=[float(get(m,s)['map50']) for s,_,_ in src]
    bs=ax.barh(y+(.5-j)*h,v,h,color=col,label=ml)
    for b,val in zip(bs,v): ax.text(val+0.01,b.get_y()+b.get_height()/2,f'{val:.3f}',va='center',fontsize=7.5)
ax.set_yticks(y,[f'{n}（{c}）' for _,n,c in src]);ax.set_xlim(0,1.12);ax.set_xlabel('mAP50');ax.legend(loc='lower right')
ax.axhline(5.5,color='gray',lw=.8,ls='--');ax.set_title('測試集依資料來源的框級 mAP50（v10b）')
save('f5_per_source.png')
# ---------- image level ----------
fig,ax=plt.subplots(figsize=(10.5,3.7))
groups=['出血 test\n(SEE-AI)','出血\ntest_external','息肉 test\n(大腸鏡全部)','息肉\nREAL-Colon','息肉\nPolypGen 序列','息肉\nPolypGen C6*','息肉\nPolypsSet*']
AP=[0.919,0.957,0.968,0.728,0.491,np.nan,np.nan];P=[0.867,0.939,0.983,0.852,0.625,1.0,1.0];R=[0.758,0.760,0.717,0.395,0.070,0.885,0.805]
x=np.arange(len(groups));w=.26
for j,(v,col,l) in enumerate([(AP,'#4A4A4A','AP'),(P,C1,'Precision@t_P90'),(R,C2,'Recall@t_P90')]):
    bs=ax.bar(x+(j-1)*w,v,w,color=col,label=l)
    for b,vv in zip(bs,v):
        if not np.isnan(vv): ax.text(b.get_x()+b.get_width()/2,vv+0.01,f'{vv:.2f}',ha='center',va='bottom',fontsize=7)
ax.set_xticks(x,groups,fontsize=8.5);ax.set_ylim(0,1.25);ax.legend(ncol=3,fontsize=8,loc='upper right');ax.set_title('INT8 部署模型（v10b）逐張影像判讀（門檻由 val 決定；* 全為陽性影像，無 AP）')
save('f6_image_level.png')
# ---------- polyp size (v10b vs v9b) ----------
fig,ax=plt.subplots(figsize=(7.4,3.4))
sz=['<0.5%','0.5–1%','1–3%','3–10%']
ax.plot(sz,[0.291,0.432,0.694,0.667],'o-',color=C1,label='REAL-Colon R@t_F1（v10b）')
ax.plot(sz,[0.291,0.514,0.671,0.764],'o:',color=C1,alpha=.45,label='REAL-Colon R@t_F1（v9b）')
ax.plot(sz,[0.091,0.243,0.471,0.528],'s--',color='#1B7F5B',label='REAL-Colon R@t_P90（v10b）')
sz5=sz+['≥10%']
ax.plot(sz5,[0.125,0.083,0.158,0.241,0.549],'^-',color=C2,label='PolypGen 序列 R@t_F1（v10b）')
ax.plot(sz5,[0.000,0.000,0.105,0.000,0.314],'^:',color=C2,alpha=.45,label='PolypGen 序列 R@t_F1（v9b）')
ax.set_xlabel('息肉面積 / 影像面積');ax.set_ylabel('影像層級 Recall');ax.set_ylim(0,0.9);ax.legend(fontsize=7.2,loc='upper left');ax.set_title('息肉召回率與息肉大小（INT8 部署，test）')
save('f8_polyp_size.png')
# ---------- v9b / v10 / v10b ----------
VC=['#9AA5B1','#6E9BD6','#E07B24'];VN=['v9b','v10','v10b']
fig,axs=plt.subplots(1,2,figsize=(11.5,3.9),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0];g=['val','val\nREAL-Colon','test\nREAL-Colon','test\nPolypGen 序列','test\nPolypGen C6\n(R@t_P90)']
D=[[.702,.682,.700,.287,.705],[.752,.726,.705,.437,.852],[.779,.757,.728,.491,.885]]
x=np.arange(len(g));w=.27
for j in range(3): lab(ax,ax.bar(x+(j-1)*w,D[j],w,color=VC[j],label=VN[j]),'{:.2f}',6.6)
ax.set_xticks(x,g,fontsize=8);ax.set_ylim(0,1.02);ax.set_ylabel('息肉逐張影像 AP');ax.set_title('(a) 息肉（INT8 部署）',fontsize=10);ax.legend(ncol=3,fontsize=8,loc='upper left')
ax=axs[1];g=['val\n膠囊','test\nSEE-AI','test_external']
D=[[.819,.883,.763],[.777,.783,.720],[.715,.758,.760]]
x=np.arange(len(g))
for j in range(3): lab(ax,ax.bar(x+(j-1)*w,D[j],w,color=VC[j],label=VN[j]),'{:.2f}',6.6)
ax.set_xticks(x,g,fontsize=8.5);ax.set_ylim(0,1.02);ax.set_ylabel('出血逐張影像 R@t_P90');ax.set_title('(b) 出血（INT8 部署，Precision ≈ 0.87–0.94）',fontsize=10)
save('v10_compare.png')
print('ok')
