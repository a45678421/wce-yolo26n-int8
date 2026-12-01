exec(open('figs.py').read().split('# 1 training curve')[0])
import csv
R=list(csv.DictReader(open('/mnt/user-data/uploads/v9/compare_versions/versions_long.csv',encoding='utf-8-sig')))
g={(r['version'],r['kind'],r['eval_set'],r['metric']):float(r['value']) for r in R}
for r in csv.DictReader(open('/mnt/user-data/uploads/v9/merged_v9b_v8fp32_qatlr1e6_mosaic/results/eval_all.csv',encoding='utf-8-sig')):
    k={'fp32_relu':'fp32','int8_deploy_folded':'int8'}.get(r['model'])
    if not k: continue
    for m in ['map50','bleeding_ap50','polyp_ap50']:
        if r[m]: g[('v9b',k,r['eval_set'],m)]=float(r[m])
V=['v2','v3','v4a','v4b','v5','v6','v7','v8','v9','v9b']
S=['mosaic','+SEE-AI','無陰性','陰性 10%','清理','色彩前處理','800＋翻轉','+KSEG/CVC','lr↓ 關mosaic','lr↓ 開mosaic']
x=np.arange(len(V)); XT=[f'{v}\n{s}' for v,s in zip(V,S)]
def ser(k,s,m): return [g.get((v,k,s,m)) for v in V]
PEND=[]
def ln(ax,ys,c,l,ls='-',mk='o',dy=6):
    xs=[a for a,y in zip(x,ys) if y is not None]; yv=[y for y in ys if y is not None]
    ax.plot(xs,yv,ls=ls,marker=mk,color=c,label=l,lw=2,ms=5.5); PEND.append((ax,ys,c))
def labels():
    for ax,ys,c in PEND:
        for i,y in enumerate(ys):
            if y is None: continue
            others=[o[1][i] for o in PEND if o[0] is ax and o[1] is not ys and o[1][i] is not None]
            hi=[o-y for o in others if o>=y and o!=y] ; lo=[y-o for o in others if o<y]
            if not hi: up=True
            elif not lo: up=False
            else: up=min(hi)>min(lo)
            ax.annotate(f'{y:.3f}',(i,y),textcoords='offset points',xytext=(0,6 if up else -8),ha='center',va='bottom' if up else 'top',fontsize=6.8,color=c)
    PEND.clear()
def fin(ax,t,yl):
    ax.set_xticks(x,XT,fontsize=8);ax.set_xlim(-.5,len(V)-.5);ax.set_title(t,fontsize=10);ax.set_ylabel(yl)
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False)
# overall + quant gap
fig,axs=plt.subplots(2,1,figsize=(10.5,8))
ax=axs[0]
ln(ax,ser('int8','test_external','map50'),'#1B7F5B','test_external',dy=6)
ln(ax,ser('int8','val','map50'),'#E07B24','val',dy=6)
ln(ax,ser('int8','test','map50'),'#2F6DB5','test（組成隨版本改變）',ls='--',mk='s',dy=-9)
ax.axvspan(6.5,9.5,color='#F2F2F2',zorder=0);ax.text(8,0.13,'test 含 Kvasir-SEG/CVC\nheld-out',ha='center',fontsize=7.5,color='#666')
ax.set_ylim(0.08,0.74);fin(ax,'(a) INT8 部署框級整體 mAP50','mAP50')
ax=axs[1];f32=ser('fp32','val','map50');i8=ser('int8','val','map50');bw=.38
for off,ys,c,l in [(-bw/2,f32,'#9A9A9A','FP32'),(bw/2,i8,'#2F6DB5','INT8 部署')]:
    b=ax.bar(x+off,ys,bw,color=c,label=l)
    for r in b: ax.text(r.get_x()+r.get_width()/2,r.get_height()+.003,f'{r.get_height():.3f}',ha='center',fontsize=6.8)
for a,p,q in zip(x,f32,i8): ax.text(a,max(p,q)+.022,f'Δ{q-p:+.3f}',ha='center',fontsize=7.5,color='#C0392B')
ax.set_ylim(.4,.56);fin(ax,'(b) 驗證集 mAP50：FP32 vs. INT8 部署（Δ = INT8 − FP32）','val mAP50')
labels();save('vv_overall.png')
# per class
fig,axs=plt.subplots(2,1,figsize=(10.5,8))
ax=axs[0]
ln(ax,ser('int8','test__seeai','bleeding_ap50'),'#E07B24','test SEE-AI',ls='--',mk='s',dy=6)
ln(ax,ser('int8','test_external','bleeding_ap50'),'#8E44AD','test_external',ls=':',mk='^',dy=-9)
ln(ax,ser('int8','val','bleeding_ap50'),'#C0392B','val 出血',dy=-9)
ax.set_ylim(0.1,0.82);fin(ax,'(a) 出血框級 AP50（INT8 部署）','AP50')
ax=axs[1]
ln(ax,ser('int8','test__real_colon','polyp_ap50'),'#1B7F5B','test REAL-Colon',ls='--',mk='s',dy=6)
ln(ax,ser('int8','val','polyp_ap50'),'#2F6DB5','val 息肉',dy=-9)
ln(ax,ser('int8','test__polypgen','polyp_ap50'),'#7A7A7A','test PolypGen',ls=':',mk='^',dy=6)
ax.set_ylim(0,0.6);fin(ax,'(b) 息肉框級 AP50（INT8 部署）','AP50')
labels();save('vv_per_class.png')
