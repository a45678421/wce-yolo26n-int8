exec(open('figs.py').read().split('# 1 training curve')[0])
import csv
def cur(p):
    r=[{k.strip():v for k,v in x.items()} for x in csv.DictReader(open(p))]
    return [int(x['epoch']) for x in r],[float(x['metrics/mAP50(B)']) for x in r]
U='/mnt/user-data/uploads/'
runs=[('v8（lr 1e-5，mosaic 開）',U+'v8/merged_v8_polyp_800_flipud/int8_qat/results.csv','#7A7A7A','-'),
      ('v9（lr 1e-6，mosaic 關）',U+'v9/merged_v9_v8fp32_qatlr1e6/int8_qat/results.csv','#C0392B','--'),
      ('v9b（lr 1e-6，mosaic 開）',U+'v9/merged_v9b_v8fp32_qatlr1e6_mosaic/int8_qat/results.csv','#2F6DB5','-')]
fig,axs=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0]
for l,p,c,ls in runs:
    e,y=cur(p); ax.plot(e,y,ls=ls,marker='o',ms=3.5,color=c,label=l,lw=1.8)
ax.axhline(.513,color='k',ls=':',lw=1);ax.text(19.3,.5145,'FP32 0.513',fontsize=7.5,ha='right',va='bottom')
ax.axhline(.494,color='#999',ls=':',lw=1);ax.text(19.3,.4925,'校正後 0.494',fontsize=7.5,ha='right',va='top',color='#666')
ax.set_xlabel('QAT epoch');ax.set_ylabel('val mAP50（BN 未折疊）');ax.set_title('(a) QAT 過程的驗證集 mAP50',fontsize=10)
ax.set_ylim(.465,.52);ax.set_xticks(range(1,20,2));ax.legend(fontsize=7.5,loc='lower right')
ax=axs[1]
st=['校正後','QAT 後','BN 折疊','部署\n（微調後）']
D={'v8':[.494,.507,.501,.498],'v9':[.494,.482,.473,.475],'v9b':[.494,.504,.480,.494]}
xx=np.arange(4);bw=.26
for i,(k,c) in enumerate(zip(D,['#7A7A7A','#C0392B','#2F6DB5'])):
    b=ax.bar(xx+(i-1)*bw,D[k],bw,color=c,label=k)
    for r in b: ax.text(r.get_x()+r.get_width()/2,r.get_height()+.001,f'{r.get_height():.3f}',ha='center',fontsize=6.3,rotation=90,va='bottom')
ax.axhline(.513,color='k',ls=':',lw=1)
ax.set_xticks(xx,st,fontsize=8.5);ax.set_ylim(.46,.525);ax.set_ylabel('val mAP50');ax.set_title('(b) 各量化階段的驗證集 mAP50',fontsize=10)
ax.legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False);ax.grid(axis='x',visible=False)
save('vq_qat_ablation.png')
