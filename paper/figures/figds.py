import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
for f in fm.findSystemFonts():
    if 'wqy' in f.lower() or 'zenhei' in f.lower(): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':['WenQuanYi Zen Hei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'axes.axisbelow':True})
O='fig/'
def save(n): plt.tight_layout(); plt.savefig(O+n,dpi=200); plt.close()
# per source: (name, train, val, test, ext)
S=[('REAL-Colon',5792,3681,1002,0),('PolypGen',1552,619,684,0),('Kvasir-SEG',850,0,150,0),('CVC-ClinicDB',488,0,124,0),
   ('WCEBleedGen',1212,369,0,0),('SEE-AI',596,242,240,0),('Kvasir-Capsule',471,66,36,0),('WCEBleedGen 官方\nTest 1＋2',0,0,0,549)]
cols=['#2F6DB5','#E07B24','#3A9E6F','#9C5FB5']; labs=['train','val','test（內部）','test_external']
# D1 stacked horizontal bar
fig,ax=plt.subplots(figsize=(8.6,4.2))
y=np.arange(len(S))[::-1]; left=np.zeros(len(S))
for j in range(4):
    v=np.array([s[j+1] for s in S]); ax.barh(y,v,left=left,color=cols[j],label=labs[j],height=.62)
    for yi,l,vi in zip(y,left,v):
        if vi>=300: ax.text(l+vi/2,yi,f'{vi:,}',ha='center',va='center',color='white',fontsize=7.5)
    left+=v
for yi,tot in zip(y,left): ax.text(tot+80,yi,f'{int(tot):,}',va='center',fontsize=8)
ax.set_yticks(y);ax.set_yticklabels([s[0] for s in S],fontsize=9);ax.set_xlabel('影像數')
ax.axhline(3.5,color='#888',ls='--',lw=.8)
ax.text(10200,5.6,'大腸鏡（息肉）',fontsize=8.5,color='#444',ha='right');ax.text(10200,2.2,'膠囊內視鏡（出血）',fontsize=8.5,color='#444',ha='right')
ax.set_xlim(0,11200);ax.grid(axis='y',visible=False)
ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.14),fontsize=8.5,frameon=False)
save('d1_source_split.png')
# D2 train composition donuts
fig,ax=plt.subplots(1,2,figsize=(9.4,3.3))
tr=[(s[0].split('\n')[0],s[1]) for s in S if s[1]>0]
pal=['#1F4E8C','#2F6DB5','#6E9BD6','#A9C4EA','#B5461A','#E07B24','#F2B27A']
w,_=ax[0].pie([v for _,v in tr],colors=pal,startangle=90,counterclock=False,wedgeprops=dict(width=.42,edgecolor='white'))
tot=sum(v for _,v in tr)
ax[0].legend(w,[f'{n}　{v:,}（{v/tot:.1%}）' for n,v in tr],loc='center left',bbox_to_anchor=(.92,.5),fontsize=8,frameon=False)
ax[0].text(0,0,f'train\n{tot:,} 張',ha='center',va='center',fontsize=9.5)
ax[0].set_title('(a) 依來源',fontsize=10)
cl=[('出血陽性',2051,'#C0392B'),('息肉陽性',7948,'#2F6DB5'),('陰性（無病灶）',962,'#9A9A9A')]
w,_=ax[1].pie([c[1] for c in cl],colors=[c[2] for c in cl],startangle=90,counterclock=False,wedgeprops=dict(width=.42,edgecolor='white'))
ax[1].legend(w,[f'{n}　{v:,}（{v/tot:.1%}）' for n,v,_ in cl],loc='center left',bbox_to_anchor=(.92,.5),fontsize=8,frameon=False)
ax[1].text(0,0,f'train\n{tot:,} 張',ha='center',va='center',fontsize=9.5)
ax[1].set_title('(b) 依類別',fontsize=10)
plt.tight_layout(); plt.subplots_adjust(wspace=1.1); plt.savefig(O+'d2_train_comp.png',dpi=200,bbox_inches='tight'); plt.close()
# D3 100% stacked: class composition per split
sp=[('train',2051,7948,962),('val',337,1397,3243),('test（內部，\n不含 KC）',120,751,1329),('test_external',325,0,224)]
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
