exec(open('figs.py').read().split('# 1 training curve')[0])
cls=['All','出血 bleeding','息肉 polyp']
d={'FP32':{'train':[.844,.715,.973],'val':[.513,.582,.444],'test':[.650,.705,.595]},
   'INT8 部署（v9b）':{'train':[.845,.718,.971],'val':[.494,.572,.417],'test':[.648,.715,.582]}}
cols={'train':'#2F6DB5','val':'#E07B24','test':'#7A7A7A'}
fig,axs=plt.subplots(1,2,figsize=(11,3.6),sharey=True);x=np.arange(3);w=.26
for ax,m in zip(axs,d):
    for j,s in enumerate(['train','val','test']):
        lab(ax,ax.bar(x+(j-1)*w,d[m][s],w,color=cols[s],label=s),'{:.3f}',7)
    ax.set_xticks(x,cls);ax.set_ylim(0,1.08);ax.set_title(m)
axs[0].set_ylabel('框級 mAP50');axs[0].legend(ncol=3,fontsize=8,loc='upper left')
fig.suptitle('train / val / test 框級 mAP50 對照',fontsize=11)
save('f3b_train_val_test.png')
