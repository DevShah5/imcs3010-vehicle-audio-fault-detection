import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))
"""Week 4 illustrative TP, TN, FP and FN reconstruction-error heatmaps (Kaggle startup)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import week2_pipeline as w2
import week3_autoencoders as w3

cfg=w2.CFG.copy();cfg['demo']=False
man=w2.build_manifest(cfg)
sub=man[(man.source=='kaggle') & (man.state=='startup')].reset_index(drop=True)
normal_idx=np.flatnonzero(sub.label.to_numpy()==0)
fault_idx=np.flatnonzero(sub.label.to_numpy()==1)
rng=np.random.default_rng(501);shuffled=rng.permutation(normal_idx)
a=int(.6*len(shuffled));b=int(.8*len(shuffled))
tr,ca,te=shuffled[:a],shuffled[a:b],shuffled[b:]
W=[w3.clip_windows(w2.load_clip(row,cfg),cfg).astype(np.float32) for _,row in sub.iterrows()]
Wtr=np.vstack([W[i] for i in tr])
mu,sd=Wtr.mean(axis=0),Wtr.std(axis=0)+1e-6
T=((Wtr-mu)/sd).astype('float32')
w3.C3['dense_hidden']=256;w3.C3['dense_iter']=100
model=w3.train_dense_ae(T,16,22)

def errmap(i):
    X=((W[i]-mu)/sd).astype(np.float32)
    err=((X-model.predict(X))**2).reshape(len(X),64,32)
    return err.mean(axis=0),float(err.mean())

score={i:errmap(i)[1] for i in np.r_[ca,te,fault_idx]}
thr=float(np.quantile([score[i] for i in ca],.95))
classes={
  'TN: normal correctly accepted':[i for i in te if score[i]<=thr],
  'FP: normal falsely flagged':[i for i in te if score[i]>thr],
  'TP: fault correctly detected':[i for i in fault_idx if score[i]>thr],
  'FN: fault missed':[i for i in fault_idx if score[i]<=thr],
}
# Representative examples: scores closest to threshold for FP/FN, far for TN/TP
picked={}
for typ,ids in classes.items():
    if not ids:continue
    if typ.startswith('TN'):picked[typ]=min(ids,key=lambda i:score[i])
    if typ.startswith('FP'):picked[typ]=min(ids,key=lambda i:score[i]-thr)
    if typ.startswith('TP'):picked[typ]=max(ids,key=lambda i:score[i])
    if typ.startswith('FN'):picked[typ]=max(ids,key=lambda i:score[i])

out=Path('outputs/week4_reconstruction')
out.mkdir(parents=True, exist_ok=True)
fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
vals=[errmap(i)[0] for i in picked.values()]
maxv=max(float(np.quantile(a,.99)) for a in vals)
rows=[]
for ax,typ in zip(axs.flat,['TN: normal correctly accepted','FP: normal falsely flagged','TP: fault correctly detected','FN: fault missed']):
    if typ not in picked:
        ax.text(.5,.5,'No example in this split',ha='center',va='center',transform=ax.transAxes)
        ax.set_axis_off();continue
    i=picked[typ];err,sc=errmap(i)
    im=ax.imshow(err,origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=maxv)
    ax.set_title(f'{typ}\nscore {sc:.2f}; threshold {thr:.2f}',fontsize=10)
    rows.append(dict(outcome=typ,file=sub.path.iloc[i],fault=sub.fault.iloc[i],score=sc,threshold=thr))
for ax in axs[1,:]:ax.set_xlabel('Frame within log-mel window (0–31)')
for ax in axs[:,0]:ax.set_ylabel('Mel-frequency band (low → high)')
fig.colorbar(im,ax=axs.ravel().tolist(),label='Mean squared reconstruction error',shrink=.75,pad=.02)
fig.suptitle('Week 3 dense autoencoder: illustrative clean startup clips',fontsize=13)
fig.savefig(out/'fig6_reconstruction_examples.png',dpi=160,bbox_inches='tight')
plt.close(fig)
pd.DataFrame(rows).to_csv(out/'heatmap_example_selection.csv',index=False)
print('selected:')
print(pd.DataFrame(rows).to_string(index=False))
