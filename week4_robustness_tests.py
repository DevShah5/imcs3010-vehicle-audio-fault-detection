"""Week 4 reproducible robustness analysis for Week2/Week3 vehicle audio project.

Run next to week2_pipeline.py and week3_autoencoders.py, using their same data folders:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python week4_robustness_tests.py
    python week4_robustness_tests.py --quick       # fewer data/repeats
    python week4_robustness_tests.py --no-ae       # baseline methods only

This script measures responses to additive *Gaussian white noise* at 20/10/5/0 dB SNR.
Clean training clips and clean calibration thresholds remain fixed across noise levels.
Labels for Kaggle/HF clips are taken from the original folder names, not externally validated.
IMPORTANT: The provided datasets lack reliable per-machine/recording source identifiers.
The random clip splits below are not proof of unseen-machine generalization; see report.
"""
from __future__ import annotations
import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))
import argparse
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

import week2_pipeline as w2
import week3_autoencoders as w3

SNRs = [None, 20, 10, 5, 0]
METHODS = ['maha','pca_recon','knn','iforest','dense_ae']
LABELS = {None:'Clean',20:'20 dB',10:'10 dB',5:'5 dB',0:'0 dB'}


def mix_noise(y, snr_db, seed):
    if snr_db is None: return y
    rng=np.random.default_rng(seed)
    n=rng.standard_normal(len(y))
    n -= n.mean()
    rms_y=np.sqrt(np.mean(np.square(y))) + 1e-12
    rms_n=np.sqrt(np.mean(np.square(n))) + 1e-12
    return y + n * (rms_y / (10**(snr_db/20)) / rms_n)


def feature_and_windows(row, cfg, noise, index, include_windows):
    y=w2.load_clip(row,cfg)
    seed=314159+index*31+int(noise or 0)*919
    y=mix_noise(y,noise,seed)
    feats,_,_=w2.extract(y,cfg)
    windows=w3.clip_windows(y,cfg).astype(np.float32) if include_windows else None
    return np.fromiter(feats.values(), dtype=float),windows


def extract_unit(sub, cfg, include_windows):
    F,Win={},{}
    for noise in SNRs:
        arr, win=[],[]
        for i, row in sub.iterrows():
            f,w=feature_and_windows(row,cfg,noise,int(i),include_windows)
            arr.append(f)
            if include_windows: win.append(w)
        F[noise]=np.nan_to_num(np.stack(arr), nan=0, posinf=0, neginf=0)
        if include_windows: Win[noise]=win
    return F,Win


def fit_models(trainX, seed):
    scaler=StandardScaler().fit(trainX)
    z=np.nan_to_num(scaler.transform(trainX))
    lw=LedoitWolf().fit(z)
    n_pca=min(z.shape[1],z.shape[0]-1)
    pca=PCA(n_components=0.90, svd_solver='full').fit(z)
    knn=NearestNeighbors(n_neighbors=min(5,len(z))).fit(z)
    forest=IsolationForest(n_estimators=150,random_state=seed,n_jobs=1).fit(z)
    return scaler,lw,pca,knn,forest


def baseline_scores(model, X):
    sc,lw,pca,knn,forest=model
    z=np.nan_to_num(sc.transform(X))
    return {
        'maha': lw.mahalanobis(z),
        'pca_recon': ((z-pca.inverse_transform(pca.transform(z)))**2).sum(axis=1),
        'knn': knn.kneighbors(z)[0].mean(axis=1),
        'iforest': -forest.score_samples(z)
    }


def train_ae(W, tr, seed, quick=False):
    Wtr=np.vstack([W[i] for i in tr]).astype('float64')
    mu,sd=Wtr.mean(axis=0), Wtr.std(axis=0)+1e-6
    Wtr=((Wtr-mu)/sd).astype('float32')
    w3.C3['dense_iter']=45 if quick else 100
    w3.C3['dense_hidden']=256
    model=w3.train_dense_ae(Wtr,16,seed)
    return model,mu,sd


def ae_scores(ae, clips):
    model,mu,sd=ae
    scores=[]
    for W in clips:
        X=((W-mu)/sd).astype(np.float32)
        # Exact score form used in Week 3 dense autoencoder sweep
        scores.append(float(np.mean(((X-model.predict(X))**2).mean(axis=1))))
    return np.array(scores)


def summarize(scores, clean_threshold, normal_test_idx, faulty_idx, unit, method, rep, noise):
    nscore=scores[normal_test_idx] 
    ascore=scores[faulty_idx]
    y=np.r_[np.zeros(len(nscore),dtype=int),np.ones(len(ascore),dtype=int)]
    s=np.r_[nscore,ascore]
    p=(s > clean_threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(unit=unit,method=method,repeat=rep,SNR=LABELS[noise],snr_db=(float(noise) if noise is not None else np.nan),
                auc=roc_auc_score(y,s),accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
                fpr=fp/(fp+tn),fnr=fn/(fn+tp),tp=tp,tn=tn,fp=fp,fn=fn,
                n_normal_test=len(nscore),n_faulty_test=len(ascore), threshold=float(clean_threshold))


def figures(df, out):
    units=sorted(df.unit.unique())
    for metric,ylabel,filename in [('auc','ROC-AUC','fig1_auc_noise.png'),('fpr','False-positive rate','fig2_false_alarm_drift.png'),('f1','F1 score','fig3_f1_noise.png')]:
        fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
        for ax,unit in zip(axs.flat,units):
            d=df[df.unit==unit]
            for m in METHODS:
                s=d[d.method==m].groupby('SNR')[metric].mean().reindex([LABELS[n] for n in SNRs])
                if s.notna().any(): ax.plot(np.arange(len(s)),s.values,marker='o',label=m)
            ax.set_title(unit.replace('_',' '));ax.grid(alpha=.25);ax.set_xticks(np.arange(5),[LABELS[n] for n in SNRs]);ax.set_ylim(-.04,1.04)
            if metric=='fpr':ax.axhline(.05,ls='--',lw=1,color='gray')
        fig.supylabel(ylabel);fig.supxlabel('Added white-noise level (left to right = noisier)')
        hh,ll=axs[0,0].get_legend_handles_labels()
        fig.legend(hh,ll,ncol=len(hh),loc='lower center',bbox_to_anchor=(0.5,-.015))
        fig.tight_layout(rect=(0,.035,1,1));fig.savefig(out/filename,dpi=160,bbox_inches='tight');plt.close(fig)


def confusion_fig(df,out):
    units=sorted(df.unit.unique())
    fig,axs=plt.subplots(2,2,figsize=(9,7))
    for ax,u in zip(axs.flat,units):
        d=df[(df.unit==u)&(df.method=='maha')&(df.SNR=='Clean')]
        counts=np.array([[d.tn.mean(),d.fp.mean()],[d.fn.mean(),d.tp.mean()]])
        ax.imshow(counts,cmap='Blues');ax.set_title(f'{u}: clean Mahalanobis')
        ax.set_xticks([0,1],['Pred normal','Pred fault']);ax.set_yticks([0,1],['True normal','True fault'])
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{counts[i,j]:.1f}',ha='center',va='center',color='black')
    fig.suptitle('Mean confusion counts over repeated clip-level splits (not pooled exact counts)',y=1.01)
    fig.tight_layout();fig.savefig(out/'fig4_confusion_clean.png',dpi=160,bbox_inches='tight');plt.close(fig)


def source_shift(man, cfg, out, quick=False):
    # Cross-source normal-only check. HF and garage recordings are *not* confirmed same state/conditions.
    subset=man[(man.source=='kaggle')&(man.state=='idle')]
    normals=subset[subset.label==0]
    shifted={'Kaggle idle normal': normals,
             'Garage presumed normal':man[man.source=='garage'],
             'HF engine normal': man[(man.source=='hf')&(man.label==0)]}
    feats={}
    for key,block in shifted.items():
        if quick: block=block.head(55)
        arr=[]
        for i,row in block.iterrows():
            f,_=feature_and_windows(row,cfg,None,int(i),False)
            arr.append(f)
        feats[key]=np.nan_to_num(np.stack(arr))
    rows=[]
    for rep in range(3 if not quick else 1):
        rng=np.random.default_rng(900+rep)
        perm=rng.permutation(len(feats['Kaggle idle normal']))
        a=int(.6*len(perm));b=int(.8*len(perm))
        tr,ca,te=perm[:a],perm[a:b],perm[b:]
        model=fit_models(feats['Kaggle idle normal'][tr],rep)
        cal=baseline_scores(model,feats['Kaggle idle normal'][ca])
        for name,X in feats.items():
            targ=X[te] if name=='Kaggle idle normal' else X
            ss=baseline_scores(model,targ)
            for method in ['maha','pca_recon','knn','iforest']:
                thr=np.quantile(cal[method],.95)
                rows.append(dict(source=name,repeat=rep,method=method,n=len(targ),flag_rate=float(np.mean(ss[method]>thr))))
    d=pd.DataFrame(rows);d.to_csv(out/'source_shift_normal_flag_rates.csv',index=False)
    s=d.groupby(['source','method']).flag_rate.mean().unstack().reindex(shifted.keys())
    fig,ax=plt.subplots(figsize=(10,4))
    s.plot(kind='bar',ax=ax);ax.axhline(.05,color='gray',ls='--',label='5% target');ax.set_ylabel('Flag rate (not confirmed false-alarm rate)')
    ax.set_title('Exploratory cross-source normal flagging: trained on Kaggle idle only')
    ax.tick_params(axis='x',rotation=0);fig.tight_layout();fig.savefig(out/'fig5_cross_source_flag_rate.png',dpi=160);plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--no-ae',action='store_true')
    ap.add_argument('--out',default='week4_out')
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--source-check',action='store_true',help='Optional exploratory cross-dataset normal-clip check')
    args=ap.parse_args()
    warnings.filterwarnings('ignore',category=UserWarning)
    cfg=w2.CFG.copy();cfg['demo']=False
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    man=w2.build_manifest(cfg)
    man['unit']=np.where(man.source=='kaggle','kaggle_'+man.state,np.where(man.source=='garage','garage',man.source))
    units=['kaggle_brakes','kaggle_idle','kaggle_startup','hf']
    rows=[]
    for unit in units:
        # Preserve original order; relative indices in the subset are 0..len-1
        sub=man[man.unit==unit].reset_index(drop=True)
        if args.quick:
            normals=sub[sub.label==0]
            faults=sub[sub.label==1]
            sub=pd.concat([normals.head(50),faults.groupby('fault',group_keys=False).head(35)],ignore_index=True)
        ni=np.flatnonzero(sub.label.to_numpy()==0)
        ai=np.flatnonzero(sub.label.to_numpy()==1)
        print(f'[{unit}] {len(ni)} normal, {len(ai)} fault clips; extracting clean/noisy features and windows...',flush=True)
        feat, win=extract_unit(sub,cfg,not args.no_ae)
        for rep in range(args.repeats if not args.quick else 1):
            rng=np.random.default_rng(501+rep)
            shuffled=rng.permutation(ni)
            a=int(.6*len(shuffled));b=int(.8*len(shuffled))
            tr,ca,te=shuffled[:a],shuffled[a:b],shuffled[b:]
            baseline=fit_models(feat[None][tr],seed=rep+11)
            cal_sc=baseline_scores(baseline,feat[None])[METHODS[0]] # overwritten below for all
            bclean=baseline_scores(baseline,feat[None])
            thresholds={m:float(np.quantile(bclean[m][ca],0.95)) for m in bclean}
            if not args.no_ae:
                ae=train_ae(win[None],tr,seed=rep+22,quick=args.quick)
                ae_clean=ae_scores(ae,win[None]);thresholds['dense_ae']=float(np.quantile(ae_clean[ca],.95))
            for noise in SNRs:
                bs=baseline_scores(baseline,feat[noise])
                if not args.no_ae:bs['dense_ae']=(ae_clean if noise is None else ae_scores(ae,win[noise]))
                for method,s in bs.items():
                    rows.append(summarize(s,thresholds[method],te,ai,unit,method,rep,noise))
            print(f'[{unit}] completed repeat {rep+1}/{args.repeats}',flush=True)
        pd.DataFrame(rows).to_csv(out/'metrics_per_run.csv',index=False)
        print(f'[{unit}] done',flush=True)
    d=pd.DataFrame(rows);d.to_csv(out/'metrics_per_run.csv',index=False)
    cols=['auc','accuracy','precision','recall','f1','fpr','fnr']
    s=d.groupby(['unit','method','SNR'],as_index=False)[cols].agg('mean')
    s.to_csv(out/'metrics_summary.csv',index=False)
    clean=s[s.SNR=='Clean'].sort_values(['unit','auc'],ascending=[True,False])
    clean.to_csv(out/'clean_model_ranking.csv',index=False)
    figures(d,out)
    confusion_fig(d,out)
    if args.source_check:
        source_shift(man,cfg,out,args.quick)
    (out/'run_metadata.txt').write_text('Data: Kaggle Car Diagnostics and Hugging Face engine WAV files from user project ZIP.\n'
        f'Repeats: {args.repeats if not args.quick else 1}; noise: added Gaussian white noise after preprocessing. SNRs: clean,20,10,5,0 dB.\n'
        'Clean NORMAL train-only fitting; clean held-out NORMAL calibrate at 95th percentile; same threshold under all noise conditions.\n'
        'Fault clips held out from fitting/calibration and used for testing. Each fault clip reused across repeats.\n'
        'Split unit is individual clip, not independently verified machine or source. Reported results may be optimistic.\n'
        'Week3 dense autoencoder uses 64x32 log-mel windows, 256-16-256 MLPRegressor, trained normal-only; exact new training each repeat.\n'
        'Reference source differences cannot establish cross-machine generalization; other-source normals are a domain-shift screening check.\n')
    print('\nCLEAN RESULTS:');print(clean[['unit','method','auc','fpr','recall','f1']].round(3).to_string(index=False))
    print('\nFILES WRITTEN:',out.resolve(),flush=True)

if __name__=='__main__': main()
