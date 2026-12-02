"""Week 5 cross-dataset anomaly detection evaluation.

Use ORIGINAL labelled normal idle audio for training + calibration. Never train
or calibrate using external test audio/labels. Compares original full features
with a preset source-resistant feature set (spectral local contrasts + temporal
variability). No cross-dataset accuracy is guaranteed.

From IMCS3010Project root:
 python Week5_Generalization_Upgrade/code/week5_generalization.py --train-normal data/car_diagnostics/normal_engine_idle --train-faulty data/car_diagnostics/low_oil data/car_diagnostics/serpentine_belt data/car_diagnostics/power_steering --external-dir Week5_Integrated_KweriMoto_Petrol/Week5_Deliverables/external_test/kwerimoto --out week5_generalization_out

Requires: numpy scipy soundfile pandas matplotlib scikit-learn joblib.
"""
from __future__ import annotations
import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import week2_pipeline as w2

AUDIO_EXT={'.wav','.flac','.ogg','.mp3','.m4a'}
CFG={k:w2.CFG[k] for k in ('sr','max_seconds','f_lo','f_hi','n_bands')}

def files_in(path):
    p=Path(path)
    if not p.exists():raise FileNotFoundError(f'Missing: {p}')
    return sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in AUDIO_EXT)

def extract_one(path):
    y,sr=w2.read_audio(str(path))
    if y.ndim>1:y=y.mean(axis=1)
    rms=float(np.sqrt(np.mean(y.astype(float)**2))) if len(y) else 0.
    duration=len(y)/sr if sr else 0
    peak=float(np.max(np.abs(y))) if len(y) else 0.
    issues=[]
    if duration<1.:issues.append('short_under_1_second')
    if rms<.0005:issues.append('near_silent')
    if peak>=.999:issues.append('possible_clipping')
    if len(y)<200:raise ValueError('Too few audio samples')
    y=w2.preprocess(y,sr,CFG)
    f,_,_=w2.extract(y,CFG)
    return f,dict(duration_s=duration,rms=rms,peak=peak,quality_flags=';'.join(issues) if issues else 'ok')

def features_from_dict(feats,variant):
    if variant=='original':return np.array(list(feats.values()),float)
    # Select in advance without consulting KweriMoto ground-truth labels.
    # local spectral differences reduce the impact of broad mic frequency coloration
    bands=np.array([feats[f'band_{i:02d}'] for i in range(CFG['n_bands'])],float)
    smooth=np.convolve(np.pad(bands,(2,2),mode='edge'),np.ones(5)/5,mode='valid')
    local=(bands-smooth)
    # MFCC standard deviations capture within-clip variability, unlike their mean
    # which strongly encodes microphone / vehicle-specific average timbre.
    mfcc_std=np.array([feats[f'mfcc_s{i:02d}'] for i in range(1,13)],float)
    time=np.array([feats[k] for k in ('temp_kurtosis','temp_zcr','temp_flux_mean','temp_flux_std','temp_rhythm')],float)
    spectral=np.array([feats[k] for k in ('shape_flatness','shape_highband_ratio','peak_max_prominence_db','peak_to_median_db')],float)
    return np.r_[local,mfcc_std,time,spectral]

def batch(paths):
    records=[]
    for i,p in enumerate(paths):
        try:f,q=extract_one(p); records.append((str(p),f,q,None))
        except Exception as e:records.append((str(p),None,dict(duration_s=np.nan,rms=np.nan,peak=np.nan,quality_flags='read_error'),str(e)))
        if (i+1)%75==0: print(f'Processed {i+1}/{len(paths)} recordings',flush=True)
    return records

def matrix(records,variant):
    successful=[r for r in records if r[1] is not None]
    return np.nan_to_num(np.array([features_from_dict(r[1],variant) for r in successful],float),nan=0,posinf=0,neginf=0),successful

def fit(X):
    scaler=RobustScaler(quantile_range=(10,90)).fit(X)
    Z=np.clip(scaler.transform(X),-20,20)  # train-fitted, winsorized robust standardized features
    maha=LedoitWolf().fit(Z)
    pca=PCA(n_components=.90,svd_solver='full').fit(Z)
    return dict(scaler=scaler,maha=maha,pca=pca)

def scores(bundle,X,method):
    z=np.clip(bundle['scaler'].transform(X),-20,20)
    if method=='maha':return bundle['maha'].mahalanobis(z)
    if method=='pca_recon':return ((z-bundle['pca'].inverse_transform(bundle['pca'].transform(z)))**2).sum(axis=1)
    raise ValueError(method)

def metrics(y,s,thr):
    pred=(s>thr).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(n=len(y),n_normal=int((y==0).sum()),n_faulty=int((y==1).sum()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),roc_auc=float(roc_auc_score(y,s)) if len(set(y))==2 else None,accuracy=float(accuracy_score(y,pred)),precision=float(precision),recall=float(recall),f1=float(f1),fpr=float(fp/(tn+fp)) if tn+fp else None)

def cm_plot(stat,name,out):
    c=np.array([[stat['tn'],stat['fp']],[stat['fn'],stat['tp']]])
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(c,cmap='Blues',vmin=0)
    for i in range(2):
        for j in range(2):
            lab=[['TN: correct normal','FP: false alarm'],['FN: missed fault','TP: detected fault']][i][j]
            ax.text(j,i,f'{lab}\n{c[i,j]:d} clips',ha='center',va='center',color='white' if c[i,j]>.6*max(c.max(),1) else '#142a42')
    ax.set_xticks([0,1],['Pred normal','Pred faulty']);ax.set_yticks([0,1],['Actual normal','Actual faulty']);ax.set_title(f'{name}\nN={stat["n"]}: {stat["n_normal"]} normal, {stat["n_faulty"]} faulty');fig.colorbar(im,ax=ax,label='Clip counts');fig.tight_layout();fig.savefig(out/f'confusion_{name}.png',dpi=155);plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train-normal',required=True);ap.add_argument('--train-faulty',nargs='*',default=[])
    ap.add_argument('--external-dir',required=True);ap.add_argument('--out',default='week5_generalization_out');ap.add_argument('--seed',type=int,default=507)
    ap.add_argument('--petrol-dir',help='Optional UNLABELLED real-engine set; scores only, no accuracy')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    normal_paths=files_in(args.train_normal)
    if len(normal_paths)<25:raise ValueError('Need at least 25 labelled normal train/calibration recordings')
    ext=Path(args.external_dir)
    ext_n=files_in(ext/'normal');ext_f=files_in(ext/'faulty')
    if not ext_n or not ext_f:raise ValueError('Need both external normal and faulty files')
    allpaths=normal_paths+ext_n+ext_f
    fault_paths=sum([files_in(p) for p in args.train_faulty],[])
    allpaths+=fault_paths
    petrol_paths=files_in(args.petrol_dir) if args.petrol_dir else []
    allpaths+=petrol_paths
    # Exact-file duplicate exclusion. Also detects overlap between dev and external data.
    def digest(p):
        h=hashlib.sha256()
        with open(p,'rb') as fh:
            for chunk in iter(lambda:fh.read(1048576),b''):h.update(chunk)
        return h.hexdigest()
    train_hash={digest(p) for p in normal_paths+fault_paths}
    dup=[str(p) for p in ext_n+ext_f if digest(p) in train_hash]
    if dup:raise ValueError(f'External/test WAV byte-identical to development: {dup[:5]}')
    rng=np.random.default_rng(args.seed)
    perm=rng.permutation(len(normal_paths));ncal=max(10,round(.2*len(perm)));nheld=max(10,round(.2*len(perm)))
    cal_paths=[normal_paths[i] for i in perm[:ncal]];held_paths=[normal_paths[i] for i in perm[ncal:ncal+nheld]];tr_paths=[normal_paths[i] for i in perm[ncal+nheld:]]
    print(f'Normal training={len(tr_paths)}, normal calibration={len(cal_paths)}, internal held-out normal={len(held_paths)}, external={len(ext_n)} normal + {len(ext_f)} faulty; internal faulty={len(fault_paths)}',flush=True)
    cache={str(p):r for p,r in zip(allpaths,batch(allpaths))}
    rows=[];pred_rows=[];quality=[]
    for origin,ps,label in [('train',tr_paths,0),('calibration',cal_paths,0),('internal_normal_test',held_paths,0),('original_faults',fault_paths,1),('external',ext_n,0),('external',ext_f,1),('petrol_unlabelled',petrol_paths,None)]:
        for p in ps:
            rr=cache[str(p)];quality.append(dict(path=str(p),source_partition=origin,reference_label=label,**rr[2],read_error=rr[3]))
    pd.DataFrame(quality).to_csv(out/'audio_quality_manifest.csv',index=False)
    for variant in ('original','source_resistant'):
        Xt,_=matrix([cache[str(p)] for p in tr_paths],variant); Xc,_=matrix([cache[str(p)] for p in cal_paths],variant)
        epaths=ext_n+ext_f;Xe,valid=matrix([cache[str(p)] for p in epaths],variant)
        ys=np.array([0 if Path(r[0]) in set(ext_n) else 1 for r in valid])
        mod=fit(Xt)
        for method in ('maha','pca_recon'):
            calib=scores(mod,Xc,method);thr=float(np.quantile(calib,.95))
            external=scores(mod,Xe,method);sta=metrics(ys,external,thr)
            rows.append(dict(variant=variant,model=method,source='kwerimoto_external',threshold=thr,**sta))
            cm_plot(sta,f'{variant}_{method}_external',out)
            if fault_paths:
                Xi,vi=matrix([cache[str(p)] for p in held_paths+fault_paths],variant)
                yi=np.array([0 if Path(r[0]) in set(held_paths) else 1 for r in vi])
                si=scores(mod,Xi,method);is_=metrics(yi,si,thr)
                rows.append(dict(variant=variant,model=method,source='internal_clip_holdout',threshold=thr,**is_))
                cm_plot(is_,f'{variant}_{method}_internal',out)
            pct=np.searchsorted(np.sort(calib),external,side='right')/len(calib)*100
            for r,y,s,pc in zip(valid,ys,external,pct):
                pred_rows.append(dict(variant=variant,model=method,path=r[0],label=int(y),raw_anomaly_score=float(s),calibration_percentile=float(pc),threshold=thr,predicted_fault=int(s>thr),quality_flags=r[2]['quality_flags']))
            joblib.dump(dict(model=mod,method=method,variant=variant,threshold=thr,calibration_scores=np.sort(calib),cfg=CFG,state='idle',note='No guarantee on new engine/source; original only normal idle training'),out/f'{variant}_{method}.joblib')
            if petrol_paths:
                Xp,pp=matrix([cache[str(p)] for p in petrol_paths],variant)
                sp=scores(mod,Xp,method)
                for r,s in zip(pp,sp):
                    pred_rows.append(dict(variant=variant,model=method,path=r[0],label='UNVERIFIED',raw_anomaly_score=float(s),calibration_percentile=float(np.searchsorted(np.sort(calib),s,side='right')/len(calib)*100),threshold=thr,predicted_fault=int(s>thr),quality_flags=r[2]['quality_flags']))
    pd.DataFrame(rows).to_csv(out/'model_comparison_external.csv',index=False)
    pd.DataFrame(pred_rows).to_csv(out/'individual_scores.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    (out/'README.txt').write_text('Original-vs-source-resistant feature experiment. Both representations selected before any dataset-specific threshold fitting. All model fits and thresholds use original normal idle recordings ONLY. External KweriMoto is a diagnostic test; its normal clips are from Revix, faulty from AudioSet, so source is confounded with label. Results on this already-inspected external set are exploratory, not final independent generalization evidence. No test-set threshold tuning. Petrol records are UNLABELLED and never counted as normal or faulty. Clip-level internal split, vehicle IDs unknown. The internal fault-class recordings are all in evaluation, not in training, and may have unknown relationships to original normal clips. Any model choice should be confirmed using a new independent labeled test set. Percentiles describe rarity relative to original normal calibration distribution, not probability of fault.\n')

if __name__=='__main__':main()
