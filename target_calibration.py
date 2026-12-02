import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))
"""Safe, labelled-healthy reference adaptation and honest single WAV screening.

This does NOT create ground-truth labels or guarantee fault diagnosis.
Create a reference set ONLY from independently verified HEALTHY cars in the same
operating state as the future test recording. Do not use KweriMoto test files.

Run:
 python code/target_calibration.py calibrate --model path/to/original_maha.joblib --healthy-dir path/to/verified_healthy --output path/to/adapted.joblib
 python code/target_calibration.py predict --model path/to/adapted.joblib --wav path/to/new_idle.wav
 python code/target_calibration.py batch --model path/to/adapted.joblib --input-dir path/to/unseen_clips --out predictions.csv
"""
import argparse,sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from week5_generalization import extract_one, features_from_dict, scores, files_in

def score_record(model, path):
    feat,quality=extract_one(path)
    v=features_from_dict(feat,model['variant']).reshape(1,-1)
    score=float(scores(model['model'],v,model['method'])[0])
    return score, quality

def fingerprint(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def screen(model,path):
    score,q=score_record(model,path)
    calibration=np.asarray(model.get('calibration_scores',[]),float)
    thr=float(model['threshold'])
    percentile=float(100*np.searchsorted(np.sort(calibration),score,side='right')/len(calibration)) if len(calibration) else None
    flags=q['quality_flags']
    if flags!='ok': verdict='UNRELIABLE_AUDIO'
    elif model.get('adaptation',{}).get('enabled') and score > thr: verdict='ANOMALOUS_FOR_REFERENCE'
    elif score>thr: verdict='ANOMALOUS_FOR_TRAINING_SOURCE'
    else: verdict='NORMAL_LIKE'
    return dict(path=str(path),verdict=verdict,anomaly_score=score,threshold=thr,calibration_percentile=percentile,quality_flags=flags,duration_s=q['duration_s'],rms=q['rms'],adapted_reference=bool(model.get('adaptation',{}).get('enabled')))

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    ca=sub.add_parser('calibrate');ca.add_argument('--model',required=True);ca.add_argument('--healthy-dir',required=True);ca.add_argument('--output',required=True);ca.add_argument('--max-fpr',type=float,default=.05);ca.add_argument('--vehicle-manifest',help='Optional CSV with filename,vehicle_id,verified_healthy,operating_state columns')
    pr=sub.add_parser('predict');pr.add_argument('--model',required=True);pr.add_argument('--wav',required=True)
    ba=sub.add_parser('batch');ba.add_argument('--model',required=True);ba.add_argument('--input-dir',required=True);ba.add_argument('--out',required=True)
    a=ap.parse_args();model=joblib.load(a.model)
    if a.cmd=='calibrate':
        if not (0<a.max_fpr<=.20):raise ValueError('--max-fpr must be in (0,0.2]')
        paths=files_in(a.healthy_dir)
        if a.vehicle_manifest:
            meta=pd.read_csv(a.vehicle_manifest)
            required={'filename','vehicle_id','verified_healthy','operating_state'}
            if not required.issubset(meta.columns):raise ValueError(f'Vehicle CSV missing {required-set(meta.columns)}')
            meta['filename']=meta.filename.astype(str)
            selected=meta[meta.verified_healthy.astype(str).str.lower().isin(['true','1','yes']) & (meta.operating_state.astype(str).str.lower()=='idle')]
            selected_names=set(selected.filename)
            if not all(p.name in selected_names for p in paths):raise ValueError('Some reference WAV files are not marked verified healthy + idle in vehicle manifest')
            if selected[selected.filename.isin([p.name for p in paths])].vehicle_id.nunique()<2:raise ValueError('Reference audio must contain >=2 verified distinct vehicle_id values')
        if len(paths)<15:raise ValueError('Need >=15 independent, verified healthy reference clips. Ideally multiple vehicles/sessions.')
        sc=[];good=[];bad=[]
        for p in paths:
            try:
                s,q=score_record(model,p)
                if q['quality_flags']=='ok':sc.append(s);good.append(p)
                else:bad.append((str(p),q['quality_flags']))
            except Exception as e:bad.append((str(p),str(e)))
        if len(sc)<15:raise ValueError(f'Only {len(sc)} quality-passing clips (<15), cannot calibrate')
        # Reference clips must be distinct from any future evaluation clips.
        threshold=float(np.quantile(sc,1-a.max_fpr))
        model['threshold']=threshold
        model['calibration_scores']=np.sort(np.asarray(sc,float))
        model['adaptation']=dict(enabled=True,n_healthy=len(sc),n_rejected=len(bad),target_fpr=a.max_fpr,reference_sha256=[fingerprint(p) for p in good],note='Healthy-only reference calibration. Apparent target FPR on reference is NOT independently measured test FPR. Do not test on reference files.')
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);joblib.dump(model,out)
        print(json.dumps(dict(saved=str(out),n_healthy=len(sc),n_bad=len(bad),new_threshold=threshold,warning='Threshold fitted to these verified healthy clips. NEVER count them as independent test data; this does not fix score ranking.'),indent=2))
    elif a.cmd=='predict':
        if model.get('adaptation',{}).get('enabled') and fingerprint(a.wav) in model['adaptation']['reference_sha256']:
            raise ValueError('This file was used for reference calibration, not an independent test')
        print(json.dumps(screen(model,a.wav),indent=2))
    else:
        ps=files_in(a.input_dir);ref=set(model.get('adaptation',{}).get('reference_sha256',[]))
        rows=[]
        for p in ps:
            if ref and fingerprint(p) in ref:
                rows.append(dict(path=str(p),verdict='EXCLUDED_REFERENCE_AUDIO'));continue
            try:rows.append(screen(model,p))
            except Exception as e:rows.append(dict(path=str(p),verdict='READ_ERROR',error=str(e)))
        out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out,index=False)
        print(f'Wrote {len(rows)} predictions to {out}; results are screening, not ground-truth diagnoses')
if __name__=='__main__':main()
