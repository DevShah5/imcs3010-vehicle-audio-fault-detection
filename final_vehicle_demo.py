"""Final research demo: supervised state-specific real-car sound classification.

Train: python final_vehicle_demo.py train --data-root data/car_diagnostics --out final_models
Predict: python final_vehicle_demo.py predict --models final_models --state idle --wav example.wav
GUI: python final_vehicle_demo.py gui --models final_models
External audit: python final_vehicle_demo.py external --models final_models --state idle --test-dir external_test/kwerimoto

NOTE: Scores are not mechanical diagnoses. Kaggle split is by clip because independent
vehicle/session identifiers are unavailable; same-source holdout is not new-car validation.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix
from sklearn.neighbors import NearestNeighbors
from scipy.io import wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parent))
import week2_pipeline as w2
CFG={k:w2.CFG[k] for k in ('sr','max_seconds','f_lo','f_hi','n_bands')}
CLASSES={
 'idle':({'normal_engine_idle':0,'low_oil':1,'serpentine_belt':1,'power_steering':1}),
 'startup':({'normal_engine_startup':0,'dead_battery':1,'bad_ignition':1}),
 'brakes':({'normal_brakes':0,'worn_out_brakes':1})
}

def audio_features(path):
    y,sr=w2.read_audio(str(path))
    if y.ndim>1:y=y.mean(axis=1)
    if sr<=0 or len(y)<sr:raise ValueError('Clip shorter than 1 second or invalid audio')
    duration=len(y)/sr;rms=float(np.sqrt(np.mean(np.square(y.astype(float)))))
    peak=float(np.max(np.abs(y)))
    if rms<0.0005:raise ValueError('Audio nearly silent; unable to classify reliably')
    yy=w2.preprocess(y,sr,CFG)
    feats,_,_=w2.extract(yy,CFG)
    return np.asarray(list(feats.values()),dtype=float),{'duration_sec':round(duration,2),'rms':round(rms,6),'peak':round(peak,4)}

def metrics(y,p,proba):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    precision,recall,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    return dict(n=len(y),normal=int((y==0).sum()),faulty=int((y==1).sum()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),accuracy=float(accuracy_score(y,p)),auc=float(roc_auc_score(y,proba)),precision=float(precision),recall=float(recall),f1=float(f1),fpr=float(fp/(tn+fp)))

def preprocessing_fit(X):
    imp=SimpleImputer(strategy='median').fit(X)
    scaler=RobustScaler(quantile_range=(10,90)).fit(imp.transform(X))
    def process(X):return np.clip(scaler.transform(imp.transform(X)),-20,20)
    return imp,scaler,process

def load_training(root,state,cache_dir):
    root=Path(root);cache_dir.mkdir(parents=True,exist_ok=True)
    paths=[];labels=[];faults=[]
    for folder,label in CLASSES[state].items():
        pp=sorted((root/folder).glob('*.wav'))
        if not pp:raise FileNotFoundError(f'No WAV files under {root/folder}')
        for p in pp:paths.append(p);labels.append(label);faults.append(folder)
    X=[];valid=[];lab=[];fault=[];err=[]
    for i,p in enumerate(paths):
        cache=cache_dir/(hashlib.sha256((str(p.resolve())+str(p.stat().st_size)+str(p.stat().st_mtime_ns)).encode()).hexdigest()+'.joblib')
        try:
            if cache.exists():f=joblib.load(cache)
            else:f,_=audio_features(p);joblib.dump(f,cache)
            X.append(f);valid.append(str(p));lab.append(labels[i]);fault.append(faults[i])
        except Exception as e:err.append((str(p),str(e)))
        if (i+1)%75==0:print(f'{state}: extracted {i+1}/{len(paths)}',flush=True)
    return np.asarray(X),np.asarray(lab),np.asarray(valid),np.asarray(fault),err

def plot_cm(y,p,out,title):
    cm=confusion_matrix(y,p,labels=[0,1]);fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues')
    labels=[['TN: normal accepted','FP: false alarm'],['FN: missed fault','TP: detected fault']]
    for r in range(2):
      for c in range(2):ax.text(c,r,f'{labels[r][c]}\n{cm[r,c]}',va='center',ha='center',color='white' if cm[r,c]>cm.max()*.55 else 'black')
    ax.set_xticks([0,1],['Predicted normal','Predicted fault']); ax.set_yticks([0,1],['Actual normal','Actual faulty'])
    ax.set_title(f'{title}\nN={cm.sum()} | normal={cm[0].sum()} | faulty={cm[1].sum()}'); fig.colorbar(im,ax=ax,label='Number of clips');fig.tight_layout();fig.savefig(out,dpi=150);plt.close(fig)

def train(args):
    output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    result=[]
    for state in args.states:
        X,y,paths,fault,errors=load_training(args.data_root,state,output/'feature_cache')
        tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=73,stratify=y)
        # 20% of training used for validation/uncertainty threshold and model choice.
        tr,va=train_test_split(tr,test_size=.25,random_state=79,stratify=y[tr])
        imp,scaler,process=preprocessing_fit(X[tr]); A,B,C=process(X[tr]),process(X[va]),process(X[te])
        candidates={
          'ExtraTrees':ExtraTreesClassifier(n_estimators=200,max_features=.8,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=34),
          'GradientBoosting':HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=12,l2_regularization=5,learning_rate=.06,random_state=34)
        }
        scores=[]
        for name,mod in candidates.items():
            mod.fit(A,y[tr]);s=mod.predict_proba(B)[:,1]; scores.append((roc_auc_score(y[va],s),name,mod))
        _,name,model=max(scores,key=lambda t:t[0]);valp=model.predict_proba(B)[:,1]
        # Threshold selected only on validation, maximizing balanced accuracy, with no test labels.
        thresholds=np.linspace(.15,.85,71)
        threshold=max(thresholds,key=lambda t: ((valp[y[va]==1]>=t).mean()+(valp[y[va]==0]<t).mean())/2)
        testprob=model.predict_proba(C)[:,1];testpred=(testprob>=threshold).astype(int)
        testmetrics=metrics(y[te],testpred,testprob)
        # Unfamiliar-audio gate: nearest labeled-training feature-neighbor radius from held-out validation samples.
        nn=NearestNeighbors(n_neighbors=1,n_jobs=-1).fit(A)
        valdist=nn.kneighbors(B)[0].ravel()
        radius=float(np.quantile(valdist,.99)*1.5)
        # Model may still be wrong on external data; gate is heuristic, not domain-generalization guarantee.
        bundle=dict(state=state,imputer=imp,scaler=scaler,classifier=model,algorithm=name,threshold=float(threshold),neighbor=nn,ood_radius=radius,training_classes=CLASSES[state],test_type='clip-level, same source; not new vehicle',feature_config=CFG)
        joblib.dump(bundle,output/f'{state}_model.joblib')
        plot_cm(y[te],testpred,output/f'{state}_confusion_test.png',f'{state.title()} – held-out Kaggle clip test')
        for i in te:pass
        pd.DataFrame([dict(path=paths[i],actual_label=int(y[i]),fault_type=fault[i],fault_probability=float(s),prediction=int(p),set='held_out_test') for i,s,p in zip(te,testprob,testpred)]).to_csv(output/f'{state}_heldout_predictions.csv',index=False)
        result.append(dict(state=state,selected_algorithm=name,validation_auc=round(max(scores)[0],4),threshold=round(float(threshold),3),train_count=len(tr),validation_count=len(va),**testmetrics))
        print(f'{state}: {name}, test AUC={testmetrics["auc"]:.3f}, accuracy={testmetrics["accuracy"]:.3f}, n={testmetrics["n"]}',flush=True)
    pd.DataFrame(result).to_csv(output/'holdout_summary.csv',index=False)
    print('Saved models and results in',output.resolve())

def predict_one(models,state,wav):
    b=joblib.load(Path(models)/f'{state}_model.joblib');f,q=audio_features(wav)
    x=np.clip(b['scaler'].transform(b['imputer'].transform(f.reshape(1,-1))),-20,20)
    prob=float(b['classifier'].predict_proba(x)[0,1]);distance=float(b['neighbor'].kneighbors(x)[0][0,0]);unfamiliar=distance>b['ood_radius']
    label=('UNFAMILIAR AUDIO – result uncertain' if unfamiliar else ('FAULT-LIKE' if prob>=b['threshold'] else 'NORMAL-LIKE'))
    return dict(file=str(wav),state=state,result=label,model=b['algorithm'],fault_like_score=round(prob,4),decision_threshold=round(b['threshold'],4),feature_distance=round(distance,3),unfamiliar_threshold=round(b['ood_radius'],3),**q,warning='Research demo, not mechanical diagnosis. A fault-like score is not a validated probability of mechanical failure. Generalization to new recording sources is unproven.')

def external(args):
    root=Path(args.test_dir); paths=[(p,lab) for sub,lab in [('normal',0),('faulty',1)] for p in sorted((root/sub).glob('*.wav'))]
    records=[]
    for p,lab in paths:
      try:r=predict_one(args.models,args.state,p); records.append(dict(actual=lab,**r))
      except Exception as e:records.append(dict(actual=lab,file=str(p),error=str(e)))
    df=pd.DataFrame(records);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'external_predictions.csv',index=False)
    ok=df[df['fault_like_score'].notna()].copy() if 'fault_like_score' in df else pd.DataFrame()
    if len(ok):
      y=ok.actual.astype(int).to_numpy();p=(ok.fault_like_score.to_numpy()>=ok.decision_threshold.to_numpy()).astype(int)
      print('Exploratory external AUC',roc_auc_score(y,ok.fault_like_score) if len(set(y))==2 else 'N/A')
      print('Flagged unfamiliar:',int(ok.result.str.startswith('UNFAMILIAR').sum()),'of',len(ok))
      print('Threshold metrics WITHOUT abstention (not a trusted new-car accuracy):',metrics(y,p,ok.fault_like_score.to_numpy()) if len(set(y))==2 else 'N/A')
    print('External source labels may be confounded. Results in',out)

def gui(args):
    import tkinter as tk
    from tkinter import filedialog,ttk,messagebox
    root=tk.Tk();root.title('Vehicle Fault Detection — Research Demonstration');root.geometry('670x480')
    root.configure(bg='#102132')
    tk.Label(root,text='VEHICLE AUDIO FAULT DETECTOR',bg='#102132',fg='white',font=('Arial',20,'bold')).pack(pady=20)
    tk.Label(root,text='Choose an engine state, then upload a WAV recording.',bg='#102132',fg='#ccd5df',font=('Arial',11)).pack(pady=6)
    state=tk.StringVar(value='idle');statebox=ttk.Combobox(root,textvariable=state,values=['idle','startup','brakes'],state='readonly',width=24);statebox.pack(pady=8)
    filepath=tk.StringVar(value='No file selected')
    tk.Label(root,textvariable=filepath,bg='#102132',fg='#cce3fd',wraplength=630).pack(pady=12)
    output=tk.Text(root,width=77,height=11,font=('Consolas',10));output.pack(pady=12)
    def run():
      p=filedialog.askopenfilename(title='Select WAV audio',filetypes=[('WAV Audio','*.wav')]);
      if not p:return
      filepath.set(p)
      try:
        r=predict_one(args.models,state.get(),p)
        output.delete('1.0','end');output.insert('end',json.dumps(r,indent=2))
      except Exception as e:messagebox.showerror('Cannot classify audio',str(e))
    tk.Button(root,text='UPLOAD WAV AND ANALYZE',command=run,bg='#80E0AC',fg='#102132',font=('Arial',12,'bold'),padx=16,pady=10).pack()
    tk.Label(root,text='Research prototype • Cross-vehicle reliability is not established',bg='#102132',fg='#f9c67e').pack(pady=12)
    root.mainloop()

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--data-root',required=True);t.add_argument('--out',default='final_models');t.add_argument('--states',nargs='+',default=['idle','startup','brakes'],choices=['idle','startup','brakes'])
    p=sub.add_parser('predict');p.add_argument('--models',default='final_models');p.add_argument('--state',choices=['idle','startup','brakes'],required=True);p.add_argument('--wav',required=True)
    g=sub.add_parser('gui');g.add_argument('--models',default='final_models')
    e=sub.add_parser('external');e.add_argument('--models',default='final_models');e.add_argument('--state',choices=['idle','startup','brakes'],default='idle');e.add_argument('--test-dir',required=True);e.add_argument('--out',default='final_external_audit')
    a=ap.parse_args()
    if a.command=='train':train(a)
    elif a.command=='predict':print(json.dumps(predict_one(a.models,a.state,a.wav),indent=2))
    elif a.command=='external':external(a)
    else:gui(a)
if __name__=='__main__':main()
