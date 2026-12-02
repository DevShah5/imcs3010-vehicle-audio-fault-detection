import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))
"""Audit previous model predictions for domain shift, source confounding and data quality.
Usage:
 python code/audit_predictions.py --predictions path/to/individual_scores.csv --quality path/to/audio_quality_manifest.csv --manifest path/to/selected_manifest.csv --out audit_results
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--quality');p.add_argument('--manifest');p.add_argument('--out',default='audit_results');a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(a.predictions)
 necessary={'variant','model','label','raw_anomaly_score','predicted_fault'}
 if not necessary.issubset(df):raise ValueError(f'prediction CSV missing {necessary-set(df)}')
 summaries=[]
 for (variant,method),g in df[df.label.astype(str).isin(['0','1'])].groupby(['variant','model']):
  normal=g[g.label.astype(str)=='0'];fault=g[g.label.astype(str)=='1'];s={ 'variant':variant,'model':method,'n_normal':len(normal),'n_faulty':len(fault),'median_normal_score':normal.raw_anomaly_score.median(),'median_fault_score':fault.raw_anomaly_score.median(),'fpr':normal.predicted_fault.mean(),'fault_recall':fault.predicted_fault.mean()};summaries.append(s)
  fig,ax=plt.subplots(figsize=(8,4));values=[normal.raw_anomaly_score.to_numpy(),fault.raw_anomaly_score.to_numpy()]
  values=[v[np.isfinite(v)] for v in values]
  ax.boxplot([np.log10(np.maximum(v,1e-9)) for v in values],tick_labels=[f'Labelled normal (n={len(normal)})',f'Labelled faulty (n={len(fault)})'],showfliers=True)
  ax.set_ylabel('log10 anomaly score (model-specific units)');ax.set_title(f'{variant} / {method} — external evaluation');fig.tight_layout();fig.savefig(out/f'log_scores_{variant}_{method}.png',dpi=150);plt.close(fig)
 pd.DataFrame(summaries).to_csv(out/'score_summary.csv',index=False)
 notes=['CROSS-DATASET AUDIT — not a new model evaluation.','Do not select a threshold or model using these already inspected external test labels.','ROC-AUC < 0.5 is a score-ordering failure: calibrating a threshold alone cannot fix ranking.','Scores may be incomparable across model variants because their numeric scales differ.']
 if a.quality and Path(a.quality).exists():
  q=pd.read_csv(a.quality);q['quality_flags']=q.quality_flags.fillna('missing');q.groupby(['source_partition','quality_flags'],dropna=False).size().rename('n').to_csv(out/'quality_counts.csv');notes.append('Quality flags are heuristic, not proof of invalid labels. Use predefined exclusion rules; show exclusions.')
 if a.manifest and Path(a.manifest).exists():
  m=pd.read_csv(a.manifest);notes.append('Source manifest fields: '+', '.join(m.columns))
  for sourcecol in ('source_dataset','original_source','source_group','source','group'):
   for labelcol in ('label','class','target'):
    if sourcecol in m and labelcol in m:
     pd.crosstab(m[sourcecol],m[labelcol]).to_csv(out/'source_by_label.csv');notes.append(f'Source vs label cross-tab generated from {sourcecol}/{labelcol}; if each class is a different source, results are confounded.');break
   else:continue
   break
 (out/'AUDIT_NOTES.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8')
 print('\n'.join(notes));print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':main()
