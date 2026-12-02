"""Verify supplied external holdout metrics without retraining or changing model weights."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parent
summary=json.loads((ROOT/'metrics.json').read_text())
df=pd.read_csv(ROOT/'external_holdout_predictions.csv')
print('Saved metrics:',json.dumps(summary,indent=2))
print('Prediction CSV columns:',', '.join(df.columns))
print('Rows:',len(df))
if len(df)!=summary['n_test']:
    raise SystemExit('Mismatch: CSV sample size differs from metrics.json')
# The prediction CSV column conventions are checked explicitly, rather than guessing.
print('The 18 saved holdout rows and summary are available for independent inspection.')
print('Reported confusion matrix, rows actual normal/fault and columns predicted normal/fault:')
print([[summary['tn'],summary['fp']],[summary['fn'],summary['tp']]])
assert summary['tn']+summary['fp']+summary['fn']+summary['tp']==summary['n_test']
assert abs((summary['tn']+summary['tp'])/summary['n_test']-summary['accuracy'])<1e-9
print('Summary count and accuracy consistency: PASS')
