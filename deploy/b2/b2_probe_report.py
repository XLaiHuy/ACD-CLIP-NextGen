from pathlib import Path
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score

p=Path('outputs_b2_probe')
manifest=json.loads((p/'manifest.json').read_text())
classes=list(manifest['rows'])
assert len(classes)==12
lines=['# VisA source diagnostic | synthetic anomalies only',
       'All 1,200 real anomalies were used in training. Selected 32 unseen normal files per class by path hash, excluding exact training duplicates by SHA-256. In each class 16 distinct files receive synthetic perturbations (line or ellipse, brightness or shifted texture), and 16 remain clean. The mask is the insertion footprint. Texture replacement can be inconspicuous and insertions may fall on background. No claim of real-defect validation.',
       'E20 core, BF16, TF32 off. No retraining. Macro by class, full-resolution AP and PRO at FPR ≤ 0.30 with the repository PRO implementation. Hits are totals over 192 masks. Lost/gained are relative to A. Stability is sign agreement with A on 100,000 sampled cross-image pixel pairs per class, excluding ties in A. Uniform sampling favors background pairs. Fixed blend averages probabilities. Bounded uses ε=0.5, τ=0.1, stage probabilities decoded independently. Detection always uses 0.5 CLS + 0.5 max(A).']
for arch in ['arch3','arch1']:
    d=json.loads((p/f'{arch}.json').read_text())
    assert len(d['rows'])==60
    det=[]
    for cls in classes:
        A,R,s,t,c,m=torch.load(p/f'{arch}_{cls}.pt',weights_only=True)
        y=m.flatten(1).any(1).numpy()
        assert y.sum()==16
        q=(.5*c+.5*A.flatten(1).amax(1)).numpy()
        det.append([roc_auc_score(y,q),average_precision_score(y,q)])
    auc,ap=100*np.mean(det,axis=0)
    lines+=['',f'## {arch}',f'Fixed image AUROC / AP {auc:.3f} / {ap:.3f} for every method.','',
            '|Method|AP|PRO|Hits|Lost|Gained|Stable %|','|---|---|---|---|---|---|---|']
    for name,v in d['summary'].items():
        lines.append(('|'+name+'|{AP:.3f}|{PRO:.3f}|{hits}|{lost}|{gained}|{stable:.3f}|').format(**v))
    lines+=['','Paired bootstrap over 12 classes (10,000 draws). These descriptive intervals omit seed and synthetic-generator uncertainty.','']
    rng=np.random.default_rng(0)
    idx=rng.integers(12,size=(10000,12))
    for method in ['bounded','agreement']:
        for ref in ['A','blend']:
            for metric in ['AP','PRO']:
                def get(key):
                    return np.array([r[metric] for r in d['rows'] if r['method']==key])
                delta=get(method)-get(ref)
                lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
                lines.append(f'- {method} vs {ref}, {metric} {delta.mean():+.3f} pp [{lo:+.3f}, {hi:+.3f}], wins {sum(delta>0)}/12')
(p/'probe.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[3:]))
