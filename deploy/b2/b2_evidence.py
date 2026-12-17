"""Count upstream modules and check matched controls. No Scenario B model."""
import csv,json,sys
from pathlib import Path
from types import SimpleNamespace
import torch
from src.b1_report import REF,ALIASES,summarize,read
import runpy,types
# Constructor only. The optional inference blur dependency is absent on ai1.
from unittest.mock import patch
with patch.dict(sys.modules,{'kornia.filters':types.SimpleNamespace(gaussian_blur2d=None)}):
    from b2_upstream.model.adapter import ACDCLIP

model=ACDCLIP(SimpleNamespace(visual=None),n_groups=2)
counts={f'{side}.{key}':sum(p.numel() for p in layer.parameters()) for side in ('image_adapter','text_adapter') for key,layer in getattr(model,side).items()}
total=sum(counts.values())
assert total==sum(p.numel() for p in model.parameters())
fusion=sum(p.numel() for n,p in model.named_parameters() if 'fusion_conv' in n)
print(counts,total,fusion,total-fusion)
root=Path('outputs_c2_v12_e20_s0')
ref=Path('outputs_b05_v12_e20_s0')
def argv(p):
    a=json.loads((p/'train_argv.json').read_text())
    a[a.index('--save_path')+1]='OUT'
    return a
a,b=argv(root),argv(ref)
assert a[a.index('--lr_gamma')+1]=='0.90' and b[b.index('--lr_gamma')+1]=='0.85'
a[a.index('--lr_gamma')+1]='0.85'
assert a==b
protocol,base=[json.loads((p/'protocol.json').read_text()) for p in [root,ref]]
assert all(protocol[k]==base[k] for k in base if k not in ('commits','flags_sha256','runner_sha256'))
pub={(r['dataset'],r['level']):(float(r['auc']),float(r['ap'])) for r in csv.DictReader((REF/'published_reference_registry.csv').open()) if r['method']=='ACD-CLIP (N=2)'}
P={(d,l):pub[n,l] for d,n in ALIASES.items() for l in ['pixel','image'] if (n,l) in pub}
P['Med-6','pixel']=(92.32,46.78)
P['Med-3','image']=(77.90,79.00)
B=json.loads((REF/'b0_e20.json').read_text())
bm=summarize(B,False)
print('B0',bm)
print('counterfactual',bm['Med-6','pixel'][1]+(54.60-bm['Brain','pixel'][1])/6)
audit=Path('nextgen_acd_clip/outputs/audit')
(audit/'b2_base.json').write_text(json.dumps(dict(B0={str(k):v for k,v in bm.items()},counts=counts,total=total,fusion=fusion,protocol=protocol),indent=2))
if '--final' not in sys.argv: sys.exit()
assert (root/'audit_report.md').read_text().count('**PASS**')==4
h=json.loads((root/'checkpoints/train_history.json').read_text())
assert len(h)==20 and all(x['steps']==541 and x['non_finite_skips']==0 for x in h)
lines=['# C2 control | AUROC / AP (%)','Published N=2 is a fixed reference across both decoder settings. B-0 is E20. B-0.5 and Arch-2 match the epoch, arm and decoder of C2. Last columns are AP differences in points.']
for e in (20,12):
    for arm in ['core','posthoc_peer']:
        f=f'e{e}_{arm}'
        r=read(root/f)
        assert len(r)==42 and len({(x['target_dataset'],x['score_rule'],'domain_agnostic' in x['run_id']) for x in r})==42
        assert all(x['status']=='COMPLETED' and x['epoch']==e and x['seed']==0 and x['pixel_stride']==1 and x['metric_thresholds'] is None and x['evaluator_mode']=='benchmark_exact' for x in r)
        for ag in (False,True):
            entries=[P]+[summarize(x,ag) for x in (B,read(ref/f),r,read(Path('outputs_b1_3archs_s0/arch2')/f))]
            lines+=['',f"## E{e} {arm} "+('Agnostic' if ag else 'Domain ACD'),'','|Metric|Published N=2|B-0|B-0.5|C2|Arch-2|C2 − B-0.5|Arch-2 − C2|','|---|---|---|---|---|---|---|---|']
            for k in entries[3]:
                vals=[x[k] for x in entries]
                lines.append('|'+' '.join(k)+'|'+'|'.join(f'{u:.2f} / {v:.2f}' for u,v in vals)+f'|{vals[3][1]-vals[2][1]:+.2f}|{vals[4][1]-vals[3][1]:+.2f}|')
(root/'C2_comparison.md').write_text('\n'.join(lines)+'\n')
