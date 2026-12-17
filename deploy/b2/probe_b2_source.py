"""VisA held-out normals, synthetic masks only. Never a zero-shot benchmark."""
import hashlib,json,tempfile,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
import run_b1_3archs as runner
from src import data,evaluate,b1
from src.metrics import ExactBinaryAccumulator,StreamingPROAccumulator
from unittest.mock import patch

out=Path('outputs_b2_probe')
out.mkdir(exist_ok=True)
root=data.DATA_PATH['VisA']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
train=data.load_manifest('VisA')
used={row['image_path'] for row in train}
real={str(p.relative_to(root)) for p in root.glob('*/Data/Images/Anomaly/*') if p.is_file()}
assert len(real)==1200 and real<=used
hashes={digest(root/p) for p in used}
classes=sorted(set(r['class_name'] for r in train))
assert len(classes)==12
chosen={}
for cls in classes:
    paths=sorted(root.glob(cls+'/Data/Images/Normal/*.JPG'),key=lambda p:hashlib.sha256(str(p.relative_to(root)).encode()).digest())
    rows=[]
    for p in paths:
        if str(p.relative_to(root)) in used: continue
        h=digest(p)
        if h in hashes: continue
        hashes.add(h)
        rows.append(dict(image_path=str(p.relative_to(root)),label=0,class_name=cls,sha=h))
        if len(rows)==32: break
    assert len(rows)==32,cls
    chosen[cls]=rows
config=dict(rows=chosen,real_heldout=len(real-used),epsilon=.5,tau=.1,blend=.5,synthetic=True)
print('source',len(used),len(real),len(real-used),flush=True)
(out/'manifest.json').write_text(json.dumps(config,indent=2))
def images(cls):
    ds=data.ZSADTestDataset('VisA',rows=chosen[cls])
    x=torch.stack([s['image'] for s in ds])
    n=x.shape[-1]
    masks=torch.zeros(32,n,n,dtype=torch.bool)
    rng=np.random.default_rng(classes.index(cls))
    for i in range(16):
        u,v=map(int,rng.integers(80,n-80,2))
        im=Image.new('L',(n,n))
        d=ImageDraw.Draw(im)
        if i%2: d.line((u-45,v-24,u+45,v+24),fill=1,width=4+2*(i%4))
        else:
            w=12+6*(i%6)
            d.ellipse((u-w,v-w,u+w,v+w),fill=1)
        m=masks[i]=torch.from_numpy(np.array(im)>0)
        if i%4<2: x[i,:,m]+= (.45 if i<8 else -.45)
        else: x[i,:,m]=x[i].roll(70,-1)[:,m]
        mean=torch.tensor(data.CLIP_MEAN)[:,None,None]
        std=torch.tensor(data.CLIP_STD)[:,None,None]
        x[i]=((x[i]*std+mean).clamp(0,1)-mean)/std
    return x,masks

@torch.no_grad()
def cache(arch):
    runner.strict_precision(torch.device('cuda'))
    ck=Path('outputs_b1_3archs_s0')/arch/'checkpoints/adapter_e20.pth'
    # Load for a distinct, hash-checked source diagnostic cohort only.
    model,_=evaluate.load_model_from_checkpoint(ck,target_dataset='VisA_unseen_normals_synthetic',device=torch.device('cuda'))
    evaluate.apply_eval_overrides(model,'VisA',eval_decoder_mode='domain_acd')
    def capture(module,args):
        stages.append(args[0])
    hook=model.decoder.register_forward_pre_hook(capture)
    for cls in classes:
        x,m=images(cls)
        batches=[]
        for batch in x.split(4):
            stages=[]
            with torch.autocast('cuda',dtype=torch.bfloat16),patch.object(b1,'peak_preserve',lambda a,r:a):
                a,det=model.forward_predict(batch.cuda(),dataset_name='VisA',class_names=[cls]*4,test_mode=True)
            assert len(stages)==2
            batches.append(([torch.stack(t).float().cpu() for t in stages],det.float().cpu(),a.cpu()))
        stages=[]
        anchor,raw=[torch.cat([v[0][j] for v in batches],1) for j in (0,1)]
        cls_score=torch.cat([v[1] for v in batches])
        def decode(t):
            return model.decoder(list(t.cuda()),img_size=model.img_size,test_mode=True,return_probs=False).cpu()
        A=decode(anchor)
        assert torch.allclose(A,torch.cat([v[2] for v in batches]),atol=1e-5)
        torch.save((anchor,raw,cls_score,m),out/f'{arch}_{cls}_logits.pt')
        torch.save((A,decode(raw),decode(anchor[:1]),decode(anchor[1:]),cls_score,m),out/f'{arch}_{cls}.pt')
        print('cached',arch,cls,flush=True)
    hook.remove()

def score(arch):
    rows=[]
    for cls in classes:
        A,R,s,t,det,m=torch.load(out/f'{arch}_{cls}.pt',weights_only=True)
        coupled=.5*det+.5*A.flatten(1).amax(1)
        a,r=[torch.logit(v,eps=1e-7) for v in (A,R)]
        delta=.5*torch.tanh((r-a)/.5)
        maps=dict(A=A,R=R,blend=(A+R)*.5,bounded=(a+delta).sigmoid(),agreement=(a+delta*torch.exp(-abs(s-t)/.1)).sigmoid())
        # 100k cross-image pairs per class. Ties in the anchor are excluded.
        rng=np.random.default_rng(classes.index(cls))
        n=A[0].numel()
        i=rng.integers(32*n,size=100000)
        j=((i//n+rng.integers(1,32,size=len(i)))%32)*n+rng.integers(n,size=len(i))
        def order(v):
            return torch.sign(v.flatten()[i]-v.flatten()[j])
        def hit(v):
            return m.flatten(1).gather(1,v.flatten(1).argmax(1,keepdim=True)).flatten()
        h=hit(A)
        ref=order(A)
        for name,v in maps.items():
            with tempfile.TemporaryDirectory() as tmp:
                ap=ExactBinaryAccumulator(Path(tmp)/'bin')
                pro=StreamingPROAccumulator(Path(tmp)/'pro')
                ap.update(v,m)
                pro.update(v,m)
                k=hit(v)
                row=dict(cls=cls,method=name,AP=100*ap.compute()[1],PRO=100*pro.compute(),hits=int(k.sum()),lost=int((h&~k).sum()),gained=int((~h&k).sum()),stable=100*float((order(v)[ref!=0]==ref[ref!=0]).double().mean()),det_mean=float(coupled.mean()))
                rows.append(row)
        print('scored',arch,cls,flush=True)
    summary={key:{f:float(np.mean([v[f] for v in rows if v['method']==key])) if f not in ('hits','lost','gained') else sum(v[f] for v in rows if v['method']==key) for f in list(rows[0])[2:]} for key in maps}
    print(summary,flush=True)
    (out/f'{arch}.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
for arch in ['arch3','arch1']:
    if '--score' not in sys.argv: cache(arch)
    if '--cache' not in sys.argv: score(arch)
