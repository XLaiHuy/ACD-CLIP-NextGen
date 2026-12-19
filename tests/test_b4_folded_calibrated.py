import torch
from torch import nn
import pytest
from src.b4_folded_calibrated import CalibratedFolded, load_adapter
from src.scenario_b import weights, normal_loss, update_ema


def make(arm):
    clip = nn.Module()
    clip.visual = nn.Module()
    clip.visual.ln_post = nn.LayerNorm(1024)
    clip.visual.proj = nn.Parameter(torch.randn(1024,768)/32)
    return CalibratedFolded(clip,None,arm)


@pytest.mark.parametrize("arm,count,coef", [("S1",2445324,.02),("S2",2445324,.05),("S3",2561038,.02)])
def test_budget_and_detection(arm,count,coef):
    torch.manual_seed(42)
    m=make(arm)
    assert m.count_trainable_parameters()==count<=2600000 and m.lambda_norm_sem==coef
    torch.testing.assert_close(m.calibration[:,0].exp(),torch.full((2,),10.))
    assert not m.calibration[:,1].any()
    grids=[]
    cls=[]
    proto=[]
    for i,adapter in enumerate(m.image_adapter["lora_adapters"]):
        x=torch.randn(49,3,1024)
        g=m.image_adapter["m_i_w"][i](x,adapter(x)).transpose(0,1)
        grids.append(g)
        c=torch.randn(3,1024,requires_grad=True)
        cls.append(c)
        with torch.no_grad():
            head=m.image_adapter["det_proj"][i]
            ln=m.image_adapter["det_layer_norms"][i]
            if arm=="S3":
                d=nn.functional.normalize(head(torch.cat([c[:,None],g],1),out_ln=ln),dim=-1)
                v=(d[:,0]+d[:,1:].mean(1))/2
            else:
                v=nn.functional.normalize(ln(head(g)),dim=-1).mean(1)
            # Controlled unit prototypes with exactly 0.03 unscaled margin.
            u=nn.functional.normalize(v,dim=-1)
            z=torch.randn_like(u)
            z=nn.functional.normalize(z-(z*u).sum(-1,keepdim=True)*u,dim=-1)
            a=.015/v.norm(dim=-1,keepdim=True)
            b=z*(1-a.square()).sqrt()
            proto.append(torch.stack([b-a*u,b+a*u],-1))
    t=torch.stack(proto).requires_grad_()
    logits=m.detection((grids,cls if arm=="S3" else None),t,20)
    torch.testing.assert_close(logits,torch.full((3,),.3),atol=1e-5,rtol=1e-5)
    nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([0.,1.,0.])).backward()
    assert t.grad.abs().sum()>0 and m.calibration.grad.abs().min()>0
    for adapter in m.image_adapter["lora_adapters"]:
        for block in adapter.blocks:
            assert block.lora_B.grad.abs().sum()>0
    if arm=="S3":
        assert all(c.grad.abs().sum()>0 for c in cls)
        assert not m.image_adapter["det_proj"][0].base_proj.requires_grad


def test_normal_pixels_only():
    x=torch.randn(1,4,8,requires_grad=True)
    y=torch.randn_like(x,requires_grad=True)
    mask=torch.zeros(1,1,28,28)
    mask[0,0,0,0]=1
    loss=normal_loss(x,y,mask)
    loss.backward()
    assert y.grad is None and not x.grad[:,0].any() and x.grad[:,1:].abs().sum()>0
    assert normal_loss(x,y,torch.ones_like(mask))==0


def test_shared_pixel_path():
    models=[]
    for arm in ("S1","S2","S3"):
        with torch.random.fork_rng(devices=[]):
            models.append(make(arm))
    for key in ("lora_adapters","seg_proj","seg_layer_norms","vision_text_gate","m_i_w"):
        for other in models[1:]:
            torch.testing.assert_close(models[0].image_adapter[key].state_dict(),other.image_adapter[key].state_dict())
    torch.testing.assert_close(weights(models[0]),weights(models[1]))


@pytest.mark.parametrize("arm",["S1","S2","S3"])
def test_strict_roundtrip(tmp_path,arm):
    m=make(arm)
    protocol=dict(seed=0,arch=arm)
    shadow={}
    update_ema(m,shadow,8)
    for tag,epoch,ema in [("e12",12,False),("e20",20,False),("e20_ema",20,True)]:
        with torch.no_grad():
            next(m.image_adapter.parameters()).add_(.01)
        update_ema(m,shadow,epoch)
        saved=shadow if ema else weights(m)
        file=tmp_path/f"adapter_{tag}.pth"
        torch.save(dict(epoch=epoch,arch=arm,protocol=protocol,source_dataset="VisA",
                        seed=0,ema=ema,state_dict=saved),file)
        p=torch.load(file,weights_only=True)
        replica=make(arm)
        load_adapter(replica,p,protocol,tag)
        torch.testing.assert_close(weights(replica),saved)
        with pytest.raises(ValueError):
            load_adapter(replica,dict(p,ema=not ema),protocol,tag)
        p["state_dict"].popitem()
        with pytest.raises(ValueError):
            load_adapter(replica,p,protocol,tag)
