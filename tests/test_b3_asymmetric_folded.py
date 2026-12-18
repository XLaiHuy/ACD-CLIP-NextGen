import torch
from torch import nn
import pytest
from src.b3_asymmetric_folded import AsymmetricFolded, load_adapter
from src.scenario_b import weights, normal_loss, update_ema


def make(arm):
    clip = nn.Module()
    clip.visual = nn.Module()
    clip.visual.ln_post = nn.LayerNorm(1024)
    clip.visual.proj = nn.Parameter(torch.randn(1024,768)/32)
    return AsymmetricFolded(clip,None,arm)


@pytest.mark.parametrize("arm,count,coef", [("R1",2445320,0.),("R2",2561034,0.),("R3",2561034,.02)])
def test_budget_and_detection(arm,count,coef):
    m=make(arm)
    assert m.count_trainable_parameters()==count<=3000000 and m.lambda_norm_sem==coef
    x=[torch.randn(3,9,1024,requires_grad=True) for _ in range(2)]
    t=torch.randn(2,3,768,2,requires_grad=True)
    m.detection(x,t,1).sum().backward()
    for v in [*x,t]:
        if arm=="R1":
            assert v.grad.abs().sum()>0
        else:
            assert v.grad is None
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.image_adapter["det_proj"].parameters())
    assert all(p.grad is None for p in m.image_adapter["seg_proj"].parameters())
    if arm!="R1":
        head=m.image_adapter["det_proj"][0]
        assert not head.base_proj.requires_grad
        torch.testing.assert_close(head.base_proj,m.image_encoder.proj)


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
    for arm in ("R1","R2","R3"):
        with torch.random.fork_rng(devices=[]):
            models.append(make(arm))
    for key in ("lora_adapters","seg_proj","seg_layer_norms","vision_text_gate","m_i_w"):
        for other in models[1:]:
            torch.testing.assert_close(models[0].image_adapter[key].state_dict(),other.image_adapter[key].state_dict())
    torch.testing.assert_close(weights(models[1]),weights(models[2]))


@pytest.mark.parametrize("arm",["R1","R2","R3"])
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
