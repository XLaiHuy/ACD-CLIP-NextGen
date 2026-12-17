import copy
import pytest
import torch
from torch import nn
from src.scenario_b import ScenarioB, Folded, orthogonal, normal_loss, update_ema, restore


def make(arch):
    clip = nn.Module()
    clip.visual = nn.Identity()
    return ScenarioB(clip, None, arch)


@pytest.mark.parametrize("arch,n", [("B-A", 6639628), ("B-B", 2446860)])
def test_count(arch,n):
    assert make(arch).count_trainable_parameters() == n <= 6640000


def test_fold():
    x = torch.randn(121, 2, 1024)
    for a in make("B-A").image_adapter["lora_adapters"]:
        f = Folded(copy.deepcopy(a))
        torch.testing.assert_close(f(x), a(x), atol=1e-6, rtol=1e-4)
        assert sum(p.numel() for p in a.parameters())-sum(p.numel() for p in f.parameters())==2097152


def test_orthogonal():
    u = torch.nn.functional.normalize(torch.randn(12,768),dim=-1)
    v = orthogonal(u,torch.randn(768))
    assert (u*v).sum(-1).abs().max()<2e-6


def test_patch_exclusion():
    mask = torch.zeros(1,1,28,28)
    mask[...,0,0] = 1
    x,y = [torch.randn(1,4,8,requires_grad=True) for _ in range(2)]
    normal_loss(x,y,mask).backward()
    assert y.grad is None and not x.grad[0,0].any() and x.grad[0,1:].abs().sum()>0
    assert normal_loss(x,y,torch.ones_like(mask)).item()==0


@pytest.mark.parametrize("arch",["B-A","B-B"])
def test_isolation(arch):
    m = make(arch)
    for epoch in (1,2):
        g=[torch.randn(2,9,1024,requires_grad=True) for _ in range(2)]
        t=torch.randn(2,2,768,2,requires_grad=True)
        m.zero_grad()
        m.detection(g,t,epoch).sum().backward()
        assert all((x.grad is None)==(epoch>=2) for x in [*g,t])
        assert m.calibration.grad.abs().sum()>0
        assert next(m.image_adapter["det_proj"].parameters()).grad.abs().sum()>0
        if m.axis is not None:
            assert m.axis.grad.abs().sum()>0


def test_ema(tmp_path):
    m=make("B-B")
    ema={}
    update_ema(m,ema,7)
    assert not ema
    update_ema(m,ema,8)
    with torch.no_grad():
        m.calibration.fill_(2.)
    update_ema(m,ema,9)
    path=tmp_path/"adapter_e20_ema.pth"
    torch.save(ema,path)
    restore(m,torch.load(path,weights_only=True))
    torch.testing.assert_close(m.calibration,torch.full_like(m.calibration,.01))


@torch.no_grad()
def test_gpu_pixel_and_teacher_parity():
    from src.clip_backbone import load_frozen_clip
    from b2_upstream.model.adapter import ACDCLIP
    from src import data
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=ScenarioB(*load_frozen_clip(device="cuda"),"B-A").cuda().eval()
    img=data.ZSADTestDataset("VisA")[0]["image"].unsqueeze(0).cuda()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        upstream,_=ACDCLIP.forward(model,img)
        _,teacher,pixels=model.visual(img,True)
        torch.testing.assert_close(pixels,torch.stack(upstream),rtol=1e-4,atol=1e-5)
        baseline=[]
        def bypass(module,args,output):
            baseline.append(args[0].transpose(0,1))
            return args[0]
        for mixer in model.image_adapter["m_i_w"]:
            mixer.register_forward_hook(bypass)
        ACDCLIP.forward(model,img)
        assert len(teacher)==len(baseline)==2
        for frozen,plain in zip(teacher,baseline):
            torch.testing.assert_close(frozen,plain,rtol=1e-4,atol=1e-5)
