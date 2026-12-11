# Phản biện mã nguồn Phase 3 — OpenAI Codex

**NO-GO FOR PHASE 3 GPU.** Trên block ViT-L/14-336 thật, BF16 và FP16 autocast làm phép nhân attention chạy ở precision thấp và vượt ngưỡng Proposition 2. Bộ tổng hợp hiện có thể tuyên bố `Supported` trên sai giao thức, với một seed và thiếu bằng chứng hiệu năng. Các probe mới dùng PyTorch 2.9.1 CPU, NumPy 2.2.6 và sklearn 1.7.0. CUDA chưa có số đo trên máy audit. Thư mục cha có mục `.git` rỗng trong môi trường đọc được, nên định danh snapshot bằng hash tệp.

## Executive Summary Table

| Mức | Trục | File:dòng | Nguyên nhân | Điều kiện trước GPU |
|---|---:|---|---|---|
| P0 R1 | 1, 2, 6 | src/modules/sink_safe_pruning.py:301–323; src/model.py:328–338; src/train.py:253–267 | `.float()` vẫn bị autocast đưa `matmul` về BF16/FP16. | Cô lập FP32 attention và chạy lại oracle `epsilon_bg=0` trên đường production. |
| P0 R2 | 4, 6 | skills/zsad-benchmark/scripts/aggregate_runs.py:37–79,82–166,231–237; src/evaluate.py:234–249 | So sánh chấp nhận khác recipe, seed thiếu, artifact sai và mặc định hiệu năng đạt. | Khóa identity, support và bằng chứng CUDA trước khi cho phép `Supported`. |
| P1 R3 | 4, 6 | src/evaluate.py:84–90,134–151,211–231; src/metrics.py:586–591 | Holdout theo tên ảnh vẫn chung stem cluster với dữ liệu đã dùng chọn decoder. | Đổi tên endpoint thành image-exclusion sensitivity hoặc xây holdout độc lập theo provenance. |
| P1 R4 | 2, 4 | src/metrics.py:380–427; frozen_plan.md:16 | Streaming AUPRO trên 500.000 pixel dùng lưới quantile; giá trị đổi so với oracle mọi ngưỡng. | Khai báo phương pháp xấp xỉ và đo sai số, hoặc tích phân chính xác theo score ties. |
| P1 R5 | 4, 5 | skills/zsad-benchmark/scripts/run_benchmark.py:646–675 | `run-suite` có thể exit 0 khi toàn bộ eval thất bại. | Giữ ledger từng failure và trả nonzero nếu bất kỳ run bắt buộc nào thất bại. |
| P1 R8 | 1, 4, 6 | src/train.py:521–528; skills/zsad-benchmark/scripts/run_benchmark.py:63–69 | A1/A2 chạy sparse curriculum trong train dù eval dense. | Khóa ablation theo train lẫn inference, sau đó so từng biến. |
| P1 R9 | 2, 5 | src/train.py:309–372 | Guard gradient hữu hạn chỉ chạy ở nhánh GradScaler. | Fault injection FP32/BF16 phải skip và bảo toàn trọng số. |
| P1 R10 | 2, 4 | src/train.py:488–519,579–605 | Resume chấp nhận checkpoint khác code/manifest/arm. | Khóa scientific identity trước khi nạp state. |
| P2 R6 | 4 | src/metrics.py:647–651,702–704,800–802 | Tỷ lệ đuôi bootstrap hữu hạn có thể xuất p=0. | Định nghĩa null và correction Monte Carlo, hoặc gắn nhãn tỷ lệ đuôi empirical cùng độ phân giải B. |

## Detailed Findings

### R1 · P0 · Hợp đồng FP32 dưới autocast sai

**Cơ chế.** `F.linear` tạo Q/K/V theo autocast. Trong cùng vùng autocast, `torch.matmul(q.float(), k.float().transpose(...))` tiếp tục bị cast. Lấy một block thật ở layer 9, batch 2, bốn kept và mười background token giống hệt nhau. Với cả `eval()` và `train()`, L1 attention lần lượt là **1.49e-7** FP32, **5.06e-4** FP16 và **4.273e-3** BF16. Max output delta lần lượt **5.96e-7**, **7.32e-4**, **3.906e-3**. Mask 2D và mask mở rộng `B*heads` cho delta 0 trong fixture. Tracer quan sát trực tiếp dtype của hai matmul. Xem lệnh AMP bên dưới.

**Vì sao test bỏ sót.** `tests/test_redteam_p0_p1.py:470–487` cast cả block/tensor sang BF16, sau đó gọi wrapper ngoài autocast. Route production bao quanh lời gọi bằng autocast. `need_weights=True` cho phép so sánh công thức cả hai phía; kiểm thử bổ sung cũng phải kiểm tra route dense SDPA mặc định, sparse production và gradient.

**Cách sửa.** Vô hiệu autocast trong vùng tính QK, bias, softmax và PV. Ghi rõ precision của QKV projection và dtype đầu ra, áp cùng policy cho hai phía oracle. Khóa L1 < 1e-5 cho `epsilon_bg=0` trên FP32, BF16/FP16 CPU và CUDA. Lặp với cluster, B>1, và mask khác nhau theo từng ảnh.

### R2 · P0 · Bộ tổng hợp có thể kết luận thắng trên sai dữ liệu và recipe

**Cơ chế.** `compare_arms` chỉ lọc trạng thái, target và model name. Dict theo seed chọn bản ghi cuối; support seed là giao. Căn hàng chỉ kiểm tra tập image ID, không kiểm tra unique mỗi artifact, labels, clusters hay `is_exploratory`. `efficiency_pass=True` mặc định ở cả API lẫn đường CLI. Artifact baseline tại runner:589–599 thiếu cờ exploratory. Primary verdict ưu tiên image AP hoặc mean per-image pixel AP, trong khi frozen plan:18–34 nêu Medical-6 dataset pixel AP/AUROC. Trung bình AP từng ảnh và AP trên pixel gộp là hai estimand khác nhau.

**Live Empirical Proof.** Fixture hai phương pháp khác source và score rule, chỉ seed 0, gồm một ảnh đã soi, trả `n_seeds=1, n_images=2, mean_diff=50.0, ci=[50,50], p=0, Supported`. Fixture duplicate `[i,j,j]` cùng gold/cluster sai được chấp nhận và score hàng cuối ghi đè hàng trước. Xem lệnh thống kê bên dưới.

**Vì sao test bỏ sót.** `tests/test_redteam_p0_p1.py:345–411` dùng artifact cùng recipe, support nhất quán và cùng metadata. Không đi qua CLI với gate thiếu hoặc lỗi; không dùng cặp full/holdout.

**Cách sửa.** Yêu cầu đủ seed 0/1/2 và đủ arm đã khóa, reject duplicate run key, xác minh checkpoint/data hash, source, target, cohort và score rule. So sánh nhãn/cluster theo ID cho mọi seed. Kiểm tra gate record CUDA cùng recipe, checkpoint, hardware, precision, batch >=4 và tỷ lệ tham số. Thiếu điều kiện trả `Inconclusive`. Lưu artifact có thống kê pixel đủ để resample đúng primary estimand hoặc khóa lại estimand khác trước kết quả. Holm phải sử dụng toàn bộ family đã định trước, không chỉ các arm hoàn tất.

### R3 · P1 · Image-level exclusion giữ cụm đã được soi

**Cơ chế.** Evaluator loại theo đường dẫn ảnh trong `PHASE1A_EXPLORATORY_IMAGE_IDS`. So với proxy stem hiện dùng để bootstrap, còn **43 Brain**, **1.100 Liver**, **1.305 Retina** ảnh holdout nằm cùng proxy cluster với ảnh đã soi, tương ứng 12, 7, 11 cụm chung. Colon dùng nguyên stem, nên 0 giao tại đó chỉ chứng minh tách tên file. Filename alone chưa chứng minh patient/video độc lập. Xem lệnh manifest bên dưới.

**Vì sao test bỏ sót.** Fixture holdout tại `tests/test_redteam_p0_p1.py:311–344` kiểm tra ảnh được loại, chưa kiểm tra cụm bị cắt.

**Cách sửa.** Dùng patient/study/video ID từ nguồn có provenance. Loại nguyên cụm từng tham gia Phase 1A. Khi chưa có ID xác thực, báo rõ đây là phân tích loại ảnh và cluster sensitivity theo proxy. Với Colon lesion-only, để image-level AUROC/AP là N/A và ghi riêng endpoint pixel.

### R4 · P1 · AUPRO large path không exact

**Cơ chế.** Sau 500.000 pixel, accumulator lượng tử hóa lưới ngưỡng theo mẫu nền và foreground. Chạy 20×518², seed 2026, một vùng dương một pixel mỗi ảnh: **0.14821274173291143** so với oracle trên các chuyển tiếp score **0.15034227915830572**, chênh **−0.00212953742539429**. Oracle giữ các ngưỡng dương và hai ngưỡng nền lân cận mỗi lần PRO đổi. AUPRO vẫn dùng FPR cap 0.30.

**Tài nguyên.** Probe 20 ảnh khác, vùng dương 20×20, CPU khoảng **0.93 s** streaming gồm spool; ngoại suy tuyến tính riêng cho AUPRO Brain khoảng **173 s** trước I/O thực tế, đọc ảnh, forward và nhân bản accumulator. Brain có **996.823.660 pixel**. Exact AP/AUROC dùng memmap khóa 8 byte/pixel, gần **7.43 GiB** cho mảng sort. Ba spool binary 5 byte/pixel cộng ba spool PRO tối thiểu 4 byte/pixel và một sort key dẫn đến khoảng **32.5 GiB** scratch khi các bộ đệm đồng thời tồn tại, trước phần 8 byte mỗi foreground PRO và sai khác kích thước holdout. Đây là kế toán file và ngoại suy, chưa phải peak RSS hoặc phép đo đĩa end-to-end.

**Vì sao test bỏ sót và cách sửa.** Oracle hoàn hảo/đảo/tie nhỏ chưa kiểm tra đường quantile. Thêm oracle lớn có rank sát FPR cap. Đo peak RSS, free scratch và thời gian trên chính host. Baseline `h2_clean/exact_metrics.py` là đối chứng cho disk-spooling, cần so sánh thêm thuật toán sort và footprint.

### R5 · P1 · Exit code suite không biểu diễn thất bại

**Cơ chế và Live Empirical Proof.** Khi `fail_fast=False`, một eval ném `RuntimeError` và toàn bộ suite không còn eval nào vẫn trả **0**. Probe bổ sung cho thấy giả lập `cmd_eval` trả 17 cũng bị bỏ qua kể cả `fail_fast=True`. Đường `cmd_eval` hiện ném exception lỗi, nên trường hợp thứ nhất là đường lỗi đang có. Xem lệnh thống kê.

**Vì sao test bỏ sót và cách sửa.** Smoke tại `tests/test_redteam_p0_p1.py:583–637` chỉ kiểm tra CLI preflight/train và ledger train. Thu cả return code và exception; ghi failure cho baseline, candidate và missing runs, trả nonzero khi còn thiếu.

### R8 · P1 · A1 và A2 dùng sparse curriculum khi train

**Vị trí.** `skills/zsad-benchmark/scripts/run_benchmark.py:63–69`, `src/train.py:521–528`, `src/modules/pillar3_training.py:31–38`.

**Cơ chế và Live Empirical Proof.** Tại các arm A1/A2, flag `--keep_ratios_eval 1.0,1.0` chỉ chi phối eval. Probe đọc cấu hình arm và gọi schedule thật ở epoch 1,4,8,15, nhận **(1,1), (0.65,0.35), (0.65,0.35), (0.65,0.35)** cho cả A1/A2/A3. `train_one_step` luôn gọi student với `force_dense=False`. Do đó A2→A3 đồng thời đổi inference sparsity và propagation, trong khi cả hai đã huấn luyện trên sparse tokens. Không thể diễn giải chênh lệch là hiệu ứng riêng của sparsification.

**Vì sao test bỏ sót và cách sửa.** Smoke train tại `tests/test_redteam_p0_p1.py:606–633` dùng một epoch, nằm trong dense warmup. Khóa train/eval keep policy riêng cho từng arm. Lưu số token từng tier theo epoch. Thêm đối chứng một yếu tố cho propagation.

### R9 · P1 · Gradient Inf qua optimizer khi không có scaler

**Vị trí.** `src/train.py:309–372`.

**Cơ chế và Live Empirical Proof.** Cổng kiểm tra gradient chỉ có ở nhánh GradScaler. Probe chèn Inf qua gradient hook với forward loss hữu hạn **1.0637744665145874**. Cả FP32 và BF16-autocast báo `skipped_nonfinite=False` và trọng số thành `nan`. Đây là fault injection độc lập cho đường xử lý lỗi, chưa xác nhận có Inf tự phát trên dữ liệu VisA.

**Vì sao test bỏ sót và cách sửa.** Oracle Dice kiểm tra backward hữu hạn ở đầu vào hữu hạn, chưa kiểm tra contract khi gradient lỗi. Kiểm tra đồng nhất sau backward/unscale, sau anchor merge và trước optimizer; reject nonfinite trước khi clip/step. Chặn checkpoint và ledger COMPLETED nếu không có bước train hữu hiệu.


### R10 · P1 · Resume không khóa code, manifest và recipe

**Vị trí.** `src/train.py:488–519,579–605`, so với `../ACD-CLIP-Plus/h2_clean/contract.py:193–264`.

**Cơ chế.** Nextgen lưu hai hash và arm vào payload, nhưng resume chỉ đối chiếu schema, source, backbone và seed trước khi nạp state. Baseline có validator cho scientific configuration, manifest, code/worktree và AMP. Một run có thể mang optimizer cũ nhưng mã/tập dữ liệu/arm mới.

**Live Empirical Proof.** Trích đúng node AST của nhánh `args.resume is not None` từ `main`, giữ nguyên code nhánh, giả lập payload và state loader để dừng ở ranh giới giao thức. Fixture khác cả code, manifest và arm được chấp nhận, `start_epoch=5`, gọi nạp state một lần. Probe chỉ kiểm tra hợp đồng resume, không nói mọi cặp tensor khác cấu trúc đều nạp được.

**Vì sao test bỏ sót và cách sửa.** Parity test resume cùng recipe không thử mismatch. Reject mismatch identity trước khi gọi state loader. Nếu cần chuyển parent checkpoint có chủ đích, khóa whitelist khác biệt và ghi branch provenance tách khỏi resume.

```powershell
@'
import ast, pathlib, types
from unittest.mock import Mock
f=pathlib.Path('src/train.py'); t=ast.parse(f.read_text(encoding='utf-8'))
main=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='main')
node=next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=='args.resume is not None')
args=types.SimpleNamespace(resume='fixture.pth',dataset='VisA',seed=0,arm_name='A5_full',save_path=pathlib.Path('__synthetic_missing_probe_dir__'))
payload=dict(schema_version=1,source_dataset='VisA',backbone_sha256='same',seed=0,optimizer_state_dict={},scheduler_state_dict={},state_dict={},epoch=4,code_sha256='different-code',manifest_sha256='different-data',arm_name='A1_subspace')
env=dict(args=args,torch=types.SimpleNamespace(load=lambda *a,**k:payload),CHECKPOINT_SCHEMA_VERSION=1,CLIP_SHA256='same',model=Mock(),optimizer=Mock(),scheduler=Mock(),anchor=Mock(),scaler=Mock(),restore_rng_state=Mock(),dl_gen=object(),manifest_sha='current-data',code_sha='current-code',history=[])
exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),env)
print('execution of actual main resume branch line',node.lineno,'different code+manifest+arm accepted, start_epoch=',env['start_epoch'],'state_loads=',env['model'].load_adapter_state_dict.call_count)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```


### R6 · P2 · Độ phân giải bootstrap và kiểm thử

Với B=2.000 và hiệu số hằng dương, `paired_seed_scalar_bootstrap` trả `p_value=0.0`. Tách trình bày empirical tail mass khỏi kiểm định giả thuyết, định nghĩa null resampling thống nhất và test elbow của Holm trên family đầy đủ. Hook AST chỉ nên phụ trợ kiểm tra runtime; test trực tiếp đường CLI, thuộc tính output ledger và các override hợp lệ.

## Các điều kiện khoa học trước khi khóa thí nghiệm

1. **Độc lập và đúng endpoint.** Hai ablation có thể đảo thứ hạng khi dùng macro/per-image AP thay cho pooled pixel AP. Chốt support của patient/video trước khi chạy và phân biệt cohort full, image-excluded và confirmatory. So sánh E09/A15 trên cùng scoring, mask và target support.
2. **Chi phí tính toán.** So throughput bằng cùng GPU, batch thực, AMP và checkpoint. Đo riêng gather/scatter, dense DWConv/inpaint, activation checkpoint, I/O và TTA teacher. Báo median/p95 và peak allocated/reserved, lặp ở B=4 và B=8. Dùng ablation centered trên cùng keep-ratio, sink budget và head. `cuda-gate` tại runner:234–344 khởi tạo model candidate mới, giữ cả baseline/candidate resident và có nhánh CPU; ledger CPU chỉ dùng chẩn đoán, không dùng làm chứng cứ tốc độ CUDA.
3. **Tách đóng góp kiến trúc.** So matched `T_0`, static và shuffled `Delta T(I)`, đo trong cùng class và tách variance theo image/seed. So decoder 3×3/7×7/9×9 với adaptive gate trên mức diện tích đã chốt. Với Proposition 1, trình bày exact arithmetic riêng khỏi empirical tolerance ở dtype cụ thể. Với Proposition 2, tách post-LN key/attention khỏi pre-LN Jensen gap và value dispersion. Với Proposition 3, báo trainable count, family gradient ratio và Frobenius radius riêng khỏi hiệu quả transfer.

## Readiness Verdict · NO-GO FOR PHASE 3 GPU

- **[P0 - MUST FIX BEFORE GPU]** Đóng R1 và R2. Chạy định lượng đường train và inference BF16/FP16 thực tế, kiểm tra lại holdout, arm/seed identity và gating trước khi viết verdict.
- **[P1 - HIGH-IMPACT SCIENTIFIC/SPEED FIXES]** Giải quyết R3–R5 và R8–R10, xác nhận scratch/latency và phân tách target dev thật khỏi placeholder. Chạy một vòng VisA → target thật, có checkpoint reload, artifacts ghép cặp, evaluator và aggregate, trên cấu hình khóa.
- **[P2 - POLISH & REGRESSION TESTS]** Thêm từng oracle nêu trên, chạy lại kiểm tra hook và checkpoint integrity. Lưu lỗi còn thiếu sample/trained checkpoint dưới dạng giới hạn đo thực tế.

## Lệnh probe snapshot hiện tại

Chạy từ `nextgen_acd_clip`. Mọi fixture viết vào system temp. Phần mã và số liệu phía dưới mục “Lịch sử” thuộc snapshot trước remediation.

| Tệp snapshot | SHA256 |
|---|---|
| src/modules/sink_safe_pruning.py | d3cdcf381c160730d35ba0961b9d47f2d89170b64c6ee3e1e74d8131cd391378 |
| src/metrics.py | 827caa3dff2216c1247932ee8b7c33d9150fc2271d00ad32de62316f3ea23d7f |
| skills/zsad-benchmark/scripts/run_benchmark.py | f2418c2c7fbdd2c203217f248f3a5b2c4013085a27f33fc6c5f08512964b081a |
| skills/zsad-benchmark/scripts/aggregate_runs.py | 5c6f870aa5fa446d2410a03e1717ce76d5b27e6cc93f40b9d9cdca1d7e2b58b4 |
| frozen_plan.md | 10768c89aac83e8046811e160a2459c902a54e7427ddf20f2b8f239ba5fc57ac |

### AMP và block thật

```powershell
@'
import torch
from unittest.mock import patch
from src.config import seed_everything
from src.clip_backbone import load_frozen_clip
from src.modules.sink_safe_pruning import forward_resblock_fp32_attn,build_proportional_attn_mask
seed_everything()
c,_=load_frozen_clip(); b=c.visual.transformer.resblocks[8]
x=torch.randn(5,2,1024); d=torch.cat((x[:4],x[4:].repeat(10,1,1)))
mask=build_proportional_attn_mask(5,10,device=x.device,dtype=x.dtype)
orig=torch.matmul
for mode in [False,True]:
 b.train(mode)
 for dtype in [torch.float32,torch.float16,torch.bfloat16]:
  dtypes=[]
  def trace(*args,**kw):
   z=orig(*args,**kw); dtypes.append(str(z.dtype));return z
  with torch.no_grad(),torch.autocast('cpu',dtype=dtype,enabled=dtype!=torch.float32),patch.object(torch,'matmul',side_effect=trace):
   o,a=forward_resblock_fp32_attn(b,d,need_weights=True)
   s,v=forward_resblock_fp32_attn(b,x,mask,need_weights=True)
   t,w=forward_resblock_fp32_attn(b,x,mask.expand(2*b.attn.num_heads,-1,-1),need_weights=True)
   agg=torch.cat((a[:,:4,:4],a[:,:4,4:].sum(-1,keepdim=True)),dim=-1)
   print('real block',mode,str(dtype),'matmul',dtypes[:2],'attention_L1',(agg-v[:,:4]).abs().sum(-1).max().item(),'output_delta',(o[:4]-s[:4]).abs().max().item(),'2D-3D',(s-t).abs().max().item(),flush=True)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Thống kê, runner và oracle AUPRO

```powershell
@'
import importlib.util, pathlib, types, tempfile, numpy as np
from unittest.mock import patch
from src.metrics import StreamingPROAccumulator, _integrate_pro_curve, paired_seed_scalar_bootstrap
def load(name):
 s=importlib.util.spec_from_file_location(name,pathlib.Path('skills/zsad-benchmark/scripts')/(name+'.py'))
 m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
r=load('run_benchmark'); a=load('aggregate_runs')
args=types.SimpleNamespace(runs_path=pathlib.Path('unused'),targets=['Brain'],source='VisA',seeds=[0],arms=[next(iter(r.ABLATION_ARMS))],work_dir=pathlib.Path('unused'),epochs=1,batch_size=1,max_steps_per_epoch=1,score_rule='cls_only',fail_fast=False)
with patch.object(r,'_load_completed_run_ids',return_value=set()),patch.object(r,'cmd_train',return_value=0),patch.object(r,'cmd_eval',side_effect=RuntimeError('all evaluations failed')) as ev:
 print('suite all eval fail:',r.cmd_run_suite(args),'eval_calls:',ev.call_count)
with tempfile.TemporaryDirectory() as td:
 root=pathlib.Path(td); records=[]
 for name,score,rule,src in [('A15_1View',[1.,0.],'cls_only','VisA'),('A5_full',[0.,1.],'hybrid','MVTec')]:
  f=root/(name+'.npz')
  np.savez(f,image_ids=['exp','holdout'],labels=[0,1],cluster_ids=['same','same'],image_scores=score,per_image_pixel_ap=score,is_exploratory=[True,False])
  records.append(dict(predictions_path=f,seed=0,score_rule=rule,source_dataset=src,model_name=name,target_dataset='Brain'))
 c=a.compare_arms(records,baseline_model='A15_1View',target_dataset='Brain',n_resamples=20)[0]
 print('accept wrong recipe and 1 seed, includes exploratory, supports without gate:',c['image_ap_boot'],c['verdict'])
 rng=np.random.default_rng(2026); x=rng.random((20,518,518),dtype=np.float32); y=np.zeros_like(x,dtype=np.uint8);y[:,0,0]=1
 pos=x[:,0,0];bg=x[y==0]; n=len(bg); p=np.sort(pos); g=np.sort(bg)
 # Exact threshold integration only needs the positive transitions and nearest background threshold on either side.
 k=np.searchsorted(g,p); th=np.unique(np.r_[p,g[np.maximum(k-1,0)],g[np.minimum(k,n-1)],g[0],g[-1]])[::-1]
 oracle=_integrate_pro_curve((n-np.searchsorted(g,th))/n,(len(p)-np.searchsorted(p,th))/len(p),.30)
 m=StreamingPROAccumulator(root/'s');m.update(x,y); approx=m.compute();m.cleanup()
 print('AUPRO approximate vs full transition oracle:',approx,oracle,approx-oracle)
print('finite bootstrap sample p=0:',paired_seed_scalar_bootstrap(np.zeros((3,4)),np.ones((3,4)),n_resamples=2000)['p_value'])
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Identity artifact

```powershell
@'
import importlib.util, tempfile, pathlib, types
from unittest.mock import patch
import numpy as np
from src.metrics import StreamingPROAccumulator, compute_pro_score
def load(name):
 p=pathlib.Path('skills/zsad-benchmark/scripts')/(name+'.py')
 s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
a=load('aggregate_runs'); r=load('run_benchmark')
with tempfile.TemporaryDirectory() as td:
 t=pathlib.Path(td)
 for n,ids,y,c in [('a',['i','j'],[0,1],['u','v']),('b',['i','j','j'],[1,0,0],['x','y','z'])]:
  np.savez(t/(n+'.npz'), image_ids=ids, labels=y, cluster_ids=c, image_scores=np.arange(len(ids)),per_image_pixel_ap=np.arange(len(ids)),is_exploratory=[True]+[False]*(len(ids)-1))
 out=a._load_aligned_predictions(*[[{'seed':7,'predictions_path':t/(n+'.npz')}] for n in ['a','b']])
 print('pair accepted; A/B image scores, gold, clusters:',out[0].tolist(),out[1].tolist(),out[4].tolist(),out[5])
 x=np.zeros((1,710,710),np.float32); y=np.zeros_like(x,dtype=np.uint8); y[0,0,0]=1
 bg=x.ravel()[1:]; bg[:int(.2999*len(bg))]=.9; bg[int(.2999*len(bg)):int(.3001*len(bg))]=.6; bg[int(.3001*len(bg)):]=.1
 x[0,0,0]=.7
 acc=StreamingPROAccumulator(t/'pro',num_thresholds=2); acc.update(x,y)
 print('PRO 504100 default exact-oracle/control settings:',acc.compute(),compute_pro_score(x,y)); acc.cleanup()
args=types.SimpleNamespace(runs_path=pathlib.Path('unused'),targets=['Brain'],source='VisA',seeds=[7],arms=[next(iter(r.ABLATION_ARMS))],work_dir=pathlib.Path('unused'),epochs=1,batch_size=1,max_steps_per_epoch=1,score_rule='cls_only',fail_fast=True)
with patch.object(r,'_load_completed_run_ids',return_value=set()),patch.object(r,'cmd_train',return_value=0),patch.object(r,'cmd_eval',return_value=17) as ev:
 print('suite fail-fast mocked eval rc 17 ->',r.cmd_run_suite(args),'calls',ev.call_count)
print('verdict missing explicit efficiency evidence:',a.decide_frozen_plan_verdict(1,2,.01))
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Manifest Medical-6

```powershell
@'
import importlib.util, collections
from src.config import PHASE1A_EXPLORATORY_IMAGE_IDS
from src.data import load_manifest
from src.metrics import extract_cluster_id
for d in ['Brain','Liver','Retina','Colon_colonDB','Colon_clinicDB','Colon_Kvasir']:
 rows=load_manifest(d); ex=set(PHASE1A_EXPLORATORY_IMAGE_IDS.get(d,()))
 a=collections.Counter(extract_cluster_id(d,r['image_path']) for r in rows if r['image_path'] in ex)
 b=collections.Counter(extract_cluster_id(d,r['image_path']) for r in rows if r['image_path'] not in ex)
 print(d,'exclude',sum(a.values()),'retained',sum(b.values()),'shared_clusters',len(a.keys()&b.keys()),'holdout_rows_in_shared_clusters',sum(b[k] for k in a),'cluster_count',len(a.keys()|b.keys()))
print('pdf_readers',[p for p in ('fitz','pypdf','pdfplumber','pymupdf') if importlib.util.find_spec(p)])
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Chi phí AUPRO 20 ảnh

```powershell
@'
import torch, numpy as np, time, tempfile
from pathlib import Path
from src.config import seed_everything, PHASE1A_EXPLORATORY_IMAGE_IDS
from src.clip_backbone import load_frozen_clip
from src.data import load_manifest
from src.metrics import StreamingPROAccumulator, compute_pro_score, extract_cluster_id
from src.modules.sink_safe_pruning import forward_resblock_fp32_attn
import inspect
seed_everything()
print('wrapper',inspect.signature(forward_resblock_fp32_attn),flush=True)
for name, ex in PHASE1A_EXPLORATORY_IMAGE_IDS.items():
 rows=load_manifest(name); print(name,'rows',len(rows),'explored',len(ex),'example',rows[0],flush=True)
x=np.random.default_rng(0).random((20,518,518),dtype=np.float32)
y=np.zeros(x.shape,np.uint8); y[:,200:220,200:220]=1
t=time.perf_counter(); print('AUPRO in-memory',compute_pro_score(x,y),'seconds',time.perf_counter()-t,flush=True)
with tempfile.TemporaryDirectory() as d:
 a=StreamingPROAccumulator(Path(d)/'s');t=time.perf_counter();a.update(x,y); print('AUPRO stream',a.compute(),'seconds',time.perf_counter()-t,flush=True);a.cleanup()
c,tok=load_frozen_clip();print('loaded real block',type(c.visual.transformer.resblocks[8]).__name__,flush=True)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### ProtoCoPS StepLR

```powershell
@'
import torch
from types import SimpleNamespace
from src.train import set_protocops_trainable
q=torch.nn.Linear(1,1); m=SimpleNamespace(lite_protocops=q)
o=torch.optim.AdamW([dict(params=list(q.parameters()),name='protocops_decay',lr=.00025,base_lr=.00025)]); s=torch.optim.lr_scheduler.StepLR(o,1,gamma=.9)
for e in range(1,7):
 set_protocops_trainable(m,o,e>3); actual=o.param_groups[0]['lr'];o.step();s.step()
 print(e,actual,o.param_groups[0]['lr'])
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Hai bước backward VisA

```powershell
@'
import torch, collections
from src.clip_backbone import load_frozen_clip
from src.config import seed_everything
from src.data import get_stratified_minibatch
from src.model import SparseSubProtoCoPSACDCLIP
from src.train import compute_segmentation_loss, set_protocops_trainable, build_optimizer
from src.modules.pillar3_training import zero_origin_parameter_family
seed_everything()
c,t=load_frozen_clip(); c.set_grad_checkpointing(True); m=SparseSubProtoCoPSACDCLIP(c,t)
v=get_stratified_minibatch('VisA',1,1)[0]; o=build_optimizer(m)
for a in (0.,.20):
 m.train(); m.lite_protocops.set_alpha(a); set_protocops_trainable(m,o,a>0);o.zero_grad(set_to_none=True)
 z=m.forward_predict(v['image'][None],dataset_name='VisA',class_names=[v['class_name']],force_dense=False,return_aux=True)
 loss=compute_segmentation_loss(z['seg_out'],v['mask'][None])+torch.nn.functional.cross_entropy(z['det_logits'],v['label'][None])
 if a: loss=loss+.01*z['l_kg']+.002*z['l_k']
 loss.backward()
 fam=collections.defaultdict(list)
 for n,p in m.named_parameters():
  if not n.startswith('image_encoder.'):
   fam[zero_origin_parameter_family(n)].append((n,None if p.grad is None else p.grad.norm().item()))
 print('alpha',a,'loss',loss.item(),'families',[(k,len(g),sum(z is None for _,z in g),max([z for _,z in g if z is not None],default=0)) for k,g in fam.items()],flush=True)
 print('low',[(n,z) for g in fam.values() for n,z in g if z is None or z<1e-10],flush=True)
 o.step();del z,loss
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Probe backward chạy hết hai bước `alpha=0` và `alpha=.20` trên một ảnh VisA thật, dùng activation checkpoint trên CPU. Ở alpha=0, cả tám tensor ProtoCoPS có `grad=None` theo freeze, còn family decoder có max norm **1.70834e-6**. CLIP đông cứng xuất hiện dưới alias `clipmodel.*` trong raw log và phải loại khỏi thống kê adapter. Một ảnh/hai bước chưa chứng minh tính thích ứng của model đã huấn luyện.

---

### AIO2026 IX.5–IX.6 · Kiểm chứng độc lập bằng ảnh

Tài liệu `doc/AI-Vibe-Researcher.pdf`, trang PDF 17–18, dùng max pixel correlation để xác minh near-duplicate và phân biệt độ giống ảnh với danh tính bệnh nhân. Áp dụng lại với grayscale 32×32, trừ mean và chuẩn hóa L2. So mỗi ảnh holdout với toàn bộ ảnh đã soi cùng dataset:

| Tập | Ảnh holdout có r >= 0.95 | Max r | Cặp đường dẫn đạt max |
|---|---:|---:|---|
| Liver | 185 | 0.9993393 | good/img/3_331.png → good/img/3_332.png |
| Retina | 132 | 0.9954849 | good/img/10_22.png → good/img/10_23.png |
| Brain | 267 | 0.9989001 | good/img/00806_62.png → good/img/00806_63.png |
| Colon_colonDB | 12 | 0.9999994 | images/271.png → images/264.png |

Đây là đối chiếu trong target giữa tập đã soi và holdout. Kết quả dataset card về VisA so với Medical-6 đo một cặp tập khác. Biện pháp cần kiểm chứng group ID hoặc dùng kết quả này như sensitivity của ngưỡng tương đồng, vì nền giống nhau có thể làm r cao.

### Đối chiếu trực tiếp đầu ra và cập nhật báo cáo

`src/model.py:692–706` trả lớp dương từ softmax của logit `10.0 * dot` trung bình theo stage ở `test_mode=True`. `src/evaluate.py:125–127` lấy đúng score này cho `cls_only`, hoặc trộn đều với pixel max khi `hybrid`. ECE ở `src/metrics.py:564–583` là sai lệch observed score/frequency trên 15 bin. Giá trị này không chứng minh temperature đã được học hoặc kiểm định độ calibration ngoài dữ liệu.

Lịch LR `base_lr` đã được kiểm tra lại tại `src/train.py:557–564`. Vòng epoch đồng bộ LR scheduler trở lại `base_lr`, kể cả decay trong thời gian đóng băng, nên probe helper đứng riêng không tái hiện lỗi ở CLI và không được tính là finding. Kiểm tra `ACD-CLIP-Plus/docs/research_workflow/snapshot_sources.py --check` trả `PASS: 23 executable sources and supporting evidence unchanged`.


Hai bước sparse trên cặp VisA `chewinggum` cùng lớp, một normal/một anomalous, đã chạy xong. Alpha=0 có 8/8 ProtoCoPS grad None theo freeze. Alpha=.20 có 8/8 grad tensor, 7 bằng 0 ở bước đầu mở nhánh và `out_proj` max norm **0.0828541**, phù hợp zero initialization của output projection. Max grad family DW là **0.0208170**, decoder **6.23615e-6**, direction logits **2.57561e-7**. Sau bước update, variance trung bình theo batch của raw out_proj là **2.70913e-12** (VisA cùng lớp) và **1.65643e-12** (Liver cùng lớp). Chỉ hai ảnh mỗi tập và một bước active, chưa đủ để quy kết collapse hoặc khả năng phân biệt normal/anomalous. Báo cáo raw out_proj để tránh đánh đồng với delta đã scale/normalize.

### Tương quan ảnh đã soi với holdout

```powershell
@'
import numpy as np
from PIL import Image
from src.config import PHASE1A_EXPLORATORY_IMAGE_IDS
from src.data import load_manifest, DATA_PATH
for d,ex in PHASE1A_EXPLORATORY_IMAGE_IDS.items():
 def v(row):
  with Image.open(DATA_PATH[d]/row['image_path']) as im:
   x=np.asarray(im.convert('L').resize((32,32)),dtype=np.float32).ravel()
  x-=x.mean()
  return x/max(np.linalg.norm(x),1e-8)
 rows=load_manifest(d)
 a=[r for r in rows if r['image_path'] in ex]; b=[r for r in rows if r['image_path'] not in ex]
 m=np.stack([v(r) for r in a])@np.stack([v(r) for r in b]).T
 best=np.unravel_index(m.argmax(),m.shape)
 print(d,'holdout with r>=.95',int((m.max(axis=0)>=.95).sum()),'max_r',float(m[best]),a[best[0]]['image_path'],b[best[1]]['image_path'],flush=True)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Schedule train của các ablation

```powershell
@'
from src.modules.pillar3_training import get_curriculum_keep_ratios
from pathlib import Path
import sys
sys.path.insert(0,str(Path('skills/zsad-benchmark/scripts').resolve()))
from run_benchmark import ABLATION_ARMS
for arm in ['A1_subspace','A2_protocops','A3_sink_sparse']:
 print(arm,ABLATION_ARMS[arm], 'training keep epochs 1,4,8,15=',[get_curriculum_keep_ratios(e) for e in [1,4,8,15]])
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Fault injection nonfinite gradient

```powershell
@'
import torch
from types import SimpleNamespace
from src.train import train_one_step
class M(torch.nn.Module):
 def __init__(self):
  super().__init__();self.w=torch.nn.Parameter(torch.tensor(.5));self.lite_protocops=SimpleNamespace(alpha_current=0.)
 def forward_predict(self, images, **kw):
  p=torch.stack((1-self.w.sigmoid(),self.w.sigmoid())).view(1,2,1,1)
  return dict(seg_out=p,det_logits=p.view(1,2),l_kg=self.w*0,l_k=self.w*0)
for amp in [False,True]:
 model=M(); model.w.register_hook(lambda grad: torch.full_like(grad,float('inf')))
 batch=dict(image=torch.ones(1,3,1,1),mask=torch.ones(1,1,1,1),label=torch.tensor([1]),class_name=['probe'])
 out=train_one_step(model,batch,'VisA',torch.optim.AdamW(model.parameters()),use_tta_distill=False,use_amp=amp)
 print('bf16_amp',amp,'loss',out['task_loss'],'reported_skipped',out['skipped_nonfinite'],'parameter',model.w.item(),flush=True)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### VisA same-class và Liver

```powershell
@'
import torch,collections
from src.clip_backbone import load_frozen_clip
from src.config import seed_everything
from src.data import ZSADTestDataset
from src.model import SparseSubProtoCoPSACDCLIP
from src.train import build_optimizer,set_protocops_trainable,compute_segmentation_loss
from src.modules.pillar3_training import zero_origin_parameter_family
seed_everything()
c,t=load_frozen_clip(); c.set_grad_checkpointing(True); m=SparseSubProtoCoPSACDCLIP(c,t)
o=build_optimizer(m)
def pair(db,cls):
 ds=ZSADTestDataset(db,class_name=cls)
 ii=[next(i for i,r in enumerate(ds.meta) if r['label']==j) for j in [0,1]]
 b=[ds[i] for i in ii]
 return torch.stack([r['image'] for r in b]),torch.stack([r['mask'] for r in b]),torch.stack([r['label'] for r in b])
x,y,l=pair('VisA','chewinggum')
samples=[]
def capture(mod,args,out): samples.append(out.detach().float())
h=m.lite_protocops.out_proj.register_forward_hook(capture)
for a in (0.,.20):
 m.train();m.lite_protocops.set_alpha(a);set_protocops_trainable(m,o,a>0);o.zero_grad(set_to_none=True)
 z=m.forward_predict(x,dataset_name='VisA',class_names=['chewinggum']*2,force_dense=False,return_aux=True)
 loss=compute_segmentation_loss(z['seg_out'],y)+torch.nn.functional.cross_entropy(z['det_logits'],l)
 if a:loss=loss+.01*z['l_kg']+.002*z['l_k']
 loss.backward();groups=collections.defaultdict(list)
 for n,p in m.named_parameters():
  if n in m.adapter_parameter_names(): groups[zero_origin_parameter_family(n)].append((n,None if p.grad is None else p.grad.norm().item()))
 print('current adapter family grads',a,[(k,len(g),sum(v is None for n,v in g),max([v for n,v in g if v is not None],default=0.0)) for k,g in groups.items()],flush=True)
 print('none or <1e-10',[(n,v) for g in groups.values() for n,v in g if v is None or v<1e-10],flush=True)
 o.step();del z,loss
m.eval()
with torch.no_grad():
 for db,cls in [('VisA','chewinggum'),('Liver','Liver')]:
  x,y,l=pair(db,cls);samples.clear()
  m.forward_predict(x,dataset_name=db,class_names=[cls]*2,force_dense=False,test_mode=True)
  v=samples[-1];print('same-class normal/abnormal raw out_proj variance',db,tuple(v.shape),v.var(dim=0,unbiased=False).mean().item(),v.norm().item(),flush=True)
h.remove()
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

### Kết quả suite trước khi chốt báo cáo

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/test_redteam_p0_p1.py tests/test_m3_sink_and_prop2.py
```

**12 passed, 1 failed trong 932.82 s, exit 1.** `tests/test_redteam_p0_p1.py:308` đo `compute_pro_score` trên 20×518² trong **0.5090359999958309 s** và fail ngưỡng **0.5 s**. Các assertion oracle perfect/inverted/tie chạy trước assertion tốc độ đã qua. Ngưỡng tuyệt đối dễ gây lỗi phụ thuộc host và tải. Tách oracle correctness khỏi benchmark perf và đo nhiều lần trên cấu hình cố định. Test decoder tách riêng cũng pass. `.claude/hooks/check_code.py --scan-all` exit 0, hai bản hook cùng SHA256 `88c1406a13233d1dde69ae2c966b6a091c2846d916d83b0a3677362f1798520d`.


## Lịch sử · audit trước remediation

Phần lưu lại dưới đây mô tả snapshot trước remediation, gồm lệnh, stdout và kết quả kiểm tra gốc. Các lỗi lịch sử không được cộng vào P0/P1 của snapshot hiện tại. Dùng bảng đầu tệp để ra quyết định GPU hiện tại.


# Phản biện mã nguồn và giao thức Phase 3 — OpenAI Codex

**NO-GO FOR PHASE 3 GPU.** Train hiện bỏ qua cổng decoder, evaluator chấp nhận checkpoint rỗng hoặc sai nguồn, và AUPRO trả 0 cho phân đoạn hoàn hảo. Chạy thêm epoch trước khi sửa ba đường này sẽ không giải đáp được các câu hỏi của thí nghiệm.

## Bảng quyết định

| Mã | Mức | Trục | File:dòng | Nguyên nhân | Tác động đến quyết định GPU |
|---|---|---|---|---|---|
| A | P0 | 1,3 | src/modules/sink_safe_pruning.py:279-295 · src/train.py:101-116,121-135 | Cổng decoder không nhận gradient tác vụ | Kiến trúc M3 chưa được huấn luyện như mô tả. |
| B | P0 | 2,4 | src/train.py:249-259 · src/evaluate.py:120-141 · src/model.py:62-64 | Checkpoint rỗng hoặc khai sai source vẫn vào đánh giá | Có thể báo điểm zero-shot cho cùng tập train/test. |
| C | P0 | 2 | src/evaluate.py:56-87 · src/metrics.py:27-39,52-82 | Đánh giá Brain gom gần một tỷ pixel trong RAM | Chặn chạy toàn tập trên host 16 GiB, 32 GiB vẫn có nguy cơ paging/OOM. |
| D | P0 | 4 | src/metrics.py:69-94 | PRO trả 0 cho dự đoán hoàn hảo | Endpoint PRO hiện sai ngay trên oracle hai pixel. |
| E | P0 | 4 | skills/zsad-benchmark/scripts/run_benchmark.py:45-88,90-104 · src/train.py:189-236 · src/data.py:176-186 | Runner chỉ ghi ledger, thiếu đường chạy benchmark và dữ liệu dev thật | Không thể chạy giao thức Phase 3 bằng entrypoint đã nêu. |
| F | P0 | 4,6 | docs/phase1a_forensic_report.md:12-19,27-40 · frozen_plan.md:9-18 | Thiết kế decoder đã dùng kết quả trên Medical-6 được gọi là locked | Không thể coi toàn bộ Medical-6 là kiểm định xác nhận độc lập. |
| G | P1 | 4 | skills/zsad-benchmark/scripts/aggregate_runs.py:14-37 · src/metrics.py:119-177 · src/evaluate.py:94-115 | Thiếu dự đoán ghép cặp và đơn vị bệnh nhân/video | CI, p-value và quyết định thắng A15 chưa tính được. |
| H | P1 | 4 | src/evaluate.py:61-90 · ../ACD-CLIP-Plus/test.py:525-555,585-590 | Metric gộp tất cả lớp khác macro-average của baseline | Có thể đảo kết luận trên dev công nghiệp. |
| I | P1 | 1,3,6 | src/modules/dw_rep_conv_lora.py:15-24,62-69 · src/modules/pillar3_training.py:96-113,151-174 · docs/mathematical_proofs.md:43-51 | DW khởi tạo lệch CLIP, cap gradient không giới hạn bán kính | Proposition 3 và diễn giải zero-origin vượt quá những gì thuật toán đảm bảo. |
| J | P1 | 2,3 | src/train.py:47-77,117-175,198-213 · src/model.py:216-238 | Retain graph, bốn teacher dense và Dice nhạy FP16 | Chưa xác lập ngân sách 24 GiB hay lợi ích thời gian train. |
| K | P1 | 1,6 | src/model.py:331-361,369-390 · src/modules/sink_safe_pruning.py:146-191 · docs/mathematical_proofs.md:7-19,25-39 | Scatter bỏ trạng thái BG cuối tier, định lý chỉ bao phủ attention cục bộ | Cần ablation và giới hạn lại tuyên bố tương đương. |
| L | P1 | 1,3 | src/model.py:153-204,305-329 · src/modules/lite_protocops.py:106-119,157-175,185-212 · ../ACD-CLIP-Plus/model/adapter.py:700-731 | T₀ khác hard anchor A15 và alpha=0 không đóng băng optimizer | Hiệu ứng của ProtoCoPS cần control cùng T₀ và cùng lịch. |
| M | P2 | 5,7 | .claude/hooks/check_code.py:31-45,63-101,145-184 · tests/test_harness_and_hooks.py:22-70 | AST và các test chưa bảo vệ các lỗi trên | Thêm regression ở entrypoint và oracle có thể bác bỏ sai sót. |

Đường dẫn tương đối lấy gốc `nextgen_acd_clip/`. Các kết quả định lượng mới là probe CPU chỉ đọc bằng chính `.venv`, seed 0, không ghi checkpoint, cache Python hoặc ledger. Các lệnh và stdout đầy đủ nằm ở phụ lục cuối. Đoạn dùng mock được đánh dấu trong từng phát hiện. Số đo CPU, kế toán bộ nhớ và ngoại suy có ý nghĩa khác nhau.

## Phát hiện theo mức độ

### A · P0 · Cổng decoder không nhận gradient tác vụ

**Vị trí** `src/modules/sink_safe_pruning.py:279-295 · src/train.py:101-116,121-135`

Hai kernel 3×3 (σ=0,6) và 7×7 (σ=1,2) trộn trên lưới 37×37 trước nội suy. Sigmoid giữ trọng số trong [0,1]. Scale và bias tự do nên có thể bão hòa hoặc đảo chiều quan hệ với độ tập trung. Nhưng cả student lẫn teacher đều gọi test_mode=False và bỏ qua toàn bộ phép trộn. TTA cũng dạy trên bản đồ chưa lọc. FamilySafe có thể thay None bằng tensor 0, sau đó AdamW decay tham số. Đây là thay đổi không có tín hiệu từ ảnh.

**Bằng chứng và điểm mù của test.** Cả hai gradient thô đều None qua ba backward VisA. M4 chỉ kiểm tra isfinite trên gradient hiện diện sau khi ghi đè. Xem lệnh và stdout [`micro`](#probe-micro), [`real`](#probe-real), [`epochs`](#probe-epochs).

**Đặc tả sửa.** Dùng chung đường tạo logits đã làm trơn ở train/eval, tách lựa chọn hình dạng đầu ra. Kiểm tra cả hai gradient trước anchor, thay đổi tham số sau optimizer, và ablate gate học được với các kernel cố định trên dev.

### B · P0 · Checkpoint rỗng hoặc khai sai source vẫn vào đánh giá

**Vị trí** `src/train.py:249-259 · src/evaluate.py:120-141 · src/model.py:62-64`

Loader bỏ qua missing/unexpected keys và tin --source_dataset mặc định VisA. Checkpoint không lưu alpha/keep ratios, đánh giá luôn dùng 0,65/0,35 và alpha khởi tạo 0,20 kể cả checkpoint warmup. Lọc clipmodel.* vẫn giữ image_encoder.* trỏ cùng visual backbone, vừa tốn đĩa vừa cho phép ghi đè trọng số đã kiểm SHA. CLI chỉ có save, không có resume, optimizer state, RNG, config hay định danh manifest.

**Bằng chứng và điểm mù của test.** Gọi main với I/O được mock và Linear thật, state_dict={} và dataset=MVTec vẫn đến guard với VisA→MVTec. Kiểm kê state thật thấy 1,136608 GiB visual mỗi epoch, khoảng 17,05 GiB/15 epoch trước các phần còn lại. Test M4 đánh giá cùng object trong RAM. Xem lệnh và stdout [`contract`](#probe-contract), [`real`](#probe-real).

**Đặc tả sửa.** Lưu allowlist trainable + buffer cần thiết, đối chiếu chính xác keys, shapes, kiến trúc, SHA CLIP, source/seed/E*, lịch alpha và chính sách inference. Chặn xung đột trước nạp. Resume cần state optimizer/scheduler/scaler, bộ sinh số, thứ tự dữ liệu và origin ban đầu. Kiểm round trip và so split-run với chạy liên tục.

### C · P0 · Đánh giá Brain gom gần một tỷ pixel trong RAM

**Vị trí** `src/evaluate.py:56-87 · src/metrics.py:27-39,52-82`

3.715×518² = 996.823.660 pixel. Riêng maps float32 ~3,99 GB (3,713 GiB), mask uint8 ~0,93 GiB. List batch + concatenate giữ 9,284 GiB. Sau cast float64 là 16,711 GiB. Chỉ thêm một index int64 đã là 24,137 GiB, chưa tính mảng đã sort, tie indices, sklearn, backbone và OS. Đây là kế toán các buffer, chưa đo RSS đỉnh toàn tập. PRO còn tạo bg_scores, một mask cỡ ảnh cho từng component và quét tối đa 200 ngưỡng.

**Bằng chứng và điểm mù của test.** 20 ảnh Brain thật (10+10), điểm ngẫu nhiên float32 cùng kích thước, 8,249 s. Phép nhân tuyến tính cho 25,54 phút/3.715 ảnh ở phân bố này, không kể inference, sort hoặc paging. Chưa có cơ sở khẳng định mất nhiều giờ hay chắc chắn OOM trên 32 GiB. M4 chỉ dùng hai ảnh. Xem lệnh và stdout [`metric`](#probe-metric).

**Đặc tả sửa.** Stream scores/labels vào ExactBinaryAccumulator theo scope đã khóa (baseline h2_clean/exact_metrics.py:150-205,211-254). Với PRO lưu nhãn component gọn và quét tích lũy theo score. Đo peak RSS, dung lượng spool, tách infer/metric/end-to-end; đối chiếu với oracle nhỏ có ties.

### D · P0 · PRO trả 0 cho dự đoán hoàn hảo

**Vị trí** `src/metrics.py:69-94`

Ngưỡng tuyến tính + lọc FPR>0,30 để lại nhiều điểm cùng FPR=0. Diện tích và độ rộng quan sát đều bằng 0. Với dữ liệu khác việc chia cho khoảng FPR quan sát cũng thay đổi mẫu số theo checkpoint.

**Bằng chứng và điểm mù của test.** Mask [0,1], score [0,1] → 0,0. Đường PRO chuẩn đạt overlap=1 tại FPR=0 và giữ mức này tới 0,30, nên AUPRO chuẩn hóa bằng 1. Không test metric nào so với oracle này. Xem lệnh và stdout [`metric`](#probe-metric).

**Đặc tả sửa.** Sweep các mức score khác nhau, xử lý ties, gom đường đơn điệu, thêm hai đầu và nội suy tại FPR=0,30, chia cho 0,30 cố định. Khóa quy ước connectivity, aggregation và ảnh không có region.

### E · P0 · Runner chỉ ghi ledger, thiếu đường chạy benchmark và dữ liệu dev thật

**Vị trí** `skills/zsad-benchmark/scripts/run_benchmark.py:45-88,90-104 · src/train.py:189-236 · src/data.py:176-186`

train.main và evaluate.main có thật. Vòng epoch huấn luyện nguồn, dev chỉ được precache text. run_benchmark không gọi train/eval/A15, không chọn E* trên dev hay quản lý B0/A1…A5/seed và thất bại. Loader generic đã khai báo tên/path/class cho BTAD, MPDD, RSDD, nhưng thiếu cả ba JSONL tại hub và ảnh local. A15 loader có ở script Phase 2 cho microbenchmark.

**Bằng chứng và điểm mù của test.** Gọi CLI mặc định chỉ kết thúc, AST không có lời gọi train/eval. MVTec bị guard bắt placeholder. Test harness quét quy tắc chứ không đi qua CLI end-to-end. Xem lệnh và stdout [`micro`](#probe-micro), [`metric`](#probe-metric), [`ledger`](#probe-ledger).

**Đặc tả sửa.** Thêm runner gọi cả hai CLI và local controls E09/A15 1/4 view, khóa dev→E* trước test, ghi run_id/config/seed/status và lỗi, xử lý retry không nhân đôi. Kiểm đủ manifest+ảnh+mask thật trước khi thuê; chỉ đòi ba tập phụ khi chạy endpoint tương ứng.

### F · P0 · Thiết kế decoder đã dùng kết quả trên Medical-6 được gọi là locked

**Vị trí** `docs/phase1a_forensic_report.md:12-19,27-40 · frozen_plan.md:9-18`

Phase 1A so blur trực tiếp trên Liver/Retina/ColonDB rồi nêu đây là động cơ chọn decoder. Tách ảnh theo hash giữa VisA và Medical-6 chỉ xử lý giao dữ liệu. Thông tin từ endpoint đã ảnh hưởng lựa chọn kiến trúc, kể cả khi train.py không nhắc tên Medical. So MVTec E1 với VisA E7/A15 còn thay cả epoch/công thức, không cô lập tác động source.

**Bằng chứng và điểm mù của test.** Các run_id Liver và câu liên kết lựa chọn trong báo cáo hiện hữu. Hook chỉ kiểm literal trong train/tune. Không có bằng chứng ảnh Medical đã tham gia backward. Xem lệnh và stdout [`ledger`](#probe-ledger).

**Đặc tả sửa.** Công khai dataset/endpoint từng xem cùng quyết định đã thay đổi. Gọi các kết quả đã dùng là exploratory, đăng ký tiêu chí trên dev công nghiệp rồi xác nhận bằng cohort/nhóm giữ kín thật sự. Nếu không có tập mới, thu hẹp tuyên bố trước khi chạy.

### G · P1 · Thiếu dự đoán ghép cặp và đơn vị bệnh nhân/video

**Vị trí** `skills/zsad-benchmark/scripts/aggregate_runs.py:14-37 · src/metrics.py:119-177 · src/evaluate.py:94-115`

Helper thực sự lấy lại mẫu seed và image dùng chung chỉ số cho hai mô hình và mọi seed. Mặc định AP ảnh, B=2.000, CI percentile. Holm dùng nhân (m−rank), cumulative max và hoàn thứ tự. CLI chỉ in JSONL; tập hợp scalar không tái dựng AP pixel. Với một lớp, vòng while không thể thoát. P hai đuôi đếm dấu bootstrap chưa phải kiểm định null đã hiệu chuẩn; 3 seed cung cấp ít thông tin về phương sai seed.

**Bằng chứng và điểm mù của test.** Probe dừng sau lần redraw thứ 10 với y toàn 1. Cả ba tập Colon chỉ dương ở mức ảnh. Liver 10 tiền tố cho 1.493 ảnh, Retina 15/1.805, Brain 777/3.715. Manifest không cung cấp ID bệnh nhân/thủ thuật xác nhận. Không suy ra tiền tố là patient hoặc đã có leakage qua split. Xem lệnh và stdout [`micro`](#probe-micro), [`contract`](#probe-contract), [`metric`](#probe-metric).

**Đặc tả sửa.** Lưu ID ảnh, seed, arm, nhãn, dự đoán/map hoặc tham chiếu spool và nhóm được xác minh. Join theo khóa, chặn thiếu/trùng, tính lại metric pixel trên ảnh lấy mẫu nguyên vẹn; đơn lớp trả N/A cho phân loại ảnh, vẫn tính pixel. Bootstrap seed × patient/procedure (ảnh trong nhóm đi cùng nhau), giữ cặp, báo độ nhạy theo nhóm nếu thiếu mapping; chỉ áp Holm trên họ giả thuyết đăng ký trước.

### H · P1 · Metric gộp tất cả lớp khác macro-average của baseline

**Vị trí** `src/evaluate.py:61-90 · ../ACD-CLIP-Plus/test.py:525-555,585-590`

Candidate concatenate mọi class trước tính AP/AUROC. Baseline exact gọi theo class rồi lấy mean. Medical một class không có sai khác này. Baseline còn chọn legacy trên industrial, cls_only trên Medical.

**Bằng chứng và điểm mù của test.** Hai lớp với scores [0,8;0,9] và [0,1;0,2], mỗi lớp xếp đúng. Macro AUROC/AP=1/1, pooled=0,75/0,833333. M4 không so evaluator của hai arm. Xem lệnh và stdout [`contract`](#probe-contract).

**Đặc tả sửa.** Khóa score_rule và macro/micro theo endpoint. Chạy cùng evaluator với cùng file ID, class weights và cùng conversion mask cho baseline/candidate. Lưu kết quả từng class.

### I · P1 · DW khởi tạo lệch CLIP, cap gradient không giới hạn bán kính

**Vị trí** `src/modules/dw_rep_conv_lora.py:15-24,62-69 · src/modules/pillar3_training.py:96-113,151-174 · docs/mathematical_proofs.md:43-51`

Head thật có B=0 nên W_eff=W0 dù A Kaiming. DW lại dùng B~Normal(0,0.02). Sau rescale chuẩn, AddWeight dùng 0,85x+0,15a. Chỉ đặt DW B=0 vẫn cho 0,85x. Penalty tính ½Σ||θ−θ_init||². A hoặc B ngẫu nhiên không gây penalty bước 0; sau cập nhật A bị kéo về A_init chứ không phải về zero. Norm tham số thừa số còn phụ thuộc chọn cơ sở. Cap chỉ chặn thành phần anchor trước AdamW, không chiếu tham số.

**Bằng chứng và điểm mù của test.** Trên stage nhỏ ||out−x||/||x||=0,21038, penalty=0. Trên ViT thật ||DW B₀||=2,54. Với gradient tác vụ hằng, 100 bước cho bán kính 90,10 dù tỉ lệ hiệu dụng ≤0,10000001. Test cũ chỉ assert ratio. Xem lệnh và stdout [`micro`](#probe-micro), [`real`](#probe-real).

**Đặc tả sửa.** Chọn rõ anchor-to-init hoặc residual chức năng. Nếu cần identity, dùng x+g·residual với nhánh có đạo hàm khởi đầu hữu ích; kiểm output/gradient khi khởi tạo. Neo head B và proto out_proj về zero, LN/id_scale/i_w về init; tránh kéo A về 0 chỉ vì tên zero-origin. Nếu cần bất đẳng thức bán kính, chiếu sau optimizer. Bỏ tỷ lệ 0,2684× như bảo đảm generalization nếu chưa có cùng chuẩn, Lipschitz, effective dimension, n độc lập, và giả thiết chuyển miền.

### J · P1 · Retain graph, bốn teacher dense và Dice nhạy FP16

**Vị trí** `src/train.py:47-77,117-175,198-213 · src/model.py:216-238`

Anchor mới chỉ phụ thuộc leaf. Giữ graph task làm kéo dài tuổi activation tới phần anchor/optimizer, không chứng minh rò qua epoch. Teacher giữ student graph trong lúc chạy 4 forward no_grad; eval gấp DW, sáu head và ba K mỗi batch, train xóa cache. Backbone được ép eval và patch dropout tắt. Không nên tái dùng cache giữa các optimizer.step. CLI TTA mặc định off, trong khi train_one_step mặc định on. Không có AMP/scaler; guard FP32 chỉ cho DW norm. CLIP có nhánh checkpoint nhưng flag mặc định False.

**Bằng chứng và điểm mù của test.** Backward anchor sau backward thường thành công. Test Dice ở p=0,5, mask toàn 1: FP16=1 so với FP32≈0,33333 vì p.sum() overflow, còn focal finite; clamp tại xác suất bão hòa cho cả hai đạo hàm bằng 0. Đây là phép nhập FP16 trực tiếp, chưa phải lỗi xảy ra mặc định FP32 hay dự báo chắc chắn CUDA autocast. Cùng logits nhỏ, norm gradient focal candidate/A15=0,407158/0,407131; Dice=0,137556/0,099990. Xem lệnh và stdout [`micro`](#probe-micro), [`real`](#probe-real), [`base`](#probe-base), [`contract`](#probe-contract), [`memory`](#probe-memory), [`loss`](#probe-loss).

**Đặc tả sửa.** Bỏ retain_graph, lấy raw gradient anchor từ θ−θ₀ trong FP32, batch phép tính norm để tránh .item() đồng bộ từng tensor. Teacher chỉ trả đầu ra dùng cho KL. Đo thực tế folding/on-off, peak allocated/reserved dense warmup và sparse B=4/6. Giữ Dice sums và focal/log trong FP32; FP16 phải unscale trước family cap và clip, skip update khi inf. Khóa rõ AdamW/Adam, LR theo nhóm và lịch, HPA-DSR ranking bật/tắt có control. Baseline train.py:339-340,544-548,1171-1172,1230-1279,1303-1311 có scaler, ranking, checkpointing, nhóm text/image/prompt và StepLR; lịch cosine không phải mặc định baseline.

### K · P1 · Scatter bỏ trạng thái BG cuối tier, định lý chỉ bao phủ attention cục bộ

**Đường ảnh hưởng gián tiếp của sink.** Trên một ảnh VisA thật, sau khi chọn bốn sink và giữ nguyên Stage-1 prototypes, cộng 10 vào các kênh chẵn của đúng bốn packed sink trước block 9 làm max |Δ seg probability| = 0,011138 và |Δ det probability| = 0,005021. Tuyên bố zero leakage chỉ đúng tại đầu vào các helper inpaint/pool. Nếu yêu cầu zero end-to-end theo kill criterion M3, cần đổi attention/masking hoặc thu hẹp phát biểu và khóa lại tiêu chí trước benchmark. [Lệnh và stdout](#probe-sink)

**Vị trí** `src/model.py:331-361,369-390 · src/modules/sink_safe_pruning.py:146-191 · docs/mathematical_proofs.md:7-19,25-39`

Với 1.369 patch, tier 1 giữ 890, bỏ 479; tier 2 giữ 479, bỏ 890. x[-1] ảnh hưởng kept/CLS qua attention trong block nhưng bị cắt khỏi scatter. Tại boundary không patch bị prune nào nhận trực tiếp delta của BG. DW vẫn xử lý cả grid và có thể thay đổi chúng. Carry-forward đúng nghĩa cache; frozen_plan không bắt buộc broadcast delta. Prop.2 dùng mean key, trong khi merge trước LayerNorm/K projection; LN(mean x) nói chung khác mean(LN(x)). Giá trị V khác nhau, CLS query và tích lũy qua nhiều block cần phân tích riêng.

**Bằng chứng và điểm mù của test.** Đổi riêng x[-1] thêm 100 trước scatter → max diff=0. Mask [L,L] có +log N ở cột cuối, dùng chung B và H do số token cố định. Block 9 thật B=2 ở train và eval cho kết quả giống nhau giữa hai mode; FP32 max output/L1≈5,36e−7/2,01e−7, FP16≈9,77e−4/4,88e−4, BF16≈4,88e−3/5,62e−3. Prop.1 folding đại số đúng, nhưng input FP32 biên độ 1e5 cho sai số 0,001465 >1e−5. Đó là phản ví dụ cho mọi X, không phải lỗi số trên ảnh thường. Xem lệnh và stdout [`micro`](#probe-micro), [`real`](#probe-real), [`contract`](#probe-contract).

**Đặc tả sửa.** Giữ hai đối chứng carry-forward và scatter(delta_BG) lên chính mask đã merge, đo AP lesion nhỏ, displacement và latency theo tier; không broadcast lên sink. Đo ε trên key từng head, attention mass và output trên ảnh thật; báo tolerance theo dtype/scale. Inpaint sau project trong cả hai đường fold nên không phá đại số của kernel. Giới hạn Ω(1) cho chế độ khối lượng BG phù hợp.

**Lỗi tại góc ảnh.** Trong `src/modules/sink_safe_pruning.py:217-227`, `valid_cnt` đã clamp_min(1) khi đem so với 0. Bốn sink mặc định có thể phủ cả vùng lân cận hợp lệ của góc trên trái. Với mọi non-sink bằng 1, kết quả góc là 0, trong khi fallback global_mean phải là 1. Giữ count gốc cho điều kiện và chỉ clamp mẫu số khi chia; thêm fixture với indices [0,1,37,38]. [Lệnh và stdout](#probe-corner)

### L · P1 · T₀ khác hard anchor A15 và alpha=0 không đóng băng optimizer

**Vị trí** `src/model.py:153-204,305-329 · src/modules/lite_protocops.py:106-119,157-175,185-212 · ../ACD-CLIP-Plus/model/adapter.py:700-731`

Candidate normalize từng prompt, mean, normalize, stack 3×768×2. Cùng cách tổng hợp baseline utils.py:160-175,220-230, nhưng EOS candidate qua ln_final và text_projection chung; A15 dùng LayerNorm riêng từng tầng, không text_projection ở đường hard anchor. Risk thô = softmax(10·seg·T₀) để chọn sink; inpaint rồi tính lại risk, entropy, normal weighted mean, top 5% anomaly cho ΔT. T₀ cache khiến cache miss vẫn gọi text encoder. Ở alpha=0, task không phụ thuộc delta nhưng L_kg vẫn nối synth, AdamW/anchor có thể cập nhật. Bias K dùng chung triệt tiêu trong softmax theo group.

**Bằng chứng và điểm mù của test.** Out_proj zero nên delta mọi ảnh bằng 0 ở init. Sau ba update đã có biến thiên trên cả cặp VisA và Liver, không chứng minh utility. Test M2 kiểm số lần gọi và sink immunity, không kiểm đối chứng T₀, hoán đổi ảnh, hay fidelity lịch freeze. Với candle, hai tensor cùng kích thước nhưng cosine từng group/state nằm trong [−0,0306; 0,0076], max |diff|=0,81732. Baseline ở đây là A15 đã huấn luyện. Cache lưu clone ở lần tạo đầu nên đối chiếu data_ptr lần đầu không đo được cache hit. Xem lệnh và stdout [`base`](#probe-base), [`real`](#probe-real), [`epochs`](#probe-epochs).

**Đặc tả sửa.** Chọn và ghi tên không gian embedding, so baseline hard anchor và frozen CLIP T₀ với cùng n_groups/checkpoint; ablate static/conditioned, hoán đổi Δ giữa ảnh cùng class và zero branch. Freeze thực sự bằng requires_grad/loại khỏi optimizer trong warmup nếu đó là ý định. Đánh giá theo cohort dev và nhiều seed, không tune trên Liver.

### M · P2 · AST và các test chưa bảo vệ các lỗi trên

**Vị trí** `.claude/hooks/check_code.py:31-45,63-101,145-184 · tests/test_harness_and_hooks.py:22-70`

Hook nhận diện tên cuối và literal, không resolve alias/dataflow hoặc **kwargs; scan-all đệ quy trong src/scripts/skills, bỏ entrypoint ở ngoài ba root. Theo prefix nên tune logic trong tên khác có thể bỏ lọt. Test dùng hooks/check_code.py; hai bản cần kiểm parity.

**Bằng chứng và điểm mù của test.** Probe check_file trong RAM trả ([],[]) cho alias split và kwargs động. PASS ở test line count hoặc snapshot không có ý nghĩa gradient/scientific readiness. Xem lệnh và stdout [`micro`](#probe-micro), [`ledger`](#probe-ledger).

**Đặc tả sửa.** Thêm fixture hồi quy A–L, kiểm runtime role/manifest/metric config ở entrypoint. Kiểm file ngoài root khi là runner thực; dùng cùng implementation hook cho hai đường gọi.

## Đọc các probe theo đường đi của tensor

- **Gradient trước FamilySafe.** `real` dùng batch VisA 2 ảnh thật, seed 0, sparse cả ba bước (alpha 0 → 0,20 → 0,20), có đủ segmentation, detection, L_kg, L_k. Bỏ TTA và cap để nhìn gradient tác vụ thô. Ở bước đầu, sáu ma trận A của head bằng 0 gradient vì B=0. Chúng nhận tín hiệu ở bước tiếp theo. DW B của cả ba stage luôn nhận tín hiệu. DCS và direction_logits nhỏ nhưng vượt 1e−10 ở cả ba bước. Bias k_up theo stage ở khoảng 1,5e−11 đến 3e−11; cùng một offset ở mọi group bị softmax khử. Gate là trường hợp None lặp lại. Phụ lục liệt kê mọi tên dưới ngưỡng, min/max mỗi family và các bước sau khởi tạo.
- **Alpha và curriculum.** `epochs` đi qua đúng train_one_step với FamilySafe, một bước cho mỗi giá trị epoch 1–15, trên cùng một ảnh VisA. Warmup dense hai bước, bước 3 dùng 0,80/0,55; alpha từ epoch 4 là 0,05, epoch 5 là 0,10, epoch 6 trở đi là 0,20. Đường chạy này phân biệt gradient bằng 0 với thay đổi do weight decay. Không dùng loss trên ảnh huấn luyện lặp để suy ra hiệu năng sau 15 epoch đầy đủ.

  Tại bước 15, task norm của LiteProtoCoPS đạt 0,103401 và direction_logits đạt 1,36e−8. Task norm của gate bằng 0 ở cả 15 bước, trong khi gate_scale trôi từ 1 xuống 0,999999106. Đây là sai lệch đo được giữa cập nhật tham số và học từ gradient tác vụ.
- **ΔT(I).** Hook lấy trực tiếp output của out_proj trước cộng T₀/normalize. Trung bình phương sai giữa hai ảnh (unbiased=False) ở init bằng 0. Sau ba update VisA là 4,124e−9; Liver là 4,738e−11. Hai ảnh VisA khác cả class (macaroni1/chewinggum), hai ảnh Liver cùng class. Số dương bác bỏ collapse hằng tuyệt đối ở trạng thái đo; mẫu hai ảnh không xác lập effect size, tính phân biệt tổn thương hay cải thiện AP. Dùng phép hoán đổi trong class và so suy giảm AP trên dev.
- **Image-level và calibration.** `src/modules/sink_safe_pruning.py:243-256` L2-normalize det patch, lấy 0,5 mean non-sink + 0,5 mean top-68 non-sink rồi normalize. `src/model.py:467-482` nhân cosine với text theo stage bằng 10, mean logits qua group rồi softmax lớp 1. Tên cls_only chỉ ánh xạ sang det_prob, không phải logit từ CLS token. Hybrid = 0,5 det_prob + 0,5 max pixel probability. ECE 15 bin đo sai lệch giữa xác suất lớp dương và tần suất dương trên ba tập có đủ hai nhãn; không có temperature fitting trên dev. Colon trả None cho metric ảnh. Không diễn giải giá trị softmax như xác suất lâm sàng đã hiệu chuẩn.
- **Chi phí GPU.** Mỗi lần chuyển eval tạo 18 tensor fold với 20.060.544 byte trên cấu hình thật, ba lần CPU 67,60 / 217,48 / 89,22 ms trong phiên chẩn đoán có tiến trình khác. train() trả backbone về eval. Các con số trên không đo CUDA hoặc phần trăm wall time do folding. Với B=6, attention dense 16 head × 1.370² × 6 × 4 byte xấp xỉ 687 MiB một tensor nếu materialize FP32. 8 block đầu trước adapter không nhất thiết lưu graph khi input/backbone frozen. `../ACD-CLIP-Plus/model/transformer.py:225-257` dùng MHA mặc định trả attention weights; `src/model.py:222-226` bỏ weights. Kiểm fast path tương đương khi tắt need_weights trên bản candidate. Đừng nhân kích thước một tensor với 24 rồi gọi đó là VRAM đỉnh.

  Trên cùng một ảnh VisA, dense forward/backward FP32 lưu khoảng 2,860 GiB storage ngoài parameters/buffers khi checkpointing tắt và 0,318 GiB khi bật, theo saved_tensors_hooks đếm storage theo địa chỉ. Phép đếm bỏ trùng địa chỉ; đây là số byte storage từng được hook thấy, không phải peak RSS hay peak CUDA. Backward anchor độc lập không cần retain_graph của tác vụ. [Lệnh và stdout](#probe-memory)
- **Loss.** Decoder trả hai probabilities cho train, một bản đồ xác suất ở test. Detection mới dùng cross_entropy trên logits. Focal dùng one-hot FP32 nên phép log chạy trên pt FP32 ở probe. Hai bản focal khác quy tắc smoothing và clamp; hai bản Dice khác smooth (1e−5 và 1). Xem `loss` để đối chiếu gradient theo cùng logits thay vì chỉ so loss vô hướng.
- **Nguồn dữ liệu và sức mạnh thống kê.** `scripts/verify_data_integrity.py:51-67,151-164` so ảnh giữa nguồn và đích bằng SHA và correlation ảnh thu nhỏ. Điều đó không chứng minh các lát MRI/CT/OCT hoặc frame nội soi độc lập trong cùng tập. Với Colon_clinicDB và Colon_colonDB tên số thứ tự không xác định đường biên video. Kvasir dùng mã ảnh, quan hệ với thủ thuật cần metadata gốc. Không báo số bệnh nhân từ tiền tố. Lưu đồng thời N ảnh, G nhóm, S seed và CI theo đơn vị dùng để suy luận; nếu chưa phục hồi được nhóm, giới hạn kết luận ở chính bộ ảnh. Hai nghìn lượt resample không tăng S hay G. IX.5–IX.6 của AI-Vibe-Researcher yêu cầu xem dữ liệu và kiểm chứng phát hiện; kết luận về metadata ở đây lấy từ manifest thực tế.

## Năm tệp test và giới hạn của 7/7 PASS

| Tệp và vị trí | Điều test thực sự kiểm | Regression còn thiếu |
|---|---|---|
| tests/test_harness_and_hooks.py:22-70 | Giới hạn dòng, scan, vài literal bị cấm, snapshot baseline | Dùng runner thật với dữ liệu nhỏ, lỗi mount, manifest thiếu, ledger bị lặp, tập ngoài scope. Kiểm CLI reject checkpoint rỗng/tráo source. Hai bản hook cùng SHA trong probe ledger. |
| tests/test_m1_parity.py:20-75,79-112 | Fold/unfold sau perturbation, end-to-end x ngẫu nhiên FP32 B=1, class candle | Đối chiếu với CLIP tại step 0, sai số tuyệt đối/tương đối theo dtype, kích thước, biên độ, checkpoint đã học và fold sau optimizer.step. |
| tests/test_m2_protocops.py:20-69 | Cache nóng hai class và sink corruption ở helper | Cold miss, cache đúng (dataset,class), T₀ so A15, hoán đổi Δ cùng class, gradient và cập nhật warmup thật. |
| tests/test_m3_sink_and_prop2.py:25-62,65-94 | Block thật, eval FP32, B=1, BG giống hệt. Thay đổi sink ngay đầu vào helper pooling/inpaint | Thay sink trước attention trên mô hình thật, đo cả ảnh hưởng gián tiếp qua kept; BG khác nhau/K,V thực, scatter hai tier, B>1, metric ở AMP. |
| tests/test_m4_backward_and_familysafe.py:23-82 | Hai bước VisA thật, tỉ lệ epoch 4 và alpha=0,20, teacher 4 view, kiểm cap; không phải test dense/alpha=0 | Mỗi family phải có gradient tác vụ mong đợi trước merge, cập nhật đúng lịch; kiểm SOFTMAX/AMP, round trip checkpoint và resume. Assertion isfinite vẫn đúng với 0 hoặc bỏ qua None. |

Báo cáo independent_review_stage_cpu.md:11-19 ghi verdict theo checklist; phase2_prototype_validation.md:23-35 phân biệt GFLOPs và wall-clock. Không có test chạy accumulator full-resolution của candidate, AUPRO trên oracle, hoặc đường từ dự đoán qua CI đến Holm.

Trong baseline, `model/adapter_modules.py` triển khai MLPAdapter, ConvLoraBlock/ConvLoraAdapter và FourDirectionSS2D trên đặc trưng cũ. Candidate chuyển scan sang bottleneck query, vẫn cần grid 37×37, pooling, LayerNorm và hai projection cho mọi stage. Dùng riêng thời gian CUDA của từng nhóm toán tử để tách phần giảm FLOPs từ attention khỏi phần memory-bound trên grid. Phase 1A (`scripts/run_phase1a_forensics.py:189-202`) dùng 6+6 ảnh Liver chọn theo diện tích mask ≤1,5%, 6+6 Brain/Retina và 8 frame ColonDB. Mức giảm peak trên mẫu này không ước lượng tác động trên toàn quần thể.

## Ba phản biện có thể làm thay đổi kết luận bài báo

1. **Đóng góp vượt các thành phần có sẵn nằm ở đâu?** Các đối chứng cần tách điều kiện hóa kiểu CoPS, pruning/merging, foldable convolution, DCS và T₀. Giữ cùng backbone/không gian text, E*, số seed và ngân sách tuning; thêm static-T₀, shuffled-Δ, fixed gate, no-prune và prune-only. So biến đổi AP trên cùng ảnh, kèm thời gian. Một stack nhiều thành phần và ít tham số tự nó không chứng minh tương tác mới. Cơ sở đối chiếu là các mục CoPS, KeepAD, ToMe, Conv-LoRA, RepVGG trong docs/paper_cards.md.
2. **Lợi tốc độ có tới người dùng ở batch thật?** Phase 2 báo 1,581× GFLOPs nhưng 1,342× wall-clock CPU; 4-view là đại lượng suy từ 4 lần single view trong scripts/run_phase2_cpu_validation.py:217-246. Gather/scatter, tạo mask, conv và DCS trên grid dense, copy CPU và bốn forward teacher đều có chi phí khác nhau. Đo candidate/A15 cùng hardware, precision, B≥4, cache nóng, synchronize và lặp; báo median/p95, train images/s, infer-only, end-to-end, VRAM/RSS, single-view và 4-view thực. tracemalloc ở script:92-99 không đo native tensors/VRAM.
3. **Có thể quy kết kết quả cho phương pháp trên bệnh nhân mới?** Dùng dữ liệu đã xem để chọn blur, so nguồn huấn luyện lẫn epoch, và dùng CI theo frame tạo ba nguồn thiên lệch. Khóa num_sinks=4, keep=(0,65;0,35), det_topk=68, mọi thử nghiệm lân cận cùng budget trên dev; ghi toàn bộ thất bại. So nguồn cùng epoch/recipe. Khóa cohort theo patient/procedure, công bố sensitivity với đơn vị resample và loại trùng theo group. Tách kết luận exploratory khỏi kiểm định trên cohort độc lập.

## Quyết định và thứ tự sửa

**NO-GO FOR PHASE 3 GPU.** Chưa cấp ngân sách cho lượt huấn luyện/benchmark chính. Sau khi sửa trên CPU, dành bước GPU đầu tiên để đo tính tương thích kernel và tài nguyên trên đúng cấu hình đích.

### [P0 - MUST FIX BEFORE GPU]

1. Sửa nhánh decoder (A) và ràng buộc checkpoint/source (B); test train–save–load–eval qua entrypoint, bao gồm checkpoint sai metadata.
2. Chuyển exact accumulator sang disk spool (C); sửa AUPRO (D). Yêu cầu oracle perfect=1, tie cases đúng và kết quả AP/AUROC trùng baseline trên fixture nhiều class với cùng quy ước.
3. Hoàn thiện runner, dữ liệu dev và control (E); chạy smoke bằng dữ liệu thật sẵn có trên CPU, chứng minh failure cũng được ghi và có thể resume đúng checkpoint.
4. Chốt lại nhãn exploratory/confirmatory và cohort kiểm định (F). Nếu chỉ có dữ liệu cũ, giới hạn ngay tuyên bố khoa học khi đăng ký run.

### [P1 - HIGH-IMPACT SCIENTIFIC/SPEED FIXES]

Khóa đơn vị/bootstrap/Holm và macro/micro (G,H) trước lượt dùng để báo kết quả. Sửa hoặc thu hẹp Proposition 1–3, đối chứng origin, delta_BG và T₀ (I,K,L). Đưa peak memory, AMP, grad checkpointing, teacher và các recipe khác baseline vào bảng đối chứng (J); giữ cổng ≥1,5× so single-view và ≥6× so 4-view ở B≥4 theo frozen_plan.md:19-29.

### [P2 - POLISH & REGRESSION TESTS]

Mở rộng hook và năm bộ test theo bảng trên (M); thêm fixture perfect/inverted/tied/all-positive, pairing thiếu seed/ID và duplicate ID, kiểm kết quả bootstrap có thể lặp lại. Bổ sung test A–L cùng thay đổi tương ứng trước khi dùng kết quả Phase 3. Không có bản vá nào được áp dụng trong cuộc audit này.

Với sweep n_groups, ghi rõ các tầng áp dụng pruning. `src/model.py:73-76,369-410` cho G=2 chỉ có một tier, G=4 prune sau block 6 và 12 rồi tiếp tục dùng tập active. So sánh số group vì thế đồng thời đổi số block chạy dense. Ghi token count theo block và thêm control có lịch pruning cố định.

## Phụ lục lệnh và kết quả trực tiếp

Chạy từ `nextgen_acd_clip/` bằng PowerShell. Here-string chuyển mã vào stdin, không tạo script tạm. `-B` chặn ghi `.pyc`. Output in số thập phân dùng dấu chấm theo Python. Các ví dụ nhỏ dùng tensor tổng hợp được ghi ngay trong lệnh; chỉ probe `real`, `epochs`, `memory`, `metric` và `sink` đọc ảnh thật hoặc mask thật.

### Probe micro

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch,numpy as np,runpy,ast,sys
from pathlib import Path
from unittest.mock import patch
from src.train import BinaryFocalLoss,BinaryDiceLoss
from src.modules import DWRepConvLoRA,AddWeight,ZeroOriginFamilySafeAnchor
from src.modules.sink_safe_pruning import scatter_carry_forward_grid,ScaleAdaptiveDualKernelDecoder
from src.modules.pillar3_training import get_protocops_alpha_for_epoch,get_curriculum_keep_ratios
torch.manual_seed(0);torch.set_num_threads(1)
d=DWRepConvLoRA(16,16);w=AddWeight(d_model=16);x=torch.randn(9,2,16);u=d(x);z=w(x,u*x.norm(dim=-1,keepdim=True)/u.norm(dim=-1,keepdim=True).clamp_min(1e-6));a=ZeroOriginFamilySafeAnchor(d)
print('init A B drift ratio anchor',d.lora_A.norm().item(),d.lora_B.norm().item(),((z-x).norm()/x.norm()).item(),a.loss(d).item())
z.sum().backward();a.loss(d).backward();print('independent backward ok')
q=torch.nn.Linear(1,1,bias=False); q.weight.data.zero_();anc=ZeroOriginFamilySafeAnchor(q)
for _ in range(100):
 g={'weight':-torch.ones_like(q.weight)};raw={'weight':q.weight.detach()};r=anc.apply_family_budget(q,task_gradients=g,raw_anchor_gradients=raw,anchor_lambda=1.)
 with torch.no_grad(): q.weight.sub_(q.weight.grad)
print('100 steps radius ratio',q.weight.item(),r['max_effective_ratio'])
base=torch.zeros(4,1,1); kept=torch.tensor([[0,1]]); tokens=torch.ones(4,1,1)
def scatter(): return scatter_carry_forward_grid(base,tokens[1:-1],kept)
y=scatter();tokens[-1]+=100; print('scatter diff', (scatter()-y).abs().max().item(),scatter().flatten().tolist())
for typ in [torch.float16,torch.bfloat16,torch.float32]:
 p=torch.full((1,2,518,518),.5,dtype=typ,requires_grad=True);t=torch.ones(1,1,518,518)
 l=BinaryFocalLoss()(p,t);l.backward();print(typ,'focal grad dice',l.item(),p.grad.abs().max().item(),BinaryDiceLoss()(p[:,1],t[:,0]).item())
p=torch.ones(1,2,1,1,requires_grad=True);p.data[:,1]=0
loss=BinaryFocalLoss()(p,torch.ones(1,1,1,1));loss.backward();print('saturated',loss.item(),p.grad.flatten().tolist())
dec=ScaleAdaptiveDualKernelDecoder();v=torch.randn(1,2,9,9,requires_grad=True)
dec([v],18)[:,1].sum().backward(); print('decoder raw grads',dec.gate_scale.grad,dec.gate_bias.grad)
for ep in [1,2,3,4,5,6,15]:print('schedule',ep,get_protocops_alpha_for_epoch(ep),get_curriculum_keep_ratios(ep))
for file in ['skills/zsad-benchmark/scripts/run_benchmark.py','skills/zsad-benchmark/scripts/aggregate_runs.py']:
 with patch.object(sys,'argv',[file]):runpy.run_path(file,run_name='__main__') if 'aggregate' not in file else None
 tree=ast.parse(Path(file).read_text())
 print(file,[e.name for e in tree.body if isinstance(e,ast.FunctionDef)],sorted({ast.unparse(c.func) for c in ast.walk(tree) if isinstance(c,ast.Call) and any(k in ast.unparse(c.func) for k in ['train','evaluate','bootstrap','holm'])}))
hook=runpy.run_path('.claude/hooks/check_code.py')
with patch.object(Path,'read_text',return_value='from sklearn.model_selection import train_test_split as split\nsplit(rows)\nf(**opts)'):
 print('hook',hook['check_file'](Path('scripts/trial.py')))
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
init A B drift ratio anchor 2.3548898696899414 0.3329292833805084 0.210382878780365 0.0
independent backward ok
100 steps radius ratio 90.10009002685547 0.10000000353902572
scatter diff 0.0 [1.0, 1.0, 0.0, 0.0]
torch.float16 focal grad dice 0.1732868254184723 4.470348358154297e-06 1.0
torch.bfloat16 focal grad dice 0.1732868254184723 4.4405460357666016e-06 0.3333035111427307
torch.float32 focal grad dice 0.1732868254184723 4.446643742994638e-06 0.3333333134651184
saturated 12.023608207702637 [0.0, 0.0]
decoder raw grads None None
schedule 1 0.0 (1.0, 1.0)
schedule 2 0.0 (1.0, 1.0)
schedule 3 0.0 (0.8, 0.55)
schedule 4 0.05 (0.65, 0.35)
schedule 5 0.1 (0.65, 0.35)
schedule 6 0.2 (0.65, 0.35)
schedule 15 0.2 (0.65, 0.35)
skills/zsad-benchmark/scripts/run_benchmark.py ['_git_sha', '_dir_code_sha256', 'append_run_record'] []
skills/zsad-benchmark/scripts/aggregate_runs.py ['summarize_runs', 'main'] []
hook ([], [])
```

### Probe metric

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import numpy as np,time
from src.config import seed_everything
from src.metrics import compute_pro_score
from src.data import get_stratified_minibatch,load_manifest,DATA_PATH
seed_everything()
n=3715*518**2
print('pixels GiB map list+concat +float64 +int64sort',n,*[round(n*k/2**30,3) for k in [4,10,18,26]])
for db in ['Brain','Liver','Retina','Colon_clinicDB','Colon_colonDB','Colon_Kvasir','BTAD','MPDD','RSDD']:
 try: rows=load_manifest(db)
 except FileNotFoundError: print(db,'missing manifest');continue
 print(db,len(rows),sorted(rows[0]),rows[0]['image_path'],sum((DATA_PATH[db]/r['image_path']).exists() for r in rows),sum(int(r['label']) for r in rows))
print('perfect PRO',compute_pro_score(np.array([[[0.,1.]]]),np.array([[[0,1]]])))
ds=get_stratified_minibatch('Brain',10,10,seed=0)
m=np.stack([u['mask'][0].numpy() for u in ds])
s=np.random.default_rng(0).random(m.shape,dtype=np.float32)
t=time.perf_counter(); v=compute_pro_score(s,m);elapsed=time.perf_counter()-t
print('20 PRO random scores real masks',v,elapsed,'linear minutes',elapsed*3715/20/60)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
pixels GiB map list+concat +float64 +int64sort 996823660 3.713 9.284 16.711 24.137
Brain 3715 ['class_name', 'image_path', 'label'] good/img/00000_96.png 3715 3075
Liver 1493 ['class_name', 'image_path', 'label'] good/img/10_295.png 1493 660
Retina 1805 ['class_name', 'image_path', 'label'] good/img/10_1.png 1805 764
Colon_clinicDB 612 ['class_name', 'image_path', 'label', 'mask_path'] images/1.png 612 612
Colon_colonDB 380 ['class_name', 'image_path', 'label', 'mask_path'] images/1.png 380 380
Colon_Kvasir 1000 ['class_name', 'image_path', 'label', 'mask_path'] images/cju0qkwl35piu0993l0dewei2.png 1000 1000
BTAD missing manifest
MPDD missing manifest
RSDD missing manifest
perfect PRO 0.0
20 PRO random scores real masks 0.14771283887017192 8.2492276999983 linear minutes 25.538234087911405
```

### Probe contract

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import sys,runpy,torch,numpy as np,ast,inspect
from unittest.mock import patch
from pathlib import Path
from src import evaluate as ev
from src.train import train_one_step
from src.metrics import paired_seed_image_bootstrap,compute_exact_auroc_ap
from src.modules import DWRepConvLoRA
from src.data import assert_no_source_target_leakage
from src.model import SparseSubProtoCoPSACDCLIP
torch.manual_seed(0);torch.set_num_threads(1)
y=np.array([0,1,0,1]);s=np.array([.8,.9,.1,.2])
print('pooled vs macro',compute_exact_auroc_ap(s,y),np.mean([compute_exact_auroc_ap(s[i:i+2],y[i:i+2]) for i in (0,2)],axis=0))
counter=0
def trace(frame,event,arg):
 global counter
 if frame.f_code is paired_seed_image_bootstrap.__code__ and event=='line' and 'img_idx = rng.' in inspect.getsourcelines(paired_seed_image_bootstrap)[0][frame.f_lineno-inspect.getsourcelines(paired_seed_image_bootstrap)[1]]:
  counter+=1
  if counter==10:raise TimeoutError
 return trace
try:
 sys.settrace(trace);paired_seed_image_bootstrap(np.zeros((1,2)),np.zeros((1,2)),np.ones(2),n_resamples=1)
except TimeoutError: print('one-class redraws interrupted',counter)
finally: sys.settrace(None)
d=DWRepConvLoRA(16,16)
v=torch.randn(49,2,16)*1e5
with torch.no_grad():
 a=d(v);d.eval();print('fold FP32 max', (a-d(v)).abs().max().item())
def capture(model,target_dataset,**kw):
 assert_no_source_target_leakage(kw['source_dataset'],target_dataset)
 print('accepted empty checkpoint and same actual source/target',target_dataset,kw['source_dataset']);return {}
with patch.object(sys,'argv',['evaluate','--checkpoint','dummy','--target_dataset','MVTec']),patch.object(ev,'load_frozen_clip',return_value=(None,None)),patch.object(ev,'SparseSubProtoCoPSACDCLIP',return_value=torch.nn.Linear(1,1)),patch.object(ev.torch,'load',return_value={'dataset':'MVTec','state_dict':{}}),patch.object(ev,'evaluate_dataset',side_effect=capture):
 ev.main()
script=inspect.getsource(train_one_step);print('dense teacher views',script.count('force_dense=True'),'per loop',next(l.strip() for l in script.splitlines() if 'views =' in l))
p=Path('src/train.py').read_text()
print('train toggles',[(k,k in p) for k in ['set_grad_checkpointing','GradScaler','StepLR','validate_resume_identity','hard_background_patch_ranking_loss','retain_graph=True']])
print('state snapshot fields',[ast.unparse(d.keys) if False else [ast.unparse(k) for k in d.keys] for d in ast.walk(ast.parse(p)) if isinstance(d,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='state_dict' for k in d.keys)])
from src.data import load_manifest
from collections import Counter
for db in ['Brain','Retina','Liver']:
 rows=load_manifest(db); c=Counter(Path(r['image_path']).stem.split('_')[0] for r in rows);print('file prefixes',db,len(c),c.most_common(3))
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
pooled vs macro (0.75, 0.8333333333333333) [1. 1.]
one-class redraws interrupted 10
fold FP32 max 0.00146484375
accepted empty checkpoint and same actual source/target MVTec VisA
{}
dense teacher views 1 per loop views = ("identity", "hflip", "vflip", "hvflip")
train toggles [('set_grad_checkpointing', False), ('GradScaler', False), ('StepLR', False), ('validate_resume_identity', False), ('hard_background_patch_ranking_loss', False), ('retain_graph=True', True)]
state snapshot fields [["'epoch'", "'seed'", "'dataset'", "'state_dict'"]]
file prefixes Brain 777 [('00020', 6), ('00078', 6), ('00166', 6)]
file prefixes Retina 15 [('14', 124), ('15', 124), ('6', 123)]
file prefixes Liver 10 [('4', 230), ('10', 164), ('6', 162)]
```

### Probe ledger

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import json,hashlib
from pathlib import Path
from src.data import assert_dataset_non_placeholder
import torch
print('runtime',torch.__version__,torch.cuda.is_available())
rows=[json.loads(l) for l in Path('outputs/results/runs.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
print('scopes',sorted(set(r['scope'] for r in rows)))
print('forensics',[(r['run_id'],r['target_dataset']) for r in rows if r['target_dataset']=='Liver'][:10])
for line in Path('docs/phase1a_forensic_report.md').read_text(encoding='utf8').splitlines():
 if 'directly motivating' in line:print(line.encode('ascii','backslashreplace').decode())
try: assert_dataset_non_placeholder('MVTec')
except Exception as e:print(type(e).__name__,str(e))
for p in ['hooks/check_code.py','.claude/hooks/check_code.py']:print(p,hashlib.sha256(Path(p).read_bytes()).hexdigest())
from src.modules.sink_safe_pruning import build_proportional_attn_mask
print('bias',[(n,build_proportional_attn_mask(5,n,device='cpu',dtype=torch.float32)[0,-1].item()) for n in (479,890)])
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
runtime 2.9.1+cpu False
scopes ['CPU_MINIBATCH_FORENSIC_CONTROL', 'CPU_PROTOTYPE_BENCHMARK']
forensics [('p1a_ACDCLIP_Local_E09_VisA_Liver_exact9x9', 'Liver'), ('p1a_ACDCLIP_Local_E09_VisA_Liver_blur_9x9_s15', 'Liver'), ('p1a_ACDCLIP_Local_E09_VisA_Liver_blur_3x3_s06', 'Liver'), ('p1a_ACDCLIP_Local_E09_VisA_Liver_dual_3x3_7x7', 'Liver'), ('p1a_ACDCLIP_Local_E09_VisA_Liver_no_blur', 'Liver'), ('p1a_ACDCLIP_Local_E09_VisA_Liver_binned1000', 'Liver'), ('p1a_ACDCLIP_Plus_A15_VisA_Liver_exact9x9', 'Liver'), ('p1a_ACDCLIP_Plus_A15_VisA_Liver_blur_9x9_s15', 'Liver'), ('p1a_ACDCLIP_Plus_A15_VisA_Liver_blur_3x3_s06', 'Liver'), ('p1a_ACDCLIP_Plus_A15_VisA_Liver_dual_3x3_7x7', 'Liver')]
  *Key Insight:* `blur_9x9_s15` actively destroys `Liver CT` micro-lesion AP (`5.46%` vs `22.96%` with `3\xd73`), yet helps broad/noisy `Retina` & `ColonDB` maps \u2014 directly motivating `ScaleAdaptiveDualKernelDecoder` in Phase 2 (`M3`).
RuntimeError Dataset 'MVTec' appears to contain zero-variance dummy placeholder images (e.g., D:\Documents\OU-TongHop-Project\ACD-CLIP++\data\mvtec_ad\grid\test\glue\009.png has std=0.0). Extract real images before training or evaluating.
hooks/check_code.py 24fab0c365ce09f3dc3fa6fb8642e4837efe26c7b1c3f61b37d379f8d6b839ac
.claude/hooks/check_code.py 24fab0c365ce09f3dc3fa6fb8642e4837efe26c7b1c3f61b37d379f8d6b839ac
bias [(479, 6.171700477600098), (890, 6.791221618652344)]
```

### Probe base

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import time,torch
from src.config import seed_everything
from scripts.run_phase2_cpu_validation import _build_a15_baseline
from src.model import SparseSubProtoCoPSACDCLIP
seed_everything()
ref,_=_build_a15_baseline()
from utils import get_hard_anchor_single_class_text_embedding
from model.tokenizer import tokenize
m=SparseSubProtoCoPSACDCLIP(ref.clipmodel,tokenize)
a=get_hard_anchor_single_class_text_embedding(ref,'VisA','candle',torch.device('cpu'))
b=m.build_class_t0('VisA','candle',torch.device('cpu'))
print('T0 shape diff cos',a.shape,b.shape,(a-b).abs().max().item(),torch.nn.functional.cosine_similarity(a,b,dim=1))
print('cache reused',b.data_ptr()==m.build_class_t0('VisA','candle',torch.device('cpu')).data_ptr())
for _ in range(3):
 t=time.perf_counter();m.eval();ms=(time.perf_counter()-t)*1000
 folded=[v for mod in m.modules() for k,v in vars(mod).items() if k.startswith('_folded_') and isinstance(v,torch.Tensor)]
 print('fold',len(folded),sum(t.nbytes for t in folded),round(ms,2))
 m.train();print('frozen visual.training',m.image_encoder.training)
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
T0 shape diff cos torch.Size([3, 768, 2]) torch.Size([3, 768, 2]) 0.8173227310180664 tensor([[-0.0140, -0.0236],
        [ 0.0076, -0.0191],
        [ 0.0071, -0.0306]])
cache reused False
fold 18 20060544 67.6
frozen visual.training False
fold 18 20060544 217.48
frozen visual.training False
fold 18 20060544 89.22
frozen visual.training False
```

### Probe loss

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import sys, torch
from src.config import REFERENCE_REPO_ROOT,seed_everything
from src.train import BinaryFocalLoss,BinaryDiceLoss
sys.path.insert(0,str(REFERENCE_REPO_ROOT))
import dataset.info
from utils import FocalLoss, BinaryDiceLoss as RefDice
seed_everything()
raw=torch.tensor([[[[.2,-.7]],[[.8,.9]]]],requires_grad=True)
p=raw.softmax(1);mask=torch.tensor([[[[0.,1.]]]])
for loss in [BinaryFocalLoss()(p,mask),FocalLoss()(p,mask),BinaryDiceLoss()(p[:,1],mask[:,0]),RefDice()(p[:,1],mask[:,0])]:
 print('loss & logits grad norm',loss.item(),torch.autograd.grad(loss,raw,retain_graph=True)[0].norm().item())
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
loss & logits grad norm 0.21884289383888245 0.4071582555770874
loss & logits grad norm 0.21882808208465576 0.40713050961494446
loss & logits grad norm 0.32838642597198486 0.1375562697649002
loss & logits grad norm 0.2339603304862976 0.09998980164527893
```

### Probe real

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch, time, collections
from src.clip_backbone import load_frozen_clip
from src.config import seed_everything
from src.data import get_stratified_minibatch
from torch.utils.data import DataLoader
from src.model import SparseSubProtoCoPSACDCLIP
from src.train import compute_segmentation_loss
from src.modules.pillar3_training import zero_origin_parameter_family,ZeroOriginFamilySafeAnchor
from src.modules.sink_safe_pruning import build_proportional_attn_mask
seed_everything()
clip,tok=load_frozen_clip()
m=SparseSubProtoCoPSACDCLIP(clip,tok)
b=clip.visual.transformer.resblocks[8]
print('checkpointing',clip.visual.transformer.grad_checkpointing)
x=torch.randn(5,2,1024)
for tr in [False,True]:
 b.train(tr)
 for dtype in (torch.float32,torch.float16,torch.bfloat16):
  with torch.no_grad(), torch.autocast('cpu',dtype=dtype,enabled=dtype!=torch.float32):
   d,w=b(torch.cat([x[:4],x[4:].repeat(10,1,1)]))
   s,v=b(x,attn_mask=build_proportional_attn_mask(5,10,device=x.device,dtype=x.dtype))
   print('mask',tr,dtype, (d[:4]-s[:4]).abs().max().item(),(torch.cat([w[:,:4,:4],w[:,:4,4:].sum(-1,keepdim=True)],-1)-v[:,:4]).abs().sum(-1).max().item())
sd=m.state_dict()
print('extra visual GiB',sum(v.nbytes for k,v in sd.items() if k.startswith('image_encoder.'))/2**30)
a=ZeroOriginFamilySafeAnchor(m)
print('anchor init',a.loss(m).item(),[(k,round(v.norm().item(),4)) for k,v in a.origin.items() if k.startswith('dw_adapters.0')])
opt=torch.optim.AdamW(m.trainable_parameters(),lr=5e-4)
def batch(db):
 return next(iter(DataLoader(get_stratified_minibatch(db,n_normal=1,n_abnormal=1,seed=0,img_size=518),batch_size=2)))
v=batch('VisA')
record=[]
hook=m.lite_protocops.out_proj.register_forward_hook(lambda mod,args,out: record.append(out.detach().clone()))
for step,alpha in enumerate([0.,.2,.2]):
 m.train();m.lite_protocops.set_alpha(alpha);opt.zero_grad(set_to_none=True)
 o=m.forward_predict(v['image'],dataset_name='VisA',class_names=list(v['class_name']),force_dense=False,return_aux=True)
 loss=compute_segmentation_loss(o['seg_out'],v['mask'])+torch.nn.functional.cross_entropy(o['det_logits'],v['label'])+.01*o['l_kg']+.002*o['l_k']
 loss.backward()
 groups=collections.defaultdict(list)
 for n,p in m.named_parameters():
  if p.requires_grad: groups[zero_origin_parameter_family(n)].append((n,None if p.grad is None else p.grad.norm().item()))
 print('step',step,alpha,'deltaPairVariance',(record[-1].var(0,unbiased=False).mean().item()),'familyRanges',[(k,min([x for _,x in g if x is not None] or [0]),max([x for _,x in g if x is not None] or [0])) for k,g in groups.items()])
 print('low',[(n,x) for g in groups.values() for n,x in g if x is None or x<1e-10])
 print('direction and dw',[(n,x) for g in groups.values() for n,x in g if 'direction_logits' in n or 'lora_B' in n])
 opt.step();del o,loss
m.eval()
with torch.no_grad():
 for db in ['VisA','Liver']:
  u=v if db=='VisA' else batch(db)
  m.forward_predict(u['image'],dataset_name=db,class_names=list(u['class_name']),test_mode=True)
  print('delta',db,list(u['class_name']),u['label'].tolist(),record[-1].var(0,unbiased=False).mean().item(),record[-1].norm().item())
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
checkpointing False
mask False torch.float32 5.364418029785156e-07 2.0116567611694336e-07
mask False torch.float16 0.0009765625 0.00048828125
mask False torch.bfloat16 0.0048828125 0.005615234375
mask True torch.float32 5.364418029785156e-07 2.0116567611694336e-07
mask True torch.float16 0.0009765625 0.00048828125
mask True torch.bfloat16 0.0048828125 0.005615234375
extra visual GiB 1.1366081237792969
anchor init 0.0 [('dw_adapters.0.dw_3x3.bias', 0.0), ('dw_adapters.0.dw_3x3.weight', 2.2606), ('dw_adapters.0.dw_5x5.bias', 0.0), ('dw_adapters.0.dw_5x5.weight', 2.2678), ('dw_adapters.0.id_scale', 4.0), ('dw_adapters.0.lora_A', 18.4412), ('dw_adapters.0.lora_B', 2.54)]
step 0 0.0 deltaPairVariance 0.0 familyRanges [('dw_rep_conv_lora', 0.0006955880671739578, 0.1910923272371292), ('m_i_w', 0.012784590013325214, 0.03636862337589264), ('seg_lowrank_head', 0.0, 0.2446824014186859), ('det_lowrank_head', 0.0, 0.34311407804489136), ('task_layer_norms', 0.006877868436276913, 0.013730483129620552), ('compact_qk', 1.802581868493025e-11, 8.394091855734587e-05), ('query_subspace_dcs', 1.5772599226693274e-06, 4.694038216257468e-05), ('direction_logits', 5.2689809848516234e-08, 1.7242922467630706e-07), ('lite_protocops', 0.0, 1.1378159699149126e-11), ('scale_decoder_gate', 0, 0)]
low [('task_heads.seg_proj.0.lora_A', 0.0), ('task_heads.seg_proj.1.lora_A', 0.0), ('task_heads.seg_proj.2.lora_A', 0.0), ('task_heads.det_proj.0.lora_A', 0.0), ('task_heads.det_proj.1.lora_A', 0.0), ('task_heads.det_proj.2.lora_A', 0.0), ('attn_gateway.vision_text_k.0.k_up.bias', 1.9848041613035328e-11), ('attn_gateway.vision_text_k.1.k_up.bias', 2.327951893754676e-11), ('attn_gateway.vision_text_k.2.k_up.bias', 1.802581868493025e-11), ('lite_protocops.group_embed', 0.0), ('lite_protocops.state_embed', 0.0), ('lite_protocops.proj_norm.weight', 0.0), ('lite_protocops.proj_norm.bias', 0.0), ('lite_protocops.proj_anom.weight', 0.0), ('lite_protocops.proj_anom.bias', 0.0), ('lite_protocops.proj_contrast.weight', 0.0), ('lite_protocops.out_proj.weight', 1.1378159699149126e-11), ('decoder.gate_scale', None), ('decoder.gate_bias', None)]
direction and dw [('dw_adapters.0.lora_B', 0.11286569386720657), ('dw_adapters.1.lora_B', 0.1910923272371292), ('dw_adapters.2.lora_B', 0.0731712207198143), ('task_heads.seg_proj.0.lora_B', 0.23278938233852386), ('task_heads.seg_proj.1.lora_B', 0.18586452305316925), ('task_heads.seg_proj.2.lora_B', 0.2446824014186859), ('task_heads.det_proj.0.lora_B', 0.19160252809524536), ('task_heads.det_proj.1.lora_B', 0.34311407804489136), ('task_heads.det_proj.2.lora_B', 0.2544234097003937), ('attn_gateway.dcs_branches.0.scan.direction_logits', 1.7242922467630706e-07), ('attn_gateway.dcs_branches.1.scan.direction_logits', 1.2348425570962718e-07), ('attn_gateway.dcs_branches.2.scan.direction_logits', 5.2689809848516234e-08)]
step 1 0.2 deltaPairVariance 6.403264575379514e-20 familyRanges [('dw_rep_conv_lora', 0.0006128830136731267, 0.22284547984600067), ('m_i_w', 0.01397651992738247, 0.03882461041212082), ('seg_lowrank_head', 0.018430564552545547, 0.22170239686965942), ('det_lowrank_head', 0.016017679125070572, 0.323465496301651), ('task_layer_norms', 0.005283190403133631, 0.014109982177615166), ('compact_qk', 1.8526857131773156e-11, 7.335731788771227e-05), ('query_subspace_dcs', 1.2637249255931238e-06, 4.285187242203392e-05), ('direction_logits', 2.6520902807192215e-08, 1.2456477804789756e-07), ('lite_protocops', 6.044996725407259e-10, 0.10661906749010086), ('scale_decoder_gate', 0, 0)]
low [('attn_gateway.vision_text_k.0.k_up.bias', 2.5866518996164878e-11), ('attn_gateway.vision_text_k.1.k_up.bias', 2.150387333477166e-11), ('attn_gateway.vision_text_k.2.k_up.bias', 1.8526857131773156e-11), ('decoder.gate_scale', None), ('decoder.gate_bias', None)]
direction and dw [('dw_adapters.0.lora_B', 0.1265665739774704), ('dw_adapters.1.lora_B', 0.22284547984600067), ('dw_adapters.2.lora_B', 0.07232384383678436), ('task_heads.seg_proj.0.lora_B', 0.21285133063793182), ('task_heads.seg_proj.1.lora_B', 0.16877011954784393), ('task_heads.seg_proj.2.lora_B', 0.22170239686965942), ('task_heads.det_proj.0.lora_B', 0.18082286417484283), ('task_heads.det_proj.1.lora_B', 0.323465496301651), ('task_heads.det_proj.2.lora_B', 0.24182909727096558), ('attn_gateway.dcs_branches.0.scan.direction_logits', 1.2456477804789756e-07), ('attn_gateway.dcs_branches.1.scan.direction_logits', 6.756761194992578e-08), ('attn_gateway.dcs_branches.2.scan.direction_logits', 2.6520902807192215e-08)]
step 2 0.2 deltaPairVariance 6.274436525899318e-10 familyRanges [('dw_rep_conv_lora', 0.0007666524033993483, 0.45546582341194153), ('m_i_w', 0.016504669561982155, 0.09063868224620819), ('seg_lowrank_head', 0.032682113349437714, 0.21429836750030518), ('det_lowrank_head', 0.029669757932424545, 0.3176175355911255), ('task_layer_norms', 0.004504266194999218, 0.021089952439069748), ('compact_qk', 1.5014009133174078e-11, 7.075499161146581e-05), ('query_subspace_dcs', 8.02963199930673e-07, 3.440595173742622e-05), ('direction_logits', 3.456910846466599e-08, 7.092698695032595e-08), ('lite_protocops', 0.00031279237009584904, 0.0982893854379654), ('scale_decoder_gate', 0, 0)]
low [('attn_gateway.vision_text_k.0.k_up.bias', 2.962606895917652e-11), ('attn_gateway.vision_text_k.1.k_up.bias', 1.5014009133174078e-11), ('attn_gateway.vision_text_k.2.k_up.bias', 2.040356598953519e-11), ('decoder.gate_scale', None), ('decoder.gate_bias', None)]
direction and dw [('dw_adapters.0.lora_B', 0.2027549296617508), ('dw_adapters.1.lora_B', 0.45546582341194153), ('dw_adapters.2.lora_B', 0.08068578690290451), ('task_heads.seg_proj.0.lora_B', 0.2020394653081894), ('task_heads.seg_proj.1.lora_B', 0.16378912329673767), ('task_heads.seg_proj.2.lora_B', 0.21429836750030518), ('task_heads.det_proj.0.lora_B', 0.1847827285528183), ('task_heads.det_proj.1.lora_B', 0.3176175355911255), ('task_heads.det_proj.2.lora_B', 0.23604416847229004), ('attn_gateway.dcs_branches.0.scan.direction_logits', 7.092698695032595e-08), ('attn_gateway.dcs_branches.1.scan.direction_logits', 3.456910846466599e-08), ('attn_gateway.dcs_branches.2.scan.direction_logits', 4.102588491150527e-08)]
delta VisA ['macaroni1', 'chewinggum'] [0, 1] 4.123899000063602e-09 0.02298257127404213
delta Liver ['Liver', 'Liver'] [0, 1] 4.737722714143189e-11 0.016162853688001633
```

### Probe corner

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch
from src.modules.sink_safe_pruning import inpaint_sink_tokens_3x3
x=torch.ones(1,1369,1)
mask=torch.zeros(1,1369,dtype=torch.bool)
mask[0,[0,1,37,38]]=True
y=inpaint_sink_tokens_3x3(x,mask)
print('four sinks at corner output vs valid global mean',y[0,0,0].item(),x[~mask].mean().item())
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
four sinks at corner output vs valid global mean 0.0 1.0
```

### Probe epochs

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch
from torch.utils.data import DataLoader
from src.config import seed_everything
from src.clip_backbone import load_frozen_clip
from src.model import SparseSubProtoCoPSACDCLIP
from src.data import get_stratified_minibatch
from src.train import train_one_step
from src.modules import ZeroOriginFamilySafeAnchor,get_curriculum_keep_ratios,get_protocops_alpha_for_epoch
seed_everything()
c,t=load_frozen_clip();m=SparseSubProtoCoPSACDCLIP(c,t); a=ZeroOriginFamilySafeAnchor(m)
batch=next(iter(DataLoader(get_stratified_minibatch('VisA',0,1),batch_size=1)))
opt=torch.optim.AdamW(m.trainable_parameters(),lr=5e-4,weight_decay=1e-4)
for ep in range(1,16):
 m.train();m.set_keep_ratios(*get_curriculum_keep_ratios(ep));m.lite_protocops.set_alpha(get_protocops_alpha_for_epoch(ep))
 r=train_one_step(m,batch,'VisA',opt,anchor=a,use_tta_distill=False)
 f=r['budget_report']['families']
 print(ep,m.keep_ratios,m.lite_protocops.alpha_current,'proto/gate/dir/task/scale',*[round(f[k]['task_norm'],10) for k in ['lite_protocops','scale_decoder_gate','direction_logits']],round(r['task_loss'],5),m.decoder.gate_scale.item())
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
1 (1.0, 1.0) 0.0 proto/gate/dir/task/scale 0.0 0.0 1.786e-07 2.26635 0.9999999403953552
2 (1.0, 1.0) 0.0 proto/gate/dir/task/scale 0.0 0.0 9.82e-08 2.08542 0.9999998807907104
3 (0.8, 0.55) 0.0 proto/gate/dir/task/scale 0.0 0.0 1.156e-07 1.94552 0.9999998211860657
4 (0.65, 0.35) 0.05 proto/gate/dir/task/scale 0.015870141 0.0 1.152e-07 1.81177 0.9999997615814209
5 (0.65, 0.35) 0.1 proto/gate/dir/task/scale 0.0306412077 0.0 1.056e-07 1.66292 0.9999997019767761
6 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.0678028635 0.0 8.25e-08 1.52452 0.9999996423721313
7 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.0765952775 0.0 7.56e-08 1.41395 0.9999995827674866
8 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.0869205773 0.0 7.07e-08 1.32593 0.9999995231628418
9 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.0963178437 0.0 6.89e-08 1.25936 0.999999463558197
10 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1042255325 0.0 6.45e-08 1.20969 0.9999994039535522
11 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1095903562 0.0 4.82e-08 1.17123 0.9999993443489075
12 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1121659442 0.0 3.54e-08 1.14138 0.9999992847442627
13 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1118251514 0.0 2.67e-08 1.11747 0.9999992251396179
14 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1088209464 0.0 1.78e-08 1.09794 0.9999991655349731
15 (0.65, 0.35) 0.2 proto/gate/dir/task/scale 0.1034012218 0.0 1.36e-08 1.08188 0.9999991059303284
```

### Probe memory

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch
from src.config import seed_everything
from src.clip_backbone import load_frozen_clip
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import ZeroOriginFamilySafeAnchor
from src.data import get_stratified_minibatch
from torch.utils.data import DataLoader
from src.train import compute_segmentation_loss
seed_everything()
c,t=load_frozen_clip();m=SparseSubProtoCoPSACDCLIP(c,t);m.train()
v=next(iter(DataLoader(get_stratified_minibatch('VisA',0,1),batch_size=1)))
m.precache_dataset_prototypes('VisA',torch.device('cpu'),list(v['class_name']))
a=ZeroOriginFamilySafeAnchor(m)
for ckpt in [False,True]:
 c.set_grad_checkpointing(ckpt)
 fixed={p.untyped_storage().data_ptr() for p in list(m.parameters())+list(m.buffers())}
 saved={}
 def pack(t):
  s=t.untyped_storage()
  if s.data_ptr() not in fixed:saved[s.data_ptr()]=s.nbytes()
  return t
 with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
  o=m.forward_predict(v['image'],dataset_name='VisA',class_names=list(v['class_name']),force_dense=True,return_aux=True)
  loss=compute_segmentation_loss(o['seg_out'],v['mask'])+torch.nn.functional.cross_entropy(o['det_logits'],v['label'])+.01*o['l_kg']+.002*o['l_k']
  print('B1 dense checkpoint raw saved-storage GiB',ckpt,sum(saved.values())/2**30)
  loss.backward()
 a.loss(m).backward();print('anchor backward ok');m.zero_grad(set_to_none=True);del o,loss
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
B1 dense checkpoint raw saved-storage GiB False 2.8604377591982484
anchor backward ok
B1 dense checkpoint raw saved-storage GiB True 0.3175963284447789
anchor backward ok
```

### Probe sink

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
@'
import torch
from unittest.mock import patch
from src.config import seed_everything
from src.clip_backbone import load_frozen_clip
from src.data import get_stratified_minibatch
from src.model import SparseSubProtoCoPSACDCLIP
import src.model as core
seed_everything()
c,t=load_frozen_clip(); m=SparseSubProtoCoPSACDCLIP(c,t).eval()
u=get_stratified_minibatch('VisA',0,1)[0]
kw=dict(dataset_name='VisA',class_names=[u['class_name']],test_mode=True)
orig=core.gather_tokens_with_merged_bg
count=0
def change(cls,g,idx,km,sm):
 global count
 seq,n=orig(cls,g,idx,km,sm); count+=1
 if count==1:
  inds=sm.gather(1,idx)[0].nonzero().flatten()+1
  seq=seq.clone();seq[inds,:,::2]+=10;print('packed sinks changed',len(inds))
 return seq,n
with torch.no_grad():
 y,p=m.forward_predict(u['image'][None],**kw)
 with patch.object(core,'gather_tokens_with_merged_bg',side_effect=change):
  v,q=m.forward_predict(u['image'][None],**kw)
 print('stage1 packed sink perturb seg max, det abs',(v-y).abs().max().item(),(q-p).abs().max().item())
'@ | .\.venv\Scripts\python.exe -B -u -c "import sys; exec(sys.stdin.read())"
```

Stdout

```text
packed sinks changed 4
stage1 packed sink perturb seg max, det abs 0.011138051748275757 0.005021035671234131
```
