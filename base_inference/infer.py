import argparse,json,time,sys
from datetime import datetime
from runtime import ROOT, DATA_ROOT

from pathlib import Path
import numpy as np,torch,torch_musa
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import modeling_pi05 as m
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
p=argparse.ArgumentParser()
p.add_argument('--weights',type=Path,default=DATA_ROOT/'weights')
p.add_argument('--dataset',type=Path,default=DATA_ROOT/'libero')
p.add_argument('--tokenizer',type=Path,default=DATA_ROOT/'tokenizer')
p.add_argument('--output',type=Path,default=ROOT/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S'))
p.add_argument('--iterations',type=int,default=30)
p.add_argument('--warmup',type=int,default=5)
a=p.parse_args()
if a.iterations<1 or a.warmup<0:p.error('iterations must be positive; warmup must be nonnegative')
out=a.output;out.mkdir(parents=True,exist_ok=False)
torch.manual_seed(0);np.random.seed(0)
config=PreTrainedConfig.from_pretrained(str(a.weights))
config.device='cpu';config.compile_model=False
print('Loading pi05_base (FP32, batch=1, chunk=50, denoising=10)',flush=True)
loaded={}
original_load=m.PI05Policy.load_state_dict
def checked_load(self,state,strict=True,**kw):
 result=original_load(self,state,strict=False,**kw)
 missing,extra=result
 pg=self.model.paligemma_with_expert.paligemma
 allowed={'model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight'}
 assert not set(missing)-allowed and not extra
 if missing:
  assert pg.get_input_embeddings().weight is pg.get_output_embeddings().weight
  assert torch.equal(pg.get_input_embeddings().weight,state['model.paligemma_with_expert.paligemma.lm_head.weight'])
 loaded.update(missing=missing,unexpected=extra)
 return result
m.PI05Policy.load_state_dict=checked_load
try:policy=m.PI05Policy.from_pretrained(str(a.weights),config=config,local_files_only=True,strict=False)
finally:m.PI05Policy.load_state_dict=original_load
assert loaded, 'Official loader returned without loading checkpoint'
(out/'load.json').write_text(json.dumps(loaded))
config.device='musa'
policy=policy.to('musa').eval()
policy.model.sample_actions=torch.compile(policy.model.sample_actions,mode='default')
dataset=LeRobotDataset('lerobot/libero',root=a.dataset,episodes=[0],video_backend='torchcodec',revision='a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4')
frame=dict(dataset[0])
pre,post=make_pre_post_processors(config,str(a.weights),preprocessor_overrides={'device_processor':{'device':'musa'},'tokenizer_processor':{'tokenizer_name':str(a.tokenizer)},'rename_observations_processor':{'rename_map':{'observation.images.image':'observation.images.base_0_rgb','observation.images.image2':'observation.images.left_wrist_0_rgb'}}})
torch.save(frame,out/'frame.pt')
def call():
 policy.reset()
 torch.manual_seed(0);torch.musa.manual_seed_all(0)
 with torch.inference_mode():
  batch=pre(dict(frame))
  action=policy.select_action(batch)
  return post(action).cpu().numpy()
torch.musa.synchronize();t=time.perf_counter();first=call();torch.musa.synchronize();cold=time.perf_counter()-t
assert first.shape==(1,32) and np.isfinite(first).all()
np.save(out/'actions.npy',first)
ref=first
for _ in range(a.warmup):call()
times=[]
max_difference=0.0
for i in range(a.iterations):
 torch.musa.synchronize();t=time.perf_counter();act=call();torch.musa.synchronize();times.append((time.perf_counter()-t)*1000)
 assert np.isfinite(act).all() and np.allclose(act,ref,atol=.01,rtol=.01)
 max_difference=max(max_difference,float(np.max(abs(act-ref))))
 print('STEP',i,times[-1],flush=True)
report={'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'hz':1000/np.mean(times),'first_s':cold,'dtype':config.dtype,'latencies':times,'max_abs_difference_from_first':max_difference,'shape':list(first.shape),'timing':'real LIBERO frame -> official preprocess -> reset/select_action (new chunk every call) -> official postprocess/CPU; excludes dataset decoding and model load'}
(out/'result.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
