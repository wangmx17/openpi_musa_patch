import argparse,json,time,sys
from datetime import datetime
from pathlib import Path
import os
import signal
import subprocess


def run_with_terminal_log():
    """Capture Python/native stdout and stderr before importing the ML stack."""
    log_dir = Path(__file__).resolve().parents[2] / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"infer_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}.log"
    env = os.environ.copy()
    env['PI05_LOG_PARENT_PID'] = str(os.getpid())
    with log_path.open('xb', buffering=0) as log:
        header = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] Terminal log: {log_path}\n"
        print(header, end='', flush=True)
        log.write(header.encode())
        with subprocess.Popen([sys.executable, '-u', *sys.argv], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            # Ctrl+C also reaches the child in the same foreground process group.
            # Keep the collector alive to drain its traceback and remaining output.
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                for line in iter(child.stdout.readline, b''):
                    stamp = datetime.now().astimezone().isoformat(timespec='milliseconds')
                    log.write(f"[{stamp}] ".encode() + line)
                    try:
                        sys.stdout.buffer.write(line)
                        sys.stdout.buffer.flush()
                    except BrokenPipeError:
                        pass  # Continue saving the log if the output consumer closes.
                code = child.wait()
                log.write(f"\n[{datetime.now().astimezone().isoformat(timespec='milliseconds')}] Exit code: {code}\n".encode())
            finally:
                signal.signal(signal.SIGINT, previous)
    return code if code >= 0 else 128 - code


if __name__ == '__main__' and os.environ.get('PI05_LOG_PARENT_PID') != str(os.getppid()):
    raise SystemExit(run_with_terminal_log())

from runtime import ROOT, DATA_ROOT
import numpy as np,torch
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
p.add_argument('--conv-channels-last', action=argparse.BooleanOptionalAction, default=True, help='Use channels_last for SigLIP patch convolution')
p.add_argument('--torch-compile-attention-mask', action=argparse.BooleanOptionalAction, default=True, help='Compile make_att_2d_masks')
p.add_argument('--torch-compile-rmsnorm', action=argparse.BooleanOptionalAction, default=True, help='Compile GemmaRMSNorm.forward')
p.add_argument('--torch-compile-attention', action=argparse.BooleanOptionalAction, default=True, help='Compile eager_attention_forward')
p.add_argument('--torch-compile-rope', action=argparse.BooleanOptionalAction, default=True, help='Compile apply_rotary_pos_emb')
a=p.parse_args()
if a.iterations<1 or a.warmup<0:p.error('iterations must be positive; warmup must be nonnegative')
out=a.output;out.mkdir(parents=True,exist_ok=False)
torch.manual_seed(0);np.random.seed(0)
# The checkpoint records mps; override it before dataclass initialization.
# Use the same registry decoder as LeRobot's config parser, without changing the checkpoint.
import draccus
config_data=json.loads((a.weights/'config.json').read_text())
config_data['device']='cpu'
config=draccus.decode(PreTrainedConfig,config_data)
config.device='cpu';config.compile_model=False
print('Loading pi05_base (FP32, batch=1, chunk=50, denoising=10)',flush=True)
# Reuse only inference-related Jira paths; never load the training bootstrap.
optimizations = {
    'sample_actions_compile': 'default',
    'conv_channels_last': a.conv_channels_last,
    'compile_attention_mask': a.torch_compile_attention_mask,
    'compile_rmsnorm': a.torch_compile_rmsnorm,
    'compile_attention': a.torch_compile_attention,
    'compile_rope': a.torch_compile_rope,
}
if a.conv_channels_last:
    import os
    sys.path.insert(0, str(ROOT))
    from openpi_musa_patches.conv_layout import apply_from_environment
    os.environ['OPENPI_CONV_CHANNELS_LAST'] = '1'
    apply_from_environment()
if a.torch_compile_attention_mask:
    m.make_att_2d_masks = torch.compile(m.make_att_2d_masks, backend='inductor', fullgraph=True)
if a.torch_compile_rmsnorm or a.torch_compile_attention or a.torch_compile_rope:
    from transformers.models.gemma import modeling_gemma as g
    if a.torch_compile_rmsnorm:
        g.GemmaRMSNorm.forward = torch.compile(g.GemmaRMSNorm.forward, backend='inductor', fullgraph=True)
    for enabled, name in [(a.torch_compile_attention, 'eager_attention_forward'),
                          (a.torch_compile_rope, 'apply_rotary_pos_emb')]:
        if enabled:
            setattr(g, name, torch.compile(getattr(g, name), backend='inductor', fullgraph=True))
print('Forward settings:', json.dumps(optimizations), flush=True)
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
config.device='cuda'
if not torch.musa.is_available():
 raise RuntimeError('MUSA is unavailable; inference requires a MUSA GPU')
policy=policy.to('cuda').eval()
assert all(p.device.type=='musa' for p in policy.parameters()), 'Model parameters are not all on MUSA'
print('Inference device:',next(policy.parameters()).device,flush=True)
policy.model.sample_actions=torch.compile(policy.model.sample_actions,mode='default')
from pyav_compat import apply
apply()
dataset=LeRobotDataset('lerobot/libero',root=a.dataset,episodes=[0],video_backend='pyav',revision='a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4')
frame=dict(dataset[0])
pre,post=make_pre_post_processors(config,str(a.weights),preprocessor_overrides={'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(a.tokenizer)},'rename_observations_processor':{'rename_map':{'observation.images.image':'observation.images.base_0_rgb','observation.images.image2':'observation.images.left_wrist_0_rgb'}}})
torch.save(frame,out/'frame.pt')
def call():
 policy.reset()
 torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 with torch.inference_mode():
  batch=pre(dict(frame))
  action=policy.select_action(batch)
  assert action.device.type=='musa', 'Actions were not computed on MUSA'
  return post(action).cpu().numpy()
torch.cuda.synchronize();t=time.perf_counter();first=call();torch.cuda.synchronize();cold=time.perf_counter()-t
assert first.shape==(1,32) and np.isfinite(first).all()
np.save(out/'actions.npy',first)
ref=first
for _ in range(a.warmup):call()
times=[]
max_difference=0.0
for i in range(a.iterations):
 torch.cuda.synchronize();t=time.perf_counter();act=call();torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
 assert np.isfinite(act).all() and np.allclose(act,ref,atol=.01,rtol=.01)
 max_difference=max(max_difference,float(np.max(abs(act-ref))))
 print('STEP',i,times[-1],flush=True)
report={'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'hz':1000/np.mean(times),'first_s':cold,'dtype':config.dtype,'optimizations':optimizations,'latencies':times,'max_abs_difference_from_first':max_difference,'shape':list(first.shape),'timing':'real LIBERO frame -> official preprocess -> reset/select_action (new chunk every call) -> official postprocess/CPU; excludes dataset decoding and model load'}
(out/'result.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
