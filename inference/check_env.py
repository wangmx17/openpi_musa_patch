"""Import-only environment check; does not create a GPU context."""
from pi05_runtime import prepare_runtime
import json
versions=prepare_runtime()
import torch,torch_musa,torchvision
from openpi.policies import policy_config
from openpi.training.config import get_config
from transformers.models.siglip import check
assert check.check_whether_transformers_replace_is_installed_correctly()
assert get_config('pi05_libero').model.action_horizon==10
assert torchvision.__version__=='0.26.0.post1+2e3d7d6'
print(json.dumps(versions,indent=2))
print('Environment imports passed')
