"""FSDP2 integration for the isolated MUSA training entrypoint."""

import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


_mesh = None


def setup_process_group():
    """Initialize the MUSA process group and return trainer device metadata."""
    global _mesh

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not dist.is_initialized():
        dist.init_process_group(
            backend=os.environ.get("TORCH_DISTRIBUTED_BACKEND", "mccl"),
            init_method="env://",
        )

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    torch.musa.set_device(local_rank)
    _mesh = init_device_mesh("musa", (world_size,))
    return True, local_rank, torch.device(f"musa:{local_rank}")


def _parameter_modules(module):
    modules = [
        (name, child)
        for name, child in module.named_modules()
        if any(True for _ in child.parameters(recurse=False))
    ]
    modules.sort(key=lambda item: item[0].count("."), reverse=True)
    return modules


def shard_model(module):
    """Shard every parameter-owning module used by the hand-written model path."""
    if getattr(module, "_openpi_fsdp2_sharded", False):
        return module
    if _mesh is None:
        raise RuntimeError("FSDP2 device mesh has not been initialized")

    parameter_modules = _parameter_modules(module)
    for _, child in parameter_modules:
        fully_shard(child, mesh=_mesh, reshard_after_forward=True)

    module._openpi_fsdp2_sharded = True
    print(
        f"[fsdp2] sharded {len(parameter_modules)} parameter modules on rank "
        f"{dist.get_rank()} / {dist.get_world_size()}",
        flush=True,
    )
    return module


class FSDP2Wrapper(torch.nn.Module):
    """DDP-shaped wrapper that lazily shards after pretrained weights load."""

    def __init__(self, module, *args, **kwargs):
        super().__init__()
        self.module = module
        self._fsdp2_ready = False

    def _ensure_sharded(self):
        if not self._fsdp2_ready:
            shard_model(self.module)
            self._fsdp2_ready = True

    def parameters(self, recurse=True):
        self._ensure_sharded()
        return self.module.parameters(recurse=recurse)

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        self._ensure_sharded()
        return self.module.named_parameters(
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )

    def forward(self, *args, **kwargs):
        self._ensure_sharded()
        return self.module(*args, **kwargs)


def _load_trainer(project_root):
    trainer_path = project_root / "scripts" / "train_pytorch.py"
    spec = importlib.util.spec_from_file_location("openpi_fsdp2_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load trainer from {trainer_path}")
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    return trainer


def install_trainer(project_root):
    """Load the unchanged trainer and replace only its DDP integration points."""
    trainer = _load_trainer(project_root)
    trainer.setup_ddp = setup_process_group
    trainer.torch.nn.parallel.DistributedDataParallel = FSDP2Wrapper

    if os.environ.get("FSDP2_SKIP_CHECKPOINT", "0") == "1":
        def skip_checkpoint(*args, **kwargs):
            if not dist.is_initialized() or dist.get_rank() == 0:
                print("[fsdp2] checkpoint saving is disabled for the smoke run", flush=True)

        trainer.save_checkpoint = skip_checkpoint

    return trainer
