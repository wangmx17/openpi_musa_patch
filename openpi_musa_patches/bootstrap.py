"""Prepare the unchanged PyTorch trainer for the r20 MUSA environment."""

import datetime
import importlib
import importlib.metadata
import os


def apply_bootstrap(*, is_worker: bool) -> None:
    os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
    # MCCL automatically selects the single-node symmetric-memory all-reduce
    # when the tensor and topology satisfy its eligibility checks. Keep an
    # explicit 0 available for A/B baselines and debugging.
    os.environ.setdefault("ENABLE_INTRA_NODE_COMM", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if not hasattr(datetime, "UTC"):
        datetime.UTC = datetime.timezone.utc

    original_version = importlib.metadata.version

    def reported_version(name, *args, **kwargs):
        if name == "huggingface-hub":
            return "0.30.2"
        return original_version(name, *args, **kwargs)

    importlib.metadata.version = reported_version
    importlib.import_module("torchada")

    import torch

    original_stack = torch.stack

    def stack_dataset_column(tensors, *args, **kwargs):
        if isinstance(tensors, torch.Tensor):
            return tensors
        if isinstance(tensors, (list, tuple)):
            return original_stack(tensors, *args, **kwargs)
        try:
            sequence = list(tensors)
        except TypeError:
            return original_stack(tensors, *args, **kwargs)
        if sequence and isinstance(sequence[0], torch.Tensor):
            return original_stack(sequence, *args, **kwargs)
        return torch.as_tensor(sequence)

    torch.stack = stack_dataset_column

    if not is_worker and os.environ.get("OPENPI_OUTER_CHECKPOINT", "0") == "0":
        import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

        original_apply_checkpoint = pi0_pytorch.PI0Pytorch._apply_checkpoint

        def apply_checkpoint_without_outer(self, func, *args, **kwargs):
            if getattr(func, "__name__", "") == "forward_func":
                return func(*args, **kwargs)
            return original_apply_checkpoint(self, func, *args, **kwargs)

        pi0_pytorch.PI0Pytorch._apply_checkpoint = apply_checkpoint_without_outer
        print("[musa-bootstrap] outer forward checkpoint disabled", flush=True)

    if not is_worker:
        checkpoint_spec = os.environ.get("OPENPI_LAYER_CHECKPOINT", "0-14").strip().lower()

        if checkpoint_spec != "all":
            import torch.utils.checkpoint as checkpoint_utils

            checkpoint_mode = "custom"
            checkpoint_indices = set()
            checkpoint_stride = 0
            if checkpoint_spec == "none":
                checkpoint_mode = "none"
            elif checkpoint_spec.startswith("every:"):
                checkpoint_mode = "every"
                checkpoint_stride = int(checkpoint_spec.split(":", 1)[1])
                if checkpoint_stride < 1:
                    raise ValueError("OPENPI_LAYER_CHECKPOINT every:N requires N >= 1")
            else:
                for part in checkpoint_spec.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    if "-" in part:
                        start, end = (int(value) for value in part.split("-", 1))
                        checkpoint_indices.update(range(start, end + 1))
                    else:
                        checkpoint_indices.add(int(part))
                if not checkpoint_indices:
                    raise ValueError("OPENPI_LAYER_CHECKPOINT must be all, none, every:N, or layer indices")

            def should_checkpoint_layer(layer_idx: int) -> bool:
                if checkpoint_mode == "none":
                    return False
                if checkpoint_mode == "every":
                    return layer_idx % checkpoint_stride == 0
                return layer_idx in checkpoint_indices

            original_checkpoint = checkpoint_utils.checkpoint

            def checkpoint_selected_layers(func, *args, **kwargs):
                func_name = getattr(func, "__name__", "")
                if func_name == "compute_layer_complete" and not should_checkpoint_layer(int(args[0])):
                    return func(*args)
                if func_name == "compute_final_norms" and checkpoint_mode == "none":
                    return func(*args)
                return original_checkpoint(func, *args, **kwargs)

            checkpoint_utils.checkpoint = checkpoint_selected_layers
            print(f"[musa-bootstrap] per-layer checkpoint policy={checkpoint_spec}", flush=True)

    from openpi_musa_patch.openpi_musa_patches.image_prep import apply_from_environment as apply_image_prep
    from openpi_musa_patch.openpi_musa_patches.segmented_checkpoint import (
        apply_from_environment as apply_segmented_checkpoint,
    )

    apply_image_prep(is_worker=is_worker)

    if not is_worker:
        from openpi_musa_patch.openpi_musa_patches.conv_layout import apply_from_environment as apply_conv_layout

        apply_conv_layout()

    if is_worker or os.environ.get("OPENPI_OPTIMIZE", "1") != "1":
        if not is_worker:
            apply_segmented_checkpoint()
        return

    from openpi_musa_patch.openpi_musa_patches.fused_ops import apply_from_environment

    apply_from_environment()

    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    from transformers.models.gemma import modeling_gemma

    pi0_pytorch.make_att_2d_masks = torch.compile(
        pi0_pytorch.make_att_2d_masks, backend="inductor", fullgraph=True
    )
    modeling_gemma.GemmaRMSNorm.forward = torch.compile(
        modeling_gemma.GemmaRMSNorm.forward, backend="inductor", fullgraph=True
    )
    modeling_gemma.eager_attention_forward = torch.compile(
        modeling_gemma.eager_attention_forward, backend="inductor", fullgraph=True
    )
    modeling_gemma.apply_rotary_pos_emb = torch.compile(
        modeling_gemma.apply_rotary_pos_emb, backend="inductor", fullgraph=True
    )

    original_adamw_init = torch.optim.AdamW.__init__

    def fused_adamw_init(optimizer, *args, **kwargs):
        kwargs.setdefault("fused", True)
        return original_adamw_init(optimizer, *args, **kwargs)

    torch.optim.AdamW.__init__ = fused_adamw_init
    print("[musa-bootstrap] enabled regional compilation and fused AdamW", flush=True)

    apply_segmented_checkpoint()
