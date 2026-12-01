"""Checkpoint large sub-layer activations while retaining cheap projections."""

import contextvars
import os

import torch
import torch.utils.checkpoint as checkpoint_utils


_SUPPORTED_SEGMENTS = {"attention", "mlp"}
_active_layer = contextvars.ContextVar("openpi_segmented_layer", default=None)
_original_mlp_forward = None
_original_attention_forward = None


def _parse_segments(raw: str) -> set[str]:
    value = raw.strip().lower()
    if value in {"", "0", "none", "off", "false", "no"}:
        return set()
    if value in {"1", "all", "true", "yes"}:
        return set(_SUPPORTED_SEGMENTS)

    segments = {part.strip() for part in value.split(",") if part.strip()}
    unsupported = segments - _SUPPORTED_SEGMENTS
    if unsupported:
        raise ValueError(
            f"OPENPI_SEGMENTED_CHECKPOINT has unsupported values {sorted(unsupported)}; "
            "use attention, mlp, attention,mlp, all, or none"
        )
    return segments


def _parse_layer_indices(raw: str, *, num_layers: int) -> set[int]:
    value = raw.strip().lower()
    if value in {"", "all"}:
        return set(range(num_layers))
    if value == "none":
        return set()
    if value.startswith("every:"):
        stride = int(value.split(":", 1)[1])
        if stride < 1:
            raise ValueError("OPENPI_SEGMENTED_LAYERS every:N requires N >= 1")
        return set(range(0, num_layers, stride))

    indices = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(item) for item in part.split("-", 1))
            indices.update(range(start, end + 1))
        else:
            indices.add(int(part))
    if any(index < 0 or index >= num_layers for index in indices):
        raise ValueError(f"OPENPI_SEGMENTED_LAYERS indices must be in [0, {num_layers - 1}]")
    return indices


def _current_layer_is_segmented() -> bool:
    return _active_layer.get() is not None and torch.is_grad_enabled()


def _checkpointed_mlp_forward(self, hidden_states):
    if not _current_layer_is_segmented():
        return _original_mlp_forward(self, hidden_states)
    return checkpoint_utils.checkpoint(
        lambda inputs: _original_mlp_forward(self, inputs),
        hidden_states,
        use_reentrant=False,
        preserve_rng_state=False,
    )


def _checkpointed_attention_forward(*args, **kwargs):
    if not _current_layer_is_segmented():
        return _original_attention_forward(*args, **kwargs)
    if not args:
        raise TypeError("eager_attention_forward must receive the attention module positionally")

    attention_module = args[0]
    tensor_inputs = args[1:]

    def attention_core(*inputs):
        return _original_attention_forward(attention_module, *inputs, **kwargs)

    return checkpoint_utils.checkpoint(
        attention_core,
        *tensor_inputs,
        use_reentrant=False,
        preserve_rng_state=False,
    )


def apply_from_environment(*, num_layers: int = 18) -> bool:
    """Install the optional sub-layer policy into the imported Transformers module."""
    global _original_mlp_forward, _original_attention_forward

    segments = _parse_segments(os.environ.get("OPENPI_SEGMENTED_CHECKPOINT", "none"))
    if not segments:
        return False

    segmented_layers = _parse_layer_indices(
        os.environ.get("OPENPI_SEGMENTED_LAYERS", "all"),
        num_layers=num_layers,
    )
    if not segmented_layers:
        return False

    from transformers.models.gemma import modeling_gemma

    if _original_mlp_forward is None:
        _original_mlp_forward = modeling_gemma.GemmaMLP.forward
    if _original_attention_forward is None:
        _original_attention_forward = modeling_gemma.eager_attention_forward

    if "mlp" in segments:
        modeling_gemma.GemmaMLP.forward = _checkpointed_mlp_forward
    if "attention" in segments:
        modeling_gemma.eager_attention_forward = _checkpointed_attention_forward

    routed_checkpoint = checkpoint_utils.checkpoint
    if not getattr(routed_checkpoint, "_openpi_segmented_router", False):
        base_checkpoint = routed_checkpoint

        def checkpoint_segmented_layers(func, *args, **kwargs):
            if getattr(func, "__name__", "") == "compute_layer_complete":
                layer_idx = int(args[0])
                if layer_idx in segmented_layers:
                    token = _active_layer.set(layer_idx)
                    try:
                        return func(*args)
                    finally:
                        _active_layer.reset(token)
            return base_checkpoint(func, *args, **kwargs)

        checkpoint_segmented_layers._openpi_segmented_router = True
        checkpoint_utils.checkpoint = checkpoint_segmented_layers

    print(
        "[musa-bootstrap] segmented checkpoint "
        f"segments={','.join(sorted(segments))} layers={sorted(segmented_layers)}",
        flush=True,
    )
    return True
