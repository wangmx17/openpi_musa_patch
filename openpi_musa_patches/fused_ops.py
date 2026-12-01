"""Fused MUSA GeGLU pointwise op adapted from the SimpleFSDP DiffSynth patches."""

import os

import torch
import triton
import triton.language as tl


_GEGLU_BLOCK_SIZE = 1024


@triton.jit
def _fused_gelu_mul_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    stride_m,
    stride_n,
    n: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    cols = block * block_size + tl.arange(0, block_size)
    mask = cols < n

    gate = tl.load(gate_ptr + row * stride_m + cols * stride_n, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_m + cols * stride_n, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
    tl.store(out_ptr + row * stride_m + cols * stride_n, gate * tl.sigmoid(2.0 * inner) * up, mask=mask)


@triton.jit
def _fused_gelu_mul_bwd_kernel(
    d_out_ptr,
    gate_ptr,
    up_ptr,
    d_gate_ptr,
    d_up_ptr,
    stride_m,
    stride_n,
    n: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    cols = block * block_size + tl.arange(0, block_size)
    mask = cols < n

    d_out = tl.load(d_out_ptr + row * stride_m + cols * stride_n, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row * stride_m + cols * stride_n, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_m + cols * stride_n, mask=mask, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
    sigmoid = tl.sigmoid(2.0 * inner)
    gelu = gate * sigmoid
    inner_grad = 0.7978845608028654 * (1.0 + 0.134145 * gate * gate)
    gelu_grad = sigmoid + 2.0 * gate * sigmoid * (1.0 - sigmoid) * inner_grad
    tl.store(d_gate_ptr + row * stride_m + cols * stride_n, d_out * up * gelu_grad, mask=mask)
    tl.store(d_up_ptr + row * stride_m + cols * stride_n, d_out * gelu, mask=mask)


class _FusedGeluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate.shape
        gate_2d = gate.reshape(-1, gate.shape[-1]).contiguous()
        up_2d = up.reshape(-1, up.shape[-1]).contiguous()
        rows, n = gate_2d.shape
        out = torch.empty_like(gate_2d)
        block_size = _GEGLU_BLOCK_SIZE
        _fused_gelu_mul_fwd_kernel[(rows, triton.cdiv(n, block_size))](
            gate_2d,
            up_2d,
            out,
            gate_2d.stride(0),
            gate_2d.stride(1),
            n=n,
            block_size=block_size,
        )
        ctx.save_for_backward(gate_2d, up_2d)
        ctx.orig_shape = orig_shape
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        d_out_2d = d_out.reshape(-1, d_out.shape[-1]).contiguous()
        rows, n = d_out_2d.shape
        d_gate = torch.empty_like(gate)
        d_up = torch.empty_like(up)
        block_size = _GEGLU_BLOCK_SIZE
        _fused_gelu_mul_bwd_kernel[(rows, triton.cdiv(n, block_size))](
            d_out_2d,
            gate,
            up,
            d_gate,
            d_up,
            gate.stride(0),
            gate.stride(1),
            n=n,
            block_size=block_size,
        )
        return d_gate.reshape(ctx.orig_shape), d_up.reshape(ctx.orig_shape)


def fused_gelu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``gelu_tanh(gate) * up`` with fused forward and backward kernels."""
    return _FusedGeluMul.apply(gate, up)


def _patched_gemma_mlp_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    activation = getattr(self.config, "hidden_act", None)
    tokens = hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
    if (
        activation != "gelu_pytorch_tanh"
        or self.gate_proj.bias is not None
        or self.up_proj.bias is not None
        or self.intermediate_size < 8192
        or tokens < 2048
    ):
        return _original_gemma_mlp_forward(self, hidden_states)
    gate = self.gate_proj(hidden_states)
    up = self.up_proj(hidden_states)
    return self.down_proj(fused_gelu_mul(gate, up))


_original_gemma_mlp_forward = None


def apply_fused_ops(*, geglu: bool = True) -> None:
    """Install the fused Gemma GeGLU into the imported Transformers modules."""
    global _original_gemma_mlp_forward
    if not geglu:
        return

    from transformers.models.gemma import modeling_gemma

    if _original_gemma_mlp_forward is None:
        _original_gemma_mlp_forward = modeling_gemma.GemmaMLP.forward
        modeling_gemma.GemmaMLP.forward = _patched_gemma_mlp_forward
        print("[musa-bootstrap] fused Gemma GELU(gate)*up enabled", flush=True)


def apply_from_environment() -> bool:
    if os.environ.get("OPENPI_FUSED_GEGLU", "1") != "1":
        return False
    apply_fused_ops(geglu=True)
    return True
