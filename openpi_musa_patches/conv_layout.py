"""Use channels_last for the SigLIP patch convolution in MUSA training."""

import functools
import os


def apply_from_environment() -> None:
    if os.environ.get("OPENPI_CONV_CHANNELS_LAST", "1") != "1":
        return

    import torch
    from transformers.models.siglip.modeling_siglip import SiglipVisionEmbeddings

    if getattr(SiglipVisionEmbeddings.__init__, "_openpi_channels_last", False):
        return
    original_init = SiglipVisionEmbeddings.__init__
    original_forward = SiglipVisionEmbeddings.forward

    @functools.wraps(original_init)
    def init_channels_last(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Before DDP/optimizer construction. Normal checkpoint loading copies
        # values into this layout without replacing the Parameter objects.
        self.patch_embedding.to(memory_format=torch.channels_last)

    @functools.wraps(original_forward)
    def forward_channels_last(self, pixel_values, *args, **kwargs):
        # Keep logical NCHW shape and the model's existing dtype. Convert after
        # preprocessing so every image-prep mode reaches Conv2d in this format.
        pixel_values = pixel_values.to(
            dtype=self.patch_embedding.weight.dtype, memory_format=torch.channels_last
        )
        return original_forward(self, pixel_values, *args, **kwargs)

    init_channels_last._openpi_channels_last = True
    SiglipVisionEmbeddings.__init__ = init_channels_last
    SiglipVisionEmbeddings.forward = forward_channels_last
    print("[musa-bootstrap] SigLIP patch convolution channels_last enabled", flush=True)
