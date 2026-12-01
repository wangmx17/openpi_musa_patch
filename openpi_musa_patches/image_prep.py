"""Optional image preprocessing placements for the MUSA training path."""

import os

import numpy as np
import torch
import triton
import triton.language as tl


_BLOCK_SIZE = 1024
_original_collate = None


@triton.jit
def _uint8_nhwc_to_float_nchw_kernel(
    image_ptr,
    output_ptr,
    numel,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel

    width_index = offsets % width
    row_index = offsets // width
    height_index = row_index % height
    channel_index = (row_index // height) % channels
    batch_index = row_index // height // channels

    input_offsets = ((batch_index * height + height_index) * width + width_index) * channels + channel_index
    values = tl.load(image_ptr + input_offsets, mask=mask, other=0).to(tl.float32)
    values = values / 255.0 * 2.0 - 1.0
    tl.store(output_ptr + offsets, values, mask=mask)


def _mode() -> str:
    mode = os.environ.get("OPENPI_IMAGE_PREP", "gpu_fused").strip().lower()
    return "gpu_fused" if mode == "gpu" else mode


def _convert_image_batch_worker(images):
    for key, image in images.items():
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            continue
        images[key] = torch.from_numpy(image).to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0


def _collate_with_image_prep(items):
    batch = _original_collate(items)
    images = batch.get("image")
    if isinstance(images, dict):
        _convert_image_batch_worker(images)
    return batch


def _apply_collate_patch() -> None:
    global _original_collate

    import openpi.training.data_loader as data_loader

    if data_loader._collate_fn is _collate_with_image_prep:
        return

    _original_collate = data_loader._collate_fn
    data_loader._collate_fn = _collate_with_image_prep
    print("[musa-image-prep] DataLoader worker image conversion enabled", flush=True)


def _apply_gpu_observation_patch(mode: str) -> None:
    import openpi.models.model as model_module
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    if getattr(model_module.Observation.from_dict, "_openpi_image_prep", False):
        return

    def from_dict_without_host_conversion(cls, data):
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        images = data["image"]
        if not any(isinstance(image, torch.Tensor) and image.dtype == torch.uint8 for image in images.values()):
            return cls(
                images=images,
                image_masks=data["image_mask"],
                state=data["state"],
                tokenized_prompt=data.get("tokenized_prompt"),
                tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
                token_ar_mask=data.get("token_ar_mask"),
                token_loss_mask=data.get("token_loss_mask"),
            )

        # Observation declares float images, so its type-checked constructor rejects
        # the deferred uint8 batch. The images become float32 in _preprocess_observation
        # after the batch and all other observation fields have moved to the device.
        observation = cls.__new__(cls)
        object.__setattr__(observation, "images", images)
        object.__setattr__(observation, "image_masks", data["image_mask"])
        object.__setattr__(observation, "state", data["state"])
        object.__setattr__(observation, "tokenized_prompt", data.get("tokenized_prompt"))
        object.__setattr__(observation, "tokenized_prompt_mask", data.get("tokenized_prompt_mask"))
        object.__setattr__(observation, "token_ar_mask", data.get("token_ar_mask"))
        object.__setattr__(observation, "token_loss_mask", data.get("token_loss_mask"))
        return observation

    from_dict_without_host_conversion._openpi_image_prep = True
    model_module.Observation.from_dict = classmethod(from_dict_without_host_conversion)

    original_preprocess = pi0_pytorch.PI0Pytorch._preprocess_observation

    converter = convert_uint8_nhwc_to_float_nchw if mode == "gpu_fused" else _convert_gpu_ops

    def preprocess_with_gpu_images(self, observation, *, train=True):
        for key, image in observation.images.items():
            observation.images[key] = converter(image)
        return original_preprocess(self, observation, train=train)

    pi0_pytorch.PI0Pytorch._preprocess_observation = preprocess_with_gpu_images
    print(f"[musa-image-prep] GPU image conversion mode={mode}", flush=True)


def apply_from_environment(*, is_worker: bool) -> None:
    mode = _mode()
    if mode == "baseline":
        return
    if mode not in {"worker", "gpu_ops", "gpu_fused"}:
        raise ValueError("OPENPI_IMAGE_PREP must be baseline, worker, gpu_ops, or gpu_fused")
    if mode == "worker":
        _apply_collate_patch()
        return
    if is_worker:
        return
    _apply_gpu_observation_patch(mode)


def _convert_gpu_ops(image: torch.Tensor) -> torch.Tensor:
    return image.to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0


def convert_uint8_nhwc_to_float_nchw(image: torch.Tensor) -> torch.Tensor:
    """Expose the fused conversion for equivalence tests."""
    if not image.is_contiguous():
        image = image.contiguous()
    batch, height, width, channels = image.shape
    output = torch.empty((batch, channels, height, width), dtype=torch.float32, device=image.device)
    numel = output.numel()
    _uint8_nhwc_to_float_nchw_kernel[(triton.cdiv(numel, _BLOCK_SIZE),)](
        image,
        output,
        numel,
        height=height,
        width=width,
        channels=channels,
        block_size=_BLOCK_SIZE,
    )
    return output
