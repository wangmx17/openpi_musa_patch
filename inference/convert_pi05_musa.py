#!/usr/bin/env python3
"""Convert pi05_libero on CPU using the patch-owned converter; upstream stays unchanged."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from infer_pi05_musa import DATA_ROOT, PROJECT_ROOT, prepare_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DATA_ROOT / "checkpoints/pi05_libero")
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT / "checkpoints/pi05_libero_pytorch")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--check-only", action="store_true", help="Check paths, imports and config without conversion")
    args = parser.parse_args()
    source, output = args.checkpoint_dir.resolve(), args.output_dir.resolve()
    # The upstream converter uses the directory name to select pi05 AdaRMSNorm keys.
    if "pi05" not in str(source):
        parser.error("The source path must contain 'pi05' for this upstream converter")
    norm = Path("assets/physical-intelligence/libero/norm_stats.json")
    for path in (source / "params/_METADATA", source / norm):
        if not path.is_file():
            parser.error(f"Required checkpoint file missing: {path}")
    if output.exists():
        parser.error(f"Output already exists; choose a new directory: {output}")
    versions = prepare_runtime()
    import torch
    from examples import convert_jax_model_to_pytorch as converter
    # Scope the loading check to the converter's model class; never edit OpenPI files.
    model_module = converter.openpi.models_pytorch.pi0_pytorch
    original_model = model_module.PI0Pytorch
    class CheckedModel(original_model):
        def load_state_dict(self, state_dict, strict=True, **kwargs):
            result = super().load_state_dict(state_dict, strict=strict, **kwargs)
            allowed = {"paligemma_with_expert.paligemma.lm_head.weight",
                       "paligemma_with_expert.gemma_expert.lm_head.weight"}
            if set(result.missing_keys) - allowed or result.unexpected_keys:
                raise ValueError(f"Incomplete conversion: {result}")
            if "paligemma_with_expert.paligemma.lm_head.weight" in result.missing_keys:
                model = self.paligemma_with_expert.paligemma
                if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
                    raise ValueError("PaliGemma output head is not tied to loaded embeddings")
            return result
    from openpi.training.config import get_config

    model_config = dataclasses.replace(
        get_config("pi05_libero").model, dtype=args.precision, pytorch_compile_mode=None
    )
    report = {"source": str(source), "output": str(output), "config": "pi05_libero",
              "precision": args.precision, "versions": versions, "compile": False,
              "jax_backend": "cpu", "initialization_seed": 0}
    print(json.dumps(report, indent=2), flush=True)
    if args.check_only:
        print("Preflight passed; no weights loaded or converted.")
        return
    # The upstream model retains an unused expert vocabulary head. Make its
    # initialization repeatable as well as the copied checkpoint tensors.
    torch.manual_seed(0)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete output; never overwrite a previous checkpoint.
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "checkpoint"
        # The upstream converter looks for assets in the checkpoint parent.
        # Expose that layout in a temporary directory rather than patch its source.
        layout = Path(temporary) / "input"
        layout.mkdir()
        checkpoint = layout / "pi05_libero"
        checkpoint.symlink_to(source, target_is_directory=True)
        (layout / "assets").symlink_to(source / "assets", target_is_directory=True)
        model_module.PI0Pytorch = CheckedModel
        try:
            converter.convert_pi0_checkpoint(str(checkpoint), args.precision, str(stage), model_config)
        finally:
            model_module.PI0Pytorch = original_model
        if not (stage / "model.safetensors").is_file():
            raise RuntimeError("Converter did not produce model.safetensors")
        if not (stage / norm).is_file():
            raise RuntimeError("Converted checkpoint is missing normalization assets")
        if (stage / norm).read_bytes() != (source / norm).read_bytes():
            raise RuntimeError("Converted normalization assets differ from the source")
        with (stage / "model.safetensors").open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        report["weights_sha256"] = digest.hexdigest()
        (stage / "conversion_manifest.json").write_text(json.dumps(report, indent=2))
        if output.exists():
            raise FileExistsError(output)
        shutil.move(str(stage), str(output))
    print(f"Converted checkpoint saved: {output}")


if __name__ == "__main__":
    main()
