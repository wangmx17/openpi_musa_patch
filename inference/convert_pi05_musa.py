#!/usr/bin/env python3
"""Convert pi05_libero on CPU using the patch-owned converter; upstream stays unchanged."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from pi05_runtime import DATA_ROOT, prepare_runtime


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
    from convert_jax_model_to_pytorch import convert_pi0_checkpoint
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
        convert_pi0_checkpoint(str(source), args.precision, str(stage), model_config)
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
