"""Process-local compatibility for the PRM-2261 image; no training patches."""

import datetime
import importlib.metadata
import os
from pathlib import Path
import sys
import subprocess

PATCH_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("OPENPI_ROOT", PATCH_ROOT.parent / "openpi")).resolve()
DATA_ROOT = Path(os.environ.get("PI05_DATA_ROOT", PATCH_ROOT / "data")).resolve()
# These must be set before importing NumPy/Torch.
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(PATCH_ROOT / "cache/inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(PATCH_ROOT / "cache/triton"))


def prepare_runtime():
    expected = "215abfb217dbac7d5f1273282331b9b1866c0479"
    head = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if head != expected:
        raise RuntimeError(f"Expected OpenPI {expected}, got {head}")
    subprocess.run(["git", "-C", str(PROJECT_ROOT), "diff", "--exit-code", "HEAD", "--", "src", "examples/convert_jax_model_to_pytorch.py"], check=True)
    sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT)]
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OPENPI_DATA_HOME", str(DATA_ROOT / "cache/openpi"))
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    if not hasattr(datetime, "UTC"):
        datetime.UTC = datetime.timezone.utc

    # Preserve the delivered package; mirror only its version-check compatibility
    # shim. Record actual metadata before installing this process-local shim.
    version = importlib.metadata.version
    actual = {name: version(name) for name in (
        "torch", "torch_musa", "torchvision", "transformers", "huggingface-hub",
        "jax", "jaxlib", "flax", "orbax-checkpoint", "sentencepiece",
    )}
    if actual["transformers"] != "4.53.2":
        raise RuntimeError("This checkout requires Transformers 4.53.2 with transformers_replace applied")
    if actual["huggingface-hub"] == "2.2.0":
        def reported_version(name, *args, **kwargs):
            return "0.30.2" if name == "huggingface-hub" else version(name, *args, **kwargs)

        importlib.metadata.version = reported_version
    return actual
