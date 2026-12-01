"""Runtime shared by the official LeRobot case; no OpenPI dependency."""
import os
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PI05_BASE_DATA", ROOT / "data/pi05_base")).resolve()
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "0")
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "cache/pi05_base/inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "cache/pi05_base/triton"))
os.sched_setaffinity(0, {int(x) for x in os.environ.get("PI05_CPU_CORES", "0,1,2,3,4,5,6,7").split(",")})
if not hasattr(datetime, "UTC"):
    datetime.UTC = datetime.timezone.utc

# Match the Jira CUDA-to-MUSA compatibility path before importing LeRobot.
os.environ["TORCHADA_FORCE_CUDA_AVAILABLE"] = "1"
import torchada
