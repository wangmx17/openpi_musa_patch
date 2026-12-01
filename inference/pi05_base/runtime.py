"""Runtime shared by the official LeRobot case; no OpenPI dependency."""
import os
import sys
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PI05_BASE_DATA", ROOT / "data/pi05_base")).resolve()
# TorchCodec's CPU wheel needs a newer C++ runtime than the image provides.
lib = ROOT / "cache/pi05_base/cxx/lib/libstdc++.so.6"
if not lib.is_file():
    raise RuntimeError("Missing C++ runtime: follow the dependency installation steps in the pi05_base guide")
if str(lib) not in os.environ.get("LD_PRELOAD", "").split(":"):
    os.environ["LD_PRELOAD"] = str(lib) + (":" + os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else "")
    ffmpeg = ROOT / "cache/pi05_base/ffmpeg/usr/lib/x86_64-linux-gnu"
    os.environ["LD_LIBRARY_PATH"] = ":".join(map(str, [ffmpeg, ffmpeg / "blas", ffmpeg / "lapack", ffmpeg / "pulseaudio", ROOT / "cache/pi05_base/ffmpeg/lib/x86_64-linux-gnu"])) + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])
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
