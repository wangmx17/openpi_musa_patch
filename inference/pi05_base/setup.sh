#!/usr/bin/env bash
set -euo pipefail
patch_root=$(cd "$(dirname "$0")/../.." && pwd)
deps="$patch_root/cache/pi05_base"
mkdir -p "$deps"
python - <<'CHECK'
import sys,importlib.metadata as m
assert sys.version_info[:2]==(3,10)
for name in ('torch','torch_musa'):assert m.version(name)=='2.11.0.post2'
CHECK
sed '\|^lerobot @ file:|d' "$patch_root/requirements.txt" > "$deps/requirements.txt"
uv pip install --system --python /usr/bin/python --no-deps -r "$deps/requirements.txt"
python -m pip install --no-deps --index-url https://pypi.org/simple zstandard==0.25.0
python - "$patch_root" <<'SOURCES'
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import tarfile
import time
import zipfile
import requests

ROOT = Path(sys.argv[1])
CACHE = ROOT / "cache/pi05_base"
DATA = Path(os.environ.get("PI05_BASE_DATA", ROOT / "data/pi05_base"))
MODEL_REV = "6f65a35cc0cf5a9b24054a823804aa70787e7a25"
DATA_REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
LEROBOT = "0b067df57d21d3a02d6c511f1609172fa39ac29b"
TRANSFORMERS = "dcddb970176382c0fcf4521b0c0e6fc15894dfe0"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(8*1024*1024), b""):
            h.update(c)
    return h.hexdigest()

def fetch(url, path, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (sha is None or digest(path) == sha):
        return
    part = path.with_name(path.name + ".part")
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                              stream=True, timeout=(30,120)) as r:
                r.raise_for_status()
                resumed = bool(offset and r.status_code == 206)
                if resumed and not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Invalid HTTP range response")
                with part.open("ab" if resumed else "wb") as f:
                    for chunk in r.iter_content(8*1024*1024):
                        f.write(chunk)
            if sha and digest(part) != sha:
                part.unlink()
                raise RuntimeError(f"SHA256 mismatch: {path.name}")
            part.replace(path)
            print("Downloaded", path, flush=True)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)

def extract_zip(path, target):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not (target/name).resolve().is_relative_to(target.resolve()):
                raise ValueError(name)
        z.extractall(target)

def sources():
    for repo, rev in [("lerobot", LEROBOT), ("transformers", TRANSFORMERS)]:
        archive = CACHE / f"{repo}-{rev}.zip"
        fetch(f"https://codeload.github.com/huggingface/{repo}/zip/{rev}", archive)
        if not (CACHE/f"{repo}-{rev}").exists():
            extract_zip(archive, CACHE)
    archive = CACHE/"libstdcxx.conda"
    fetch("https://conda.anaconda.org/conda-forge/linux-64/libstdcxx-14.4.0-h934c35e_7.conda", archive)
    if not (CACHE/"cxx/lib/libstdc++.so.6").exists():
        import zstandard
        with zipfile.ZipFile(archive) as z:
            name = next(n for n in z.namelist() if n.startswith("pkg-"))
            raw = zstandard.ZstdDecompressor().decompress(z.read(name), max_output_size=100*1024*1024)
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for member in t.getmembers():
                if member.name.startswith("lib/libstdc++") and ".." not in Path(member.name).parts:
                    t.extract(member, CACHE/"cxx")


sources()
SOURCES
tv_sha=2e3d7d67b407f20ac94c5a62fd74aea254902b65
tv_zip=${TORCHVISION_ZIP:-$patch_root/downloads/torchvision-$tv_sha.zip}
echo "0dda11c52506c883d99012be5af7fdd3305745431e39443753329bffb048cdc5  $tv_zip" | sha256sum -c -
python - "$tv_zip" "$deps" <<'PY'
import sys,zipfile
from pathlib import Path
base=Path(sys.argv[2]);src=base/'torchvision-2e3d7d67b407f20ac94c5a62fd74aea254902b65'
if not src.exists():
 with zipfile.ZipFile(sys.argv[1]) as z:
  for name in z.namelist():
   assert (base/name).resolve().is_relative_to(base.resolve()),name
  z.extractall(base)
target=Path('/workspace/torchvision');target.parent.mkdir(parents=True,exist_ok=True)
if target.exists() or target.is_symlink():
 if target.resolve()!=src.resolve():raise RuntimeError('Existing torchvision source differs; use a fresh container')
else:target.symlink_to(src,target_is_directory=True)
PY
uv pip install --python /usr/bin/python --target "$deps/build-tools" --no-deps setuptools==80.9.0
cd "$deps/torchvision-$tv_sha"
PYTHONPATH="$deps/build-tools${PYTHONPATH:+:$PYTHONPATH}" BUILD_VERSION=0.26.0.post1+2e3d7d6 MAX_JOBS=8 python setup.py build_ext --inplace
python -m pip install --no-deps --no-build-isolation \
  -e "$deps/lerobot-0b067df57d21d3a02d6c511f1609172fa39ac29b" \
  "$deps/transformers-dcddb970176382c0fcf4521b0c0e6fc15894dfe0"
python -m pip install --no-deps --index-url https://pypi.org/simple accelerate==1.10.1 diffusers==0.35.1 \
  pyserial==3.5 draccus==0.10.0 deepdiff==8.6.1 huggingface-hub==0.35.3
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==0.12.0
apt-get update
# Extract decoder dependencies into the patch cache: do not overwrite runtime-mounted driver libraries.
mkdir -p "$deps/ffmpeg-debs/partial" "$deps/ffmpeg"
apt-get install -y --download-only --no-install-recommends \
  -o Dir::Cache::archives="$deps/ffmpeg-debs" \
  libavdevice58 libavcodec58 libavformat58 libavutil56 libavfilter7 libswresample3 libswscale5 libblas3 liblapack3
for deb in "$deps/ffmpeg-debs/"*.deb; do
  dpkg-deb -x "$deb" "$deps/ffmpeg"
done
printf '%s\n' 'Setup complete. Download model and dataset using the guide, then run python inference/pi05_base/infer.py'
