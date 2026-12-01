#!/usr/bin/env bash
set -euo pipefail
patch_root=$(cd "$(dirname "$0")/../.." && pwd)
proj=${OPENPI_ROOT:-$(dirname "$patch_root")/openpi}
deps="$patch_root/cache/deps"
mkdir -p "$deps"
test "$(git -C "$proj" rev-parse HEAD)" = 215abfb217dbac7d5f1273282331b9b1866c0479
git -C "$proj" diff --exit-code HEAD -- src examples/convert_jax_model_to_pytorch.py
python - <<'PY'
import sys,importlib.metadata as m
assert sys.version_info[:2]==(3,10),sys.version
for p in ('torch','torch_musa'):assert m.version(p)=='2.11.0.post2',(p,m.version(p))
PY
sed '\|^lerobot @ file:|d' "$patch_root/requirements.txt" > "$deps/requirements.txt"
uv pip install --system --python /usr/bin/python --no-deps -r "$deps/requirements.txt"
if [ ! -d "$deps/lerobot/.git" ]; then
 timeout 180 git -c http.version=HTTP/1.1 clone --filter=blob:none https://github.com/huggingface/lerobot.git "$deps/lerobot"
fi
test -z "$(git -C "$deps/lerobot" status --porcelain)"
git -C "$deps/lerobot" checkout 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
uv pip install --system --python /usr/bin/python --no-deps -e "$deps/lerobot"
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
python - "$proj" "$deps" <<'PY'
from pathlib import Path
import importlib.util,shutil,sys
src=Path(sys.argv[1])/'src/openpi/models_pytorch/transformers_replace'
dst=Path(importlib.util.find_spec('transformers').origin).parent
for p in src.rglob('*.py'):
 rel=p.relative_to(src);target=dst/rel;backup=Path(sys.argv[2])/'transformers-original'/rel
 if target.exists() and not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,backup)
 target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
PY
cd "$patch_root"
python -m pip check > "$deps/pip-check.txt" 2>&1 || true
git -C "$proj" diff --exit-code
printf '%s\n' 'Environment configured. See cache/deps/pip-check.txt for delivered metadata conflicts.'
