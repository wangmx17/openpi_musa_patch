"""Download the official model-card resources; never downloads another model's weights."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[2]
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

def model_files(repo, rev, names, target):
    r = requests.get(f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files",
                     params={"Revision":rev,"Recursive":"true"}, timeout=30)
    r.raise_for_status()
    listing = r.json()["Data"]["Files"]
    target.mkdir(parents=True,exist_ok=True)
    (target/"download-manifest.json").write_text(json.dumps(listing,indent=2))
    for name in names:
        item = next(x for x in listing if x["Path"] == name)
        fetch(f"https://www.modelscope.cn/models/{repo}/resolve/{rev}/{name}",
              target/name, item["Sha256"])

def assets():
    model_files("lerobot/pi05_base", MODEL_REV,
                ["config.json","model.safetensors","policy_preprocessor.json","policy_postprocessor.json"],
                DATA/"weights")
    # Public mirror of the same tokenizer requested by the official processor.
    model_files("google/paligemma-3b-pt-224", "master",
                ["tokenizer_config.json","special_tokens_map.json","tokenizer.json",
                 "tokenizer.model","added_tokens.json","config.json"], DATA/"tokenizer")
    paths = ["meta/info.json","meta/stats.json","meta/tasks.parquet",
             "meta/episodes/chunk-000/file-000.parquet","data/chunk-000/file-000.parquet",
             "videos/observation.images.image/chunk-000/file-000.mp4",
             "videos/observation.images.image2/chunk-000/file-000.mp4"]
    for name in paths:
        fetch(f"https://huggingface.co/datasets/lerobot/libero/resolve/{DATA_REV}/{name}", DATA/"libero"/name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    sources() if args.sources else assets()
