"""Launch the unchanged trainer after applying the MUSA compatibility patch."""

import os
import sys
from pathlib import Path


project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from openpi_musa_patch.openpi_musa_patches.bootstrap import apply_bootstrap


os.environ.setdefault("OPENPI_SEGMENTED_CHECKPOINT", "attention,mlp")
if os.environ["OPENPI_SEGMENTED_CHECKPOINT"].strip().lower() not in {
    "", "0", "none", "off", "false", "no",
}:
    os.environ.setdefault("OPENPI_LAYER_CHECKPOINT", "all")

apply_bootstrap(is_worker=__name__ == "__mp_main__")

original_script = project_root / "scripts" / "train_pytorch.py"
with original_script.open(encoding="utf-8") as original_file:
    original_code = compile(original_file.read(), str(original_script), "exec")
exec(original_code, globals())
