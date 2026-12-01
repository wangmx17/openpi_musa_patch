#!/usr/bin/env python3
"""Run the existing PyTorch trainer with the isolated FSDP2 integration."""

import os
import sys
from pathlib import Path


script_path = Path(__file__).resolve()
patch_root = script_path.parents[1]
project_root = script_path.parents[3]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(patch_root))

os.environ.setdefault("OPENPI_OPTIMIZE", "0")

from openpi_musa_patch.openpi_musa_patches.bootstrap import apply_bootstrap
from openpi_musa_patch.fsdp2.fsdp2 import install_trainer


apply_bootstrap(is_worker=__name__ == "__mp_main__")


if __name__ == "__main__":
    trainer = install_trainer(project_root)
    trainer.main()
