"""Launch the MUSA training profiler."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_musa_patch.openpi_musa_patches.profiling import main


if __name__ == "__main__":
    main()
