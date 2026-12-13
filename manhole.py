"""Run directly from a checkout, without a package install."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from manhole_detection.cli import main

    main()
