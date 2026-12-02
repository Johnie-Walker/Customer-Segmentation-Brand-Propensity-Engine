"""Run the full pipeline end to end: data -> features -> segments -> propensity -> Power BI project."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import generate_data  # noqa: E402
import features  # noqa: E402
import clustering  # noqa: E402
import propensity  # noqa: E402
import powerbi_export  # noqa: E402
import build_powerbi_project  # noqa: E402

STEPS = [
    ("1/6 Generate synthetic transactions", generate_data.main),
    ("2/6 Build prescriber features", features.main),
    ("3/6 Segment prescribers", clustering.main),
    ("4/6 Train propensity models", propensity.main),
    ("5/6 Export Power BI tables", powerbi_export.main),
    ("6/6 Build Power BI project (.pbip)", build_powerbi_project.main),
]

if __name__ == "__main__":
    skip_data = "--skip-data" in sys.argv  # reuse data/raw if it already exists
    for name, fn in STEPS:
        if skip_data and fn is generate_data.main:
            continue
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        t0 = time.time()
        fn()
        print(f"[{time.time() - t0:.1f}s]")
