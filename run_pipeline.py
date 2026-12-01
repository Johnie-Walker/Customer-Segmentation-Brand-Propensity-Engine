"""Run the full pipeline end to end: data -> features -> segments -> propensity -> Power BI."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import generate_data  # noqa: E402
import features  # noqa: E402
import clustering  # noqa: E402
import propensity  # noqa: E402
import powerbi_export  # noqa: E402

STEPS = [
    ("1/5 Generate synthetic transactions", generate_data.main),
    ("2/5 Build prescriber features", features.main),
    ("3/5 Segment prescribers", clustering.main),
    ("4/5 Train propensity models", propensity.main),
    ("5/5 Export Power BI tables", powerbi_export.main),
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
