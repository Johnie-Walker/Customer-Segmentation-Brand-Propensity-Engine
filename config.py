"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
MODELS = ROOT / "models"
POWERBI = ROOT / "powerbi" / "data"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, MODELS, POWERBI):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# Study period: 12 months. Features use the first 9 (observation window),
# the switching label uses the last 3 (outcome window), so there is no leakage.
STUDY_START = "2025-01-01"
N_MONTHS = 12
N_OBS_MONTHS = 9

TARGET_BRAND = "Glucora"

# Switching label: brand share in outcome window minus observation window.
SWITCH_UPLIFT_PP = 0.08       # >= 8 percentage-point gain in target-brand share
MIN_OBS_RX = 10               # prescriber needs enough scripts for a stable share
MIN_OUTCOME_RX = 5

N_CLUSTERS = 4
