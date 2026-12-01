"""
Aggregate transactions to one row per prescriber and build the 12 features.

Observation window (months 1-9) -> features
Outcome window     (months 10-12) -> switching label (used in propensity.py)

Outputs (data/processed/):
    prescriber_features.parquet  raw + transformed features, label, master data
    X_scaled.parquet             12 standardised features for clustering
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    DATA_PROCESSED, DATA_RAW, FIGURES, MIN_OBS_RX, MIN_OUTCOME_RX, N_OBS_MONTHS,
    STUDY_START, SWITCH_UPLIFT_PP, TABLES,
)
import plot_style as ps  # noqa: E402

# The 12 model features, in the order used everywhere downstream.
FEATURES = [
    "rx_volume_log",        # total scripts, log1p (right-skewed)
    "brand_share",          # target brand share of the prescriber's scripts (loyalty)
    "generic_share",        # share of generic scripts (price sensitivity)
    "premium_class_share",  # share of newer classes: SGLT2 + GLP-1 (adoption)
    "new_rx_share",         # share of new prescriptions vs refills (initiation)
    "patients_log",         # unique patients, log1p (right-skewed)
    "product_breadth",      # distinct products prescribed
    "specialist_flag",      # 1 = specialist (endocrinology, cardiology, ...), 0 = GP
    "active_months",        # months with >= 1 script, out of 9 (consistency)
    "volume_trend",         # log ratio of scripts, months 7-9 vs 1-3
    "brand_share_trend",    # target share, months 7-9 minus months 1-3
    "avg_days_supply",      # mean days supply per script
]
LOG_FEATURES = {"rx_volume_log": "rx_volume", "patients_log": "unique_patients"}


def load_raw():
    tx = pd.read_parquet(DATA_RAW / "transactions.parquet")
    prescribers = pd.read_parquet(DATA_RAW / "prescribers.parquet")
    territories = pd.read_parquet(DATA_RAW / "territories.parquet")
    return tx, prescribers, territories


def add_month_index(tx):
    start = pd.Timestamp(STUDY_START)
    tx = tx.copy()
    tx["month"] = (tx["rx_date"].dt.year - start.year) * 12 + tx["rx_date"].dt.month - start.month + 1
    return tx


def window_share(df, months):
    """Target-brand share for a month range; falls back to NaN when no scripts."""
    sub = df[df["month"].isin(months)]
    g = sub.groupby("prescriber_id")["is_target_brand"].agg(["sum", "count"])
    return g["sum"] / g["count"], g["count"]


def build_features(tx, prescribers):
    tx = add_month_index(tx)
    obs = tx[tx["month"] <= N_OBS_MONTHS]
    out = tx[tx["month"] > N_OBS_MONTHS]

    premium = obs["drug_class"].isin(["SGLT2 inhibitor", "GLP-1 receptor agonist"])
    g = obs.assign(premium=premium.astype(int), new=(obs["rx_type"] == "NEW").astype(int)).groupby("prescriber_id")
    f = pd.DataFrame({
        "rx_volume": g.size(),
        "brand_share": g["is_target_brand"].mean(),
        "generic_share": g["is_generic"].mean(),
        "premium_class_share": g["premium"].mean(),
        "new_rx_share": g["new"].mean(),
        "unique_patients": g["patient_id"].nunique(),
        "product_breadth": g["product"].nunique(),
        "active_months": g["month"].nunique(),
        "avg_days_supply": g["days_supply"].mean(),
        "obs_net_sales_gbp": g["net_sales_gbp"].sum(),
    })

    early_n = obs[obs["month"] <= 3].groupby("prescriber_id").size()
    late_n = obs[obs["month"] >= N_OBS_MONTHS - 2].groupby("prescriber_id").size()
    f["volume_trend"] = np.log((late_n.reindex(f.index, fill_value=0) + 1) /
                               (early_n.reindex(f.index, fill_value=0) + 1))

    early_s, _ = window_share(obs, range(1, 4))
    late_s, _ = window_share(obs, range(N_OBS_MONTHS - 2, N_OBS_MONTHS + 1))
    # A window with no scripts gets the prescriber's overall share, so its trend is 0.
    early_s = early_s.reindex(f.index).fillna(f["brand_share"])
    late_s = late_s.reindex(f.index).fillna(f["brand_share"])
    f["brand_share_trend"] = late_s - early_s

    for log_col, raw_col in LOG_FEATURES.items():
        f[log_col] = np.log1p(f[raw_col])

    # Outcome window -> switching label.
    out_share, out_n = window_share(out, range(N_OBS_MONTHS + 1, 13))
    f["outcome_rx"] = out_n.reindex(f.index, fill_value=0)
    f["outcome_brand_share"] = out_share.reindex(f.index)
    f["brand_share_uplift"] = f["outcome_brand_share"] - f["brand_share"]
    f["model_eligible"] = (f["rx_volume"] >= MIN_OBS_RX) & (f["outcome_rx"] >= MIN_OUTCOME_RX)
    f["switched"] = np.where(
        f["model_eligible"], (f["brand_share_uplift"] >= SWITCH_UPLIFT_PP).astype(float), np.nan
    )

    f = f.reset_index().merge(prescribers, on="prescriber_id", how="left")
    f["specialist_flag"] = (f["specialty"] != "General Practice").astype(int)
    return f


BINARY_FEATURES = ["specialist_flag"]


def scale(f):
    """StandardScaler on continuous features; binary flags stay 0/1.

    A z-scored flag with 20% prevalence spans ~2.5 SD (-0.5 to +2.0), so K-Means
    splits the data on it alone (all specialists in one cluster). Keeping it 0/1
    gives it the weight of roughly one SD, comparable to the continuous features.
    """
    X = f[FEATURES]
    cont = [c for c in FEATURES if c not in BINARY_FEATURES]
    X_std = X.copy().astype(float)
    X_std[cont] = StandardScaler().fit_transform(X[cont])
    X_std.index = f["prescriber_id"]
    # MinMax kept for comparison: it maps to [0, 1] but is driven by outliers.
    X_mm = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=FEATURES, index=f["prescriber_id"])
    return X_std, X_mm


def plot_log_transform(f):
    ps.apply()
    fig, axes = ps.plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(f["rx_volume"], bins=60, color=ps.SERIES[0], edgecolor=ps.SURFACE, linewidth=0.5)
    axes[0].set_title(f"Raw Rx volume (skew {f['rx_volume'].skew():.2f})")
    axes[0].set_xlabel("Scripts per prescriber, months 1-9")
    axes[0].set_ylabel("Prescribers")
    axes[1].hist(f["rx_volume_log"], bins=60, color=ps.SERIES[0], edgecolor=ps.SURFACE, linewidth=0.5)
    axes[1].set_title(f"After log1p (skew {f['rx_volume_log'].skew():.2f})")
    axes[1].set_xlabel("log(1 + scripts)")
    fig.tight_layout()
    ps.save(fig, FIGURES / "01_rx_volume_log_transform.png")


def main():
    tx, prescribers, _ = load_raw()
    f = build_features(tx, prescribers)
    X_std, X_mm = scale(f)

    f.to_parquet(DATA_PROCESSED / "prescriber_features.parquet", index=False)
    X_std.to_parquet(DATA_PROCESSED / "X_scaled.parquet")
    plot_log_transform(f)

    summary = f[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
    summary["skew"] = f[FEATURES].skew().round(2)
    summary.to_csv(TABLES / "feature_summary.csv")

    elig = f["model_eligible"]
    print(f"prescribers after aggregation: {len(f):,}")
    print(f"model-eligible (>= {MIN_OBS_RX} obs Rx, >= {MIN_OUTCOME_RX} outcome Rx): {elig.sum():,}")
    print(f"switch rate (uplift >= {SWITCH_UPLIFT_PP:.0%} pts): {f.loc[elig, 'switched'].mean():.1%}")
    print(f"skew rx_volume {f['rx_volume'].skew():.2f} -> log {f['rx_volume_log'].skew():.2f}")
    print("\n" + summary.to_string())
    cont = [c for c in FEATURES if c not in BINARY_FEATURES]
    print(f"\nscaled check (continuous): max |mean| {X_std[cont].mean().abs().max():.1e}, "
          f"mean sd {X_std[cont].std(ddof=0).mean():.3f}; binary kept 0/1: {BINARY_FEATURES}")


if __name__ == "__main__":
    main()
