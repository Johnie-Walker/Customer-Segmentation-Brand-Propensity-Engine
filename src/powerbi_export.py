"""
Export tidy tables for the Power BI customer-profiling dashboard.

Call priority combines two rankings:
    value band       - deciles of net sales (what the prescriber is worth today)
    propensity band  - deciles of predicted switching propensity (what they could become)

                     propensity High   Medium    Low
    value High            Tier 1      Tier 2    Tier 3
    value Medium          Tier 2      Tier 3    Tier 4
    value Low             Tier 3      Tier 4    Tier 4

Recommended calls are capacity-neutral: the field force's current total calls are
re-allocated across prescribers by tier weight, so the plan needs no extra headcount.

Outputs (powerbi/data/):
    prescribers.csv          one row per prescriber (fact + attributes)
    territories.csv          territory dimension with lat/lon
    territory_summary.csv    pre-aggregated territory KPIs (also computable with DAX)
    segment_summary.csv      segment KPIs
    monthly_share.csv        territory x month x product scripts (regional therapeutic share)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, DATA_RAW, FIGURES, POWERBI, STUDY_START, TABLES  # noqa: E402
from clustering import SEGMENT_ORDER  # noqa: E402
import plot_style as ps  # noqa: E402

BANDS = {1: "High", 2: "High", 3: "High", 4: "Medium", 5: "Medium", 6: "Medium"}
PRIORITY = {
    ("High", "High"): "Tier 1", ("High", "Medium"): "Tier 2", ("High", "Low"): "Tier 3",
    ("Medium", "High"): "Tier 2", ("Medium", "Medium"): "Tier 3", ("Medium", "Low"): "Tier 4",
    ("Low", "High"): "Tier 3", ("Low", "Medium"): "Tier 4", ("Low", "Low"): "Tier 4",
}
TIER_WEIGHT = {"Tier 1": 4.0, "Tier 2": 2.0, "Tier 3": 1.0, "Tier 4": 0.25}
TIER_ACTION = {
    "Tier 1": "Face-to-face, high frequency: grow",
    "Tier 2": "Face-to-face, regular: protect or develop",
    "Tier 3": "Mixed face-to-face and remote",
    "Tier 4": "Digital / remote only",
}


def largest_remainder(shares, total):
    """Round to integers that sum exactly to `total` (Hamilton / largest-remainder method).

    Rounding each prescriber independently drifts: 1.18 calls -> 1 for 2,700 Tier 4
    prescribers loses ~480 calls. Here everyone gets the floor, then the leftover calls
    go to the largest fractional parts, so the plan is exactly capacity-neutral.
    """
    shares = np.asarray(shares, dtype=float)
    base = np.floor(shares).astype(int)
    leftover = int(total - base.sum())
    if leftover > 0:
        # Stable sort: ties broken by row order, so results are deterministic.
        order = np.argsort(-(shares - base), kind="stable")[:leftover]
        base[order] += 1
    return base


def band(decile):
    return BANDS.get(int(decile), "Low")


def build():
    f = pd.read_parquet(DATA_PROCESSED / "prescriber_features.parquet")
    seg = pd.read_parquet(DATA_PROCESSED / "segments.parquet")
    sc = pd.read_parquet(DATA_PROCESSED / "propensity_scores.parquet")
    terr = pd.read_parquet(DATA_RAW / "territories.parquet")

    p = f.merge(seg[["prescriber_id", "segment_name"]], on="prescriber_id") \
         .merge(sc[["prescriber_id", "propensity", "propensity_decile"]], on="prescriber_id") \
         .merge(terr[["territory_id", "territory", "region", "country"]], on="territory_id")

    p["value_decile"] = pd.qcut(p["obs_net_sales_gbp"].rank(method="first", ascending=False),
                                10, labels=range(1, 11)).astype(int)
    p["value_band"] = p["value_decile"].map(band)
    p["propensity_band"] = p["propensity_decile"].map(band)
    p["call_priority"] = [PRIORITY[(v, s)] for v, s in zip(p["value_band"], p["propensity_band"])]
    p["recommended_channel"] = p["call_priority"].map(TIER_ACTION)

    # Capacity-neutral call plan: same total calls, re-weighted by tier.
    w = p["call_priority"].map(TIER_WEIGHT)
    total_calls = int(p["rep_calls_12m"].sum())
    p["recommended_calls_12m"] = largest_remainder(total_calls * w / w.sum(), total_calls)
    p["call_gap"] = p["recommended_calls_12m"] - p["rep_calls_12m"]

    # Numeric sort keys: Power BI otherwise sorts "High/Low/Medium" alphabetically.
    order = {"High": 1, "Medium": 2, "Low": 3}
    p["value_band_order"] = p["value_band"].map(order)
    p["propensity_band_order"] = p["propensity_band"].map(order)
    p["segment_order"] = p["segment_name"].map({n: i + 1 for i, n in enumerate(SEGMENT_ORDER)})

    cols = [
        "prescriber_id", "specialty", "practice_setting", "years_in_practice",
        "territory_id", "territory", "region", "country", "segment_name", "segment_order",
        "rx_volume", "unique_patients", "brand_share", "generic_share", "premium_class_share",
        "new_rx_share", "obs_net_sales_gbp", "switched", "model_eligible",
        "propensity", "propensity_decile", "propensity_band", "propensity_band_order",
        "value_decile", "value_band", "value_band_order",
        "call_priority", "recommended_channel", "rep_calls_12m", "recommended_calls_12m", "call_gap",
    ]
    p = p[cols].rename(columns={"obs_net_sales_gbp": "net_sales_gbp", "switched": "switched_actual"})
    return p, terr


def territory_summary(p, terr):
    g = p.assign(
        target_rx=p["rx_volume"] * p["brand_share"],
        tier1=(p["call_priority"] == "Tier 1").astype(int),
    ).groupby(["territory_id", "territory", "region"])
    t = g.agg(
        prescribers=("prescriber_id", "size"),
        total_rx=("rx_volume", "sum"),
        target_rx=("target_rx", "sum"),
        net_sales_gbp=("net_sales_gbp", "sum"),
        tier1_prescribers=("tier1", "sum"),
        expected_switchers=("propensity", "sum"),
        current_calls=("rep_calls_12m", "sum"),
        recommended_calls=("recommended_calls_12m", "sum"),
    ).reset_index()
    t["brand_share"] = t["target_rx"] / t["total_rx"]
    t["call_change_pct"] = t["recommended_calls"] / t["current_calls"] - 1
    t = t.merge(terr[["territory_id", "latitude", "longitude", "country"]], on="territory_id")
    return t.drop(columns="target_rx").sort_values("expected_switchers", ascending=False)


def segment_summary(p):
    s = p.groupby("segment_name").agg(
        prescribers=("prescriber_id", "size"),
        avg_rx_volume=("rx_volume", "mean"),
        avg_brand_share=("brand_share", "mean"),
        avg_propensity=("propensity", "mean"),
        actual_switch_rate=("switched_actual", "mean"),
        net_sales_gbp=("net_sales_gbp", "sum"),
        current_calls=("rep_calls_12m", "sum"),
        recommended_calls=("recommended_calls_12m", "sum"),
    ).reset_index()
    return s


def monthly_share():
    tx = pd.read_parquet(DATA_RAW / "transactions.parquet",
                         columns=["rx_date", "prescriber_id", "product", "drug_class"])
    pres = pd.read_parquet(DATA_RAW / "prescribers.parquet", columns=["prescriber_id", "territory_id"])
    tx = tx.merge(pres, on="prescriber_id")
    tx["month"] = tx["rx_date"].dt.to_period("M").dt.to_timestamp()
    m = tx.groupby(["territory_id", "month", "product", "drug_class"]).size().rename("scripts").reset_index()
    m["window"] = np.where(m["month"] < pd.Timestamp(STUDY_START) + pd.DateOffset(months=9),
                           "Observation (M1-9)", "Outcome (M10-12)")
    return m


def plot_call_reallocation(tiers):
    ps.apply()
    fig, ax = ps.plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(tiers))
    wdt = 0.27
    series = [("share_of_sales", "Share of net sales", ps.NEUTRAL),
              ("share_of_calls_now", "Share of calls today", ps.SERIES[1]),
              ("share_of_calls_plan", "Share of calls in plan", ps.SERIES[0])]
    for k, (col, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1) * wdt, tiers[col] * 100, width=wdt - 0.02, color=color,
                      label=label, edgecolor=ps.SURFACE, linewidth=1)
        for b, v in zip(bars, tiers[col]):
            ax.annotate(f"{v:.0%}", (b.get_x() + b.get_width() / 2, v * 100), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=8, color=ps.TEXT)
    ax.set_xticks(x, [f"{t}\n{TIER_ACTION[t].split(':')[0]}" for t in tiers.index], fontsize=9)
    ax.set_ylabel("% of total")
    ax.set_title("Same call capacity, re-allocated to value x propensity")
    ax.legend(loc="upper right", ncols=3, fontsize=9, bbox_to_anchor=(1, 1.02))
    ax.set_ylim(0, max(tiers[[s[0] for s in series]].max()) * 118)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    ps.save(fig, FIGURES / "13_call_reallocation.png")


def main():
    p, terr = build()
    t = territory_summary(p, terr)
    s = segment_summary(p)
    m = monthly_share()

    p.to_csv(POWERBI / "prescribers.csv", index=False)
    terr.to_csv(POWERBI / "territories.csv", index=False)
    t.to_csv(POWERBI / "territory_summary.csv", index=False)
    s.to_csv(POWERBI / "segment_summary.csv", index=False)
    m.to_csv(POWERBI / "monthly_share.csv", index=False)

    matrix = pd.crosstab(p["value_band"], p["propensity_band"]).loc[["High", "Medium", "Low"],
                                                                   ["High", "Medium", "Low"]]
    matrix.to_csv(TABLES / "call_priority_matrix.csv")
    tiers = p.groupby("call_priority").agg(
        prescribers=("prescriber_id", "size"),
        avg_propensity=("propensity", "mean"),
        net_sales_gbp=("net_sales_gbp", "sum"),
        current_calls=("rep_calls_12m", "sum"),
        recommended_calls=("recommended_calls_12m", "sum"),
    )
    tiers["share_of_sales"] = tiers["net_sales_gbp"] / tiers["net_sales_gbp"].sum()
    tiers["share_of_calls_now"] = tiers["current_calls"] / tiers["current_calls"].sum()
    tiers["share_of_calls_plan"] = tiers["recommended_calls"] / tiers["recommended_calls"].sum()
    tiers.round(3).to_csv(TABLES / "call_priority_tiers.csv")
    plot_call_reallocation(tiers)

    print(f"exported {len(p):,} prescribers, {len(t)} territories, {len(m):,} monthly rows -> powerbi/data/")
    print("\nValue band (rows) x propensity band (cols):\n" + matrix.to_string())
    pd.set_option("display.width", 200)
    print("\nCall priority tiers:\n" + tiers.round(3).to_string())
    print("\nTop 5 territories by expected switchers:\n" +
          t.head(5)[["territory", "prescribers", "tier1_prescribers", "expected_switchers",
                     "current_calls", "recommended_calls"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
