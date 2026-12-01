"""
Generate a synthetic prescription-transaction dataset.

Therapeutic area: Type 2 diabetes. All brand names are fictional.
Target brand: Glucora (SGLT2 inhibitor).

Outputs (data/raw/):
    transactions.parquet   one row per prescription (~600K rows)
    prescribers.parquet    prescriber master (specialty, territory, rep calls)
    territories.parquet    territory -> region, lat/lon (for the Power BI map)
    _ground_truth.parquet  hidden archetype + latent switch flag (validation only,
                           never used as a model feature)

The generator plants four latent behaviour archetypes and a switching event in
the last 3 months, with enough noise that the clusters are not trivially separable.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_RAW, N_MONTHS, N_OBS_MONTHS, SEED, STUDY_START  # noqa: E402

N_PRESCRIBERS = 6000

PRODUCTS = pd.DataFrame(
    [
        # product,                 drug_class,               target, generic, price_per_pack
        ("Glucora",                "SGLT2 inhibitor",        1, 0, 38.0),
        ("Duvantra",               "SGLT2 inhibitor",        0, 0, 36.0),
        ("Incretix",               "GLP-1 receptor agonist", 0, 0, 75.0),
        ("Gliptova",               "DPP-4 inhibitor",        0, 0, 30.0),
        ("Sitagliptin (generic)",  "DPP-4 inhibitor",        0, 1, 9.0),
        ("Metformin (generic)",    "Biguanide",              0, 1, 2.0),
        ("Gliclazide (generic)",   "Sulfonylurea",           0, 1, 3.0),
    ],
    columns=["product", "drug_class", "is_target_brand", "is_generic", "price_per_pack"],
)
P_GLUCORA, P_DUVANTRA, P_INCRETIX, P_GLIPTOVA, P_SITA_GEN, P_METFORMIN, P_GLICLAZIDE = range(7)

# 12 UK regions x 2 sales territories. Region weight ~ population share.
REGIONS = [
    # region,                     weight, lat,    lon
    ("London",                    0.135, 51.507, -0.128),
    ("South East England",        0.137, 51.300, -0.800),
    ("South West England",        0.085, 50.900, -3.500),
    ("East of England",           0.094, 52.200,  0.500),
    ("West Midlands",             0.088, 52.480, -2.000),
    ("East Midlands",             0.073, 52.830, -1.000),
    ("Yorkshire and the Humber",  0.082, 53.800, -1.300),
    ("North West England",        0.110, 53.800, -2.600),
    ("North East England",        0.040, 54.900, -1.600),
    ("Scotland",                  0.081, 56.500, -4.200),
    ("Wales",                     0.047, 52.300, -3.700),
    ("Northern Ireland",          0.028, 54.600, -6.700),
]

SPECIALTIES = ["General Practice", "Endocrinology", "Internal Medicine", "Cardiology", "Nephrology"]

# Archetype -> parameters. Means of Beta distributions unless stated.
#   A early adopters, B mainstream high-volume, C price/generic-sensitive, D low-volume occasional
ARCHETYPES = {
    "A": dict(weight=0.15, log_rate=4.45, premium=0.55, glp1_within=0.35, loyalty=0.45,
              dpp4_within=0.40, generic_pref=0.30, new_rx=0.35, p_active=0.97, p_keep=0.90,
              specialist=0.45, days_84=0.20, switch_logit=1.6),
    "B": dict(weight=0.30, log_rate=4.85, premium=0.35, glp1_within=0.20, loyalty=0.60,
              dpp4_within=0.40, generic_pref=0.35, new_rx=0.14, p_active=0.98, p_keep=0.85,
              specialist=0.25, days_84=0.45, switch_logit=0.0),
    "C": dict(weight=0.35, log_rate=4.25, premium=0.14, glp1_within=0.15, loyalty=0.35,
              dpp4_within=0.30, generic_pref=0.80, new_rx=0.20, p_active=0.96, p_keep=0.80,
              specialist=0.12, days_84=0.55, switch_logit=-0.7),
    "D": dict(weight=0.20, log_rate=2.90, premium=0.25, glp1_within=0.20, loyalty=0.45,
              dpp4_within=0.30, generic_pref=0.50, new_rx=0.25, p_active=0.60, p_keep=0.50,
              specialist=0.10, days_84=0.30, switch_logit=-0.5),
}


def beta_mean(rng, mean, size, concentration=12.0):
    """Beta draw parameterised by its mean."""
    mean = np.clip(mean, 0.02, 0.98)
    return rng.beta(mean * concentration, (1 - mean) * concentration, size=size)


def build_territories() -> pd.DataFrame:
    rows = []
    for i, (region, w, lat, lon) in enumerate(REGIONS):
        for j, (suffix, dlat, dlon) in enumerate([("North", 0.25, 0.0), ("South", -0.25, 0.0)]):
            rows.append(dict(
                territory_id=f"T{i * 2 + j + 1:02d}",
                territory=f"{region} {suffix}",
                region=region,
                country="United Kingdom",
                latitude=lat + dlat,
                longitude=lon + dlon,
                weight=w / 2,
            ))
    return pd.DataFrame(rows)


def build_prescribers(rng, territories):
    n = N_PRESCRIBERS
    names = list(ARCHETYPES)
    arche = rng.choice(names, size=n, p=[ARCHETYPES[a]["weight"] for a in names])
    par = {k: np.array([ARCHETYPES[a][k] for a in arche]) for k in ARCHETYPES["A"]}

    specialist = rng.random(n) < par["specialist"]
    specialty = np.where(
        specialist,
        rng.choice(SPECIALTIES[1:], size=n, p=[0.45, 0.30, 0.15, 0.10]),
        "General Practice",
    )
    setting = np.where(
        specialist,
        rng.choice(["Hospital", "Group practice"], size=n, p=[0.75, 0.25]),
        rng.choice(["Group practice", "Single-handed practice"], size=n, p=[0.8, 0.2]),
    )
    terr_idx = rng.choice(len(territories), size=n, p=territories["weight"] / territories["weight"].sum())

    annual_rate = np.exp(rng.normal(par["log_rate"], 0.55))
    # Reps call higher writers more often (a realistic confounder).
    rep_calls = rng.poisson(np.exp(0.3 + 0.35 * np.log(annual_rate)) * rng.uniform(0.5, 1.5, n))

    p = pd.DataFrame(dict(
        prescriber_id=[f"PR{i:05d}" for i in range(1, n + 1)],
        specialty=specialty,
        practice_setting=setting,
        territory_id=territories["territory_id"].to_numpy()[terr_idx],
        years_in_practice=rng.integers(2, 40, size=n),
        rep_calls_12m=rep_calls,
    ))

    latent = dict(
        archetype=arche,
        annual_rate=annual_rate,
        premium=beta_mean(rng, par["premium"], n),
        glp1_within=beta_mean(rng, par["glp1_within"], n),
        loyalty=beta_mean(rng, par["loyalty"], n, concentration=6.0),
        dpp4_within=beta_mean(rng, par["dpp4_within"], n),
        generic_pref=beta_mean(rng, par["generic_pref"], n),
        new_rx=beta_mean(rng, par["new_rx"], n, concentration=20.0),
        p_active=par["p_active"],
        p_keep=par["p_keep"],
        days_84=beta_mean(rng, par["days_84"], n),
        scripts_per_patient=rng.uniform(2.0, 7.0, n) * (1 - 0.8 * par["new_rx"]),
        specialist=specialist.astype(int),
    )

    # Latent switching propensity: early adopters, specialists, premium-class users,
    # those with room to grow, and reps' attention all raise it.
    z = (-1.9 + par["switch_logit"] + 0.6 * latent["specialist"]
         + 2.0 * (latent["premium"] - 0.3) - 1.2 * (latent["loyalty"] - 0.45)
         + 0.25 * (np.log1p(rep_calls) - 2.0) + rng.normal(0, 0.7, n))
    latent["will_switch"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    # Small random drift for everyone else (some drift away from the brand).
    latent["drift"] = rng.normal(0, 0.04, n)
    return p, latent


def product_probabilities(rng, latent):
    """Per-prescriber, per-month product probability tensor, shape (n, months, 7)."""
    n = len(latent["premium"])
    m = np.arange(N_MONTHS)
    t = m / (N_MONTHS - 1)

    switch = latent["will_switch"][:, None]
    # Switchers show a weak early signal in months 7-9, then the full shift in 10-12.
    ramp = np.where(m >= N_OBS_MONTHS, 1.0, np.where(m >= N_OBS_MONTHS - 3, 0.2, 0.0))[None, :]
    jump = rng.uniform(0.35, 0.75, n)[:, None]

    loyalty0 = latent["loyalty"][:, None]
    loyalty = loyalty0 + latent["drift"][:, None] * t[None, :]
    loyalty = loyalty + switch * ramp * jump * (1 - loyalty0)
    loyalty = np.clip(loyalty, 0.01, 0.99)

    premium = latent["premium"][:, None] * (1 + switch * ramp * 0.35) + 0.02 * t[None, :]
    premium = np.clip(premium, 0.02, 0.95)

    glp1 = latent["glp1_within"][:, None]
    dpp4 = latent["dpp4_within"][:, None]
    gen = latent["generic_pref"][:, None]

    sglt2 = premium * (1 - glp1)
    non_premium = 1 - premium
    probs = np.zeros((n, N_MONTHS, 7))
    probs[..., P_GLUCORA] = sglt2 * loyalty
    probs[..., P_DUVANTRA] = sglt2 * (1 - loyalty)
    probs[..., P_INCRETIX] = premium * glp1
    probs[..., P_GLIPTOVA] = non_premium * dpp4 * (1 - gen)
    probs[..., P_SITA_GEN] = non_premium * dpp4 * gen
    probs[..., P_METFORMIN] = non_premium * (1 - dpp4) * 0.7
    probs[..., P_GLICLAZIDE] = non_premium * (1 - dpp4) * 0.3

    # Product breadth: each prescriber only uses a subset of products.
    keep = rng.random((n, 7)) < latent["p_keep"][:, None]
    keep[:, P_METFORMIN] = True                       # everyone writes metformin
    keep[latent["will_switch"] == 1, P_GLUCORA] = True  # switchers need Glucora available
    probs = probs * keep[:, None, :]
    probs = probs / probs.sum(axis=2, keepdims=True)
    return probs


def build_transactions(rng, prescribers, latent):
    n = len(prescribers)
    m = np.arange(N_MONTHS)
    season = 1 + 0.08 * np.cos(2 * np.pi * m / 12)  # winter peak
    active = rng.random((n, N_MONTHS)) < latent["p_active"][:, None]
    lam = latent["annual_rate"][:, None] / 12 * season[None, :] * active
    counts = rng.poisson(lam)

    probs = product_probabilities(rng, latent)

    p_idx = np.repeat(np.repeat(np.arange(n), N_MONTHS), counts.ravel())
    m_idx = np.repeat(np.tile(m, n), counts.ravel())
    n_rows = len(p_idx)

    # Vectorised categorical draw: one uniform per row against the row's CDF.
    cdf = np.cumsum(probs[p_idx, m_idx], axis=1)
    u = rng.random(n_rows)[:, None]
    prod_idx = np.minimum((u > cdf).sum(axis=1), 6)

    month_start = pd.Timestamp(STUDY_START) + pd.DateOffset(months=0)
    month_starts = pd.date_range(month_start, periods=N_MONTHS, freq="MS")
    days_in_month = month_starts.days_in_month.to_numpy()
    day = (rng.random(n_rows) * days_in_month[m_idx]).astype(int)
    rx_date = month_starts.to_numpy()[m_idx] + day.astype("timedelta64[D]")

    # Patients: pool size per prescriber ~ annual volume / scripts per patient.
    pool = np.maximum(1, np.round(latent["annual_rate"] / latent["scripts_per_patient"])).astype(int)
    patient_num = (rng.random(n_rows) * pool[p_idx]).astype(int) + 1
    pid = prescribers["prescriber_id"].to_numpy()

    days_84 = latent["days_84"][p_idx]
    u2 = rng.random(n_rows)
    days_supply = np.where(u2 < days_84, 84, np.where(u2 < days_84 + 0.15, 56, 28))
    packs = days_supply // 28
    is_new = rng.random(n_rows) < latent["new_rx"][p_idx]

    price = PRODUCTS["price_per_pack"].to_numpy()[prod_idx]
    tx = pd.DataFrame(dict(
        transaction_id=np.arange(1, n_rows + 1),
        rx_date=rx_date,
        prescriber_id=pid[p_idx],
        patient_id=pd.Series(pid[p_idx]).str.cat(pd.Series(patient_num).astype(str), sep="-P").to_numpy(),
        product=PRODUCTS["product"].to_numpy()[prod_idx],
        drug_class=PRODUCTS["drug_class"].to_numpy()[prod_idx],
        is_target_brand=PRODUCTS["is_target_brand"].to_numpy()[prod_idx],
        is_generic=PRODUCTS["is_generic"].to_numpy()[prod_idx],
        rx_type=np.where(is_new, "NEW", "REFILL"),
        days_supply=days_supply,
        packs=packs,
        net_sales_gbp=np.round(price * packs * rng.uniform(0.95, 1.05, n_rows), 2),
    ))
    tx = tx.sort_values(["rx_date", "prescriber_id"]).reset_index(drop=True)
    tx["transaction_id"] = np.arange(1, len(tx) + 1)
    return tx


def main():
    rng = np.random.default_rng(SEED)
    territories = build_territories()
    prescribers, latent = build_prescribers(rng, territories)
    tx = build_transactions(rng, prescribers, latent)

    territories.drop(columns="weight").to_parquet(DATA_RAW / "territories.parquet", index=False)
    prescribers.to_parquet(DATA_RAW / "prescribers.parquet", index=False)
    tx.to_parquet(DATA_RAW / "transactions.parquet", index=False)
    pd.DataFrame(dict(
        prescriber_id=prescribers["prescriber_id"],
        archetype=latent["archetype"],
        will_switch=latent["will_switch"],
    )).to_parquet(DATA_RAW / "_ground_truth.parquet", index=False)

    print(f"transactions: {len(tx):,} rows | prescribers: {len(prescribers):,} | "
          f"territories: {len(territories)}")
    print(f"date range: {tx['rx_date'].min().date()} to {tx['rx_date'].max().date()}")
    print("product mix:\n" + tx["product"].value_counts(normalize=True).round(3).to_string())
    print(f"latent switchers: {latent['will_switch'].mean():.1%}")


if __name__ == "__main__":
    main()
