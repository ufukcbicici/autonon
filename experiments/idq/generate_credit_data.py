"""Generate a synthetic credit-card portfolio dataset for IDQ experiments.

Produces 6 monthly snapshots (2025-10 .. 2026-03) of a credit-card portfolio.
Months 2025-10 and 2025-11 are the clean baseline. Drift is progressively
injected from 2025-12 onward so IDQ has interesting signals to detect:

  2025-10  baseline
  2025-11  baseline (slightly resampled customers)
  2025-12  mild nominal drift: more 'Self-employed' (seasonal hiring change)
  2026-01  numeric drift: utilization_ratio mean shifts up ~6pp
  2026-02  schema-ish drift: a brand-new channel value 'MobileApp' appears
  2026-03  severe drift: income shifts down, utilization spikes, delinquency
           rate roughly doubles, and avg_transaction_amount mean drops

Output: experiments/idq/data/credit_portfolio.parquet (and .csv for inspection)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent / "data"
ROWS_PER_MONTH = 1500
RNG_SEED = 20260427

MONTHS = ["2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]

EMPLOYMENT_BASELINE = {
    "Salaried": 0.62,
    "Self-employed": 0.18,
    "Retired": 0.12,
    "Student": 0.05,
    "Unemployed": 0.03,
}

CITY_SEGMENTS = ["Tier1_Metro", "Tier2_Urban", "Tier3_Town", "Rural"]
CITY_PROBS = [0.45, 0.30, 0.18, 0.07]

PRODUCT_TYPES = ["Standard", "Gold", "Platinum"]
PRODUCT_PROBS = [0.55, 0.30, 0.15]

MERCHANT_CATEGORIES = [
    "Grocery", "Fuel", "Restaurants", "Travel", "Apparel",
    "Electronics", "Healthcare", "Utilities", "Entertainment", "Other",
]
MERCHANT_PROBS_BASELINE = [0.22, 0.14, 0.13, 0.08, 0.10, 0.08, 0.07, 0.10, 0.05, 0.03]

CHANNELS_BASELINE = ["Branch", "Web", "CallCenter"]
CHANNEL_PROBS_BASELINE = [0.55, 0.35, 0.10]


def _employment_dist_for_month(month: str) -> dict:
    if month == "2025-12":
        # seasonal: more self-employed, fewer salaried (mild nominal drift)
        return {
            "Salaried": 0.55,
            "Self-employed": 0.26,
            "Retired": 0.12,
            "Student": 0.04,
            "Unemployed": 0.03,
        }
    return EMPLOYMENT_BASELINE


def _channel_choices_for_month(month: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if month == "2026-02":
        # new channel appears — purely in this month
        channels = CHANNELS_BASELINE + ["MobileApp"]
        probs = [0.40, 0.28, 0.07, 0.25]
        return rng.choice(channels, size=n, p=probs)
    return rng.choice(CHANNELS_BASELINE, size=n, p=CHANNEL_PROBS_BASELINE)


def _utilization_for_month(month: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if month == "2026-01":
        mean, sigma = 0.36, 0.18  # +~6pp vs baseline
    elif month == "2026-03":
        mean, sigma = 0.48, 0.22  # severe spike
    else:
        mean, sigma = 0.30, 0.17
    vals = rng.normal(mean, sigma, size=n)
    return np.clip(vals, 0.0, 1.0)


def _income_for_month(month: str, n: int, employment: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    base_mu = {
        "Salaried": 10.9, "Self-employed": 11.0, "Retired": 10.4,
        "Student": 9.6,   "Unemployed": 9.4,
    }
    base_sigma = 0.45
    mu = np.array([base_mu[e] for e in employment])
    if month == "2026-03":
        mu = mu - 0.20  # ~18% income compression (severe drift)
    return np.exp(rng.normal(mu, base_sigma)).round(2)


def _delinquency_rate_for_month(month: str) -> float:
    return {
        "2025-10": 0.045, "2025-11": 0.046, "2025-12": 0.050,
        "2026-01": 0.055, "2026-02": 0.058, "2026-03": 0.092,  # ~2x baseline
    }[month]


def _avg_txn_amount_mean_for_month(month: str) -> float:
    if month == "2026-03":
        return 38.0  # consumers cut discretionary spend in the severe-drift month
    return 52.0


def _generate_month(month: str, rng: np.random.Generator) -> pd.DataFrame:
    n = ROWS_PER_MONTH

    employment_dist = _employment_dist_for_month(month)
    employment = rng.choice(
        list(employment_dist.keys()),
        size=n,
        p=list(employment_dist.values()),
    )

    age = np.clip(rng.normal(42, 13, size=n).round().astype(int), 18, 85)
    income = _income_for_month(month, n, employment, rng)

    # credit_limit roughly tracks income but with noise + product effect
    product = rng.choice(PRODUCT_TYPES, size=n, p=PRODUCT_PROBS)
    product_mult = np.where(product == "Platinum", 6.0,
                    np.where(product == "Gold", 3.5, 2.0))
    credit_limit = (income * product_mult * rng.uniform(0.8, 1.2, size=n)).round(-2)
    credit_limit = np.clip(credit_limit, 1000, 250_000)

    utilization = _utilization_for_month(month, n, rng)

    num_txn = rng.poisson(lam=18 if month != "2026-03" else 13, size=n)
    avg_txn_amount = np.round(
        rng.gamma(shape=2.0, scale=_avg_txn_amount_mean_for_month(month) / 2.0, size=n),
        2,
    )

    days_since_last = np.clip(rng.exponential(scale=4.5, size=n).round().astype(int), 0, 60)

    delinquency_rate = _delinquency_rate_for_month(month)
    delinquency_flag = rng.binomial(1, delinquency_rate, size=n)

    merchant_top = rng.choice(MERCHANT_CATEGORIES, size=n, p=MERCHANT_PROBS_BASELINE)
    city_segment = rng.choice(CITY_SEGMENTS, size=n, p=CITY_PROBS)
    channel = _channel_choices_for_month(month, n, rng)

    customer_id = [f"C{month.replace('-', '')}_{i:05d}" for i in range(n)]

    return pd.DataFrame({
        "snapshot_month": month,
        "customer_id": customer_id,
        "age": age,
        "income": income,
        "credit_limit": credit_limit,
        "utilization_ratio": np.round(utilization, 4),
        "num_transactions_30d": num_txn,
        "avg_transaction_amount_30d": avg_txn_amount,
        "days_since_last_transaction": days_since_last,
        "merchant_category_top": merchant_top,
        "city_segment": city_segment,
        "product_type": product,
        "employment_status": employment,
        "channel": channel,
        "delinquency_flag": delinquency_flag.astype(int),
    })


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    frames = [_generate_month(m, rng) for m in MONTHS]
    df = pd.concat(frames, ignore_index=True)
    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = generate()

    parquet_path = OUTPUT_DIR / "credit_portfolio.parquet"
    csv_path = OUTPUT_DIR / "credit_portfolio.csv"
    try:
        df.to_parquet(parquet_path, index=False)
        print(f"Wrote {parquet_path}  ({len(df):,} rows)")
    except Exception as exc:  # pragma: no cover  -- parquet engine optional
        print(f"Parquet write skipped ({exc!r})")
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}  ({len(df):,} rows)")

    print("\nRows per snapshot_month:")
    print(df["snapshot_month"].value_counts().sort_index().to_string())

    print("\nutilization_ratio mean by month:")
    print(df.groupby("snapshot_month")["utilization_ratio"].mean().round(4).to_string())

    print("\ndelinquency_flag rate by month:")
    print(df.groupby("snapshot_month")["delinquency_flag"].mean().round(4).to_string())

    print("\nemployment_status share by month:")
    print(
        (df.groupby("snapshot_month")["employment_status"]
           .value_counts(normalize=True)
           .unstack(fill_value=0.0)
           .round(3))
        .to_string()
    )

    print("\nchannel share by month:")
    print(
        (df.groupby("snapshot_month")["channel"]
           .value_counts(normalize=True)
           .unstack(fill_value=0.0)
           .round(3))
        .to_string()
    )


if __name__ == "__main__":
    main()
