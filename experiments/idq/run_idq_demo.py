"""Run IDQ on the synthetic credit-portfolio dataset.

Loads experiments/idq/data/credit_portfolio.parquet, partitions by
`snapshot_month` (one partition per month), runs IDQ, and prints the
alert/signal summary so we can see drift detection in action.

Run:
    python experiments/idq/run_idq_demo.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from organon.idq.services.idq_executor import IDQ

DATA_DIR = Path(__file__).resolve().parent / "data"
PARQUET_PATH = DATA_DIR / "credit_portfolio.parquet"

PARTITION_COLUMN = "snapshot_month"
MONTHS = ["2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]


def _load() -> pd.DataFrame:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"{PARQUET_PATH} not found. Run generate_credit_data.py first."
        )
    df = pd.read_parquet(PARQUET_PATH)
    print(f"Loaded {len(df):,} rows from {PARQUET_PATH.name}")
    return df


def _build_partitions(months):
    # IDQ expects List[List[dict]] — outer = one entry per calculation,
    # inner = list of partition criteria AND'd together (one per calc here).
    return [[{"column_name": PARTITION_COLUMN, "column_values": [m]}] for m in months]


def _print_alerts(alerts_df: pd.DataFrame) -> None:
    if alerts_df is None or alerts_df.empty:
        print("\nNo alerts raised.")
        return
    print(f"\n=== Alerts ({len(alerts_df)}) ===")
    with pd.option_context("display.max_rows", 200, "display.max_colwidth", 80,
                            "display.width", 200):
        print(alerts_df.to_string(index=False))


def _print_signal_summary(signals_df: pd.DataFrame) -> None:
    if signals_df is None or signals_df.empty:
        print("\nNo signals raised.")
        return
    print(f"\n=== Signals ({len(signals_df)} total) ===")
    print("\nBy signal type:")
    print(signals_df["signal"].value_counts().to_string())
    print("\nBy column (top 15):")
    print(signals_df["data_entity_name"].value_counts().head(15).to_string())
    print("\nFull signal table:")
    with pd.option_context("display.max_rows", 200, "display.max_colwidth", 80,
                            "display.width", 200):
        print(signals_df.to_string(index=False))


def main() -> None:
    df = _load()
    print(f"Partitioning by `{PARTITION_COLUMN}` into {len(MONTHS)} monthly slices.")

    idq = IDQ()

    idq.set_calculation_settings(
        input_source_settings={
            "source": df,
            "name": "credit_portfolio",
        },
        partitions=_build_partitions(MONTHS),
    )

    idq.set_settings(
        # exclude id-style + partition columns from comparisons:
        # `customer_id` is high-cardinality and not a quality signal,
        # `snapshot_month` is constant within each partition by construction.
        excluded_column_names=["customer_id", "snapshot_month"],
        include_date_columns=False,
    )

    print("\nRunning IDQ.execute() ...")
    report = idq.execute()
    print("Done.")

    _print_alerts(report.alerts_df)
    _print_signal_summary(report.signals_df)

    # Persist to disk for follow-up exploration
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    if report.alerts_df is not None:
        report.alerts_df.to_csv(out_dir / "alerts.csv", index=False)
    if report.signals_df is not None:
        report.signals_df.to_csv(out_dir / "signals.csv", index=False)
    print(f"\nWrote alerts.csv and signals.csv under {out_dir}")


if __name__ == "__main__":
    main()
