"""
Clean the Our World in Data energy dataset for the dashboard.

Run:  python clean_data.py
Reads owid_energy.csv and writes owid_energy_clean.csv beside it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = "owid_energy.csv"
CLEAN_FILE = "owid_energy_clean.csv"

# Earliest year kept. Before 1965 only a handful of countries have
# energy figures, which makes yearly averages misleading.
FIRST_YEAR = 1965

# Former countries that no longer exist (kept, but labelled).
HISTORICAL = {
    "USSR", "Czechoslovakia", "East Germany", "West Germany",
    "Yugoslavia", "Serbia and Montenegro", "Netherlands Antilles",
}

# Real countries that OWID publishes without an ISO code.
COUNTRIES_WITHOUT_ISO = {"Kosovo"}

INCOME_GROUPS = {
    "High-income countries", "Upper-middle-income countries",
    "Lower-middle-income countries", "Low-income countries",
}


def classify(country: str, iso_code) -> str:
    """Label each row as a country, region, income group or historical."""
    if country in HISTORICAL:
        return "Historical country"
    if country in INCOME_GROUPS:
        return "Income group"
    if isinstance(iso_code, str) and len(iso_code) == 3:
        return "Country"
    if country in COUNTRIES_WITHOUT_ISO:
        return "Country"
    return "Region"


def clean_energy_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    report = [f"Raw data: {len(df):,} rows, {df.shape[1]} columns, "
              f"{df['country'].nunique()} countries/regions"]

    df = df.copy()

    # 1. Tidy text columns
    df["country"] = df["country"].astype("string").str.strip()
    df["iso_code"] = df["iso_code"].astype("string").str.strip().str.upper()
    # OWID aggregate codes such as OWID_WRL are not real country codes
    df.loc[df["iso_code"].str.startswith("OWID", na=False), "iso_code"] = pd.NA

    # 2. Numeric columns: force numbers, remove infinities
    num_cols = [c for c in df.columns if c not in ("country", "iso_code")]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

    # 3. Drop rows without a country or year, and duplicates
    before = len(df)
    df = df.dropna(subset=["country", "year"])
    df = df.drop_duplicates(subset=["country", "year"], keep="first")
    df["year"] = df["year"].astype(int)
    report.append(f"Removed {before - len(df)} rows with missing keys or duplicates")

    # 4. Drop duplicate regional aggregates from other sources
    #    e.g. "Europe (EI)" and "Europe (Ember)" duplicate "Europe"
    source_dupes = df["country"].str.contains(r"\((?:EI|Ember)\)", regex=True)
    report.append(
        f"Removed {source_dupes.sum():,} rows of source-specific regional "
        f"duplicates ({df.loc[source_dupes, 'country'].nunique()} entities, "
        f"e.g. 'Europe (EI)', 'Asia (Ember)')"
    )
    df = df[~source_dupes]

    # 5. Keep the modern period with reasonable coverage
    before = len(df)
    df = df[df["year"] >= FIRST_YEAR]
    report.append(f"Removed {before - len(df):,} rows before {FIRST_YEAR} "
                  f"(very sparse coverage)")

    # 6. Values that cannot be negative
    non_negative = [
        c for c in num_cols
        if c.endswith(("_twh", "_kwh", "population", "gdp"))
        and "annual_change" not in c and "net_imports" not in c
    ]
    neg = 0
    for c in non_negative:
        mask = df[c] < 0
        neg += int(mask.sum())
        df.loc[mask, c] = np.nan
    report.append(f"Set {neg} impossible negative values to missing")

    # 7. Share columns must lie between 0 and 100 %
    share_cols = [c for c in num_cols if c.endswith("_share_pct")
                  and "net_imports" not in c]
    bad = 0
    for c in share_cols:
        mask = (df[c] < 0) | (df[c] > 100.5)
        bad += int(mask.sum())
        df.loc[mask, c] = np.nan
    report.append(f"Set {bad} out-of-range percentage values to missing")

    # 8. Drop rows that have no energy data at all
    energy_cols = [c for c in num_cols
                   if c not in ("year", "population", "gdp")]
    empty = df[energy_cols].isna().all(axis=1)
    report.append(f"Removed {empty.sum():,} rows with no energy data at all")
    df = df[~empty]

    # 9. Label each entity
    df["entity_type"] = [
        classify(c, i) for c, i in zip(df["country"], df["iso_code"])
    ]

    # 10. Round for readability
    df[energy_cols] = df[energy_cols].round(3)

    # Tidy column order
    front = ["country", "iso_code", "entity_type", "year", "population", "gdp"]
    df = df[front + [c for c in df.columns if c not in front]]
    df = df.sort_values(["country", "year"]).reset_index(drop=True)

    counts = df.groupby("entity_type")["country"].nunique().to_dict()
    report.append(f"Clean data: {len(df):,} rows, years "
                  f"{df['year'].min()}–{df['year'].max()}, entities: {counts}")
    return df, report


def main():
    folder = Path(__file__).parent
    raw = pd.read_csv(folder / RAW_FILE, low_memory=False)
    clean, report = clean_energy_data(raw)
    clean.to_csv(folder / CLEAN_FILE, index=False)
    print("\n".join(report))
    print(f"\nSaved {CLEAN_FILE}")


if __name__ == "__main__":
    main()
