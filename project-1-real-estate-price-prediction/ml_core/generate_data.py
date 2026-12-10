"""
Generates a synthetic US residential real-estate dataset for the
Price Prediction POC.

Usage:
    python generate_data.py [--n 20000] [--out data/properties.csv] [--seed 42]
"""

import argparse
import numpy as np
import pandas as pd

from ml_core.config import (
    CITIES, CITY_NAMES, PROPERTY_TYPES, CONDITIONS, SEASONS,
    RANDOM_SEED, N_SAMPLES, DEFAULT_DATA_PATH,
)
from ml_core.data_generation.price_logic import generate_price


def sample_city_block(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample cities (with mild popularity skew) and derive city-level columns."""
    # Give bigger metros higher sampling weight
    weights = np.array([2.5 if CITIES[c]["tier"] == 3 else 1.5 if CITIES[c]["tier"] == 2 else 1.0
                         for c in CITY_NAMES])
    weights = weights / weights.sum()
    cities = rng.choice(CITY_NAMES, size=n, p=weights)

    state = [CITIES[c]["state"] for c in cities]
    base_lat = np.array([CITIES[c]["lat"] for c in cities])
    base_lon = np.array([CITIES[c]["lon"] for c in cities])
    tier = np.array([CITIES[c]["tier"] for c in cities])
    base_ppsf = np.array([CITIES[c]["base_ppsf"] for c in cities])

    # jitter lat/lon within the metro area (~ +-0.25 degrees)
    lat = base_lat + rng.normal(0, 0.12, size=n)
    lon = base_lon + rng.normal(0, 0.12, size=n)

    return pd.DataFrame({
        "city": cities,
        "state": state,
        "latitude": lat,
        "longitude": lon,
        "city_tier": tier,
        "_city_base_ppsf": base_ppsf,  # helper, dropped later
    })


def generate_dataset(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = sample_city_block(n, rng)

    # --- Physical characteristics ---
    df["living_area_sqft"] = np.clip(rng.normal(2000, 750, n), 400, 8000).round(0)
    df["lot_size_sqft"] = np.clip(rng.lognormal(mean=8.7, sigma=0.6, size=n), 1000, 200000).round(0)
    df["bedrooms"] = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.05, 0.15, 0.32, 0.30, 0.13, 0.05])
    df["bathrooms"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.40, 0.30, 0.15, 0.05])
    df["half_bathrooms"] = rng.choice([0, 1, 2], size=n, p=[0.6, 0.32, 0.08])
    df["floors"] = rng.choice([1, 2, 3], size=n, p=[0.45, 0.45, 0.10])
    df["property_age_years"] = np.clip(rng.exponential(20, n), 0, 120).round(0)
    reno_raw = rng.exponential(15, n)
    df["year_renovated_ago"] = np.minimum(reno_raw, df["property_age_years"]).round(0)
    df["garage_spaces"] = rng.choice([0, 1, 2, 3], size=n, p=[0.15, 0.30, 0.40, 0.15])
    df["property_type"] = rng.choice(PROPERTY_TYPES, size=n, p=[0.55, 0.25, 0.15, 0.05])
    df["condition"] = rng.choice(CONDITIONS, size=n, p=[0.05, 0.20, 0.40, 0.25, 0.10])

    # --- Amenities (binary), with mild dependence on property_type/age for realism ---
    df["has_pool"] = (rng.random(n) < np.where(df["property_type"] == "Single Family", 0.22, 0.05)).astype(int)
    df["has_basement"] = (rng.random(n) < 0.35).astype(int)
    df["has_garden"] = (rng.random(n) < np.where(df["property_type"] == "Condo", 0.05, 0.55)).astype(int)
    df["has_fireplace"] = (rng.random(n) < 0.30).astype(int)
    df["has_ac"] = (rng.random(n) < 0.78).astype(int)
    df["has_solar_panels"] = (rng.random(n) < 0.10).astype(int)
    df["has_smart_home"] = (rng.random(n) < 0.18).astype(int)
    df["gated_community"] = (rng.random(n) < 0.15).astype(int)

    # --- Neighborhood quality (with mild city-tier correlation) ---
    tier_boost = (df["city_tier"] - 1) * 5
    df["neighborhood_quality_score"] = np.clip(rng.normal(60 + tier_boost, 15, n), 5, 100).round(1)
    df["school_rating"] = np.clip(rng.normal(6 + 0.3 * (df["city_tier"] - 1), 1.8, n), 1, 10).round(1)
    df["safety_index"] = np.clip(rng.normal(65 + tier_boost * 0.5, 15, n), 5, 100).round(1)
    df["walkability_score"] = np.clip(rng.normal(50 + tier_boost, 20, n), 0, 100).round(1)
    df["crime_rate_per_1000"] = np.clip(rng.normal(30 - tier_boost * 0.3, 12, n), 1, 100).round(1)

    # --- Market / economic ---
    df["mortgage_rate_pct"] = np.clip(rng.normal(6.5, 1.0, n), 3.0, 10.0).round(2)
    df["days_on_market"] = np.clip(rng.exponential(35, n), 1, 365).round(0)
    df["hoa_fee_monthly"] = np.where(
        df["property_type"].isin(["Condo", "Townhouse"]),
        np.clip(rng.normal(280, 120, n), 0, 1200),
        np.clip(rng.normal(40, 60, n), 0, 500),
    ).round(0)
    df["property_tax_rate_pct"] = np.clip(rng.normal(1.1, 0.35, n), 0.2, 2.5).round(2)
    df["unemployment_rate_region_pct"] = np.clip(rng.normal(5.0, 1.5, n), 2.0, 12.0).round(2)
    df["population_density_per_km2"] = np.clip(
        rng.lognormal(mean=6.5 + 0.4 * (df["city_tier"] - 1), sigma=0.8, size=n), 50, 15000
    ).round(0)
    df["local_price_index"] = np.clip(rng.normal(1.0, 0.12, n), 0.6, 1.5).round(3)
    df["season_listed"] = rng.choice(SEASONS, size=n, p=[0.20, 0.30, 0.30, 0.20])

    # --- Distances (derived from lat/lon jitter, not from price) ---
    df["distance_to_city_center_km"] = np.clip(rng.exponential(8, n), 0.1, 60).round(2)
    df["distance_to_coast_km"] = np.clip(rng.exponential(40, n), 0.1, 500).round(2)

    # --- City-level market aggregate (constant per city, NOT derived from row price) ---
    df["city_market_avg_ppsf"] = df["_city_base_ppsf"].astype(float)
    df = df.drop(columns=["_city_base_ppsf"])

    # --- Target ---
    df["price"] = generate_price(df, rng)

    # --- Introduce some realistic missingness (for EDA / imputation demo) ---
    for col, frac in [
        ("school_rating", 0.03),
        ("hoa_fee_monthly", 0.05),
        ("walkability_score", 0.04),
        ("year_renovated_ago", 0.02),
        ("population_density_per_km2", 0.03),
    ]:
        mask = rng.random(n) < frac
        df.loc[mask, col] = np.nan

    # --- id column ---
    df.insert(0, "property_id", [f"P{100000+i}" for i in range(n)])

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic real estate dataset")
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    parser.add_argument("--out", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    print(f"Generating {args.n} synthetic properties (seed={args.seed})...")
    df = generate_dataset(args.n, args.seed)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Saved dataset to {args.out}")
    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("\nPrice stats:")
    print(df["price"].describe())
    print("\nMissing values per column (non-zero only):")
    miss = df.isna().sum()
    print(miss[miss > 0])


if __name__ == "__main__":
    main()
