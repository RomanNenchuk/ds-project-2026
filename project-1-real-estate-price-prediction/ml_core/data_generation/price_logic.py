"""
Synthetic price-generation logic.

Design goals:
- Nonlinear relationships (log/sqrt terms, diminishing returns)
- Feature interactions (e.g. school_rating * neighborhood_quality)
- City-level effects (base price per sqft, market multiplier)
- Random noise (multiplicative, so variance scales with price)
- NO target leakage: nothing here is computed FROM the final price.
  city_market_avg_ppsf is a city-level constant, not derived from this row.
"""

import numpy as np
from ml_core.config import (
    CITIES, PROPERTY_TYPE_MULTIPLIER, CONDITION_MULTIPLIER, SEASON_MULTIPLIER,
)


def age_depreciation_factor(age_years: np.ndarray) -> np.ndarray:
    """Diminishing depreciation: fast early, flattens out (nonlinear)."""
    return 1.0 - 0.35 * (1 - np.exp(-age_years / 25.0))


def renovation_bonus(years_since_reno: np.ndarray, age_years: np.ndarray) -> np.ndarray:
    """Recent renovation partially restores value; irrelevant if never renovated (== age)."""
    was_renovated = years_since_reno < age_years
    recency_bonus = np.clip(1 - years_since_reno / 20.0, 0, 1) * 0.15
    return 1.0 + np.where(was_renovated, recency_bonus, 0.0)


def quality_multiplier(neighborhood_quality, school_rating, safety_index) -> np.ndarray:
    """
    Interaction term: a great school in a great neighborhood is worth more
    than the sum of the parts (superlinear interaction), safety adds a
    smaller independent effect.
    """
    nq = neighborhood_quality / 100.0
    sch = school_rating / 10.0
    saf = safety_index / 100.0

    interaction = 0.5 * nq + 0.35 * sch + 0.55 * (nq * sch)  # interaction term
    return 0.75 + 0.5 * interaction + 0.15 * saf


def amenities_bonus_usd(row_amenities: dict, living_area_sqft: np.ndarray) -> np.ndarray:
    """Flat + area-scaled bonuses for amenities, in USD."""
    bonus = np.zeros_like(living_area_sqft, dtype=float)
    bonus += row_amenities["has_pool"] * (15000 + 5 * living_area_sqft)
    bonus += row_amenities["has_basement"] * 12000
    bonus += row_amenities["has_garden"] * 6000
    bonus += row_amenities["has_fireplace"] * 3500
    bonus += row_amenities["has_ac"] * 4000
    bonus += row_amenities["has_solar_panels"] * 9000
    bonus += row_amenities["has_smart_home"] * 5000
    bonus += row_amenities["gated_community"] * 7000
    return bonus


def lot_size_effect(lot_size_sqft: np.ndarray) -> np.ndarray:
    """Nonlinear (log) diminishing-returns effect of lot size."""
    return 8.0 * np.log1p(lot_size_sqft)


def market_condition_effect(mortgage_rate_pct: np.ndarray, unemployment_pct: np.ndarray,
                              local_price_index: np.ndarray) -> np.ndarray:
    """Higher mortgage rates and unemployment suppress prices; local index scales them."""
    rate_effect = 1.0 - 0.04 * (mortgage_rate_pct - 5.0)
    unemployment_effect = 1.0 - 0.015 * (unemployment_pct - 5.0)
    return rate_effect * unemployment_effect * local_price_index


def generate_price(df, rng: np.random.Generator) -> np.ndarray:
    """
    Compute the target `price` column for a dataframe of generated features.
    df must already contain all raw feature columns (city, living_area_sqft, etc.)
    """
    n = len(df)
    city_base_ppsf = df["city"].map(lambda c: CITIES[c]["base_ppsf"]).values
    city_tier = df["city_tier"].values

    # 1. Base price from living area * city base price-per-sqft (nonlinear via sqrt scaling)
    base_price = city_base_ppsf * (df["living_area_sqft"].values ** 0.97)

    # 2. Multiplicative effects
    age_factor = age_depreciation_factor(df["property_age_years"].values)
    reno_factor = renovation_bonus(df["year_renovated_ago"].values, df["property_age_years"].values)
    qual_factor = quality_multiplier(
        df["neighborhood_quality_score"].values,
        df["school_rating"].values,
        df["safety_index"].values,
    )
    type_factor = df["property_type"].map(PROPERTY_TYPE_MULTIPLIER).values
    cond_factor = df["condition"].map(CONDITION_MULTIPLIER).values
    season_factor = df["season_listed"].map(SEASON_MULTIPLIER).values
    market_factor = market_condition_effect(
        df["mortgage_rate_pct"].values,
        df["unemployment_rate_region_pct"].values,
        df["local_price_index"].values,
    )
    tier_factor = 1.0 + 0.08 * (city_tier - 1)  # bigger metros scale up slightly beyond ppsf

    price = (
        base_price
        * age_factor
        * reno_factor
        * qual_factor
        * type_factor
        * cond_factor
        * season_factor
        * market_factor
        * tier_factor
    )

    # 3. Additive effects (nonlinear lot size + amenities)
    price = price + lot_size_effect(df["lot_size_sqft"].values)
    price = price + amenities_bonus_usd(
        {
            "has_pool": df["has_pool"].values,
            "has_basement": df["has_basement"].values,
            "has_garden": df["has_garden"].values,
            "has_fireplace": df["has_fireplace"].values,
            "has_ac": df["has_ac"].values,
            "has_solar_panels": df["has_solar_panels"].values,
            "has_smart_home": df["has_smart_home"].values,
            "gated_community": df["gated_community"].values,
        },
        df["living_area_sqft"].values,
    )

    # 4. Bedrooms/bathrooms marginal contribution (diminishing, nonlinear)
    price = price + 4000 * np.sqrt(df["bedrooms"].values) * 1000 / 1000  # kept simple & explicit
    price = price + 6000 * np.sqrt(df["bathrooms"].values + 0.5 * df["half_bathrooms"].values)

    # 5. HOA / property tax act as a small drag on price (buyers discount for carrying costs)
    price = price - df["hoa_fee_monthly"].values * 12 * 2.0
    price = price - price * (df["property_tax_rate_pct"].values / 100.0) * 0.5

    # 6. Days on market: properties that sit too long get a small negative signal
    #    (NOTE: this is a realistic proxy, not leakage — it's known before sale price is set)
    dom_effect = -0.0008 * np.clip(df["days_on_market"].values - 30, 0, None)
    price = price * (1 + dom_effect)

    # 7. Multiplicative random noise (variance scales with price) + small additive noise
    mult_noise = rng.normal(loc=1.0, scale=0.08, size=n)
    add_noise = rng.normal(loc=0.0, scale=3000, size=n)
    price = price * mult_noise + add_noise

    # Floor to avoid unrealistic non-positive prices
    price = np.clip(price, 30000, None)

    return np.round(price, 2)
