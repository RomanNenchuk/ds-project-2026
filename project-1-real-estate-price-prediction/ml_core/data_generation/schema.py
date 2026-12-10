"""
Defines the feature schema for the synthetic dataset: which columns exist,
their type (numerical/categorical/binary), and their sampling distribution.
This is the single source of truth used both by generate_data.py and by
the Streamlit UI (e.g. to know which columns are categorical for OHE,
or which are candidate features for training/analytics).
"""

from dataclasses import dataclass, field
from typing import Literal, Any
from ml_core.config import CITY_NAMES, PROPERTY_TYPES, CONDITIONS, SEASONS


FeatureKind = Literal["numerical", "categorical", "binary"]


@dataclass
class FeatureSpec:
    name: str
    kind: FeatureKind
    description: str = ""
    # for categorical: allowed values; for binary: implicit [0, 1]
    values: list | None = None


# NOTE: this list intentionally does NOT include engineered/leakage-risk
# columns like "price_per_sqft" computed from the row's own price.
FEATURE_SPECS: list[FeatureSpec] = [
    # --- Location ---
    FeatureSpec("city", "categorical", "City name", CITY_NAMES),
    FeatureSpec("state", "categorical", "US state code"),
    FeatureSpec("latitude", "numerical", "Latitude of property"),
    FeatureSpec("longitude", "numerical", "Longitude of property"),
    FeatureSpec("distance_to_city_center_km", "numerical", "Distance to city center, km"),
    FeatureSpec("distance_to_coast_km", "numerical", "Distance to nearest coast, km"),

    # --- Physical characteristics ---
    FeatureSpec("living_area_sqft", "numerical", "Interior living area, sqft"),
    FeatureSpec("lot_size_sqft", "numerical", "Lot size, sqft"),
    FeatureSpec("bedrooms", "numerical", "Number of bedrooms"),
    FeatureSpec("bathrooms", "numerical", "Number of full bathrooms"),
    FeatureSpec("half_bathrooms", "numerical", "Number of half bathrooms"),
    FeatureSpec("floors", "numerical", "Number of floors"),
    FeatureSpec("property_age_years", "numerical", "Age of the property, years"),
    FeatureSpec("year_renovated_ago", "numerical", "Years since last renovation (0 = never/new)"),
    FeatureSpec("garage_spaces", "numerical", "Number of garage spaces"),
    FeatureSpec("property_type", "categorical", "Type of property", PROPERTY_TYPES),
    FeatureSpec("condition", "categorical", "Overall property condition", CONDITIONS),

    # --- Amenities (binary) ---
    FeatureSpec("has_pool", "binary", "Has a swimming pool"),
    FeatureSpec("has_basement", "binary", "Has a basement"),
    FeatureSpec("has_garden", "binary", "Has a garden/yard"),
    FeatureSpec("has_fireplace", "binary", "Has a fireplace"),
    FeatureSpec("has_ac", "binary", "Has central air conditioning"),
    FeatureSpec("has_solar_panels", "binary", "Has solar panels"),
    FeatureSpec("has_smart_home", "binary", "Has smart-home features"),
    FeatureSpec("gated_community", "binary", "Located in a gated community"),

    # --- Neighborhood quality ---
    FeatureSpec("neighborhood_quality_score", "numerical", "Neighborhood quality, 0-100"),
    FeatureSpec("school_rating", "numerical", "School rating, 0-10"),
    FeatureSpec("safety_index", "numerical", "Safety index, 0-100"),
    FeatureSpec("walkability_score", "numerical", "Walkability score, 0-100"),
    FeatureSpec("crime_rate_per_1000", "numerical", "Crime rate per 1000 residents"),

    # --- Market / economic ---
    FeatureSpec("mortgage_rate_pct", "numerical", "Prevailing mortgage rate at listing, %"),
    FeatureSpec("days_on_market", "numerical", "Days the listing stayed on market"),
    FeatureSpec("hoa_fee_monthly", "numerical", "Monthly HOA fee, USD"),
    FeatureSpec("property_tax_rate_pct", "numerical", "Effective property tax rate, %"),
    FeatureSpec("unemployment_rate_region_pct", "numerical", "Regional unemployment rate, %"),
    FeatureSpec("population_density_per_km2", "numerical", "Population density, per km2"),
    FeatureSpec("local_price_index", "numerical", "Local housing price index (relative)"),
    FeatureSpec("season_listed", "categorical", "Season the property was listed", SEASONS),

    # --- Aggregated market context (city-level, NOT derived from this row's price) ---
    FeatureSpec("city_market_avg_ppsf", "numerical", "City-wide average price per sqft (market aggregate)"),
    FeatureSpec("city_tier", "numerical", "City tier (1=smaller market, 3=major metro)"),
]

NUMERICAL_FEATURES = [f.name for f in FEATURE_SPECS if f.kind == "numerical"]
CATEGORICAL_FEATURES = [f.name for f in FEATURE_SPECS if f.kind == "categorical"]
BINARY_FEATURES = [f.name for f in FEATURE_SPECS if f.kind == "binary"]

ALL_FEATURE_NAMES = [f.name for f in FEATURE_SPECS]
