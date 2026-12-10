"""
Global configuration and constants for the Real Estate Price Prediction POC.
"""

import numpy as np

RANDOM_SEED = 42

N_SAMPLES = 20000

# --- Cities -----------------------------------------------------------
# Each city has a base price level (per sqft, roughly) and a market
# multiplier used both in generation and later for aggregation demos.
CITIES = {
    "New York":      {"state": "NY", "base_ppsf": 650, "lat": 40.7128, "lon": -74.0060, "tier": 3},
    "Los Angeles":   {"state": "CA", "base_ppsf": 520, "lat": 34.0522, "lon": -118.2437, "tier": 3},
    "San Francisco": {"state": "CA", "base_ppsf": 780, "lat": 37.7749, "lon": -122.4194, "tier": 3},
    "Chicago":       {"state": "IL", "base_ppsf": 260, "lat": 41.8781, "lon": -87.6298, "tier": 2},
    "Houston":       {"state": "TX", "base_ppsf": 180, "lat": 29.7604, "lon": -95.3698, "tier": 1},
    "Phoenix":       {"state": "AZ", "base_ppsf": 240, "lat": 33.4484, "lon": -112.0740, "tier": 1},
    "Philadelphia":  {"state": "PA", "base_ppsf": 220, "lat": 39.9526, "lon": -75.1652, "tier": 1},
    "San Antonio":   {"state": "TX", "base_ppsf": 165, "lat": 29.4241, "lon": -98.4936, "tier": 1},
    "San Diego":     {"state": "CA", "base_ppsf": 610, "lat": 32.7157, "lon": -117.1611, "tier": 3},
    "Dallas":        {"state": "TX", "base_ppsf": 210, "lat": 32.7767, "lon": -96.7970, "tier": 1},
    "Austin":        {"state": "TX", "base_ppsf": 330, "lat": 30.2672, "lon": -97.7431, "tier": 2},
    "Seattle":       {"state": "WA", "base_ppsf": 480, "lat": 47.6062, "lon": -122.3321, "tier": 3},
    "Denver":        {"state": "CO", "base_ppsf": 350, "lat": 39.7392, "lon": -104.9903, "tier": 2},
    "Boston":        {"state": "MA", "base_ppsf": 560, "lat": 42.3601, "lon": -71.0589, "tier": 3},
    "Miami":         {"state": "FL", "base_ppsf": 400, "lat": 25.7617, "lon": -80.1918, "tier": 2},
    "Atlanta":       {"state": "GA", "base_ppsf": 230, "lat": 33.7490, "lon": -84.3880, "tier": 1},
    "Portland":      {"state": "OR", "base_ppsf": 340, "lat": 45.5152, "lon": -122.6784, "tier": 2},
    "Nashville":      {"state": "TN", "base_ppsf": 270, "lat": 36.1627, "lon": -86.7816, "tier": 2},
    "Columbus":      {"state": "OH", "base_ppsf": 175, "lat": 39.9612, "lon": -82.9988, "tier": 1},
    "Charlotte":     {"state": "NC", "base_ppsf": 220, "lat": 35.2271, "lon": -80.8431, "tier": 1},
}

CITY_NAMES = list(CITIES.keys())

PROPERTY_TYPES = ["Single Family", "Condo", "Townhouse", "Multi-Family"]
PROPERTY_TYPE_MULTIPLIER = {
    "Single Family": 1.00,
    "Condo": 0.85,
    "Townhouse": 0.92,
    "Multi-Family": 1.15,
}

CONDITIONS = ["Poor", "Fair", "Good", "Very Good", "Excellent"]
CONDITION_MULTIPLIER = {
    "Poor": 0.72,
    "Fair": 0.85,
    "Good": 1.00,
    "Very Good": 1.12,
    "Excellent": 1.25,
}

SEASONS = ["Winter", "Spring", "Summer", "Fall"]
SEASON_MULTIPLIER = {
    "Winter": 0.97,
    "Spring": 1.03,
    "Summer": 1.02,
    "Fall": 0.99,
}

# Target column name kept in one place so every module agrees
TARGET_COLUMN = "price"

DEFAULT_MODEL_DIR = "models"
DEFAULT_DATA_PATH = "data/properties.csv"
