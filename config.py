"""
Central configuration for Air Seva — Verified locations, CPCB standards, feature schemas & paths.
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
DATABASE_PATH = os.environ.get("AIRSEVA_DATABASE_PATH") or os.path.join(BASE_DIR, "database", "airseva.db")


def _autoload_dotenv() -> None:
    """Safely load .env values into os.environ without printing or logging secrets."""
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                val = v.strip().strip('"').strip("'")
                if k.strip() and val:
                    os.environ.setdefault(k.strip(), val)
    except Exception:
        pass


_autoload_dotenv()


def get_active_champion_version() -> str:
    reg_path = os.path.join(ARTIFACTS_DIR, "champion_registry.json")
    if os.path.exists(reg_path):
        try:
            with open(reg_path, "r", encoding="utf-8") as fh:
                reg = json.load(fh)
            if reg.get("active_champion") == "v3":
                return "airseva-v3.0"
        except Exception:
            pass
    return "airseva-v2.0"


PROJECT_NAME = "Air Seva"
PROJECT_TAGLINE = "Predict the Air. Plan Your Day. Protect Your Health."
MODEL_VERSION = get_active_champion_version()

# Chronological anti-leakage boundary dates (verified globally across all cities)
TRAIN_END_FEATURE_DATE = "2018-12-30"
VAL_START_DATE = "2019-01-01"
VAL_END_FEATURE_DATE = "2019-09-29"
TEST_START_DATE = "2019-10-01"

# Official CPCB National AQI breakpoints: (BP_lo, BP_hi, I_lo, I_hi)
CPCB_BREAKPOINTS = {
    "PM2.5": [  # ug/m3 (24h avg)
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 51, 100),
        (60.0, 90.0, 101, 200),
        (90.0, 120.0, 201, 300),
        (120.0, 250.0, 301, 400),
        (250.0, 380.0, 401, 500),
    ],
    "PM10": [  # ug/m3 (24h avg)
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 250.0, 101, 200),
        (250.0, 350.0, 201, 300),
        (350.0, 430.0, 301, 400),
        (430.0, 600.0, 401, 500),
    ],
    "NO2": [  # ug/m3 (24h avg)
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 180.0, 101, 200),
        (180.0, 280.0, 201, 300),
        (280.0, 400.0, 301, 400),
        (400.0, 800.0, 401, 500),
    ],
    "SO2": [  # ug/m3 (24h avg)
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 380.0, 101, 200),
        (380.0, 800.0, 201, 300),
        (800.0, 1600.0, 301, 400),
        (1600.0, 2620.0, 401, 500),
    ],
    "CO": [  # mg/m3 (8h avg / daily CPCB)
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 50.0, 401, 500),
    ],
    "O3": [  # ug/m3 (8h avg / daily CPCB)
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 168.0, 101, 200),
        (168.0, 208.0, 201, 300),
        (208.0, 748.0, 301, 400),
        (748.0, 1000.0, 401, 500),
    ],
    "NH3": [  # ug/m3 (24h avg)
        (0.0, 200.0, 0, 50),
        (200.0, 400.0, 51, 100),
        (400.0, 800.0, 101, 200),
        (800.0, 1200.0, 201, 300),
        (1200.0, 1800.0, 301, 400),
        (1800.0, 2400.0, 401, 500),
    ],
}

# Verified coordinates for the 26 historical CPCB cities + candidate expansion stations (e.g. Vijayawada)
CITY_COORDS = {
    "Ahmedabad": {"lat": 23.0258, "lon": 72.5873, "state": "Gujarat", "in_city_day": True},
    "Aizawl": {"lat": 23.7289, "lon": 92.7179, "state": "Mizoram", "in_city_day": True},
    "Amaravati": {"lat": 16.5140, "lon": 80.5160, "state": "Andhra Pradesh", "in_city_day": True},
    "Amritsar": {"lat": 31.6223, "lon": 74.8753, "state": "Punjab", "in_city_day": True},
    "Bengaluru": {"lat": 12.9719, "lon": 77.5937, "state": "Karnataka", "in_city_day": True},
    "Bhopal": {"lat": 23.2547, "lon": 77.4029, "state": "Madhya Pradesh", "in_city_day": True},
    "Brajrajnagar": {"lat": 21.8167, "lon": 83.9167, "state": "Odisha", "in_city_day": True},
    "Chandigarh": {"lat": 30.7363, "lon": 76.7884, "state": "Chandigarh", "in_city_day": True},
    "Chennai": {"lat": 13.0878, "lon": 80.2785, "state": "Tamil Nadu", "in_city_day": True},
    "Coimbatore": {"lat": 11.0055, "lon": 76.9661, "state": "Tamil Nadu", "in_city_day": True},
    "Delhi": {"lat": 28.6519, "lon": 77.2315, "state": "Delhi", "in_city_day": True},
    "Ernakulam": {"lat": 9.9671, "lon": 76.2904, "state": "Kerala", "in_city_day": True},
    "Gurugram": {"lat": 28.4601, "lon": 77.0263, "state": "Haryana", "in_city_day": True},
    "Guwahati": {"lat": 26.1844, "lon": 91.7458, "state": "Assam", "in_city_day": True},
    "Hyderabad": {"lat": 17.3840, "lon": 78.4564, "state": "Telangana", "in_city_day": True},
    "Jaipur": {"lat": 26.9196, "lon": 75.7878, "state": "Rajasthan", "in_city_day": True},
    "Jorapokhar": {"lat": 22.4114, "lon": 85.7650, "state": "Jharkhand", "in_city_day": True},
    "Kochi": {"lat": 9.9399, "lon": 76.2602, "state": "Kerala", "in_city_day": True},
    "Kolkata": {"lat": 22.5626, "lon": 88.3630, "state": "West Bengal", "in_city_day": True},
    "Lucknow": {"lat": 26.8393, "lon": 80.9231, "state": "Uttar Pradesh", "in_city_day": True},
    "Mumbai": {"lat": 19.0728, "lon": 72.8826, "state": "Maharashtra", "in_city_day": True},
    "Patna": {"lat": 25.5941, "lon": 85.1356, "state": "Bihar", "in_city_day": True},
    "Shillong": {"lat": 25.5689, "lon": 91.8831, "state": "Meghalaya", "in_city_day": True},
    "Talcher": {"lat": 20.9493, "lon": 85.2335, "state": "Odisha", "in_city_day": True},
    "Thiruvananthapuram": {"lat": 8.4855, "lon": 76.9492, "state": "Kerala", "in_city_day": True},
    "Visakhapatnam": {"lat": 17.6801, "lon": 83.2016, "state": "Andhra Pradesh", "in_city_day": True},
    # Expansion station in stations.csv — trained & evaluated in V3 via XKDR 2023-2026 ground archive:
    "Vijayawada": {"lat": 16.5062, "lon": 80.6480, "state": "Andhra Pradesh", "in_city_day": False, "xkdr_supported": True},
}

# Strictly aligned daily pollutant + temporal feature definitions shared across training AND inference
# (Note: NO / NOx / NH3 excluded from core cross-source live schema unless truly observed to avoid fabricated defaults!)
CORE_DAILY_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]

POLLUTANT_FEATURE_COLS = [
    "AQI", "AQI_lag_1", "AQI_lag_2", "AQI_lag_3", "AQI_lag_7",
    "PM2.5", "PM25_lag_1", "PM25_lag_2", "PM25_lag_7",
    "PM10", "NO2", "CO", "SO2", "O3",
    "PM_Ratio", "Combustion_Proxy",
    "AQI_roll_3D", "AQI_roll_7D", "PM25_roll_3D", "PM25_roll_7D",
    "Month_Sin", "Month_Cos", "DayOfWeek_Sin", "DayOfWeek_Cos", "IsWeekend",
]

WEATHER_FEATURE_COLS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
    "precipitation_sum", "rain_sum", "wind_speed_10m_max", "wind_speed_10m_mean",
    "wind_gusts_10m_max", "shortwave_radiation_sum",
    "temp_diurnal_range", "dewpoint_depression", "wind_dir_sin", "wind_dir_cos",
    "pressure_diff_1d", "wind_diff_1d", "temp_diff_1d", "rain_3d_sum", "wind_3d_mean",
]

CANDIDATE_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.55, 0.60]

DEFAULT_CACHE_TTL_SECONDS = 900.0
DEFAULT_MAX_OBSERVATION_AGE_HOURS = 36.0
