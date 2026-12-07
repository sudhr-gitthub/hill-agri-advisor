"""Central configuration for HillAgri Advisor."""

from pathlib import Path

SEED: int = 42

# Project paths
ROOT_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
NASA_POWER_DIR: Path = RAW_DATA_DIR / "nasa_power"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
KNOWLEDGE_DIR: Path = DATA_DIR / "knowledge"

SRC_DIR: Path = ROOT_DIR / "src"
APP_DIR: Path = ROOT_DIR / "app"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TESTS_DIR: Path = ROOT_DIR / "tests"
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
DOCS_DIR: Path = ROOT_DIR / "docs"
DAILY_LOGS_DIR: Path = DOCS_DIR / "daily_logs"
NOTES_DIR: Path = DOCS_DIR / "notes"
FINAL_DOCS_DIR: Path = DOCS_DIR / "final"

# Key data and result files
CROP_RAW_CSV: Path = RAW_DATA_DIR / "Crop_recommendation.csv"
CROP_HILL_CSV: Path = PROCESSED_DATA_DIR / "crop_hill_dataset.csv"
LOCATIONS_JSON: Path = KNOWLEDGE_DIR / "locations.json"
HILL_CROP_RANGES_JSON: Path = KNOWLEDGE_DIR / "hill_crop_ranges.json"
CROP_KNOWLEDGE_JSON: Path = KNOWLEDGE_DIR / "crop_knowledge.json"
NASA_QUALITY_CSV: Path = RESULTS_DIR / "nasa_power_quality.csv"
EDA_SUMMARY_JSON: Path = RESULTS_DIR / "eda_summary.json"

# External free API base URLs (no API key required)
OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ELEVATION_URL: str = "https://api.open-meteo.com/v1/elevation"
NASA_POWER_URL: str = "https://power.larc.nasa.gov/api/temporal/daily/point"

# NASA POWER daily parameters
NASA_POWER_PARAMS: list[str] = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
]

# Dataset column names
SOIL_AND_CLIMATE_COLS: list[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]
TERRAIN_NUMERIC_COLS: list[str] = ["elevation_m", "slope_deg"]
TERRAIN_CATEGORICAL_COLS: list[str] = ["slope_class", "elevation_band"]
TERRAIN_COLS: list[str] = TERRAIN_NUMERIC_COLS + TERRAIN_CATEGORICAL_COLS
CROP_FEATURE_COLS: list[str] = SOIL_AND_CLIMATE_COLS + TERRAIN_NUMERIC_COLS
CROP_TARGET_COL: str = "label"
SOURCE_COL: str = "source"

# Physics constants
LAPSE_RATE_C_PER_M: float = 0.0065
