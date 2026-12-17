"""Central configuration, constants, reproducibility seed, and PM Accelerator metadata."""

from pathlib import Path

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

RAW_CSV_CANDIDATES = [
    DATA_DIR / "GlobalWeatherRepository.csv",
    DATA_DIR / "Global Weather Repository.csv",
    DATA_DIR / "raw" / "GlobalWeatherRepository.csv",
    BASE_DIR / "GlobalWeatherRepository.csv",
    BASE_DIR / "Global Weather Repository.csv",
]

REQUIRED_RAW_COLUMNS = [
    "country",
    "location_name",
    "latitude",
    "longitude",
    "timezone",
    "last_updated",
    "temperature_celsius",
    "precip_mm",
    "humidity",
    "wind_kph",
    "pressure_mb",
]

PM_ACCELERATOR_INFO = {
    "name": "Product Manager Accelerator (PM Accelerator)",
    "website": "https://www.pmaccelerator.io/",
    "linkedin": "https://www.linkedin.com/school/pmaccelerator/",
    "mission": (
        "The Product Manager Accelerator Program is designed to support PM professionals "
        "through every stage of their career. From students looking for entry-level jobs "
        "to Directors looking to take on a leadership role, our program has helped over "
        "hundreds of students fulfill their career aspirations. By making industry-leading "
        "tools and education available to individuals from all backgrounds, we level the "
        "playing field for future product leaders."
    ),
}

WEATHER_CORE_FEATURES = [
    "temperature_celsius",
    "feels_like_celsius",
    "humidity",
    "precip_mm",
    "wind_kph",
    "gust_kph",
    "pressure_mb",
    "cloud",
    "visibility_km",
    "uv_index",
]

AIR_QUALITY_FEATURES = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
    "air_quality_us-epa-index",
    "air_quality_gb-defra-index",
]

CONTINENT_OVERRIDE = {
    "Indian/Antananarivo": "Africa",
    "Indian/Comoro": "Africa",
    "Indian/Mayotte": "Africa",
    "Indian/Mauritius": "Africa",
    "Indian/Reunion": "Africa",
    "Indian/Mahe": "Africa",
    "Indian/Maldives": "Asia",
    "Indian/Chagos": "Asia",
    "Indian/Christmas": "Oceania",
    "Indian/Cocos": "Oceania",
    "Indian/Kerguelen": "Africa",
    "Atlantic/Azores": "Europe",
    "Atlantic/Canary": "Europe",
    "Atlantic/Faroe": "Europe",
    "Atlantic/Madeira": "Europe",
    "Atlantic/Reykjavik": "Europe",
    "Atlantic/Cape_Verde": "Africa",
    "Atlantic/St_Helena": "Africa",
    "Atlantic/Bermuda": "North America",
    "Atlantic/South_Georgia": "South America",
    "Atlantic/Stanley": "South America",
    "Australia/Sydney": "Oceania",
    "Australia/Melbourne": "Oceania",
    "Australia/Perth": "Oceania",
    "Australia/Brisbane": "Oceania",
    "Australia/Adelaide": "Oceania",
    "Australia/Darwin": "Oceania",
    "Australia/Hobart": "Oceania",
}

SOUTH_AMERICA_COUNTRIES = {
    "Argentina",
    "Bolivia",
    "Brazil",
    "Chile",
    "Colombia",
    "Ecuador",
    "Guyana",
    "Paraguay",
    "Peru",
    "Suriname",
    "Uruguay",
    "Venezuela",
    "French Guiana",
    "Falkland Islands",
}


def ensure_directories() -> None:
    """Create required output directories if they do not already exist."""
    for directory in (DATA_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
