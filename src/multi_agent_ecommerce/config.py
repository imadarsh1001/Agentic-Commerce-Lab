"""Central configuration: paths, environment, tuning constants."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
WAREHOUSE_DIR = PROJECT_ROOT / "data" / "warehouse"
DB_PATH = WAREHOUSE_DIR / "olist.duckdb"
CHECKPOINTS_DB = WAREHOUSE_DIR / "checkpoints.sqlite"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"

load_dotenv(PROJECT_ROOT / ".env")

NUMES_API_KEY = os.getenv("NUMES_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.numes.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash")

# Agent tuning
LLM_TIMEOUT_S = 90  # a hung model request must not stall a turn for minutes
SQL_TIMEOUT_S = 20
SQL_PREVIEW_ROWS = 25
SQL_MEMORY_LIMIT = "1GB"
MAX_HOPS = 8
RESULT_CACHE_SIZE = 10
