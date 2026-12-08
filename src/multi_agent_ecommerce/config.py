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

LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("NUMES_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.numes.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash:free")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT") or None

# Cloudflare account: shared by the AI Gateway (primary) and Workers AI (fallback).
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "")
CF_AIG_TOKEN = os.getenv("CF_AIG_TOKEN", "")
CF_API_TOKEN = os.getenv("CF_API_TOKEN") or CF_AIG_TOKEN

# Primary route: Numes through Cloudflare AI Gateway (BYOK). When these are set
# the app calls the gateway; otherwise it calls Numes directly.
CF_GATEWAY_ID = os.getenv("CF_GATEWAY_ID", "")
CF_GATEWAY_MODEL = os.getenv(
    "CF_GATEWAY_MODEL", "custom-nume/deepseek/deepseek-v4.1-flash:free"
)
CF_GATEWAY_BASE_URL = os.getenv("CF_GATEWAY_BASE_URL") or (
    f"https://gateway.ai.cloudflare.com/v1/{CF_ACCOUNT_ID}/{CF_GATEWAY_ID}/compat"
)

# Fallback: Workers AI (free daily neuron allocation, OpenAI-compatible).
WORKERS_AI_MODEL = os.getenv("WORKERS_AI_MODEL", "@cf/google/gemma-4-26b-a4b-it")
WORKERS_AI_BASE_URL = os.getenv("WORKERS_AI_BASE_URL") or (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1"
)

# Numes retry budget, then Workers AI retries; cooldown skips dead Numes.
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "5"))
LLM_RETRY_BUDGET_S = float(os.getenv("LLM_RETRY_BUDGET_S", "120"))
LLM_RETRY_BASE_S = float(os.getenv("LLM_RETRY_BASE_S", "1"))
LLM_FALLBACK_RETRIES = int(os.getenv("LLM_FALLBACK_RETRIES", "2"))
LLM_FALLBACK_COOLDOWN_S = int(os.getenv("LLM_FALLBACK_COOLDOWN_S", "600"))

# Agent tuning
LLM_TIMEOUT_S = 90  # a hung model request must not stall a turn for minutes
SQL_TIMEOUT_S = 20
SQL_PREVIEW_ROWS = 25
SQL_MEMORY_LIMIT = "1GB"
MAX_HOPS = 8
RESULT_CACHE_SIZE = 10
