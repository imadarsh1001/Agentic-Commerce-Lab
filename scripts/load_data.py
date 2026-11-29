"""Force-rebuild the DuckDB warehouse and print integrity counts.

Usage:
    uv run python scripts/load_data.py            # build if missing
    uv run python scripts/load_data.py --rebuild  # drop and rebuild
"""

import sys

from multi_agent_ecommerce import config
from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.data.loader import integrity_report
from multi_agent_ecommerce.logging_setup import setup_logging


def main() -> int:
    setup_logging()
    if "--rebuild" in sys.argv and config.DB_PATH.exists():
        config.DB_PATH.unlink()
        print(f"removed existing {config.DB_PATH}")
    path = warehouse.ensure_db()
    counts = integrity_report(path)
    width = max(len(name) for name in counts)
    print(f"\nwarehouse: {path}\n")
    for name, n in sorted(counts.items()):
        marker = " (view)" if name in {
            "orders_enriched", "order_items_enriched", "geo_by_zip"
        } else ""
        print(f"  {name:<{width}}  {n:>9,}{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
