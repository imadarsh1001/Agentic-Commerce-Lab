"""Build the DuckDB warehouse from the raw Olist CSVs."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from multi_agent_ecommerce import config

logger = logging.getLogger(__name__)

ORDER_TS_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
REVIEW_TS_COLS = ["review_creation_date", "review_answer_timestamp"]

# Data rows expected per table (verified against the local dataset variant).
EXPECTED_ROWS = {
    "orders": 99441,
    "customers": 99441,
    "order_items": 112650,
    "payments": 103886,
    "reviews": 99224,
    "reviews_translated": 99224,
    "products": 32951,
    "sellers": 3095,
    "geolocation": 1000163,
    "category_translation": 71,
}

# Primary-key / composite-key uniqueness requirements.
# Note: reviews.review_id is deliberately absent — the raw dataset repeats it
# (99,224 rows, 98,410 distinct); orders_enriched dedupes to the latest review
# per order via ROW_NUMBER.
UNIQUE_KEYS = {
    "orders": ["order_id", "customer_id"],
    "customers": ["customer_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
}


class IntegrityError(RuntimeError):
    """Raised when loaded warehouse contents fail expected counts or keys."""


def _scalar(con: duckdb.DuckDBPyConnection, sql: str):
    """Run a single-value query, fully consuming the result.

    DuckDB requires fetchall()/complete() before further statements on the
    same connection — a bare fetchone() leaves the result streaming.
    """
    return con.execute(sql).fetchall()[0][0]


def load_frames() -> dict[str, pd.DataFrame]:
    """Read all raw CSVs into typed DataFrames."""
    raw = config.DATA_RAW

    orders = pd.read_csv(raw / "olist_orders_dataset.csv", dtype=str)
    for col in ORDER_TS_COLS:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    reviews = pd.read_csv(raw / "olist_order_reviews_dataset.csv", dtype=str)
    reviews["review_score"] = pd.to_numeric(reviews["review_score"], errors="raise").astype("int64")
    for col in REVIEW_TS_COLS:
        reviews[col] = pd.to_datetime(reviews[col], errors="coerce")

    reviews_translated = pd.read_csv(
        raw / "olist_order_reviews_dataset_translated.csv",
        index_col=0,
        dtype=str,
    ).reset_index(drop=True)
    reviews_translated["review_score"] = pd.to_numeric(
        reviews_translated["review_score"], errors="raise"
    ).astype("int64")
    for col in REVIEW_TS_COLS:
        reviews_translated[col] = pd.to_datetime(reviews_translated[col], errors="coerce")

    frames: dict[str, pd.DataFrame] = {
        "customers": pd.read_csv(
            raw / "olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": str}
        ),
        "geolocation": pd.read_csv(
            raw / "olist_geolocation_dataset.csv",
            dtype={"geolocation_zip_code_prefix": str, "geolocation_city": str},
        ),
        "order_items": pd.read_csv(raw / "olist_order_items_dataset.csv"),
        "payments": pd.read_csv(raw / "olist_order_payments_dataset.csv"),
        "orders": orders,
        "reviews": reviews,
        "reviews_translated": reviews_translated,
        "products": pd.read_csv(raw / "olist_products_dataset.csv"),
        "sellers": pd.read_csv(
            raw / "olist_sellers_dataset.csv", dtype={"seller_zip_code_prefix": str}
        ),
        "category_translation": pd.read_csv(
            raw / "product_category_name_translation.csv", encoding="utf-8-sig"
        ),
    }
    return frames


GOLD_VIEWS = {
    "orders_enriched": """
        WITH pay AS (
            SELECT
                order_id,
                SUM(payment_value)                          AS payment_total,
                COUNT(*)                                    AS payment_count,
                MAX(payment_installments)                   AS max_installments,
                arg_max(payment_type, payment_value)        AS payment_main_type,
                bool_or(payment_type = 'voucher')           AS has_voucher
            FROM payments
            GROUP BY order_id
        ),
        rev AS (
            SELECT order_id, review_score
            FROM (
                SELECT
                    order_id,
                    review_score,
                    ROW_NUMBER() OVER (
                        PARTITION BY order_id
                        ORDER BY review_answer_timestamp DESC NULLS LAST
                    ) AS rn
                FROM reviews
            )
            WHERE rn = 1
        )
        SELECT
            o.order_id,
            c.customer_unique_id,
            c.customer_zip_code_prefix                      AS customer_zip_prefix,
            c.customer_city,
            c.customer_state,
            o.order_status,
            o.order_purchase_timestamp                      AS purchase_ts,
            o.order_approved_at                             AS approved_ts,
            o.order_delivered_customer_date                 AS delivered_ts,
            o.order_estimated_delivery_date                 AS estimated_ts,
            date_diff(
                'day',
                CAST(o.order_purchase_timestamp AS DATE),
                CAST(o.order_delivered_customer_date AS DATE)
            )                                               AS delivery_days,
            date_diff(
                'day',
                CAST(o.order_estimated_delivery_date AS DATE),
                CAST(o.order_delivered_customer_date AS DATE)
            )                                               AS delivery_delay_days,
            CAST(o.order_delivered_customer_date AS DATE)
                > CAST(o.order_estimated_delivery_date AS DATE) AS is_late,
            rev.review_score,
            pay.payment_total,
            pay.payment_count,
            pay.max_installments,
            pay.payment_main_type,
            pay.has_voucher
        FROM orders o
        JOIN customers c USING (customer_id)
        LEFT JOIN pay USING (order_id)
        LEFT JOIN rev USING (order_id)
    """,
    "order_items_enriched": """
        SELECT
            oi.order_id,
            oi.order_item_id,
            oi.product_id,
            p.product_category_name                         AS product_category_pt,
            t.product_category_name_english                 AS product_category_en,
            p.product_weight_g,
            p.product_length_cm,
            p.product_height_cm,
            p.product_width_cm,
            p.product_photos_qty,
            oi.seller_id,
            s.seller_city,
            s.seller_state,
            oi.shipping_limit_date                          AS shipping_limit_ts,
            oi.price,
            oi.freight_value,
            oi.price + oi.freight_value                     AS total_value
        FROM order_items oi
        LEFT JOIN products p USING (product_id)
        LEFT JOIN category_translation t
            ON t.product_category_name = p.product_category_name
        LEFT JOIN sellers s USING (seller_id)
    """,
    "geo_by_zip": """
        SELECT
            geolocation_zip_code_prefix                     AS zip_prefix,
            AVG(geolocation_lat)                            AS avg_lat,
            AVG(geolocation_lng)                            AS avg_lng,
            COUNT(*)                                        AS n_points
        FROM geolocation
        GROUP BY geolocation_zip_code_prefix
    """,
}


def build_warehouse(db_path: Path | None = None) -> dict[str, int]:
    """Create tables + gold views at ``db_path``; returns row counts per relation.

    Raises :class:`IntegrityError` if counts or key uniqueness fail.
    """
    db_path = Path(db_path or config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    frames = load_frames()
    counts: dict[str, int] = {}
    con = duckdb.connect(str(db_path))
    try:
        for name, df in frames.items():
            con.register(f"reg_{name}", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM reg_{name}")
            counts[name] = _scalar(con, f"SELECT COUNT(*) FROM {name}")
            con.unregister(f"reg_{name}")

        for view, sql in GOLD_VIEWS.items():
            con.execute(f"CREATE OR REPLACE VIEW {view} AS {sql}")
            counts[view] = _scalar(con, f"SELECT COUNT(*) FROM {view}")

        _assert_integrity(con)
        logger.info("warehouse built at %s", db_path)
    finally:
        con.close()
    return counts


def _assert_integrity(con: duckdb.DuckDBPyConnection) -> None:
    for name, expected in EXPECTED_ROWS.items():
        got = _scalar(con, f"SELECT COUNT(*) FROM {name}")
        if got != expected:
            raise IntegrityError(f"{name}: expected {expected} rows, got {got}")

    for table, keys in UNIQUE_KEYS.items():
        key_list = ", ".join(keys)
        total, distinct = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT ({key_list})) FROM {table}"
        ).fetchall()[0]
        if total != distinct:
            raise IntegrityError(f"{table}: key ({key_list}) not unique ({distinct} vs {total})")

    covered = _scalar(
        con,
        """
        SELECT COUNT(*) FROM (
            SELECT DISTINCT p.product_category_name
            FROM products p
            JOIN category_translation t USING (product_category_name)
        )
        """,
    )
    logger.info("category translation covers %d distinct categories", covered)


def integrity_report(db_path: Path | None = None) -> dict[str, int]:
    """Row counts for every table and view in an existing warehouse."""
    db_path = Path(db_path or config.DB_PATH)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        relations = con.execute(
            "SELECT table_name FROM information_schema.tables"
        ).fetchall()
        return {
            name: _scalar(con, f"SELECT COUNT(*) FROM {name}")
            for (name,) in relations
        }
    finally:
        con.close()
