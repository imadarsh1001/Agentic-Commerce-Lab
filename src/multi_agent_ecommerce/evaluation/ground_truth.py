"""Ground-truth oracles: answers computed directly with pandas from the CSVs.

These are the "business truth" the LLM team is scored against — independent
of the DuckDB layer, so a warehouse bug can't hide behind a matching bug.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

from multi_agent_ecommerce.data.loader import load_frames


@functools.lru_cache(maxsize=1)
def _frames():
    return load_frames()


def _delivered_items():
    """Delivered order lines with purchase timestamp attached."""
    frames = _frames()
    items = frames["order_items"]
    orders = frames["orders"][["order_id", "order_status", "order_purchase_timestamp"]]
    merged = items.merge(orders, on="order_id", how="inner")
    return merged[merged["order_status"] == "delivered"].assign(
        year=lambda d: d["order_purchase_timestamp"].dt.year,
        month=lambda d: d["order_purchase_timestamp"].dt.to_period("M").astype(str),
        line_total=lambda d: d["price"] + d["freight_value"],
    )


def delivered_revenue_total() -> dict:
    total = float(_delivered_items()["line_total"].sum())
    return {"numbers": [round(total, 2)], "texts": []}


def delivered_revenue_by_year() -> dict:
    by_year = _delivered_items().groupby("year")["line_total"].sum().sort_index()
    return {"numbers": [round(float(v), 2) for v in by_year], "texts": []}


def top_category_revenue() -> dict:
    frames = _frames()
    items = _delivered_items().merge(
        frames["products"][["product_id", "product_category_name"]],
        on="product_id",
        how="left",
    ).merge(frames["category_translation"], on="product_category_name", how="left")
    by_cat = items.groupby("product_category_name_english")["line_total"].sum()
    best = by_cat.idxmax()
    return {"numbers": [round(float(by_cat.max()), 2)], "texts": [str(best)]}


def late_delivered_orders() -> dict:
    frames = _frames()
    orders = frames["orders"]
    delivered = orders[orders["order_status"] == "delivered"].copy()
    # Estimates are whole days; compare dates, not timestamps, so a delivery
    # on the promised calendar day is on time.
    late = (
        delivered["order_delivered_customer_date"].dt.normalize()
        > delivered["order_estimated_delivery_date"].dt.normalize()
    )
    return {"numbers": [int(late.sum())], "texts": []}


def average_review_score() -> dict:
    score = float(_frames()["reviews"]["review_score"].mean())
    return {"numbers": [round(score, 4)], "texts": []}


def credit_card_payment_share() -> dict:
    payments = _frames()["payments"]
    by_type = payments.groupby("payment_type")["payment_value"].sum()
    share = 100.0 * float(by_type.get("credit_card", 0.0)) / float(by_type.sum())
    return {"numbers": [round(share, 2)], "texts": []}


def unique_customers() -> dict:
    frames = _frames()
    n = int(frames["customers"]["customer_unique_id"].nunique())
    return {"numbers": [n], "texts": []}


def repeat_customers() -> dict:
    customers = _frames()["customers"]
    counts = customers["customer_unique_id"].value_counts()
    return {"numbers": [int((counts > 1).sum())], "texts": []}


def average_delivery_delay_days() -> dict:
    frames = _frames()
    orders = frames["orders"]
    delivered = orders[orders["order_status"] == "delivered"].copy()
    delay = (
        delivered["order_delivered_customer_date"].dt.normalize()
        - delivered["order_estimated_delivery_date"].dt.normalize()
    ).dt.days
    return {"numbers": [round(float(delay.mean()), 2)], "texts": []}


def best_month_revenue() -> dict:
    by_month = _delivered_items().groupby("month")["line_total"].sum().sort_index()
    best = by_month.idxmax()
    return {"numbers": [round(float(by_month.max()), 2)], "texts": [str(best)]}


ORACLES: dict[str, Callable[[], dict]] = {
    "delivered_revenue_total": delivered_revenue_total,
    "delivered_revenue_by_year": delivered_revenue_by_year,
    "top_category_revenue": top_category_revenue,
    "late_delivered_orders": late_delivered_orders,
    "average_review_score": average_review_score,
    "credit_card_payment_share": credit_card_payment_share,
    "unique_customers": unique_customers,
    "repeat_customers": repeat_customers,
    "average_delivery_delay_days": average_delivery_delay_days,
    "best_month_revenue": best_month_revenue,
}
