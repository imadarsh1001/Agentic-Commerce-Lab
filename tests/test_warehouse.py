"""Warehouse build + sandbox tests (deterministic, no LLM)."""

import duckdb
import pytest

from multi_agent_ecommerce.data import loader, warehouse


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("warehouse") / "olist.duckdb"
    loader.build_warehouse(path)
    return path


@pytest.fixture(scope="session")
def con(db_path):
    return warehouse.agent_connection(db_path)


def test_row_counts_match_expected(con):
    for name, expected in loader.EXPECTED_ROWS.items():
        got = con.execute(f"SELECT COUNT(*) FROM {name}").fetchall()[0][0]
        assert got == expected, name


def test_orders_enriched_joins_all_orders(con):
    n_orders = con.execute("SELECT COUNT(*) FROM orders").fetchall()[0][0]
    n_view = con.execute("SELECT COUNT(*) FROM orders_enriched").fetchall()[0][0]
    assert n_view == n_orders
    # every order got a payment total (payments cover delivered + canceled alike)
    null_pay = con.execute(
        "SELECT COUNT(*) FROM orders_enriched WHERE payment_total IS NULL"
    ).fetchall()[0][0]
    assert null_pay < n_orders * 0.01


def test_orders_enriched_business_columns(con):
    # delivery_delay_days computed only for delivered orders; others NULL.
    # Known anomaly: 8 delivered orders in this dataset lack a delivery
    # timestamp entirely — they stay NULL in the view.
    delivered, delayed = con.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE order_status = 'delivered'),
            COUNT(*) FILTER (WHERE order_status = 'delivered' AND delivery_delay_days IS NOT NULL)
        FROM orders_enriched
        """
    ).fetchall()[0]
    assert delivered > 0
    assert delayed == delivered - 8


def test_is_late_matches_calendar_delay(con):
    # Both "late" indicators must encode the same calendar-day rule.
    mismatches = con.execute(
        """
        SELECT COUNT(*) FROM orders_enriched
        WHERE order_status = 'delivered'
          AND is_late IS DISTINCT FROM (delivery_delay_days > 0)
        """
    ).fetchall()[0][0]
    assert mismatches == 0


def test_order_items_enriched_joins_categories(con):
    n_items = con.execute("SELECT COUNT(*) FROM order_items").fetchall()[0][0]
    n_view = con.execute("SELECT COUNT(*) FROM order_items_enriched").fetchall()[0][0]
    assert n_view == n_items
    known_pt, known_en = con.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE product_category_pt IS NOT NULL),
            COUNT(*) FILTER (WHERE product_category_en IS NOT NULL)
        FROM order_items_enriched
        """
    ).fetchall()[0]
    assert known_pt > 0
    # Known gap: 2 categories are absent from the translation table
    # (portateis_cozinha_e_preparadores_de_alimentos: 15 items, pc_gamer: 9).
    untranslated = known_pt - known_en
    assert untranslated == 24


def test_total_value_is_price_plus_freight(con):
    mismatches = con.execute(
        """
        SELECT COUNT(*) FROM order_items_enriched
        WHERE ABS(total_value - (price + freight_value)) > 1e-9
        """
    ).fetchall()[0][0]
    assert mismatches == 0


def test_geo_by_zip_reduces_geolocation(con):
    raw_zips, view_rows = con.execute(
        """
        SELECT
            (SELECT COUNT(DISTINCT geolocation_zip_code_prefix) FROM geolocation),
            COUNT(*)
        FROM geo_by_zip
        """
    ).fetchall()[0]
    assert view_rows == raw_zips > 1000


def test_readonly_connection_blocks_ddl(db_path):
    con = warehouse.agent_connection(db_path)
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE hacked (x INT)")


def test_external_access_blocked(con, tmp_path):
    csv = tmp_path / "leak.csv"
    csv.write_text("secret\n42\n")
    with pytest.raises(duckdb.Error) as excinfo:
        con.execute(f"SELECT * FROM read_csv_auto('{csv.as_posix()}')")
    assert "external" in str(excinfo.value).lower()


def test_memory_limit_rejects_oversized_allocation(con):
    # a single 2GB string allocation must trip the 1GB memory_limit instantly
    # (NB: list()/aggregates can allocate outside the tracked buffer pool —
    # avoid those as probes; a giant repeat() allocation is deterministic)
    with pytest.raises(duckdb.Error):
        con.execute("SELECT octet_length(repeat('x', 2_000_000_000))")
