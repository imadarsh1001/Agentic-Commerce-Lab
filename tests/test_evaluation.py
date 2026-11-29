"""Evaluation harness tests (deterministic: oracles + scoring, no LLM)."""

import pytest

from multi_agent_ecommerce.evaluation.ground_truth import ORACLES
from multi_agent_ecommerce.evaluation.runner import (
    _number_matches,
    extract_numbers,
    load_questions,
)


def test_questions_cover_all_oracles():
    questions = load_questions()
    ids = {q["id"] for q in questions}
    assert ids == set(ORACLES), "questions.yaml and ORACLES must stay in sync"
    for q in questions:
        assert q["question"].strip()


@pytest.mark.parametrize("oracle_id", sorted(ORACLES))
def test_oracles_return_sane_payloads(oracle_id):
    out = ORACLES[oracle_id]()
    assert out["numbers"], f"{oracle_id} must yield at least one number"
    assert all(isinstance(n, (int, float)) for n in out["numbers"])
    for n in out["numbers"]:
        assert n == n  # no NaN


def test_ground_truth_matches_known_dataset_facts():
    # Published Olist analyses agree on these magnitudes; a regression in the
    # warehouse or oracles breaks one of these.
    assert ORACLES["delivered_revenue_total"]()["numbers"][0] == pytest.approx(15.42e6, rel=0.01)
    assert ORACLES["credit_card_payment_share"]()["numbers"][0] == pytest.approx(78.3, rel=0.02)
    assert ORACLES["unique_customers"]()["numbers"][0] == pytest.approx(96096, rel=0.01)
    assert ORACLES["best_month_revenue"]()["texts"] == ["2017-11"]


def test_extract_numbers_handles_formatting():
    assert extract_numbers("Revenue: R$ 1,234.56 (up 12% from 1000)") == [
        1234.56,
        12.0,
        1000.0,
    ]
    assert extract_numbers("no numbers here") == []
    assert extract_numbers("negative: -11.88") == [-11.88]


def test_number_matching_tolerance():
    assert _number_matches(100.0, [101.0])  # within 1%
    assert _number_matches(100.0, [100.5, 250.0])
    assert not _number_matches(100.0, [110.0])  # 10% off
    assert _number_matches(4.0864, [4.09])  # abs tolerance guards tiny values
    assert not _number_matches(4.0864, [3.0])
