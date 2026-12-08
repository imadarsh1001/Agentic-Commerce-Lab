"""Evaluation harness tests (deterministic: oracles + scoring, no LLM)."""

import pytest
from langchain_core.messages import AIMessage

from multi_agent_ecommerce.evaluation.ground_truth import ORACLES
from multi_agent_ecommerce.evaluation.runner import (
    _number_matches,
    evaluate_question,
    extract_numbers,
    load_questions,
    normalize_text,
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
    assert extract_numbers("6.92154e+06 and 4.5e-3") == [6921540.0, 0.0045]


def test_scoring_normalizes_typographic_dashes():
    assert normalize_text("2017\u201111\u201101") == "2017-11-01"
    assert extract_numbers("\u221211.88") == [-11.88]


def test_best_month_answer_passes_despite_typographic_dashes():
    answer = (
        "**Highest delivered-revenue month:** November\u202f2017, "
        "with **1,153,364.2\u202fBRL** in revenue.\n\n"
        "| Month (first day) | Delivered revenue (BRL) |\n"
        "|---|---|\n| 2017\u201111\u201101 | 1,153,364.2 |"
    )

    class AnswerGraph:
        def invoke(self, *args, **kwargs):
            return {"messages": [AIMessage(content=answer)]}

    entry = {
        "id": "best_month_revenue",
        "question": "Which month had the highest delivered revenue?",
        "oracle": "best_month_revenue",
    }
    result = evaluate_question(entry, AnswerGraph())
    assert result["pass"] is True


def test_number_matching_tolerance():
    assert _number_matches(100.0, [101.0])  # within 1%
    assert _number_matches(100.0, [100.5, 250.0])
    assert not _number_matches(100.0, [110.0])  # 10% off
    assert _number_matches(4.0864, [4.09])  # abs tolerance guards tiny values
    assert not _number_matches(4.0864, [3.0])


def test_evaluate_question_records_invocation_errors():
    class BoomGraph:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("tool_use_failed")

    entry = {
        "id": "late_delivered_orders",
        "question": "How many delivered orders were late?",
        "oracle": "late_delivered_orders",
    }
    result = evaluate_question(entry, BoomGraph())
    assert result["pass"] is False
    assert "tool_use_failed" in result["error"]
