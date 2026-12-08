"""Run the agent team against ground-truth oracles and score the answers.

LLM behavior is evaluated here — NOT in pytest. Numbers are matched with a
1% relative tolerance; required phrases are matched case-insensitively.
"""

from __future__ import annotations

import logging
import re
import unicodedata
import uuid
from importlib import resources
from pathlib import Path

import yaml

from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.evaluation.ground_truth import ORACLES

logger = logging.getLogger(__name__)

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")
REL_TOL = 0.01
ABS_TOL = 0.02

# Models emit typographic dashes (e.g. "2017‑11‑01" with U+2011); NFKC alone
# keeps them non-ASCII, so scoring folds every dash to "-" before matching.
_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"})


def normalize_text(text: str) -> str:
    """Fold Unicode compatibility forms and typographic dashes for matching."""
    return unicodedata.normalize("NFKC", text).translate(_DASHES)


def load_questions(path: Path | None = None) -> list[dict]:
    if path is None:
        path = Path(str(resources.files("multi_agent_ecommerce") / "evaluation" / "questions.yaml"))
    return list(yaml.safe_load(path.read_text(encoding="utf-8")))


def extract_numbers(text: str) -> list[float]:
    """Pull every numeric token out of an answer ('1,234.56' -> 1234.56)."""
    values = []
    for token in NUM_RE.findall(normalize_text(text)):
        cleaned = token.replace(",", "")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def _number_matches(target: float, candidates: list[float]) -> bool:
    for n in candidates:
        if abs(n - target) <= max(ABS_TOL, abs(target) * REL_TOL):
            return True
    return False


def evaluate_question(entry: dict, graph) -> dict:
    """Ask one question in a fresh thread; score the answer against its oracle."""
    qid = entry["id"]
    oracle = ORACLES[entry["oracle"]]()
    thread_id = f"eval-{qid}-{uuid.uuid4().hex[:6]}"

    try:
        result = graph.invoke(
            {"messages": [("user", entry["question"])]},
            config={"configurable": {"thread_id": thread_id}},
        )
        answer = str(getattr(result["messages"][-1], "content", ""))
    except Exception as exc:  # noqa: BLE001 — one flaky call must not abort the suite
        logger.exception("eval %s: invocation failed", qid)
        return {
            "id": qid,
            "question": entry["question"],
            "pass": False,
            "answer": "",
            "expected": oracle,
            "missed_numbers": [],
            "missed_texts": [],
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }

    got_numbers = extract_numbers(answer)
    lowered = normalize_text(answer).lower()

    missed_numbers = [
        t for t in oracle["numbers"] if not _number_matches(float(t), got_numbers)
    ]
    missed_texts = [
        t for t in oracle["texts"] if str(t).lower() not in lowered
    ]
    passed = not missed_numbers and not missed_texts
    logger.info("eval %s: pass=%s", qid, passed)
    return {
        "id": qid,
        "question": entry["question"],
        "pass": passed,
        "answer": answer,
        "expected": oracle,
        "missed_numbers": missed_numbers,
        "missed_texts": missed_texts,
        "error": None,
    }


def run_eval(graph, limit: int | None = None, only: str | None = None) -> dict:
    """Run all questions; returns summary with pass rate."""
    warehouse.ensure_db()
    questions = load_questions()
    if only:
        questions = [q for q in questions if q["id"] == only]
    if limit:
        questions = questions[:limit]

    results = [evaluate_question(q, graph) for q in questions]
    passed = sum(1 for r in results if r["pass"])
    return {
        "results": results,
        "total": len(results),
        "passed": passed,
        "pass_rate": (passed / len(results)) if results else 0.0,
    }
