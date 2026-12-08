# Olist Multiagent E-commerce Analytics

A production-style multi-agent analytics system over the
[Olist Brazilian E-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100k orders, 2016-09 → 2018-10): a LangGraph supervisor team answers business
questions via **text-to-SQL over a local DuckDB warehouse**, producing computed
tables and charts in a Streamlit chat UI. LLM: DeepSeek 4.1 via Numes through
**Cloudflare AI Gateway** (`custom-nume/deepseek/deepseek-v4.1-flash:free`), with
**Cloudflare Workers AI** (`@cf/google/gemma-4-26b-a4b-it`) as the automatic
fallback when Numes is out of free capacity.

```
                          ┌──────────────┐
 user question ──────────▶│  supervisor  │──────────────┐
                          └──────┬───────┘              │ every decision via
                    ┌────────────┴────────────┐         │ structured Route
                    ▼                         ▼         │ output
             ┌────────────┐           ┌────────────┐    │
             │  analyst   │           │    viz     │    │
             │ run_sql()  │           │ run_sql()  │    │
             │            │           │create_chart│    │
             └─────┬──────┘           └─────┬──────┘    │
                   └──────────┬─────────────┘           │
                              ▼                         ▼
                        (loop, ≤ 8 hops)        ┌────────────┐
                          budget exhausted ────▶│  reporter  │──▶ markdown answer
                                                └────────────┘    + chart PNGs
```

## Architecture

- **Data layer** — `data/raw/*.csv` → typed DuckDB tables (`data/warehouse/olist.duckdb`)
  plus two **gold views** the agents query (`orders_enriched`, `order_items_enriched`)
  and a cleaned `geo_by_zip`. Integrity counts and key-uniqueness are asserted on build.
- **Sandboxed `run_sql`** — defense in depth: read-only connection with
  `enable_external_access=false` + `memory_limit=1GB`; sqlglot **allowlist**
  (single SELECT/WITH/set-op only — DDL/DML/ATTACH/COPY rejected); auto-LIMIT 1000;
  20s worker-thread timeout with `cursor.interrupt()`; fresh `.cursor()` per call;
  DuckDB errors returned verbatim so the agent self-corrects.
- **Charts by spec, not code** — `create_chart(result_id, type, x, y)` renders cached
  results declaratively; no arbitrary-code execution anywhere.
- **Team graph** — supervisor routes with a typed `Route` decision (forced tool
  call + Pydantic validation on both providers) and always closes its
  prompt with an explicit
  decision request, so a specialist's answer is never continued as the route; a
  **deterministic** `iterations ≥ MAX_HOPS → reporter` edge guarantees the user
  always gets an answer;
  message-window trimming keeps long chats inside the model context; `SqliteSaver`
  (`check_same_thread=False`) persists each conversation by `thread_id`.
- **Reliability** — Numes (via AI Gateway, or direct when the gateway is not
  configured) first with exponential retries (429/5xx/network, bounded by a
  wall-clock budget), then Cloudflare Workers AI; auth/credit errors fall over
  immediately and a cooldown keeps dead Numes from stalling every hop.
  Every answer carries a collapsed **“Thinking & tool calls”** trace (routes,
  reasoning, SQL/chart calls, results, retry/fallback events); structured logging
  records every hop, and the UI shows friendly error bubbles.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.10 (managed by uv).

```bash
uv sync                          # create .venv, install everything
cp .env.example .env             # set the Cloudflare gateway token (primary) and Workers AI token (fallback)
```

The dataset must exist at `data/raw/` (gitignored — download the Kaggle files there,
including the community translation `olist_order_reviews_dataset_translated.csv`;
`uv run python scripts/load_data.py` builds the warehouse and prints integrity counts).

## Usage

```bash
uv run streamlit run src/multi_agent_ecommerce/ui/app.py   # chat UI (recommended)
uv run python main.py                                      # terminal chat
uv run python scripts/eval_questions.py                    # agent eval vs ground truth
uv run pytest                                              # deterministic tests (no LLM)
```

The eval suite scores 10 business questions against pandas **ground-truth oracles**
computed independently of the warehouse; numbers match within 1% tolerance.
Pass rate is printed at the end — iterate `agents/prompts.py` if it drops below 80%.

## Project layout

```
src/multi_agent_ecommerce/
  data/       warehouse.py (sandboxed connect, ensure_db), loader.py
  agents/     llm.py (backends, retries/fallback), supervisor.py, analyst.py,
              viz.py, reporter.py, prompts.py, windowing.py
  tools/      sql_exec.py, charts.py
  graph.py    StateGraph assembly (budget edge, trimming, trace, checkpointing)
  evaluation/ ground_truth.py, runner.py, questions.yaml
  ui/         app.py (Streamlit), trace.py, cli.py (REPL)
tests/        deterministic tests: warehouse, sandbox, charts, graph logic, eval scoring
scripts/      load_data.py, eval_questions.py
notebooks/    thin exploration notebooks (import the package, no logic)
```

## Known dataset quirks (encoded in prompts + tests)

- `customer_id` is unique **per order**; `customer_unique_id` identifies a person
  (repeat-customer questions must use the latter).
- `review_id` repeats across rows; `orders_enriched.review_score` is deduplicated
  to the latest review per order.
- 8 delivered orders have no delivery timestamp; 2 Portuguese categories
  (`portateis_cozinha_e_preparadores_de_alimentos`, `pc_gamer`) lack English
  translations (24 items).
- Revenue = `price + freight_value`; installments are informational, never multiplied.

## Attribution

Dataset: [Olist Brazilian E-commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
by Olist (Kaggle), used under its published terms — for study/analytics use.
Review translation file from the Kaggle community. Not affiliated with Olist.
