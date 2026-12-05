"""Harness tax breakdown: split one log's cost into repeated prefix,
accumulated context, new output, and sub-agent calls.

Toy arithmetic: model "m" charges $10 per 1M input, $20 output, $1
cached input, so 1M uncached input tokens cost exactly $10 and each
cached token costs $1 per million. Model "n" has no cached price, so
the cached-fraction fallback applies. Model "sub" ($5/$5, no cached
price) plays the sub-agent.
"""

import json
from importlib import resources
from pathlib import Path

import pytest

from cost_per_task.prices import Price, PriceTable, load_prices
from cost_per_task.records import Attempt, attempt_cost, load_records
from cost_per_task.report import render_tax_json, render_tax_markdown
from cost_per_task.tax import (
    BUCKETS,
    analyze_tax_breakdown,
    build_tax_insights,
)

PRICES = PriceTable(
    {
        "m": Price(
            "m", input_per_m=10.0, output_per_m=20.0, cached_input_per_m=1.0
        ),
        "n": Price("n", input_per_m=10.0, output_per_m=20.0),
        "sub": Price("sub", input_per_m=5.0, output_per_m=5.0),
    }
)


def att(model, task, inp=1_000_000, out=0, cached=0, run=None, agent=None,
        success=True):
    return Attempt(
        model=model,
        task_id=task,
        success=success,
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        run_id=run,
        agent=agent,
    )


def _row(report, model):
    return next(r for r in report.rows if r.model == model)


def test_single_attempt_is_all_prefix_and_output():
    report = analyze_tax_breakdown([att("m", "t1", out=250_000)], PRICES)
    row = _row(report, "m")
    # 1M input @ $10 = $10 prefix; 250K output @ $20 = $5 new output.
    assert row.prefix_cost == pytest.approx(10.0)
    assert row.context_cost == pytest.approx(0.0)
    assert row.output_cost == pytest.approx(5.0)
    assert row.subagent_cost == pytest.approx(0.0)
    assert row.total_cost == pytest.approx(15.0)
    assert report.largest_bucket == "prefix"
    assert report.bucket_share("prefix") == pytest.approx(2 / 3)
    assert report.bucket_share("output") == pytest.approx(1 / 3)
    assert report.n_sessions == 1
    assert report.n_attempts == 1


def test_buckets_sum_to_attempt_costs():
    attempts = [
        att("m", "t1", inp=900_000, out=100_000, cached=0),
        att("m", "t1", inp=1_400_000, out=120_000, cached=850_000),
        att("m", "t1", inp=1_900_000, out=90_000, cached=1_350_000),
        att("n", "t2", inp=500_000, out=50_000, cached=200_000),
        att("sub", "t1", inp=300_000, out=40_000, agent="researcher"),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    expected = sum(
        attempt_cost(a, PRICES.price_for(a.model)) for a in attempts
    )
    bucket_sum = sum(report.bucket_cost(b) for b in BUCKETS)
    assert bucket_sum == pytest.approx(expected)
    assert report.total_cost == pytest.approx(expected)
    for row in report.rows:
        row_sum = sum(row.bucket_cost(b) for b in BUCKETS)
        assert row_sum == pytest.approx(row.total_cost)


def test_prefix_attribution_with_cache():
    attempts = [
        att("m", "t1", inp=1_000_000, cached=0),
        att("m", "t1", inp=1_500_000, cached=1_000_000),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    row = _row(report, "m")
    # Round 1: 1M uncached prefix = $10. Round 2: the 1M prefix is
    # fully cached ($1); the 500K of new context is uncached ($5).
    assert row.prefix_cost == pytest.approx(11.0)
    assert row.context_cost == pytest.approx(5.0)
    assert report.bucket_share("prefix") == pytest.approx(11 / 16)
    assert report.bucket_share("context") == pytest.approx(5 / 16)


def test_cached_tokens_spill_from_prefix_into_context():
    attempts = [
        att("m", "t1", inp=500_000, cached=0),
        att("m", "t1", inp=1_000_000, cached=800_000),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    row = _row(report, "m")
    # Round 2: prefix is 500K, all of it cached ($0.50); of the 500K
    # context, 300K cached ($0.30) and 200K uncached ($2.00).
    assert row.prefix_cost == pytest.approx(5.0 + 0.50)
    assert row.context_cost == pytest.approx(2.30)


def test_cached_fraction_fallback_when_no_cached_price():
    report = analyze_tax_breakdown(
        [att("n", "t1", inp=1_000_000, cached=400_000)], PRICES
    )
    row = _row(report, "n")
    # Default fraction 0.5: cached rate $5 -> 0.6*10 + 0.4*5 = $8,
    # all of it prefix (single-attempt session).
    assert row.prefix_cost == pytest.approx(8.0)
    assert row.total_cost == pytest.approx(8.0)


def test_prefix_capped_when_input_shrinks():
    attempts = [
        att("m", "t1", inp=1_000_000, cached=0),
        att("m", "t1", inp=400_000, cached=0),  # context was compacted
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    row = _row(report, "m")
    # Round 2's whole 400K input is prefix; no context is invented.
    assert row.prefix_cost == pytest.approx(10.0 + 4.0)
    assert row.context_cost == pytest.approx(0.0)


def test_subagent_attempts_land_wholly_in_subagent_bucket():
    attempts = [
        att("m", "t1", inp=1_000_000, out=100_000, agent="main"),
        att("sub", "t1", inp=200_000, out=100_000, agent="researcher"),
        att("m", "t1", inp=1_200_000, out=100_000, agent="main"),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    sub_row = _row(report, "sub")
    # The sub-agent's whole attempt cost: 200K @ $5 + 100K @ $5 = $1.50.
    assert sub_row.subagent_cost == pytest.approx(1.50)
    assert sub_row.total_cost == pytest.approx(1.50)
    assert sub_row.prefix_cost == pytest.approx(0.0)
    root_row = _row(report, "m")
    assert root_row.subagent_cost == pytest.approx(0.0)
    assert report.bucket_cost("subagent") == pytest.approx(1.50)
    assert report.subagents_marked is True
    # The sub-agent call does not move the root session's prefix
    # estimate: round 3's prefix is still round 1's 1M input.
    assert root_row.prefix_cost == pytest.approx(10.0 + 10.0)
    assert root_row.context_cost == pytest.approx(2.0)


def test_unmarked_records_default_to_root_agent():
    attempts = [
        att("m", "t1", inp=1_000_000),
        att("sub", "t1", inp=200_000, out=100_000),  # no agent field
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    # Without `agent` fields nothing can be told apart: the second
    # attempt counts as the root agent's own call on its own model.
    assert report.subagents_marked is False
    assert report.bucket_cost("subagent") == pytest.approx(0.0)
    insights = build_tax_insights(report)
    assert any("`agent` field" in text for text in insights)


def test_marked_records_without_subagents():
    attempts = [att("m", "t1", agent="main"), att("m", "t1", agent="main")]
    report = analyze_tax_breakdown(attempts, PRICES)
    assert report.subagents_marked is True
    assert report.bucket_cost("subagent") == pytest.approx(0.0)
    insights = build_tax_insights(report)
    assert any("no sub-agent calls" in text for text in insights)


def test_largest_bucket_and_share_consistency():
    attempts = [
        # Output-heavy session: generations dominate the bill.
        att("m", "t1", inp=100_000, out=2_000_000),
        att("m", "t1", inp=150_000, out=2_000_000, cached=100_000),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    assert report.largest_bucket == "output"
    shares = [report.bucket_share(b) for b in BUCKETS]
    assert sum(shares) == pytest.approx(1.0)
    row = _row(report, "m")
    assert row.largest_bucket == "output"
    assert sum(row.bucket_share(b) for b in BUCKETS) == pytest.approx(1.0)
    insights = build_tax_insights(report)
    assert "New output is the largest bucket" in insights[0]


def test_prefix_largest_without_cache_flags_cache_insight():
    attempts = [att("m", "t1"), att("m", "t1", inp=1_100_000)]
    report = analyze_tax_breakdown(attempts, PRICES)
    assert report.largest_bucket == "prefix"
    insights = build_tax_insights(report)
    assert any("prompt cache" in text for text in insights)


def test_sessions_grouped_by_run_id():
    attempts = [
        att("m", "t1", inp=1_000_000, run="r1"),
        att("m", "t1", inp=2_000_000, run="r2"),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    # Same task, two runs: each run estimates its own prefix, so the
    # second run's 2M input is all prefix, not 1M prefix + 1M context.
    assert report.n_sessions == 2
    row = _row(report, "m")
    assert row.prefix_cost == pytest.approx(30.0)
    assert row.context_cost == pytest.approx(0.0)
    assert row.sessions == 2


def test_empty_log_raises():
    with pytest.raises(ValueError, match="empty"):
        analyze_tax_breakdown([], PRICES)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="no price known"):
        analyze_tax_breakdown([att("mystery", "t1")], PRICES)


def test_zero_cost_log_has_no_largest_bucket():
    report = analyze_tax_breakdown(
        [att("m", "t1", inp=0, out=0)], PRICES
    )
    assert report.total_cost == 0.0
    assert report.largest_bucket is None
    assert all(report.bucket_share(b) == 0.0 for b in BUCKETS)
    assert build_tax_insights(report) == [
        "No cost recorded in this log: every bucket is $0."
    ]


def test_agent_field_parsed_from_records(tmp_path):
    path = tmp_path / "runs.jsonl"
    lines = [
        {"model": "m", "task_id": "t1", "success": True,
         "input_tokens": 10, "output_tokens": 5, "agent": "researcher"},
        {"model": "m", "task_id": "t1", "success": True,
         "input_tokens": 10, "output_tokens": 5},
    ]
    path.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n",
        encoding="utf-8",
    )
    records = load_records(path)
    assert records[0].agent == "researcher"
    assert records[1].agent is None


def test_render_markdown_and_json():
    attempts = [
        att("m", "t1", inp=1_000_000, out=100_000, agent="main"),
        att("sub", "t1", inp=200_000, out=100_000, agent="researcher"),
    ]
    report = analyze_tax_breakdown(attempts, PRICES)
    insights = build_tax_insights(report)
    md = render_tax_markdown(report, insights)
    assert "# Harness tax breakdown" in md
    assert "Repeated prefix (system prompt + tool definitions) **(largest)**" in md
    assert "## Assumptions" in md
    data = json.loads(render_tax_json(report, insights))
    assert data["metric"] == "harness_tax_breakdown_usd"
    assert data["largest_bucket"] == "prefix"
    assert data["subagents_marked"] is True
    share_sum = sum(b["share"] for b in data["buckets"].values())
    assert share_sum == pytest.approx(1.0, abs=0.001)
    assert data["buckets"]["subagent"]["cost_usd"] == pytest.approx(1.50)


def test_bundled_sample_prefix_is_largest():
    path = Path(
        str(
            resources.files("cost_per_task").joinpath("data/sample_tax.jsonl")
        )
    )
    report = analyze_tax_breakdown(load_records(path), load_prices())
    assert report.n_sessions == 6
    assert report.subagents_marked is True
    assert report.largest_bucket == "prefix"
    assert report.bucket_cost("subagent") > 0


def test_cli_tax_and_demo_tax(capsys, tmp_path):
    from cost_per_task.cli import main

    assert main(["demo-tax"]) == 0
    out = capsys.readouterr().out
    assert "# Harness tax breakdown" in out
    assert "(largest)" in out

    log = tmp_path / "runs.jsonl"
    log.write_text(
        json.dumps(
            {"model": "gpt-5", "task_id": "t1", "success": True,
             "input_tokens": 1000, "output_tokens": 100}
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["tax", str(log), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["metric"] == "harness_tax_breakdown_usd"
    assert data["total_cost_usd"] > 0
