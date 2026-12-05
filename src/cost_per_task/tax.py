"""Harness tax breakdown: where one run's bill actually goes.

The headline analyses price a log as one number per model. That hides
*what the tokens were doing*. In an agent loop the same system prompt
and tool definitions are re-sent on every round, the accumulated
conversation is dragged along and re-read with them, and a harness
that fans out to sub-agents pays for whole extra sessions. This module
splits a log's total cost into four buckets:

* **prefix** -- the repeated prefix: the system prompt and tool
  definitions, re-sent (and re-billed) on every round.
* **context** -- accumulated context: the conversation beyond the
  prefix (earlier outputs, tool results) re-read on each round.
* **output** -- new output: tokens the model actually generated.
* **subagent** -- sub-agent calls: whole attempts made by a spawned
  sub-agent rather than the session's root agent.

The split is exact: the four buckets sum to the same total the main
analysis computes for the log, because each root-agent attempt's cost
is partitioned token-class by token-class (see `analyze_tax_breakdown`
for the attribution rules and their assumptions).

Motivated by HarnessTax (arXiv:2612.05657): across 7,092 runs, swapping
the harness around a model barely moved success rates but changed cost
by up to 5.1x, and the extra money concentrated in exactly these
places -- the system prompt and tool definitions re-sent every round
(94% of one harness's extra spend; 18 of 23 tools never called yet
31% of its cost), the ever-growing context, and sub-agent fan-out
(3x cost, no success gain, when enabled in one harness):
https://arxiv.org/abs/2612.05657
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .analyze import DEFAULT_CACHED_FRACTION
from .prices import Price, PriceTable
from .records import Attempt, attempt_cost

#: Bucket keys, in report order.
BUCKETS = ("prefix", "context", "output", "subagent")

#: Human-readable bucket labels for reports.
BUCKET_LABELS = {
    "prefix": "Repeated prefix (system prompt + tool definitions)",
    "context": "Accumulated context",
    "output": "New output",
    "subagent": "Sub-agent calls",
}

#: The agent name an attempt counts as when its record carries no
#: `agent` field.
DEFAULT_AGENT = "main"

#: The estimation rules the breakdown rests on, surfaced verbatim in
#: every report so the numbers are never read as more precise than
#: they are.
ASSUMPTIONS = [
    "A session is the attempts sharing a run_id, else a task_id, in "
    "log order -- the same grouping as the cache scenarios.",
    "The repeated prefix is estimated as the session's first attempt's "
    "input_tokens: the log does not separate the system prompt, the "
    "tool definitions, and the initial task message inside it. That "
    "many tokens of each later attempt's input are attributed to the "
    "prefix, capped at the attempt's input.",
    "Cached input tokens are assumed to be a prefix of the attempt's "
    "input -- how provider prompt caches match -- so they are "
    "attributed to the repeated prefix first, then to accumulated "
    "context.",
    "Sub-agent calls are attempts whose `agent` field names a "
    "different agent than the session's first attempt (the root "
    "agent, \"main\" when the field is absent); a sub-agent attempt's "
    "whole cost lands in the sub-agent bucket. A log whose records "
    "carry no `agent` field cannot be split this way.",
]


@dataclass
class TaxModelRow:
    """One model's spend, split into the four buckets."""

    model: str
    attempts: int = 0
    sessions: int = 0  # sessions this model appears in
    prefix_cost: float = 0.0
    context_cost: float = 0.0
    output_cost: float = 0.0
    subagent_cost: float = 0.0

    def bucket_cost(self, bucket: str) -> float:
        return getattr(self, f"{bucket}_cost")

    @property
    def total_cost(self) -> float:
        return (
            self.prefix_cost
            + self.context_cost
            + self.output_cost
            + self.subagent_cost
        )

    def bucket_share(self, bucket: str) -> float:
        """Fraction of this row's total in `bucket` (0..1)."""
        if self.total_cost == 0.0:
            return 0.0
        return self.bucket_cost(bucket) / self.total_cost

    @property
    def largest_bucket(self) -> Optional[str]:
        """The bucket key holding most of this row's spend, or None
        when the row cost nothing. Ties go to the earliest bucket in
        report order."""
        if self.total_cost == 0.0:
            return None
        return max(BUCKETS, key=lambda b: self.bucket_cost(b))


@dataclass
class TaxReport:
    rows: list[TaxModelRow]  # ranked by total cost, biggest first
    n_sessions: int
    n_attempts: int
    subagents_marked: bool  # any record carried an `agent` field
    total_cached_tokens: int
    assumptions: list[str]

    def bucket_cost(self, bucket: str) -> float:
        return sum(r.bucket_cost(bucket) for r in self.rows)

    @property
    def total_cost(self) -> float:
        return sum(r.total_cost for r in self.rows)

    def bucket_share(self, bucket: str) -> float:
        """Fraction of the whole log's spend in `bucket` (0..1)."""
        if self.total_cost == 0.0:
            return 0.0
        return self.bucket_cost(bucket) / self.total_cost

    @property
    def largest_bucket(self) -> Optional[str]:
        """The bucket key holding most of the log's spend, or None
        when the log cost nothing."""
        if self.total_cost == 0.0:
            return None
        return max(BUCKETS, key=lambda b: self.bucket_cost(b))


def _session_key(attempt: Attempt) -> str:
    return attempt.run_id if attempt.run_id is not None else attempt.task_id


def _effective_agent(attempt: Attempt) -> str:
    return attempt.agent if attempt.agent is not None else DEFAULT_AGENT


def _split_root_attempt(
    attempt: Attempt,
    price: Price,
    cached_fraction: float,
    prefix_tokens: int,
) -> tuple[float, float, float]:
    """Partition one root-agent attempt's cost into (prefix, context,
    output). The three parts sum to `attempt_cost` for the attempt:
    cached tokens are attributed to the prefix first (a prompt cache
    matches a prefix), the remaining cached tokens to the context, and
    every uncached input token to whichever part it falls in."""
    if price.cached_input_per_m is not None:
        cached_rate = price.cached_input_per_m
    else:
        cached_rate = price.input_per_m * cached_fraction
    cached = min(attempt.cached_input_tokens, attempt.input_tokens)
    prefix_tok = min(prefix_tokens, attempt.input_tokens)
    prefix_cached = min(cached, prefix_tok)
    context_tok = attempt.input_tokens - prefix_tok
    context_cached = cached - prefix_cached
    prefix_cost = (
        (prefix_tok - prefix_cached) * price.input_per_m
        + prefix_cached * cached_rate
    ) / 1_000_000.0
    context_cost = (
        (context_tok - context_cached) * price.input_per_m
        + context_cached * cached_rate
    ) / 1_000_000.0
    output_cost = attempt.output_tokens * price.output_per_m / 1_000_000.0
    return prefix_cost, context_cost, output_cost


def analyze_tax_breakdown(
    attempts: Iterable[Attempt],
    prices: PriceTable,
    cached_fraction: float = DEFAULT_CACHED_FRACTION,
) -> TaxReport:
    """Split a log's total cost into the four harness-tax buckets,
    per model.

    Sessions are groups of attempts sharing a `run_id` (else
    `task_id`), in log order. Within a session, the first attempt's
    input size estimates the repeated prefix, and the first attempt's
    agent (its `agent` field, else "main") is the root agent: attempts
    naming a different agent are sub-agent calls and their whole cost
    lands in the sub-agent bucket. Raises ValueError on an empty log
    or a model missing from the price table.
    """
    attempts = list(attempts)
    if not attempts:
        raise ValueError("no records: the log is empty")
    # Fail fast on unknown models, with the price table's own message.
    for model in {a.model for a in attempts}:
        prices.price_for(model)

    sessions: dict[str, list[Attempt]] = {}
    for attempt in attempts:
        sessions.setdefault(_session_key(attempt), []).append(attempt)

    rows: dict[str, TaxModelRow] = {}
    total_cached_tokens = 0
    for session in sessions.values():
        prefix_tokens = session[0].input_tokens
        root_agent = _effective_agent(session[0])
        models_in_session = set()
        for attempt in session:
            price = prices.price_for(attempt.model)
            row = rows.setdefault(attempt.model, TaxModelRow(model=attempt.model))
            row.attempts += 1
            total_cached_tokens += attempt.cached_input_tokens
            if _effective_agent(attempt) != root_agent:
                row.subagent_cost += attempt_cost(
                    attempt, price, cached_fraction
                )
            else:
                prefix, context, output = _split_root_attempt(
                    attempt, price, cached_fraction, prefix_tokens
                )
                row.prefix_cost += prefix
                row.context_cost += context
                row.output_cost += output
            models_in_session.add(attempt.model)
        for model in models_in_session:
            rows[model].sessions += 1

    ranked = sorted(
        rows.values(),
        key=lambda r: (-round(r.total_cost, 10), r.model),
    )
    return TaxReport(
        rows=ranked,
        n_sessions=len(sessions),
        n_attempts=len(attempts),
        subagents_marked=any(a.agent is not None for a in attempts),
        total_cached_tokens=total_cached_tokens,
        assumptions=list(ASSUMPTIONS),
    )


_BUCKET_ADVICE = {
    "prefix": (
        "The system prompt and tool definitions are re-sent on every "
        "round; trimming unused tool definitions, or loading them "
        "only when a round actually needs them, attacks the biggest "
        "line item directly."
    ),
    "context": (
        "The conversation the agent drags along grows every round and "
        "is re-read with it; pruning stale tool results or compacting "
        "the session mid-flight attacks the biggest line item directly."
    ),
    "output": (
        "Most of the bill is tokens the model actually generated, so "
        "the harness around it is comparatively lean: savings here "
        "mean a cheaper model or shorter generations, not harness "
        "surgery."
    ),
    "subagent": (
        "Fan-out dominates the bill: check that every spawned "
        "sub-agent earns its keep, because each one re-pays the "
        "prefix and builds its own context from scratch."
    ),
}


def build_tax_insights(report: TaxReport) -> list[str]:
    """Short human-readable takeaways that fall out of the split."""
    insights: list[str] = []
    if report.total_cost == 0.0:
        insights.append(
            "No cost recorded in this log: every bucket is $0."
        )
        return insights

    largest = report.largest_bucket
    assert largest is not None  # total > 0 guarantees a largest bucket
    insights.append(
        f"{BUCKET_LABELS[largest]} is the largest bucket: "
        f"${report.bucket_cost(largest):.4f} "
        f"({report.bucket_share(largest):.0%} of the "
        f"${report.total_cost:.4f} bill). {_BUCKET_ADVICE[largest]}"
    )
    if largest == "prefix" and report.total_cached_tokens == 0:
        insights.append(
            "No cached input tokens were recorded, so the repeated "
            "prefix is billed at the full input rate on every round: "
            "engaging the prompt cache would discount the largest "
            "bucket directly."
        )
    if not report.subagents_marked:
        insights.append(
            "No record in this log carries an `agent` field, so "
            "sub-agent calls cannot be told apart from the root "
            "agent's own calls: the sub-agent bucket is $0.0000 and "
            "any sub-agent spend is counted inside the other buckets."
        )
    elif report.bucket_cost("subagent") == 0.0:
        insights.append(
            "Records carry `agent` fields, but no attempt names an "
            "agent other than its session's root agent: no sub-agent "
            "calls in this log."
        )
    return insights
