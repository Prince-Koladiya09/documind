"""Token pricing, cost estimation and per-run budget cap."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from app.core.config import ROOT

PRICING_FILE = ROOT / "configs" / "pricing.yaml"


class BudgetExceeded(RuntimeError):
    """Raised when a benchmark run exceeds its hard budget cap."""


@lru_cache(maxsize=4)
def load_pricing(path: str | None = None) -> dict:
    p = Path(path) if path else PRICING_FILE
    if not p.exists():
        return {"models": {}}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {"models": {}}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate USD cost. Matches the first pricing key that is a substring of the model id."""
    models = load_pricing().get("models", {})
    lowered = model.lower()
    for key, price in models.items():
        if key.lower() in lowered:
            return (tokens_in * price["input_per_1m"] + tokens_out * price["output_per_1m"]) / 1_000_000
    return 0.0


class CostTracker:
    """Accumulates spend and enforces a hard budget (``None`` = unlimited)."""

    def __init__(self, budget_usd: float | None = None) -> None:
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.calls = 0

    def add(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd
        self.calls += 1
        if self.budget_usd is not None and self.spent_usd > self.budget_usd:
            raise BudgetExceeded(f"Budget cap ${self.budget_usd:.2f} exceeded (spent ${self.spent_usd:.4f}).")
