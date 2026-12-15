"""LLM-as-judge with a fixed rubric, temperature 0 and JSON-schema output (FR-26), plus calibration (FR-27)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from app.llm.base import LLMClient
from app.prompts.templates import JUDGE_SCHEMA, JUDGE_SYSTEM, JUDGE_TEMPLATE


@dataclass
class JudgeResult:
    faithfulness: float
    relevance: int
    correctness: int
    abstained: bool
    unsupported_claims: int
    reasoning: str
    cost_usd: float = 0.0


class Judge:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm  # should be a Pro-tier model, ideally different from the one being evaluated

    def score(self, question: str, gold_answer: str | None, context: str, answer: str) -> JudgeResult:
        prompt = JUDGE_TEMPLATE.format(
            question=question,
            gold_answer=gold_answer or "UNANSWERABLE",
            context=context or "(no context)",
            answer=answer,
        )
        resp = self.llm.generate(prompt, system=JUDGE_SYSTEM, temperature=0.0, json_schema=JUDGE_SCHEMA)
        text = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = {}
        return JudgeResult(
            faithfulness=float(min(1.0, max(0.0, d.get("faithfulness", 0.0)))),
            relevance=int(min(5, max(1, d.get("relevance", 1)))),
            correctness=int(min(5, max(1, d.get("correctness", 1)))),
            abstained=bool(d.get("abstained", False)),
            unsupported_claims=int(d.get("unsupported_claims", 0)),
            reasoning=str(d.get("reasoning", "")),
            cost_usd=resp.cost_usd,
        )


def calibration_report(human: list[dict], judge: list[dict], within: int = 1) -> dict:
    """Agreement between human and judge labels on the same items (1-5 correctness scores).

    Returns exact agreement, within-``within`` agreement and Cohen's kappa.
    """
    assert len(human) == len(judge) and human, "need equal, non-empty label lists"
    h = [int(x["correctness"]) for x in human]
    j = [int(x["correctness"]) for x in judge]
    n = len(h)
    exact = sum(a == b for a, b in zip(h, j)) / n
    near = sum(abs(a - b) <= within for a, b in zip(h, j)) / n
    cats = sorted(set(h) | set(j))
    po = exact
    pe = sum((h.count(c) / n) * (j.count(c) / n) for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "exact_agreement": exact, f"within_{within}_agreement": near, "cohens_kappa": kappa}
