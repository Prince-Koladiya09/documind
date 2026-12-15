"""Compare the LLM judge against 20 human-labelled answers and report agreement (FR-27).

Input JSONL (one per line): {"question", "gold_answer", "context", "answer", "human": {"correctness": 1-5}}
    python -m scripts.calibrate_judge data/judge_calibration.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.llm.gemini import GeminiClient
from eval.judge import Judge, calibration_report


def main(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    judge = Judge(GeminiClient.for_tier("pro", get_settings()))
    human, auto = [], []
    for r in rows:
        j = judge.score(r["question"], r.get("gold_answer"), r.get("context", ""), r["answer"])
        human.append(r["human"])
        auto.append({"correctness": j.correctness})
    print(json.dumps(calibration_report(human, auto), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
