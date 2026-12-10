"""First-call statistics of the diagnosis agent from the logged runs of one evaluation.

Counts the frames without agent faults (A1 to A3), how many first VLM answers were invalid
(empty reply or request timeout) and the wall-clock latency of the first call. The report
quotes these numbers for the Thinking model (61 of 1,370 first answers invalid; mean latency)
next to the Instruct model, both on test seed 0 (Section 6.7).

    uv run python scripts/vlm_call_stats.py outputs/eval/test_abl_thinking
    uv run python scripts/vlm_call_stats.py outputs/eval/test_final --seed 0
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

AGENT_FAULTS = {"A1", "A2", "A3"}


def first_attempts(run_dir: Path, seed: int, method: str) -> list[dict]:
    """First VLM attempt of every logged frame that has no agent fault."""
    attempts = []
    for path in sorted((run_dir / "runs").glob(f"*_s{seed}.jsonl")):
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if rec["label"]["fault_id"] in AGENT_FAULTS:
                continue
            attempts.append(rec["methods"][method]["extra"]["attempts"][0])
    return attempts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="evaluation output directory, e.g. outputs/eval/test_abl_thinking")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="ours_full")
    args = ap.parse_args()

    attempts = first_attempts(args.run_dir, args.seed, args.method)
    invalid = [a for a in attempts if not a["valid"]]
    reasons = Counter("timeout" if a["timeout"] else "empty reply" for a in invalid)
    lat = [a["latency_s"] for a in attempts]
    print(f"{args.run_dir.name}, seed {args.seed}, method {args.method}")
    print(f"frames without agent faults: {len(attempts)}")
    print(f"invalid first answers: {len(invalid)} ({dict(reasons)})")
    print(f"first-call latency (s): mean {statistics.mean(lat):.1f}, median {statistics.median(lat):.1f}")


if __name__ == "__main__":
    main()
