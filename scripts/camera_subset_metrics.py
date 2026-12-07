"""Compare the checks-only monitor watching six cameras vs. only CAM_FRONT + CAM_BACK on the same dev frames.

Report appendix A.1. Reads the per-frame logs of two runs (only the sensor-fault runs C1-C4, L1, L2, L4), checks that
both hold the same frames and labels, and prints E1/E2 metrics (mean ± std over seeds), recall and missed fallback by
fault location, and the false alarms on clean frames by blamed sensor. Log analysis only, no GPU:

    uv run python scripts/camera_subset_metrics.py outputs/eval/dev_checks_only \
        outputs/eval/analysis_2cam/dev_2cam > outputs/eval/analysis_2cam/summary.txt
"""

import argparse
import glob
import json
from collections import Counter

import numpy as np

from recoverdrive.metrics import e1_counts, e2_counts

SENSOR_FAULTS = {"C1", "C2", "C3", "C4", "L1", "L2", "L4"}
M = "checks_only"


def load(d):
    recs = []
    for f in glob.glob(f"{d}/runs/*.jsonl"):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if "error" not in r and r["run_fault"] in SENSOR_FAULTS:
                    recs.append(r)
    return recs


def where(label):
    s = label["sensor"]
    if s == "lidar":
        return "LiDAR"
    if s in ("camera:CAM_FRONT", "camera:CAM_BACK"):
        return s.split(":")[1]
    return "side cameras"


def stats(recs):
    out = {}
    for seed in sorted({r["seed"] for r in recs}):
        rs = [r for r in recs if r["seed"] == seed]
        pairs = [(r, r["methods"][M]) for r in rs]
        e1, e2 = e1_counts(pairs), e2_counts(pairs, True)
        row = {"F1": e1["F1"], "precision": e1["P"], "recall": e1["R"], "false alarm": e1["false_alarm"],
               "sensor acc": e1["sensor_acc"], "unnecessary": e2["unnecessary"], "missed": e2["missed"],
               "recovery": e2["rec_success"]}
        for loc in ("CAM_FRONT", "CAM_BACK", "side cameras", "LiDAR"):
            sub = [(r, o) for r, o in pairs if r["label"]["fault_id"] != "none" and where(r["label"]) == loc]
            row[f"recall {loc}"] = np.mean([o["alarm"] for _, o in sub]) if sub else None
            row[f"missed {loc}"] = e2_counts(sub, True)["missed"] if sub else None
            row[f"n {loc}"] = len(sub)
        for k, v in row.items():
            out.setdefault(k, []).append(v)
    return {k: (np.mean(v), np.std(v)) for k, v in out.items()}


def clean_flag_sources(recs):
    c = Counter()
    n = 0
    for r in recs:
        if r["label"]["fault_id"] != "none":
            continue
        n += 1
        o = r["methods"][M]
        if o["alarm"]:
            c[o["pred_sensor"]] += 1
    return n, c


def key(r):
    return r["scene"], r["run_fault"], r["seed"], r["frame_idx"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("six", help="run folder of the monitor that watches all six cameras")
    p.add_argument("two", help="run folder of the monitor that watches only CAM_FRONT and CAM_BACK")
    args = p.parse_args()

    six, two = load(args.six), load(args.two)
    assert sorted(map(key, six)) == sorted(map(key, two)), "frame sets differ"
    assert all(a["label"] == b["label"] for a, b in zip(sorted(six, key=key), sorted(two, key=key))), "labels differ"
    print(f"same {len(six)} frames and labels in both runs (seeds {sorted({r['seed'] for r in six})})\n")
    S6, S2 = stats(six), stats(two)
    print(f"{'metric':24s} {'6 cameras':>16s} {'front+back':>16s}")
    for k in S6:
        a, b = S6[k], S2[k]
        if k.startswith("n "):
            print(f"{k:24s} {a[0]:16.0f} {b[0]:16.0f}")
        else:
            print(f"{k:24s} {a[0]:9.3f} ± {a[1]:.3f} {b[0]:9.3f} ± {b[1]:.3f}")
    for name, recs in (("6 cameras", six), ("front+back", two)):
        n, c = clean_flag_sources(recs)
        print(f"\nfalse alarms on {n} clean frames, {name}: {sum(c.values())} -> by blamed sensor {dict(c.most_common())}")


if __name__ == "__main__":
    main()
