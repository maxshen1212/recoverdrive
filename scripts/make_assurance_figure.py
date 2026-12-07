"""Draw the assurance case of RecoverDrive in Goal Structuring Notation (GSN): docs/media/assurance_case.png.

Numbers come from the generated result files, so the figure can be redrawn after new runs:

    uv run python scripts/make_assurance_figure.py \
        --requirements /data/maxshen/recoverdrive/report_figures/requirements.json \
        --formal /data/maxshen/recoverdrive/report_figures/formal.json \
        --e2 /data/maxshen/recoverdrive/report_figures/summary.json \
        --falsify /data/maxshen/recoverdrive/outputs/falsify/nuscenes_{cpu,gpu}_v1/trials.jsonl \
        --carla /data/maxshen/recoverdrive/outputs/falsify/carla_v1_*/trials.jsonl
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

INK, MUTED, EDGE = "#1b2230", "#4d5664", "#5b6270"
FILL = {"goal": ("#e8f0fb", "#2f6db5"), "strategy": ("#f3f3f3", "#7a7a7a"), "evidence": ("#eaf2ea", "#4f7a52"),
        "context": ("#fff2dd", "#c27400"), "assumption": ("#fbeaea", "#a94442")}
W, H = 1840, 1180
LINE_H = 21  # approximate height of one text line at fontsize 11.5, in canvas units
AGENT_FAULTS = ("A1", "A2", "A3")


def label(ax, x, cy, tag, text, width, size=11.5):
    """Tag and wrapped text, centered vertically on cy."""
    wrapped = textwrap.fill(text, width, break_on_hyphens=False)
    block = (wrapped.count("\n") + 1) * LINE_H + 22
    top = cy - block / 2
    ax.text(x, top + 16, tag, ha="center", va="bottom", fontsize=12, weight="bold", color=INK)
    ax.text(x, top + 24, wrapped, ha="center", va="top", fontsize=size, color=MUTED, linespacing=1.35)


def node(ax, kind, cx, cy, w, h, tag, text, wrap):
    fill, edge = FILL[kind]
    if kind in ("goal", "context"):
        rounding = 0 if kind == "goal" else 18
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                    fc=fill, ec=edge, lw=2.0))
    elif kind == "strategy":
        s = 30
        ax.add_patch(Polygon([(cx - w / 2 + s, cy - h / 2), (cx + w / 2 + s, cy - h / 2),
                              (cx + w / 2 - s, cy + h / 2), (cx - w / 2 - s, cy + h / 2)], fc=fill, ec=edge, lw=2.0))
    else:
        ax.add_patch(Ellipse((cx, cy), w, h, fc=fill, ec=edge, lw=2.0))
    label(ax, cx, cy, tag, text, wrap)
    return cx, cy, w, h


def arrow(ax, start, end, dashed=False):
    """Solid arrow = "supported by"; dashed arrow with a hollow head = "in context of"."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17, color=EDGE, lw=1.5,
                                 fc="white" if dashed else EDGE, ls=(0, (5, 3)) if dashed else "-",
                                 shrinkA=0, shrinkB=0))


def bottom(n):
    return n[0], n[1] + n[3] / 2


def top(n, dx=0.0):
    return n[0] + dx, n[1] - n[3] / 2


def agent_unnecessary(e2_rows: list[dict], method: str) -> float:
    """Unnecessary fallback (share of frames) of a method on the test split, averaged over the agent faults A1-A3."""
    vals = [r["unnecessary"] for r in e2_rows if r["method"] == method and r["fault"] in AGENT_FAULTS]
    if len(vals) != len(AGENT_FAULTS):
        raise SystemExit(f"{method}: expected one E2 row per agent fault, found {len(vals)}")
    return sum(vals) / len(vals)


def numbers(req_path: Path, formal_path: Path, e2_path: Path, falsify_paths: list[Path],
            carla_paths: list[Path]) -> dict:
    req = json.loads(req_path.read_text())
    formal = json.loads(formal_path.read_text())
    e2_rows = json.loads(e2_path.read_text())["test_main"]["e2"]
    cross = req["nuscenes"]["cross_check"]["ours_full"]
    # Episode-level R1 bounds of the sensor faults only: under an agent fault, continuing is acceptable, so R1 cannot
    # be violated there.
    sensor_bounds = [r["upper"] for r in req["nuscenes"]["bounds"]["ours_full"] if r["fault_id"] not in AGENT_FAULTS]
    proved = [r["name"] for r in formal["shield"] if r["holds"]]
    ctrl = [r["name"] for r in formal["controller"] if r["holds"]]
    all_ctrl = [r["name"] for r in formal["controller"]]
    out = {"missed": cross["missed_frames"] / cross["frames"], "worst_bound": max(sensor_bounds),
           "proved": proved, "ctrl": ctrl,
           "ctrl_text": f"{all_ctrl[0]}-{all_ctrl[-1]}" if ctrl == all_ctrl else ", ".join(ctrl),
           "states": formal["controller_states"],
           "unn_full": agent_unnecessary(e2_rows, "ours_full"), "unn_detect": agent_unnecessary(e2_rows, "ours_detect"),
           "fals": None, "carla": None}
    rows = [json.loads(line) for p in falsify_paths if p.exists() for line in p.read_text().splitlines() if line]
    if rows:
        out["fals"] = {s: (sum(not r["satisfied"] for r in rows if r["sampler"] == s),
                           sum(r["sampler"] == s for r in rows)) for s in ("random", "tpe")}
    runs = [json.loads(line) for p in carla_paths if p.exists() for line in p.read_text().splitlines() if line]
    if runs:
        out["carla"] = (sum(not r["satisfied"] for r in runs), len(runs), sum(bool(r["collision"]) for r in runs))
    return out


def draw(n: dict, out: Path) -> None:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    g0 = node(ax, "goal", 760, 110, 780, 130, "G0",
              "Under the faults C1-C4, L1, L2, L4 and A1-A3, and within assumptions AS1-AS4, the vehicle meets R1-R6 "
              "whenever the monitor detects the fault correctly; violations caused by detection errors are measured "
              "and bounded (G2).", 80)
    c0 = node(ax, "context", 1500, 110, 560, 180, "CX0",
              "R1-R6 in STL: missed / unnecessary fallback, recovery, front-fault reaction, TTC braking, no restore "
              "while faulty. AS1 single fault, AS2 calibration, AS3 >= 2 reference objects, AS4 oracle LiDAR.", 62)
    s0 = node(ax, "strategy", 760, 300, 940, 100, "ST0",
              "Argue over the four parts: the shield, the monitor's detection, the closed loop, and VLM failures.", 96)
    gy, gw, gh = 500, 340, 150
    goals = [
        node(ax, "goal", 230, gy, gw, gh, "G1", "The shield picks an acceptable action whenever the fault is "
             "detected (and nothing else is alarmed).", 36),
        node(ax, "goal", 640, gy, gw, gh, "G2", "The monitor detects faults that need a fallback often enough.",
             36),
        node(ax, "goal", 1110, gy, gw, gh, "G3", "R1-R6 are checked on every logged run, and every "
             "violation found by search is explained.", 36),
        node(ax, "goal", 1590, gy, gw, gh, "G4", "Failures of the VLM itself (corrupted output, wrong answer, timeout) "
             "are contained.", 36),
    ]
    a1 = node(ax, "assumption", 440, 720, 250, 160, "AS5",
              "The fault is detected. SH1 needs it; without it, SH6a and SH6b fail (false alarm, missed fault).", 26)
    ey, eh = 950, 300
    fals = n["fals"]
    fals_text = ("Falsification, checks-only. nuScenes dev: "
                 f"random {fals['random'][0]:,}/{fals['random'][1]:,}, TPE {fals['tpe'][0]:,}/{fals['tpe'][1]:,} "
                 "trials violate R1-R6" if fals else "Falsification: pending")
    if n["carla"]:
        v, total, coll = n["carla"]
        fals_text += f"; CARLA: {v}/{total} runs violate R4/R5 ({coll} collision{"" if coll == 1 else "s"})"
    fals_text += (". Every class traced to the checks' evidence, an assumption or a design choice; no logic bug."
                  if fals else ".")
    evidence = [
        node(ax, "evidence", 215, ey, 300, eh, "Sn1",
             f"Exhaustive check of the real shield: {', '.join(n['proved'])} hold on every case.", 28),
        node(ax, "evidence", 565, ey, 370, eh, "Sn2",
             f"Frozen test split: missed fallback on {n['missed']:.1%} of frames; the 95% Clopper-Pearson upper bound "
             "on the share of episodes that violate R1 (a missed fallback lasting 2+ steps) is at most "
             f"{n['worst_bound']:.0%} per sensor fault type.", 32),
        node(ax, "evidence", 895, ey, 260, eh, "Sn3",
             "R1-R6 checked on every logged run (E2 test split, E3 CARLA closed loop).", 26),
        node(ax, "evidence", 1230, ey, 380, eh, "Sn4", fals_text, 33),
        node(ax, "evidence", 1615, ey, 360, eh, "Sn5",
             f"Controller model checking ({n['states']} states): {n['ctrl_text']} hold; "
             + ("RC4: a VLM with no valid answer is isolated. " if "RC4" in n["ctrl"] else "")
             + f"A1-A3 test runs: unnecessary fallback {n['unn_full']:.0%} with recovery vs "
             f"{n['unn_detect']:.0%} without (Ours-detect).", 33),
    ]

    arrow(ax, bottom(g0), top(s0))
    arrow(ax, (g0[0] + g0[2] / 2, g0[1]), (c0[0] - c0[2] / 2, c0[1]), dashed=True)
    for g in goals:
        arrow(ax, bottom(s0), top(g))
    arrow(ax, (goals[0][0] + 120, goals[0][1] + gh / 2), (a1[0] - 70, a1[1] - 65), dashed=True)
    for g, e in ((goals[0], evidence[0]), (goals[1], evidence[1]), (goals[3], evidence[4])):
        arrow(ax, bottom(g), top(e))
    arrow(ax, (goals[2][0] - 80, goals[2][1] + gh / 2), top(evidence[2]))
    arrow(ax, (goals[2][0] + 80, goals[2][1] + gh / 2), top(evidence[3]))

    legend = [("goal", "goal (claim)"), ("strategy", "strategy"), ("evidence", "solution (evidence)"),
              ("context", "context"), ("assumption", "assumption")]
    for i, (kind, text) in enumerate(legend):
        fill, edge = FILL[kind]
        x = 60 + i * 300
        ax.add_patch(FancyBboxPatch((x, 1132), 26, 26, boxstyle="round,pad=0,rounding_size=4", fc=fill, ec=edge,
                                    lw=1.6))
        ax.text(x + 38, 1145, text, va="center", fontsize=12, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--requirements", type=Path, required=True)
    p.add_argument("--formal", type=Path, required=True)
    p.add_argument("--e2", type=Path, required=True,
                   help="report_figures/summary.json (test-split E2 rows: unnecessary fallback per method and fault)")
    p.add_argument("--falsify", type=Path, nargs="*", default=[], help="trials.jsonl of nuScenes falsification runs")
    p.add_argument("--carla", type=Path, nargs="*", default=[], help="trials.jsonl of CARLA falsification runs")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs/media/assurance_case.png")
    args = p.parse_args()
    draw(numbers(args.requirements, args.formal, args.e2, args.falsify, args.carla), args.out)
    print(args.out)


if __name__ == "__main__":
    main()
