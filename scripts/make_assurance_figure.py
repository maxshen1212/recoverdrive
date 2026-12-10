"""Draw the assurance case of RecoverDrive in Goal Structuring Notation (GSN): docs/media/assurance_case.png.

Numbers come from the generated result files, so the figure can be redrawn after new runs:

    uv run python scripts/make_assurance_figure.py \
        --requirements /data/maxshen/recoverdrive/report_figures/requirements.json \
        --formal /data/maxshen/recoverdrive/report_figures/formal.json \
        --e2 /data/maxshen/recoverdrive/report_figures/summary.json \
        --falsify /data/maxshen/recoverdrive/outputs/falsify/nuscenes_{cpu,gpu}_v1/trials.jsonl \
        --carla /data/maxshen/recoverdrive/outputs/falsify/carla_v1_*/trials.jsonl

The canvas is the printed size of the figure in the report (467.8 pt wide), so every font size below is the printed
size in points. The PNG keeps the aspect ratio 1840:1180 of earlier versions. Box text is wrapped by measuring the
real text width.
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

INK, MUTED, EDGE = "#1b2230", "#4d5664", "#5b6270"
FILL = {"goal": ("#e8f0fb", "#2f6db5"), "strategy": ("#f3f3f3", "#7a7a7a"), "evidence": ("#eaf2ea", "#4f7a52"),
        "context": ("#fff2dd", "#c27400"), "assumption": ("#fbeaea", "#a94442")}
W, H = 467.8, 467.8 * 1180 / 1840  # canvas in printed points (300 pt high)
TITLE, SUB = 7.6, 6.7  # printed font sizes in points
LH = 7.6  # line pitch of the box text
SKEW = 8.0  # slant of the strategy parallelogram
AGENT_FAULTS = ("A1", "A2", "A3")
REG: list = []  # (text artist, containing rectangle), used by check()


def compress(names: list[str]) -> str:
    """['SH1', 'SH2', 'SH3', 'SH4', 'SH5', 'SH7'] -> 'SH1–SH5, SH7' (runs of three or more consecutive numbers)."""
    parts, i = [], 0
    while i < len(names):
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", names[i])
        j = i
        while m and j + 1 < len(names):
            nxt = re.fullmatch(r"([A-Za-z]+)(\d+)", names[j + 1])
            if not (nxt and nxt.group(1) == m.group(1) and int(nxt.group(2)) == int(names[j][len(m.group(1)):]) + 1):
                break
            j += 1
        parts.append(f"{names[i]}–{names[j]}" if j - i >= 2 else ", ".join(names[i:j + 1]))
        i = j + 1
    return ", ".join(parts)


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
           "ctrl_text": f"{all_ctrl[0]}–{all_ctrl[-1]}" if ctrl == all_ctrl else ", ".join(ctrl),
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


class Canvas:
    """Axes in printed points plus text measurement, wrapping and the GSN node shapes."""

    def __init__(self, out_px_width: int):
        self.fig = plt.figure(figsize=(W / 72, H / 72), dpi=out_px_width / (W / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.rend = self.fig.canvas.get_renderer()

    def width(self, s: str, size: float = SUB, weight: str = "normal") -> float:
        w, _, _ = self.rend.get_text_width_height_descent(s, FontProperties(size=size, weight=weight), False)
        return w * 72 / self.fig.dpi

    def wrap(self, text: str, avail: float) -> list[str]:
        lines, cur = [], ""
        for word in text.split(" "):  # split on plain spaces only: a no-break space keeps a number with its unit
            trial = f"{cur} {word}".strip()
            if cur and self.width(trial) > avail:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        return lines + [cur] if cur else lines

    def plan(self, kind: str, x: float, w: float, tag: str, text: str) -> dict:
        """Wrap the text for a node of width w; the node height follows from the number of lines."""
        pad = 4.5 + (SKEW if kind == "strategy" else 0)
        lines = self.wrap(text, w - 2 * pad)
        return {"kind": kind, "x": x, "w": w, "tag": tag, "lines": lines, "need": 16.2 + LH * len(lines)}

    def put(self, p: dict, y: float, h: float | None = None) -> tuple[float, float, float, float]:
        """Draw a planned node at y with height h (default: its natural height); returns (x, y, w, h)."""
        kind, x, w = p["kind"], p["x"], p["w"]
        h = h or p["need"]
        fill, edge = FILL[kind]
        if kind == "goal":
            self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fill, ec=edge, lw=1.0))
        elif kind == "context":
            self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", fc=fill, ec=edge,
                                             lw=1.0))
        elif kind in ("evidence", "assumption"):  # drawn as rounded boxes: ellipses waste too much of the text area
            self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", fc=fill, ec=edge,
                                             lw=1.0))
        else:  # strategy
            self.ax.add_patch(Polygon([(x + SKEW, y), (x + w, y), (x + w - SKEW, y + h), (x, y + h)], fc=fill, ec=edge,
                                      lw=1.0))
        block = 9.0 + 3.0 + LH * len(p["lines"]) - 1.5
        top = y + (h - block) / 2 + 0.6
        rect = (x, y, x + w, y + h)
        t = self.ax.text(x + w / 2, top, p["tag"], ha="center", va="top", fontsize=TITLE, weight="bold", color=INK)
        s = self.ax.text(x + w / 2, top + 10.2, "\n".join(p["lines"]), ha="center", va="top", fontsize=SUB,
                         color=MUTED, linespacing=1.13)
        REG.extend([(t, rect), (s, rect)])
        return x, y, w, h

    def arrow(self, pts, dashed: bool = False) -> None:
        """Solid arrow = "supported by"; dashed arrow with a hollow head = "in context of"."""
        last = pts[-2:]
        if dashed:  # dashed shaft, then a solid hollow head
            (x0, y0), (x1, y1) = last
            d = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1e-6)
            tail = (x1 - (x1 - x0) / d * 0.6, y1 - (y1 - y0) / d * 0.6)
            for a, b in pairwise(pts[:-1]):
                self.ax.plot([a[0], b[0]], [a[1], b[1]], color=EDGE, lw=0.9, ls=(0, (3.5, 2.5)), solid_capstyle="butt")
            self.ax.plot([x0, tail[0]], [y0, tail[1]], color=EDGE, lw=0.9, ls=(0, (3.5, 2.5)), solid_capstyle="butt")
            self.ax.add_patch(FancyArrowPatch(tail, (x1, y1), arrowstyle="-|>", mutation_scale=8, color=EDGE, lw=0.9,
                                              fc="white", shrinkA=0, shrinkB=0))
            return
        for a, b in pairwise(pts[:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=EDGE, lw=0.9, solid_capstyle="round")
        self.ax.add_patch(FancyArrowPatch(last[0], last[1], arrowstyle="-|>", mutation_scale=7.5, color=EDGE, lw=0.9,
                                          fc=EDGE, shrinkA=0, shrinkB=0))


def bottom(n, dx=0.0):
    return n[0] + n[2] / 2 + dx, n[1] + n[3]


def top(n, dx=0.0):
    return n[0] + n[2] / 2 + dx, n[1]


def check(c: Canvas) -> None:
    """Warn about text that leaves its node, leaves the canvas or overlaps other text."""
    c.fig.canvas.draw()
    inv = c.ax.transData.inverted()
    boxes = []
    for t, rect in REG:
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(c.rend).get_points())
        y0, y1 = min(y0, y1), max(y0, y1)
        boxes.append((x0, y0, x1, y1, t.get_text().replace("\n", " ")[:30]))
        if rect and (x0 < rect[0] + 2 or x1 > rect[2] - 2 or y0 < rect[1] + 1 or y1 > rect[3] - 1):
            print(f"  TEXT OUTSIDE NODE: {t.get_text()[:30]!r} text={x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f} node={rect}")
        if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1:
            print(f"  TEXT AT EDGE: {t.get_text()[:30]!r} {x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}")
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                print(f"  TEXT OVERLAP: {a[4]!r} / {b[4]!r}")


def draw(n: dict, out: Path) -> None:
    REG.clear()
    c = Canvas(2760)  # 2760 px wide, as before
    X0, X1 = 3.0, W - 3.0

    # column layout: the evidence nodes sit right under the goals they support
    w1, gap1, gx = 98.0, 12.0, 5.0
    w2, w3, w4 = 88.0, 55.8, 90.0
    x1 = X0
    x2 = x1 + w1 + gap1
    x3 = x2 + w2 + gx
    x4 = x3 + w3 + gx
    x5 = x4 + w4 + gx
    w5 = X1 - x5

    # texts
    fals = n["fals"]
    fals_text = ("Falsification, checks-only. nuScenes dev: "
                 f"random {fals['random'][0]:,}/{fals['random'][1]:,}, TPE {fals['tpe'][0]:,}/{fals['tpe'][1]:,} "
                 "trials violate R1–R6" if fals else "Falsification: pending")
    if n["carla"]:
        v, total, coll = n["carla"]
        fals_text += f"; CARLA: {v}/{total} runs violate R4/R5 ({coll} collision{'' if coll == 1 else 's'})"
    fals_text += (". Every class traced to evidence, an assumption or a design choice; no logic bug."
                  if fals else ".")
    sn2 = (f"Frozen test split: missed fallback on {n['missed']:.1%} of frames. Upper end of the two-sided 95% "
           "Clopper–Pearson interval for the share of episodes violating R1 (a missed fallback lasting 2+ steps): "
           f"at most {n['worst_bound']:.0%} for every sensor fault type.")
    sn5 = (f"Controller model checking ({n['states']} states): {n['ctrl_text']} hold. "
           + ("RC4 proves that a VLM with no valid answer is isolated (A1, A3). " if "RC4" in n["ctrl"] else "")
           + "The vote against wrong answers (A2) is measured, not proved: A1–A3 test runs, unnecessary fallback "
           f"{n['unn_full']:.0%} with recovery vs {n['unn_detect']:.0%} without (Ours-detect).")

    # ---- row A: GL0 and its context
    g0w = 264.0
    g0 = c.plan("goal", X0, g0w, "GL0",
                "Under faults C1–C4, L1, L2, L4 and A1–A3 and assumptions AS1–AS4, the vehicle meets R1–R6 whenever "
                "the monitor detects the fault correctly (proved only for the action part of R4 and R5, not their "
                "speed or gap bound); violations caused by detection errors are measured and bounded (GL2).")
    cx0 = c.plan("context", X0 + g0w + 10.5, X1 - (X0 + g0w + 10.5), "CX0",
                 "R1–R6 in STL: missed / unnecessary fallback, recovery, front-fault reaction, TTC braking, no "
                 "restore while faulty. AS1 single fault, AS2 calibration, AS3 ≥ 2 reference objects, AS4 oracle "
                 "LiDAR.")
    rowA = max(g0["need"], cx0["need"])
    y = 3.0
    g0n = c.put(g0, y, rowA)
    cx0n = c.put(cx0, y, rowA)
    y += rowA + 13

    # ---- row B: strategy
    st0 = c.plan("strategy", X0, g0w, "ST0",
                 "Argue over the four parts: the shield, the monitor's detection, the closed loop, and VLM failures.")
    st0n = c.put(st0, y)
    y += st0n[3] + 17

    # ---- row C: goals (GL1 reaches over the gap, so that its text fits in five lines)
    goals_p = [
        c.plan("goal", x1, 114.0, "GL1", "The shield picks an acceptable action whenever the fault is detected (AS5) and "
               "nothing else is alarmed, if four sensors cover every sensor role."),
        c.plan("goal", x1 + 114 + 6, x2 + w2 - (x1 + 120), "GL2", "The monitor detects faults that need a fallback "
               "often enough."),
        c.plan("goal", x3, x5 - gx - x3, "GL3", "R1–R6 are checked on every logged run, and every violation found by "
               "search is explained."),
        c.plan("goal", x5, w5, "GL4", "Failures of the VLM itself (corrupted output, wrong answer, timeout) are "
               "handled by the controller."),
    ]
    rowC = max(p["need"] for p in goals_p)
    goals = [c.put(p, y, rowC) for p in goals_p]
    y += rowC + 15

    # ---- row D: evidence (and the assumption AS5 under Sn1)
    sn1_p = c.plan("evidence", x1, w1, "Sn1", f"Exhaustive check of the real shield: {compress(n['proved'])} hold on "
                   "every case.")
    as5_p = c.plan("assumption", x1, w1, "AS5", "The fault is detected and isolated correctly. SH1 needs it; "
                   "without it, SH6a and SH6b fail (false alarm, missed fault).")
    ev_p = [
        c.plan("evidence", x2, w2, "Sn2", sn2),
        c.plan("evidence", x3, w3, "Sn3", "R1–R6 checked on every logged run (E2 test split, E3 CARLA closed loop)."),
        c.plan("evidence", x4, w4, "Sn4", fals_text),
        c.plan("evidence", x5, w5, "Sn5", sn5),
    ]
    sep = 6.0
    rowD = max([p["need"] for p in ev_p] + [sn1_p["need"] + sep + as5_p["need"]])
    extra = rowD - (sn1_p["need"] + sep + as5_p["need"])
    sn1 = c.put(sn1_p, y, sn1_p["need"] + extra / 2)
    as5 = c.put(as5_p, y + sn1[3] + sep, as5_p["need"] + extra / 2)
    ev = [c.put(p, y, rowD) for p in ev_p]
    y += rowD

    # ---- arrows
    c.arrow([bottom(g0n), top(st0n, (g0n[0] + g0n[2] / 2) - (st0n[0] + st0n[2] / 2))])
    c.arrow([(g0n[0] + g0n[2], g0n[1] + g0n[3] / 2), (cx0n[0], g0n[1] + g0n[3] / 2)], dashed=True)
    sx, sy = g0n[0] + g0n[2] / 2, st0n[1] + st0n[3]
    for g in goals:
        c.arrow([(sx, sy), top(g)])
    c.arrow([(sn1[0] + sn1[2] / 2, goals[0][1] + goals[0][3]), top(sn1)])
    c.arrow([(ev[0][0] + ev[0][2] / 2, goals[1][1] + goals[1][3]), top(ev[0])])
    c.arrow([(ev[1][0] + ev[1][2] / 2, goals[2][1] + goals[2][3]), top(ev[1])])
    c.arrow([(ev[2][0] + ev[2][2] / 2, goals[2][1] + goals[2][3]), top(ev[2])])
    c.arrow([bottom(goals[3]), top(ev[3])])
    xg = x1 + w1 + gap1 / 2
    c.arrow([(xg, goals[0][1] + goals[0][3]), (xg, as5[1] + as5[3] / 2), (as5[0] + as5[2], as5[1] + as5[3] / 2)],
            dashed=True)

    # ---- legend: the node shapes of the figure, spread over the width
    ly = H - 11.5
    items = [("goal", "goal (claim)"), ("strategy", "strategy"), ("evidence", "solution (evidence)"),
             ("context", "context"), ("assumption", "assumption")]
    sw = 14.0
    widths = [c.width(text) for _, text in items]
    space = (W - 2 * X0 - sum(w + sw + 4 for w in widths)) / (len(items) - 1)
    lx = X0
    for (kind, text), w in zip(items, widths):
        fill, edge = FILL[kind]
        if kind == "strategy":
            c.ax.add_patch(Polygon([(lx + 3, ly), (lx + sw, ly), (lx + sw - 3, ly + 8), (lx, ly + 8)], fc=fill, ec=edge,
                                   lw=0.9))
        else:
            style = {"goal": "square,pad=0", "context": "round,pad=0,rounding_size=2",
                     "evidence": "round,pad=0,rounding_size=4", "assumption": "round,pad=0,rounding_size=4"}[kind]
            c.ax.add_patch(FancyBboxPatch((lx, ly), sw, 8, boxstyle=style, fc=fill, ec=edge, lw=0.9))
        t = c.ax.text(lx + sw + 4, ly + 4, text, va="center", fontsize=SUB, color=INK)
        REG.append((t, None))
        lx += sw + 4 + w + space
    print(f"  rows end at y={y:.1f}; legend at y={ly:.1f}; canvas {H:.1f}")
    check(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.fig.savefig(out, facecolor="white")
    plt.close(c.fig)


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
