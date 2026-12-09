"""Draw the system data-flow block diagram (docs/media/dataflow.png): what goes in and out of every module, the
diagnosis-agent variants, and the verification loop (STL requirements, falsification, proofs).

Run: uv run python scripts/make_dataflow_figure.py [--out docs/media/dataflow.png]
Same visual style as scripts/make_architecture_figure.py. The canvas is the printed size of the figure in the report
(467.8 pt wide), so every font size below is the printed size in points; the PNG keeps the aspect ratio 1700:1290 of
earlier versions.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STYLE = {  # (fill, edge)
    "code": ("#e8f0fb", "#2f6db5"),  # deterministic Python
    "vlm": ("#fff2dd", "#c27400"),  # Qwen3-VL call
    "data": ("#eaf2ea", "#4f7a52"),  # data source, simulator or output
    "eval": ("#f3f3f3", "#7a7a7a"),  # evaluation and verification only (dashed)
}
INK, MUTED, EDGE = "#1b2230", "#4d5664", "#5b6270"
W, H = 467.8, 467.8 * 1290 / 1700  # canvas in printed points; same aspect ratio as the old 1700 x 1290 figure
TITLE, SUB = 7.6, 6.7  # printed font sizes in points
LH = 7.6  # line pitch of the sub text
REG: list = []  # (text artist, containing rectangle or None), used by check()
RECTS: list = []  # rectangles of all boxes, used by check()


def box(ax, x, y, w, kind, title, sub="", dashed=False):
    """Rounded box with a bold title and a few lines of sub text; returns (x, y, w, h)."""
    fill, edge = STYLE[kind]
    n = sub.count("\n") + 1 if sub else 0
    h = 16.2 + LH * n if sub else 18.0
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3.5", fc=fill, ec=edge,
                                lw=1.0, ls=(0, (4, 2.5)) if dashed else "-"))
    rect = (x, y, x + w, y + h)
    RECTS.append(rect)
    t = ax.text(x + w / 2, y + 3.4, title, ha="center", va="top", fontsize=TITLE, weight="bold", color=INK)
    REG.append((t, rect))
    if sub:
        s = ax.text(x + w / 2, y + 13.2, sub, ha="center", va="top", fontsize=SUB, color=MUTED, linespacing=1.13)
        REG.append((s, rect))
    return x, y, w, h


def arrow(ax, pts, label=None, label_xy=None, ha="left", dashed=False):
    """Polyline from pts[0] to pts[-1] with an arrowhead at the end."""
    ls = (0, (3.5, 2.5)) if dashed else "-"
    for a, b in pairwise(pts[:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=EDGE, lw=0.9, ls=ls, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, color=EDGE, lw=0.9,
                                 linestyle=ls, shrinkA=0, shrinkB=0))
    if label:
        t = ax.text(*label_xy, label, ha=ha, va="center", fontsize=SUB, color=MUTED, style="italic",
                    linespacing=1.1)
        REG.append((t, None))


def check(fig, ax) -> None:
    """Warn about text that leaves its box, leaves the canvas, sits on a box or overlaps other text."""
    fig.canvas.draw()
    inv = ax.transData.inverted()
    rend = fig.canvas.get_renderer()
    boxes = []
    for t, rect in REG:
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(rend).get_points())
        y0, y1 = min(y0, y1), max(y0, y1)
        boxes.append((x0, y0, x1, y1, t.get_text().replace("\n", " ")[:30]))
        if rect and (x0 < rect[0] + 2 or x1 > rect[2] - 2 or y0 < rect[1] + 1 or y1 > rect[3] - 1):
            print(f"  TEXT OUTSIDE BOX: {t.get_text()[:30]!r} text={x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f} box={rect}")
        if rect is None:  # a label must not touch any box
            for r in RECTS:
                if x0 < r[2] and r[0] < x1 and y0 < r[3] and r[1] < y1:
                    print(f"  LABEL ON BOX: {t.get_text()[:30]!r} text={x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f} box={r}")
        if x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1:
            print(f"  TEXT AT EDGE: {t.get_text()[:30]!r} {x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}")
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                print(f"  TEXT OVERLAP: {a[4]!r} / {b[4]!r}")


def draw(out: Path) -> None:
    REG.clear()
    RECTS.clear()
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=2550 / (W / 72))  # 2550 px wide, as before
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    X0, X1 = 3.0, W - 3.0  # full width
    VW = 126.0  # width of the verification column
    CORR = 10.0  # corridor right of the verification column (arrow "logged traces")
    V0 = X1 - CORR - VW  # left edge of the verification column
    L, R = X0, V0 - 33  # main column
    mid = (L + R) / 2
    g = 8.5  # gap between rows

    y = 2.5
    XB = X1 - CORR  # right edge of the data and adapter boxes: aligned with the verification column
    half = (XB - X0 - 4) / 2
    ns = box(ax, X0, y, half, "data", "nuScenes-mini (offline, 2 Hz)",
             "6 cameras 1600×900 · 32-beam LiDAR, ~34k points\nannotated 3D boxes")
    ca = box(ax, X0 + half + 4, y, half, "data", "CARLA 0.9.16 (closed loop)",
             "2 cameras · ray-cast LiDAR · perception every 0.5 s\npedestrian and lead-car-braking hazards")
    y += ns[3] + g - 2
    ada = box(ax, X0, y, XB - X0, "code", "Source adapter → Frame",
              "per sensor: image or point cloud, calibration, ego pose at the sensor's own timestamp")
    y += ada[3] + g + 1
    inj = box(ax, L, y, R - L, "eval", "Fault injector (evaluation and falsification only)",
              "C1–C4: camera images · L1, L2, L4: point cloud · A1–A3: the VLM's answers\n"
              "out: faulted Frame + ground-truth FaultLabel (fault, sensor, severity)", dashed=True)
    fal = box(ax, V0, y, VW, "eval", "Falsification (Optuna)",
              "random vs. guided (TPE)\nsearch over fault type, level,\ntiming and scenario;\nminimizes STL robustness",
              dashed=True)
    y += inj[3] + g - 1
    wa, wb, gx = 108, 93, 3
    sam = box(ax, L, y, wa, "code", "SAM 3 camera detector", "in: each camera image\nout: 2D boxes, 6 classes,\nscore ≥ 0.5")
    lid = box(ax, L + wa + gx, y, wb, "code", "LiDAR objects",
              "in: point cloud + 3D boxes\nout: objects with ≥ 5\npoints ≤ 50 m")
    ren = box(ax, L + wa + wb + 2 * gx, y, R - (L + wa + wb + 2 * gx), "code", "Render",
              "out: camera mosaic\n(now and 0.5 s ago)\nLiDAR top view (±50 m)")
    y += max(sam[3], lid[3], ren[3]) + g
    chk = box(ax, L, y, 212, "code", "Consistency checks (deterministic)",
              "project LiDAR objects into each camera,\nmatch SAM 3 boxes (IoU ≥ 0.3), point counts per sector,\n"
              "frozen images → CheckReport: match rates, flags")
    stl = box(ax, V0, y - 8, VW, "eval", "STL requirements R1–R6",
              "robustness on the logged traces\nR1 missed, R2 unnecessary fallback\nR3 recovery · R6 no early restore\n"
              "R4/R5 closed-loop slow-down,\nbraking", dashed=True)
    y += chk[3] + g
    dia = box(ax, L, y, R - L, "vlm", "Diagnosis agent: Qwen3-VL-8B on vLLM (JSON-schema output)",
              "in: mosaic, previous mosaic, top view, check report\n"
              "out: verdict (ok / uncertain / fault:<sensor>), fault type, confidence\n"
              "Ours (frozen): 1 call · Think: reasons first, told the checks may be wrong\n"
              "Perceive, then decide: sensor notes first · Per-sensor, then decide: 7 calls\n"
              "VLM image flag: 1 call marks abnormal camera images → one more check-report flag\n"
              "also: trusting the checks (frozen prompt) · no checks (report dropped)")
    y += dia[3] + g
    rec = box(ax, L, y, R - L, "code", "Recovery controller",
              "re-ask a bad answer · 3-sample vote (T = 0.7) · re-observe · isolate · verify\n"
              "out: RecoveryResult (state, isolated sensors)")
    box(ax, V0, y, VW, "eval", "Formal proofs",
              "shield: exhaustive over all inputs\nrecovery: explicit-state\nmodel checking", dashed=True)
    y += rec[3] + g
    shd = box(ax, L, y, 140, "code", "Safety shield (rules, no LLM)", "in: RecoveryResult and severity\nout: continue < slow_down < stop")
    veh = box(ax, L + 140 + 14, y, R - L - 154, "data", "Vehicle and logs",
              "action to the controller (CARLA)\nJSONL + Rerun logs → metrics E1–E4")

    def bot(b):
        return b[1] + b[3]

    def cx(b):
        return b[0] + b[2] / 2

    arrow(ax, [(cx(ns), bot(ns)), (cx(ns), ada[1])])
    arrow(ax, [(cx(ca), bot(ca)), (cx(ca), ada[1])])
    arrow(ax, [(mid, bot(ada)), (mid, inj[1])], "Frame", (mid + 5, bot(ada) + g / 2 + 0.5))
    for b in (sam, lid, ren):
        arrow(ax, [(cx(b), bot(inj)), (cx(b), b[1])])
    arrow(ax, [(cx(sam), bot(sam)), (cx(sam), chk[1])], "2D boxes", (cx(sam) + 5, bot(sam) + g / 2))
    arrow(ax, [(cx(lid), bot(lid)), (cx(lid), chk[1])], "3D objects", (cx(lid) + 5, bot(lid) + g / 2))
    arrow(ax, [(cx(ren), bot(ren)), (cx(ren), dia[1])], "images", (cx(ren) + 5, chk[1] + chk[3] / 2))
    arrow(ax, [(L + 70, bot(chk)), (L + 70, dia[1])], "CheckReport", (L + 75, bot(chk) + g / 2))
    arrow(ax, [(mid, bot(dia)), (mid, rec[1])], "Diagnosis", (mid + 5, bot(dia) + g / 2))
    arrow(ax, [(cx(shd) - 20, bot(rec)), (cx(shd) - 20, shd[1])], "RecoveryResult", (cx(shd) - 15, bot(rec) + g / 2))
    arrow(ax, [(shd[0] + shd[2], shd[1] + shd[3] / 2), (veh[0], shd[1] + shd[3] / 2)])
    yv = veh[1] + veh[3] / 2
    xc = X1 - 5
    arrow(ax, [(R, yv + 6), (xc, yv + 6), (xc, stl[1] + stl[3] / 2), (V0 + VW, stl[1] + stl[3] / 2)])
    ax_t = ax.text((R + xc) / 2, yv - 0.6, "logged traces", ha="center", va="center", fontsize=SUB, color=MUTED,
                   style="italic")
    REG.append((ax_t, None))
    arrow(ax, [(V0 + VW / 2, stl[1]), (V0 + VW / 2, bot(fal))], "robustness", (V0 + VW / 2 + 5, (stl[1] + bot(fal)) / 2))
    yf = inj[1] + 16
    arrow(ax, [(V0, yf), (R, yf)], "fault +\nscenario", (R + 2.5, yf + 11), dashed=True)
    yp = rec[1] + 16
    arrow(ax, [(V0, yp), (R, yp)], "proofs", (R + 2.5, yp + 7), dashed=True)

    # legend in the free space of the verification column, between the STL and the proof box
    items = [("code", "deterministic Python"), ("vlm", "Qwen3-VL call"), ("data", "data, simulator, output"),
             ("eval", "evaluation and verification")]
    ly0 = bot(stl) + 14
    for i, (kind, text) in enumerate(items):
        fill, edge = STYLE[kind]
        ly = ly0 + i * 11.5
        ax.add_patch(FancyBboxPatch((V0, ly), 13, 8, boxstyle="round,pad=0,rounding_size=2", fc=fill, ec=edge,
                                    lw=0.9, ls=(0, (3, 2)) if kind == "eval" else "-"))
        t = ax.text(V0 + 17, ly + 4, text, va="center", fontsize=SUB, color=INK)
        REG.append((t, None))
    print(f"  bottom of the last row at y={bot(shd):.1f} of {H:.1f}; legend ends at y={ly0 + 3 * 11.5 + 8:.1f}")
    check(fig, ax)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("docs/media/dataflow.png"))
    draw(p.parse_args().out)
