"""Draw the RecoverDrive architecture diagram (docs/media/architecture.png). Run: uv run python scripts/make_architecture_figure.py

The canvas is the printed size of the figure in the report (360 pt wide), so every font size below is the printed size
in points. The PNG keeps the aspect ratio 1400:1430 of earlier versions.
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
    "data": ("#eaf2ea", "#4f7a52"),  # data source or simulator
    "eval": ("#f3f3f3", "#7a7a7a"),  # evaluation only (dashed)
}
INK, MUTED, EDGE = "#1b2230", "#4d5664", "#5b6270"
W, H = 360.0, 360.0 * 1430 / 1400  # canvas in printed points; same aspect ratio as the old 1400 x 1430 figure
TITLE, SUB = 7.7, 6.7  # printed font sizes in points
LH = 8.0  # line pitch of the sub text
REG: list = []  # (text artist, containing rectangle or None), used by check()
RECTS: list = []  # rectangles of all boxes, used by check()


def box(ax, x, y, w, kind, title, sub="", dashed=False, h=None):
    """Rounded box with a bold title and up to a few lines of sub text; returns (x, y, w, h)."""
    fill, edge = STYLE[kind]
    n = sub.count("\n") + 1 if sub else 0
    h = h or 20.0 + LH * n
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=fill, ec=edge,
                                lw=1.0, ls=(0, (4, 2.5)) if dashed else "-"))
    rect = (x, y, x + w, y + h)
    RECTS.append(rect)
    if sub:
        t = ax.text(x + w / 2, y + 4.6, title, ha="center", va="top", fontsize=TITLE, weight="bold", color=INK)
        s = ax.text(x + w / 2, y + 4.6 + 11.7, sub, ha="center", va="top", fontsize=SUB, color=MUTED, linespacing=1.12)
        REG.extend([(t, rect), (s, rect)])
    else:
        t = ax.text(x + w / 2, y + h / 2, title, ha="center", va="center_baseline", fontsize=TITLE, weight="bold",
                    color=INK)
        REG.append((t, rect))
    return x, y, w, h


def arrow(ax, pts, label=None, label_xy=None, ha="left", rotation=0):
    """Polyline from pts[0] to pts[-1] with an arrowhead at the end."""
    for a, b in pairwise(pts[:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=EDGE, lw=0.9, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, color=EDGE, lw=0.9,
                                 shrinkA=0, shrinkB=0))
    if label:
        t = ax.text(*label_xy, label, ha=ha, va="center", fontsize=SUB, color=MUTED, style="italic",
                    rotation=rotation, linespacing=1.12)
        REG.append((t, None))


def check(fig, ax) -> None:
    """Warn about text that leaves its box, leaves the canvas or overlaps other text."""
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
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=420)  # 5.0 in wide: 2100 px
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    L, R = 32, 288  # main column
    mid = (L + R) / 2
    gap = 10.4

    y = 3.0
    ns = box(ax, 4, y, 174, "data", "nuScenes-mini", "offline evaluation (detection,\nfallback, latency, ablation)")
    ca = box(ax, 182, y, 174, "data", "CARLA 0.9.16", "closed loop:\ndoes the car crash?")
    y += ns[3] + gap
    inj = box(ax, L, y, R - L, "eval", "Fault injector (evaluation only)", "camera C1–C4  ·  LiDAR L1, L2, L4",
              dashed=True)
    y += inj[3] + gap
    lid = box(ax, L, y, 126, "code", "LiDAR objects", "ground-truth boxes with\n≥ 5 points (oracle detector)")
    sam = box(ax, L + 134, y, R - L - 134, "code", "SAM 3 camera detection", "2D boxes on 6 cameras\n6 text prompts")
    y += lid[3] + gap
    chk = box(ax, L, y, R - L, "code", "Consistency checks (deterministic)",
              "cross-sensor match rate  ·  LiDAR health\nLiDAR–camera agreement  ·  frozen image")
    y += chk[3] + gap + 1
    dia = box(ax, L, y, R - L, "vlm", "Diagnosis agent: Qwen3-VL-8B",
              "camera mosaic (now + previous)  ·  LiDAR top view  ·  check report\n"
              "→ JSON verdict: ok / uncertain / fault:<sensor>")
    y += dia[3] + gap + 1
    rec = box(ax, L, y, R - L, "code", "Recovery controller",
              "re-ask ≤ 2  ·  3-sample vote  ·  re-observe  ·  isolate  →  verify")
    y += rec[3] + gap + 1
    shd = box(ax, L, y, R - L, "code", "Safety shield (rules, no LLM)",
              "healthy → continue  ·  otherwise → stop\ndegraded, front camera or LiDAR usable → slow_down\n"
              "time-to-collision < 2 s → brake (CARLA)")
    y += shd[3] + gap
    act = box(ax, L, y, R - L, "code", "Action + logs", "continue / slow_down / stop  ·  JSONL + Rerun")
    agt = box(ax, R + 7, dia[1] - 14, W - 3 - R - 7, "eval", "Agent faults", "A1–A3 at\nthe VLM call", dashed=True)

    def bot(b):
        return b[1] + b[3]

    arrow(ax, [(ns[0] + ns[2] / 2, bot(ns)), (ns[0] + ns[2] / 2, inj[1])])
    arrow(ax, [(ca[0] + ca[2] / 2, bot(ca)), (ca[0] + ca[2] / 2, inj[1])])
    xa, xb = lid[0] + lid[2] / 2, sam[0] + sam[2] / 2
    arrow(ax, [(xa, bot(inj)), (xa, lid[1])], "points", (xa + 5, bot(inj) + gap / 2))
    arrow(ax, [(xb, bot(inj)), (xb, sam[1])], "images", (xb + 5, bot(inj) + gap / 2))
    arrow(ax, [(xa, bot(lid)), (xa, chk[1])], "3D boxes → projected", (xa + 5, bot(lid) + gap / 2))
    arrow(ax, [(xb, bot(sam)), (xb, chk[1])], "2D boxes", (xb + 5, bot(sam) + gap / 2))
    arrow(ax, [(mid, bot(chk)), (mid, dia[1])], "flags + check report", (mid + 5, bot(chk) + (dia[1] - bot(chk)) / 2))
    arrow(ax, [(agt[0], agt[1] + 21), (R, agt[1] + 21)])
    arrow(ax, [(mid, bot(dia)), (mid, rec[1])], "verdict", (mid + 5, bot(dia) + (rec[1] - bot(dia)) / 2))
    arrow(ax, [(mid, bot(rec)), (mid, shd[1])], "state: healthy / degraded / unresolved",
          (mid + 5, bot(rec) + (shd[1] - bot(rec)) / 2))
    arrow(ax, [(mid, bot(shd)), (mid, act[1])])
    # recovery loops
    xr_loop = R + 9
    y_re, y_dia = rec[1] + 10, dia[1] + dia[3] - 9
    arrow(ax, [(R, y_re), (xr_loop, y_re), (xr_loop, y_dia), (R, y_dia)], "re-ask,\n3 samples",
          (xr_loop + 4, (y_re + y_dia) / 2))
    xv = L - 9
    y_v1, y_v2 = rec[1] + rec[3] - 10, chk[1] + 12
    arrow(ax, [(L, y_v1), (xv, y_v1), (xv, y_v2), (L, y_v2)], "verify: re-check remaining sensors",
          (xv - 6, (y_v1 + y_v2) / 2), ha="center", rotation=90)

    # legend, spread over the width
    items = [("code", "deterministic Python", False), ("vlm", "Qwen3-VL call", False),
             ("data", "data / simulator", False), ("eval", "evaluation only", True)]
    ly = bot(act) + 6.5
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    texts = []
    for kind, text, dashed in items:
        t = ax.text(0, ly + 4, text, va="center", fontsize=SUB, color=MUTED)
        (x0, _), (x1, _) = inv.transform(t.get_window_extent(rend).get_points())
        texts.append((t, x1 - x0))
        REG.append((t, None))
    sw = 13  # swatch width
    total = sum(w + sw + 3 for _, w in texts)
    space = (W - 8 - total) / (len(items) - 1)
    lx = 4
    for (kind, _, dashed), (t, w) in zip(items, texts):
        fill, edge = STYLE[kind]
        ax.add_patch(FancyBboxPatch((lx, ly), sw, 8, boxstyle="round,pad=0,rounding_size=2", fc=fill, ec=edge,
                                    lw=0.9, ls=(0, (3, 2)) if dashed else "-"))
        t.set_x(lx + sw + 3)
        lx += sw + 3 + w + space

    print(f"  bottom of legend at y={ly + 8:.1f} of {H:.1f}")
    check(fig, ax)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("docs/media/architecture.png"))
    draw(p.parse_args().out)
