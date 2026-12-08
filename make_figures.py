"""Step 9: figures for the paper.

Builds every figure from the result logs and the crypto overhead table, and saves
each one as PDF (for the paper) and PNG (for slides) in figures/.

    python make_figures.py

Run analyze.py and crypto/measure_overhead.py first so the inputs are current.
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from analyze import cell_table, load_results, paired_table  # noqa: E402
from src.config import PROJECT_ROOT  # noqa: E402

OUT_DIR = PROJECT_ROOT / "figures"
OVERHEAD_CSV = PROJECT_ROOT / "crypto" / "overhead_by_cell.csv"

# ---------- style: reference palette, light mode (validated slots 1-3) ----------
SERIES = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua
INK, INK_2 = "#191919", "#666666"            # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
NEUTRAL_FILL, NEUTRAL_EDGE = "#f4f4f4", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

GROUPS = [("single_agent", "single_step"), ("single_agent", "multi_step"),
          ("multi_agent", "single_step"), ("multi_agent", "multi_step")]
GROUP_LABEL = {
    ("single_agent", "single_step"): "Single agent\nsingle-step",
    ("single_agent", "multi_step"): "Single agent\nmulti-step",
    ("multi_agent", "single_step"): "Multi-agent\nsingle-step",
    ("multi_agent", "multi_step"): "Multi-agent\nmulti-step",
}


def save(fig, name: str):
    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  figures/{name}.pdf / .png")


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# ---------- Fig 1: architecture ----------
BOX_W, BOX_H = 1.9, 0.8


def box(ax, x, y, title, sub=None, accent=False, w=BOX_W, h=BOX_H):
    """A rounded box with (x, y) as its lower-left corner. Returns its anchor points."""
    face, edge = ("#e8f1fc", SERIES[0]) if accent else (NEUTRAL_FILL, NEUTRAL_EDGE)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=face, ec=edge, lw=1.1))
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", color=INK,
                fontsize=8, weight="bold")
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center",
                color=INK_2, fontsize=6.5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=INK,
                fontsize=8, weight="bold")
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h),
            "b": (x + w / 2, y), "x": x, "y": y, "w": w, "h": h}


def arrow(ax, start, end, color=INK_2, both=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=8, lw=1.0, color=color,
                                 shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}"))


def note(ax, x, y, text, color=INK_2, ha="center", va="center", backed=False):
    ax.text(x, y, text, ha=ha, va=va, fontsize=6.5, color=color, linespacing=1.15,
            bbox=dict(fc="white", ec="none", pad=1.5) if backed else None)


def diagram_axes(ax, xlim, ylim, title):
    ax.set_axis_off()
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.set_title(title, pad=2, fontsize=9)


def fig_architecture():
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.4))
    cols = [0.1, 3.0, 6.3, 9.6]   # x of the four box columns

    # (a) single agent: query goes to the index; passages come back through the bus
    diagram_axes(a, (0, 11.6), (-0.1, 3.3), "(a) Single agent")
    q = box(a, cols[0], 1.3, "Question")
    ag = box(a, cols[1], 1.3, "Agent", "LLM + retrieve tool")
    bus = box(a, cols[2], 1.3, "MessageBus", "level + log", accent=True)
    idx = box(a, cols[3], 1.3, "BM25 index", "10 docs per task")
    fa = box(a, cols[1] - 0.1, 0.0, "FINAL ANSWER", h=0.6, w=2.1)
    arrow(a, q["r"], ag["l"])
    arrow(a, ag["b"], fa["t"])
    arrow(a, (ag["t"][0] + 0.3, ag["t"][1]), (idx["t"][0] - 0.3, idx["t"][1]), rad=-0.25)
    note(a, bus["t"][0], 2.83, "query (tool call)", va="bottom", backed=True)
    arrow(a, idx["l"], bus["r"], color=SERIES[0])
    note(a, (bus["r"][0] + idx["l"][0]) / 2, 1.78, "passages", va="bottom")
    arrow(a, bus["l"], ag["r"], color=SERIES[0])
    note(a, (ag["r"][0] + bus["l"][0]) / 2, 1.78, "passages\n(level applied)", va="bottom")

    # (b) multi-agent: every delegation and reply goes through the bus
    diagram_axes(b, (0, 11.6), (-0.1, 3.3), "(b) Multi-agent")
    q = box(b, cols[0], 1.1, "Question")
    orch = box(b, cols[1], 1.1, "Orchestrator", "sees no documents")
    bus = box(b, cols[2], 1.1, "MessageBus", "level + log", accent=True)
    ret = box(b, cols[3], 2.0, "Retriever", "BM25 retrieve tool")
    sol = box(b, cols[3], 0.2, "Solver", "evidence only")
    fa = box(b, cols[1] - 0.1, -0.05, "FINAL ANSWER", h=0.6, w=2.1)
    arrow(b, q["r"], orch["l"])
    arrow(b, orch["b"], fa["t"])
    arrow(b, orch["r"], bus["l"], both=True, color=SERIES[0])
    note(b, (orch["r"][0] + bus["l"][0]) / 2, 1.58, "ask_retriever\nask_solver", va="bottom")
    arrow(b, (bus["r"][0], bus["r"][1] + 0.2), ret["l"], both=True, color=SERIES[0])
    note(b, 8.75, 2.3, "request /\nreport", va="bottom")
    arrow(b, (bus["r"][0], bus["r"][1] - 0.2), sol["l"], both=True, color=SERIES[0])
    note(b, 8.5, 0.85, "evidence /\nanswer", va="top")

    fig.subplots_adjust(hspace=0.25)
    save(fig, "fig1_architecture")


# ---------- Fig 2: live vs replay ----------
def fig_replay():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    diagram_axes(ax, (0, 13.75), (0.2, 4.6), "")
    xs = [2.75, 5.55, 8.35, 11.15]
    w = 2.5
    rows = [
        (3.6, "Live · full",
         [("Agents run", None), ("Original message", None),
          ("Passed unchanged", None), ("Logged", "the frozen record")], ()),
        (2.0, "Replay · summary",
         [("Frozen originals", "reused in order"), ("Same message", "as the full run"),
          ("Summarized", "to 15% of words"), ("Receiver answers", "only summary differs")],
         (0, 1, 2)),
        (0.4, "Live · summary",
         [("Agents run", None), ("Original message", "may differ"),
          ("Summarized", "to 15% of words"), ("Receiver answers", "path may diverge")],
         (2,)),
    ]
    boxes = {}
    for y, label, steps, accent in rows:
        ax.text(0.05, y + 0.4, label, va="center", ha="left", fontsize=8,
                weight="bold", color=INK)
        for i, (x, (title, sub)) in enumerate(zip(xs, steps)):
            boxes[(label, i)] = box(ax, x, y, title, sub, accent=i in accent, w=w)
            if i:
                arrow(ax, boxes[(label, i - 1)]["r"], boxes[(label, i)]["l"])
    arrow(ax, boxes[("Live · full", 3)]["b"], boxes[("Replay · summary", 0)]["t"],
          color=SERIES[0])
    note(ax, 7.95, 3.2, "frozen originals reused in replay", color=SERIES[0], backed=True)
    save(fig, "fig2_live_vs_replay")


# ---------- Fig 3: accuracy ----------
def fig_accuracy(results):
    live = {(r["setting"], r["complexity"]): r for r in paired_table(results, "live")}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.32
    for g, key in enumerate(GROUPS):
        row = live[key]
        for i, (val, color) in enumerate([(row["EM_full"], SERIES[0]),
                                          (row["EM_summary"], SERIES[1])]):
            x = g + (i - 0.5) * (width + 0.03)
            ax.bar(x, val, width, color=color, zorder=2,
                   label=["Full context", "Short summary"][i] if g == 0 else None)
            ax.text(x, val + 0.015, f"{val:.2f}", ha="center", va="bottom",
                    fontsize=8, color=INK)
        sig = " *" if row["holm_p"] < 0.05 else ""
        ax.text(g, 1.0, f"Δ {row['EM_change']:+.2f}{sig}\n{p_text(row['holm_p'])} (Holm)",
                ha="center", va="top", fontsize=7.5, color=INK_2)
    ax.set_xticks(range(len(GROUPS)), [GROUP_LABEL[k] for k in GROUPS])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Exact match (live runs)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0))
    ax.set_title("Accuracy with full context vs short summary", pad=18)
    save(fig, "fig3_accuracy")


# ---------- Fig 4: effect sizes ----------
def fig_effects(results):
    tables = {"Live": paired_table(results, "live"), "Replay": paired_table(results, "replay")}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for s, (mode, table) in enumerate(tables.items()):
        rows = {(r["setting"], r["complexity"]): r for r in table}
        for g, key in enumerate(GROUPS):
            r = rows[key]
            y = len(GROUPS) - 1 - g + (0.15 if s == 0 else -0.15)
            ax.plot([r["F1_CI_low"], r["F1_CI_high"]], [y, y], color=SERIES[s], lw=2,
                    solid_capstyle="round", zorder=2)
            ax.scatter(r["F1_change"], y, s=42, color=SERIES[s], edgecolor="white",
                       linewidth=1.5, zorder=3, label=mode if g == 0 else None)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.set_yticks(range(len(GROUPS)), [GROUP_LABEL[k].replace("\n", ", ")
                                       for k in reversed(GROUPS)])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in F1, summary − full (mean, 95% bootstrap CI)")
    ax.legend(loc="lower left")
    ax.set_title("Effect of summarizing messages, live vs controlled replay")
    save(fig, "fig4_effect_sizes")


# ---------- Fig 5: compression vs accuracy change ----------
def fig_compression(results):
    cells = {(c["mode"], c["level"], c["setting"], c["complexity"]): c
             for c in cell_table(list(results.values()))}
    points = {}
    for mode in ("live", "replay"):
        rows = {(r["setting"], r["complexity"]): r for r in paired_table(results, mode)}
        for key in GROUPS:
            c = cells[(mode, "short_summary", *key)]
            points[(mode, key)] = (c["compression"] * 100, rows[key]["EM_change"])

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for key in GROUPS:   # hairline joining the same condition in live and replay
        (x1, y1), (x2, y2) = points[("live", key)], points[("replay", key)]
        ax.plot([x1, x2], [y1, y2], color=AXIS, lw=1, zorder=2)
    for s_i, mode in enumerate(("live", "replay")):
        xs, ys = zip(*(points[(mode, key)] for key in GROUPS))
        ax.scatter(xs, ys, s=48, color=SERIES[s_i], edgecolor="white", linewidth=1.5,
                   zorder=3, label=mode.capitalize())
    offsets = {("single_agent", "single_step"): (8, -2), ("single_agent", "multi_step"): (8, 2),
               ("multi_agent", "single_step"): (8, -4), ("multi_agent", "multi_step"): (8, -8)}
    for key in GROUPS:
        ax.annotate(GROUP_LABEL[key].replace("\n", ", "), points[("live", key)],
                    xytext=offsets[key], textcoords="offset points", fontsize=7.5,
                    color=INK_2, va="center",
                    bbox=dict(fc="white", ec="none", pad=0.5))
    ax.axhline(0, color=AXIS, lw=1, zorder=1)
    ax.set_xlabel("Words kept after summarizing (% of original)")
    ax.set_ylabel("Change in exact match (summary − full)")
    ax.set_xlim(0, 65); ax.set_ylim(-0.36, 0.06)
    ax.legend(loc="lower right")
    ax.set_title("Compression achieved vs accuracy lost")
    save(fig, "fig5_compression_vs_accuracy")


# ---------- Fig 6: signing overhead ----------
def fig_overhead():
    with open(OVERHEAD_CSV, encoding="utf-8") as f:
        rows = {(r["setting"], r["complexity"], r["level"]): r for r in csv.DictReader(f)}
    series = [("payload_B_per_task", "Message text"),
              ("ed25519_B_per_task", "Ed25519 envelope"),
              ("mldsa44_B_per_task", "ML-DSA-44 envelope")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    height = 0.24
    for ax, level, title in zip(axes, ("full", "short_summary"),
                                ("Full context", "Short summary")):
        for g, key in enumerate(GROUPS):
            r = rows[(*key, level)]
            base = len(GROUPS) - 1 - g
            for i, (col, label) in enumerate(series):
                y = base + (1 - i) * (height + 0.03)
                ax.barh(y, float(r[col]) / 1000, height, color=SERIES[i], zorder=2,
                        label=label if g == 0 else None)
            pq = float(r["mldsa44_B_per_task"]) / 1000
            ax.text(pq + 0.3, base - (height + 0.03), f"+{float(r['mldsa44_overhead_pct']):,.0f}%",
                    va="center", ha="left", fontsize=7, color=INK_2)
        ax.set_yticks(range(len(GROUPS)), [GROUP_LABEL[k].replace("\n", ", ")
                                           for k in reversed(GROUPS)])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 23)
        ax.set_xlabel("Kilobytes per task")
        ax.set_title(title, fontsize=9, pad=4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0))
    fig.suptitle("Bytes sent per task with signed messages "
                 "(labels: ML-DSA-44 overhead over message text)",
                 x=0.0, ha="left", y=1.08, fontsize=10, weight="bold", color=INK)
    fig.subplots_adjust(top=0.82, wspace=0.08)
    save(fig, "fig6_signing_overhead")


def main():
    results = load_results()
    print(f"Loaded {len(results)} results. Writing figures:")
    fig_architecture()
    fig_replay()
    fig_accuracy(results)
    fig_effects(results)
    fig_compression(results)
    fig_overhead()


if __name__ == "__main__":
    main()
