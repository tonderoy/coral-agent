from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

messages = pd.read_csv(
    OUTPUT_DIR / "information_retention.csv"
)

runs = pd.read_csv(
    OUTPUT_DIR / "retention_by_run.csv"
)

relationship = pd.read_csv(
    OUTPUT_DIR / "retention_accuracy_relationship.csv"
)

correlations = pd.read_csv(
    OUTPUT_DIR / "retention_correlations.csv",
    index_col=0
)

# Plot styling
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

BLUE = "#3979B9"
ORANGE = "#E58B39"
GREEN = "#469B85"
GRAY = "#8494A7"

def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved {name}.png and .pdf")


# ------------------------------------------
# Filter primary analysis dataset
# ------------------------------------------

live = messages[
    (messages["mode"] == "live") &
    (messages["level"] == "short_summary") &
    (messages["message_changed"])
].copy()

metrics = [
    "word_retention",
    "numerical_retention",
    "entity_retention",
    "semantic_retention",
    "answer_retained"
]

metric_labels = [
    "Words",
    "Numbers",
    "Named\nentities",
    "Semantic\nsimilarity",
    "Reference\nwording"
]

# ------------------------------------------
# Figure 1: Retention by Architecture
# and Task Complexity
# ------------------------------------------

conditions = [
    ("single_agent", "single_step",
     "Single-agent / Single-step", ORANGE, ""),

    ("single_agent", "multi_step",
     "Single-agent / Multi-step", ORANGE, "//"),

    ("multi_agent", "single_step",
     "Multi-agent / Single-step", BLUE, ""),

    ("multi_agent", "multi_step",
     "Multi-agent / Multi-step", BLUE, "//")
]

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(metrics))
width = 0.19

for i, (setting, complexity, label,
        color, hatch) in enumerate(conditions):

    subset = live[
        (live["setting"] == setting) &
        (live["complexity"] == complexity)
    ]

    values = subset[metrics].mean().values

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=label,
        color=color,
        hatch=hatch,
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        fontsize=8,
        padding=3
    )

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Mean retention / similarity score")

ax.set_title(
    "Information Retention Across Experimental Conditions"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.17),
    ncol=2,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(fig, "retention_by_condition")


# ------------------------------------------
# Figure 2: Reference Wording Availability
# and Final Answer Performance
# ------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

performance_metrics = [
    "exact_match",
    "f1",
    "semantic_accuracy"
]

performance_labels = [
    "Exact match",
    "Token F1",
    "Answer semantic\nsimilarity"
]

groups = [
    ("single_agent", "reference_wording_present",
     "Single-agent / Present", ORANGE, ""),

    ("single_agent", "reference_wording_absent",
     "Single-agent / Absent", ORANGE, "//"),

    ("multi_agent", "reference_wording_present",
     "Multi-agent / Present", BLUE, ""),

    ("multi_agent", "reference_wording_absent",
     "Multi-agent / Absent", BLUE, "//")
]

x = np.arange(len(performance_metrics))
width = 0.19

for i, (setting, status, label,
        color, hatch) in enumerate(groups):

    subset = relationship[
        (relationship["setting"] == setting) &
        (relationship["answer_status"] == status)
    ].iloc[0]

    values = [
        subset[metric]
        for metric in performance_metrics
    ]

    n = int(subset["runs"])

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=f"{label} (n={n})",
        color=color,
        hatch=hatch,
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        fontsize=9,
        padding=3
    )

ax.set_xticks(x)
ax.set_xticklabels(performance_labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Mean answer performance")

ax.set_title(
    "Answer Performance by Reference Wording Availability"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.17),
    ncol=2,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(fig, "retention_vs_accuracy")


# ------------------------------------------
# Figure 3: Spearman Correlations
# ------------------------------------------

retention_variables = [
    "byte_retention",
    "mean_semantic_retention",
    "mean_numerical_retention",
    "mean_entity_retention",
    "answer_retention_rate"
]

retention_labels = [
    "Byte retention",
    "Message semantic similarity",
    "Numerical retention",
    "Named entity retention",
    "Reference wording retention"
]

outcomes = [
    "em",
    "f1",
    "answer_semantic_similarity"
]

outcome_labels = [
    "Exact match",
    "Token F1",
    "Answer semantic similarity"
]

matrix = correlations.loc[
    retention_variables,
    outcomes
].values

fig, ax = plt.subplots(figsize=(9, 5))

image = ax.imshow(
    matrix,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(np.arange(len(outcomes)))
ax.set_xticklabels(outcome_labels)

ax.set_yticks(np.arange(len(retention_labels)))
ax.set_yticklabels(retention_labels)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        ax.text(
            j, i,
            f"{value:.3f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.5
            else "black"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Spearman correlation coefficient"
)

ax.set_title(
    "Association Between Information Retention "
    "and Answer Performance"
)

save_figure(fig, "retention_correlation_heatmap")


# ------------------------------------------
# Figure 4: Retention by Communication Channel
# ------------------------------------------

channels = [
    ("RetrievalTool", "Agent",
     "RetrievalTool to Agent"),

    ("Retriever", "Orchestrator",
     "Retriever to Orchestrator"),

    ("Orchestrator", "Solver",
     "Orchestrator to Solver"),

    ("Orchestrator", "Retriever",
     "Orchestrator to Retriever")
]

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(metrics))
width = 0.19

colors = [ORANGE, BLUE, GREEN, GRAY]

for i, (sender, receiver, label) in enumerate(channels):

    subset = live[
        (live["sender"] == sender) &
        (live["receiver"] == receiver)
    ]

    values = subset[metrics].mean().values

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=f"{label} (n={len(subset)})",
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        fontsize=8,
        padding=3
    )

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.10)
ax.set_ylabel("Mean retention / similarity score")

ax.set_title(
    "Information Retention by Communication Channel"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.17),
    ncol=2,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(fig, "retention_by_communication")


# ------------------------------------------
# Calculate Exact Architecture-Level Results
# ------------------------------------------

architecture_summary = live.groupby(
    "setting"
)[metrics].mean()

architecture_counts = live.groupby(
    "setting"
)[metrics].count()

architecture_summary.to_csv(
    OUTPUT_DIR / "retention_by_architecture.csv"
)

architecture_counts.to_csv(
    OUTPUT_DIR / "retention_architecture_counts.csv"
)

print("\n--- Live Retention by Architecture ---")
print(architecture_summary.round(4).to_string())

print("\n--- Valid Observations by Architecture ---")
print(architecture_counts.to_string())


# ------------------------------------------
# Correlation Sample Sizes
# ------------------------------------------

live_runs = runs[
    (runs["mode"] == "live") &
    (runs["level"] == "short_summary")
].copy()

sample_sizes = pd.DataFrame(
    index=retention_variables,
    columns=outcomes,
    dtype=int
)

for variable in retention_variables:
    for outcome in outcomes:

        sample_sizes.loc[variable, outcome] = (
            live_runs[[variable, outcome]]
            .dropna()
            .shape[0]
        )

sample_sizes = sample_sizes.astype(int)

sample_sizes.to_csv(
    OUTPUT_DIR / "retention_correlation_sample_sizes.csv"
)

print("\n--- Correlation Sample Sizes ---")
print(sample_sizes.to_string())

print("\nAll information retention figures generated!")
