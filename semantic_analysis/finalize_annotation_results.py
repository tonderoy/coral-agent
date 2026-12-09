
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"

compression = pd.read_csv(
    RESULTS / "compression_error_review_final.csv"
)

semantic = pd.read_csv(
    RESULTS / "semantic_validation_final.csv",
    keep_default_na=False
)

ORDER = [
    "correct",
    "partially_correct",
    "incorrect",
    "uncertain"
]

COLORS = ["#469B85", "#E5A343", "#C85C5C", "#929292"]

# Validate final datasets
assert len(compression) == 35
assert len(semantic) == 30
assert compression["case_id"].is_unique
assert semantic["run_id"].is_unique

for df in [compression, semantic]:
    assert df["human_correctness"].isin(ORDER).all()


# 1. Final correctness summaries
def correctness_summary(df, filename):
    counts = (
        df["human_correctness"]
        .value_counts()
        .reindex(ORDER, fill_value=0)
    )

    summary = counts.rename("count").to_frame()
    summary["percentage"] = (
        summary["count"] / len(df) * 100
    ).round(2)

    summary.to_csv(RESULTS / filename)
    return summary


compression_summary = correctness_summary(
    compression,
    "final_compression_correctness.csv"
)

semantic_summary = correctness_summary(
    semantic,
    "final_semantic_correctness.csv"
)


# 2. Compression error categories
categories = compression["error_category"].value_counts()

categories.rename("count").to_csv(
    RESULTS / "final_compression_error_categories.csv"
)

attribution = compression[
    "compression_attribution"
].value_counts()

attribution.rename("count").to_csv(
    RESULTS / "final_compression_attribution.csv"
)

condition_summary = pd.crosstab(
    [compression["setting"], compression["complexity"]],
    compression["human_correctness"]
).reindex(columns=ORDER, fill_value=0)

condition_summary.to_csv(
    RESULTS / "final_compression_by_condition.csv"
)

architecture_summary = pd.crosstab(
    compression["error_category"],
    compression["setting"]
)

architecture_summary.to_csv(
    RESULTS / "final_error_categories_by_architecture.csv"
)


# 3. Semantic validation by similarity group
semantic_groups = pd.crosstab(
    semantic["sample_category"],
    semantic["human_correctness"]
).reindex(columns=ORDER, fill_value=0)

semantic_groups.to_csv(
    RESULTS / "final_semantic_validation_by_group.csv"
)

score_summary = semantic.groupby(
    "sample_category"
)["semantic_similarity"].agg(
    ["count", "min", "max", "mean", "std"]
)

score_summary.to_csv(
    RESULTS / "final_semantic_similarity_ranges.csv"
)


# Save each figure as PNG and PDF
def save_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        RESULTS / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# 4. Compression correctness figure
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Correct", "Partially correct", "Incorrect", "Uncertain"],
    compression_summary["count"],
    color=COLORS
)

ax.bar_label(bars, padding=3)
ax.set_ylabel("Number of cases")
ax.set_title("Human-Reviewed Compression Error Cases (n=35)")
ax.set_ylim(0, compression_summary["count"].max() + 4)
ax.spines[["top", "right"]].set_visible(False)

save_figure(fig, "final_compression_correctness")


# 5. Compression error category figure
fig, ax = plt.subplots(figsize=(9, 5))

plot_categories = categories.sort_values()

bars = ax.barh(
    plot_categories.index.str.replace("_", " ").str.title(),
    plot_categories.values,
    color="#527C9B"
)

ax.bar_label(bars, padding=3)
ax.set_xlabel("Number of cases")
ax.set_title("Human-Reviewed Compression Error Categories")
ax.set_xlim(0, categories.max() + 3)
ax.spines[["top", "right"]].set_visible(False)

save_figure(fig, "final_compression_error_categories")


# 6. Semantic validation stacked bar figure
group_order = sorted(
    semantic_groups.index,
    key=lambda group: (
        0 if "high" in group.lower()
        else 1 if "moderate" in group.lower()
        else 2
    )
)

plot_groups = semantic_groups.loc[group_order]

fig, ax = plt.subplots(figsize=(9, 5))

left = [0] * len(plot_groups)

for category, color in zip(ORDER, COLORS):
    values = plot_groups[category].values

    bars = ax.barh(
        plot_groups.index.str.replace("_", " ").str.title(),
        values,
        left=left,
        color=color,
        label=category.replace("_", " ").title()
    )

    for bar, value in zip(bars, values):
        if value > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                str(value),
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

    left = [a + b for a, b in zip(left, values)]

ax.invert_yaxis()
ax.set_xlabel("Number of cases")
ax.set_title("Human Correctness by Semantic Similarity Group")
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=4,
    frameon=False
)
ax.spines[["top", "right"]].set_visible(False)

save_figure(fig, "final_semantic_validation")


# 7. Print final results
print("\nFINAL COMPRESSION CORRECTNESS")
print(compression_summary.to_string())

print("\nFINAL COMPRESSION ERROR CATEGORIES")
print(categories.to_string())

print("\nFINAL COMPRESSION ATTRIBUTION")
print(attribution.to_string())

print("\nFINAL SEMANTIC CORRECTNESS")
print(semantic_summary.to_string())

print("\nSEMANTIC VALIDATION BY GROUP")
print(semantic_groups.to_string())

print("\nSEMANTIC SIMILARITY RANGES")
print(score_summary.round(4).to_string())

print("\nFinal summary tables and figures saved successfully.")
