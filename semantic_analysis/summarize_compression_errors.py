from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

df = pd.read_csv(
    OUTPUT_DIR / "compression_error_review_annotated.csv"
)

assert len(df) == 35
assert df["case_id"].is_unique

# ------------------------------------------
# 1. Summary Statistics
# ------------------------------------------

def summarize(column, filename):

    summary = df[column].value_counts(
        dropna=False
    ).rename_axis(column).reset_index(name="cases")

    summary["percentage"] = (
        summary["cases"] / len(df) * 100
    ).round(2)

    summary.to_csv(
        OUTPUT_DIR / f"{filename}.csv",
        index=False
    )

    print(f"\n--- {column.replace('_', ' ').title()} ---")
    print(summary.to_string(index=False))

    return summary


correctness = summarize(
    "proposed_correctness",
    "compression_error_correctness_summary"
)

categories = summarize(
    "error_category",
    "compression_error_category_summary"
)

attribution = summarize(
    "compression_attribution",
    "compression_attribution_summary"
)

# ------------------------------------------
# 2. Error Categories by Architecture
# ------------------------------------------

architecture = pd.crosstab(
    df["error_category"],
    df["setting"]
)

architecture.to_csv(
    OUTPUT_DIR / "compression_errors_by_architecture.csv"
)

print("\n--- Error Categories by Architecture ---")
print(architecture.to_string())

# ------------------------------------------
# 3. Correctness by Experimental Condition
# ------------------------------------------

condition = pd.crosstab(
    [df["setting"], df["complexity"]],
    df["proposed_correctness"]
)

condition.to_csv(
    OUTPUT_DIR / "compression_errors_by_condition.csv"
)

print("\n--- Correctness by Condition ---")
print(condition.to_string())

# ------------------------------------------
# 4. Figure Styling
# ------------------------------------------

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

BLUE = "#3979B9"
ORANGE = "#E58B39"
GREEN = "#469B85"
RED = "#C85C5C"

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
# Figure 1: Semantic Correctness of
# Candidate Compression Failures
# ------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

labels = [
    "Correct",
    "Partially correct",
    "Incorrect"
]

values = [
    (df["proposed_correctness"] == "correct").sum(),
    (df["proposed_correctness"] == "partially_correct").sum(),
    (df["proposed_correctness"] == "incorrect").sum()
]

bars = ax.bar(
    labels,
    values,
    color=[GREEN, ORANGE, RED],
    width=0.55
)

ax.bar_label(
    bars,
    labels=[
        f"{v} ({v / len(df):.1%})"
        for v in values
    ],
    padding=5
)

ax.set_ylim(0, max(values) * 1.25)
ax.set_ylabel("Number of cases")

ax.set_title(
    "Semantic Correctness of Candidate Compression Failures"
)

ax.text(
    0.5, -0.16,
    "AI-assisted annotations; pending human review (n=35)",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="gray"
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "compression_error_correctness"
)

# ------------------------------------------
# Figure 2: Primary Error Categories
# ------------------------------------------

counts = df["error_category"].value_counts()
counts = counts.sort_values()

labels = [
    str(label).replace("_", " ").capitalize()
    for label in counts.index
]

colors = [
    GREEN if "evaluation" in label.lower()
    else BLUE
    for label in labels
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    labels,
    counts.values,
    color=colors
)

ax.bar_label(
    bars,
    labels=[
        f"{v} ({v / len(df):.1%})"
        for v in counts.values
    ],
    padding=5
)

ax.set_xlim(0, counts.max() * 1.35)
ax.set_xlabel("Number of cases")

ax.set_title(
    "Primary Categories of Candidate Compression Failures"
)

ax.text(
    0.5, -0.15,
    "AI-assisted annotations; pending human review (n=35)",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="gray"
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "compression_error_categories"
)

# ------------------------------------------
# 5. Export Cases Requiring Verification
# ------------------------------------------

verification = df[
    df["requires_source_verification"] == True
]

review_columns = [
    "case_id",
    "question",
    "gold",
    "full_prediction",
    "compressed_prediction",
    "proposed_correctness",
    "error_category",
    "compression_attribution",
    "review_notes",
    "human_correctness",
    "review_status"
]

verification[review_columns].to_csv(
    OUTPUT_DIR / "compression_cases_needing_verification.csv",
    index=False
)

print("\n--- Review Status ---")

print(
    df["review_status"]
    .value_counts()
    .to_string()
)

print(
    "\nCases requiring additional source verification:",
    len(verification)
)

print("\n--- Cases Requiring Verification ---")

print(
    verification[[
        "case_id",
        "question",
        "proposed_correctness"
    ]].to_string(index=False)
)

print("\nCompression error summaries complete!")
