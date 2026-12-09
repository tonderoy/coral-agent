from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Locate results directory
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

# Load summarized results
df = pd.read_csv(
    OUTPUT_DIR / "semantic_accuracy_summary.csv"
)

# Define experimental conditions
conditions = [
    ("single_agent", "single_step"),
    ("single_agent", "multi_step"),
    ("multi_agent", "single_step"),
    ("multi_agent", "multi_step")
]

labels = [
    "Single-Agent\nSingle-Step",
    "Single-Agent\nMulti-Step",
    "Multi-Agent\nSingle-Step",
    "Multi-Agent\nMulti-Step"
]

full_scores = []
summary_scores = []

# Extract scores for each condition
for setting, complexity in conditions:
    subset = df[
        (df["setting"] == setting) &
        (df["complexity"] == complexity)
    ]

    full_scores.append(
        subset.loc[
            subset["level"] == "full",
            "semantic_similarity"
        ].iloc[0]
    )

    summary_scores.append(
        subset.loc[
            subset["level"] == "short_summary",
            "semantic_similarity"
        ].iloc[0]
    )

# Create grouped bar chart
x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars_full = ax.bar(
    x - width / 2,
    full_scores,
    width,
    label="Full Communication",
    color="#4472C4"
)

bars_summary = ax.bar(
    x + width / 2,
    summary_scores,
    width,
    label="Compressed Communication",
    color="#ED7D31"
)

# Add numerical labels above bars
ax.bar_label(bars_full, fmt="%.3f", padding=3)
ax.bar_label(bars_summary, fmt="%.3f", padding=3)

# Format chart
ax.set_ylabel("Mean Semantic Similarity")
ax.set_xlabel("Experimental Condition")
ax.set_title(
    "Impact of Semantic Compression on Answer Similarity"
)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,
    frameon=False
)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

# Save high-resolution and vector versions
plt.savefig(
    OUTPUT_DIR / "semantic_similarity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_DIR / "semantic_similarity_comparison.pdf",
    bbox_inches="tight"
)

print("Figures saved successfully!")

plt.show()
