from pathlib import Path
import pandas as pd

# Locate the semantic accuracy results
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

# Load our previously calculated scores
df = pd.read_csv(OUTPUT_DIR / "semantic_accuracy.csv")

# Focus on live experiments for the initial analysis
live = df[df["mode"] == "live"].copy()

# Group results by experimental condition
summary = live.groupby(
    ["setting", "complexity", "level"]
).agg(
    runs=("run_id", "count"),
    exact_match=("em", "mean"),
    f1=("f1", "mean"),
    semantic_similarity=("semantic_similarity", "mean"),
    semantic_std=("semantic_similarity", "std"),
    scored_runs=("semantic_similarity", "count")
).reset_index()

# Display the results
print("\n--- Semantic Accuracy by Condition ---\n")
print(summary.round(4).to_string(index=False))

# Save the summary
summary.to_csv(
    OUTPUT_DIR / "semantic_accuracy_summary.csv",
    index=False
)

print("\nSummary saved successfully!")

# Analyze replay experiments
replay = df[df["mode"] == "replay"].copy()

# Summarize replay results by experimental condition
replay_summary = replay.groupby(
    ["setting", "complexity", "level"]
).agg(
    runs=("run_id", "count"),
    exact_match=("em", "mean"),
    f1=("f1", "mean"),
    semantic_similarity=("semantic_similarity", "mean"),
    semantic_std=("semantic_similarity", "std"),
    scored_runs=("semantic_similarity", "count"),
    divergence_rate=("replay_diverged", "mean")
).reset_index()

print("\n--- Replay Semantic Accuracy by Condition ---\n")
print(replay_summary.round(4).to_string(index=False))

# Compare divergent and non-divergent replay runs
divergence_summary = replay.groupby(
    ["replay_diverged"]
).agg(
    runs=("run_id", "count"),
    exact_match=("em", "mean"),
    f1=("f1", "mean"),
    semantic_similarity=("semantic_similarity", "mean"),
    semantic_std=("semantic_similarity", "std"),
    scored_runs=("semantic_similarity", "count")
).reset_index()

print("\n--- Semantic Accuracy by Replay Divergence ---\n")
print(divergence_summary.round(4).to_string(index=False))

# Save both summaries
replay_summary.to_csv(
    OUTPUT_DIR / "replay_semantic_summary.csv",
    index=False
)

divergence_summary.to_csv(
    OUTPUT_DIR / "replay_divergence_summary.csv",
    index=False
)

print("\nReplay summaries saved successfully!")
