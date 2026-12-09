from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

df = pd.read_csv(
    OUTPUT_DIR / "information_retention.csv"
)

# ------------------------------------------
# 1. Retention by Experimental Condition
# ------------------------------------------

# Separate live experiments from replay
# and focus on messages that actually changed.
changed = df[df["message_changed"]].copy()

metrics = [
    "word_retention",
    "byte_retention",
    "numerical_retention",
    "entity_retention",
    "semantic_retention",
    "answer_retained"
]

group_columns = [
    "mode", "setting", "complexity", "level"
]

summary = changed.groupby(
    group_columns
)[metrics].mean().reset_index()

counts = changed.groupby(
    group_columns
).size().reset_index(name="messages")

summary = summary.merge(
    counts, on=group_columns
)

summary.to_csv(
    OUTPUT_DIR / "retention_by_condition.csv",
    index=False
)

valid_counts = changed.groupby(
    group_columns
)[metrics].count().reset_index()

valid_counts.to_csv(
    OUTPUT_DIR / "retention_valid_counts.csv",
    index=False
)

print("\n--- Retention by Condition ---")
print(summary.round(4).to_string(index=False))

# ------------------------------------------
# 2. Retention by Communication Type
# ------------------------------------------

communication = changed.groupby([
    "mode", "setting", "sender", "receiver"
])[metrics].mean().reset_index()

communication["messages"] = changed.groupby([
    "mode", "setting", "sender", "receiver"
]).size().values

communication.to_csv(
    OUTPUT_DIR / "retention_by_communication.csv",
    index=False
)

print("\n--- Retention by Communication Type ---")
print(communication.round(4).to_string(index=False))

# ------------------------------------------
# 3. Aggregate at Run Level
# ------------------------------------------

run_records = []

for run_id, group in df.groupby("run_id"):

    first = group.iloc[0]

    modified = group[group["message_changed"]]

    eligible = modified[
        modified["original_has_answer"]
    ]

    original_bytes = group["bytes_original"].sum()
    sent_bytes = group["bytes_sent"].sum()

    run_records.append({
        "run_id": run_id,
        "task_id": first["task_id"],
        "mode": first["mode"],
        "setting": first["setting"],
        "complexity": first["complexity"],
        "level": first["level"],

        "messages": len(group),
        "changed_messages": len(modified),

        "original_bytes": original_bytes,
        "sent_bytes": sent_bytes,

        "byte_retention":
            sent_bytes / original_bytes
            if original_bytes > 0 else None,

        "mean_semantic_retention":
            modified["semantic_retention"].mean(),

        "mean_numerical_retention":
            modified["numerical_retention"].mean(),

        "mean_entity_retention":
            modified["entity_retention"].mean(),

        "eligible_answer_messages": len(eligible),

        "answer_messages_retained":
            int((eligible["answer_retained"] == 1).sum()),

        "answer_messages_lost":
            int((eligible["answer_retained"] == 0).sum()),

        "answer_retention_rate":
            eligible["answer_retained"].mean(),

        "any_original_answer":
            bool(group["original_has_answer"].any()),

        "any_sent_answer":
            bool(group["sent_has_answer"].any()),

        "em": first["em"],
        "f1": first["f1"],

        "answer_semantic_similarity":
            first["answer_semantic_similarity"]
    })

runs = pd.DataFrame(run_records)

runs.to_csv(
    OUTPUT_DIR / "retention_by_run.csv",
    index=False
)

print("\n--- Run-Level Dataset ---")
print("Total runs:", len(runs))
print("Live runs:", (runs["mode"] == "live").sum())
print("Replay runs:", (runs["mode"] == "replay").sum())

# ------------------------------------------
# 4. Reference Wording and Answer Accuracy
# ------------------------------------------

# Restrict to live compressed runs that had
# reference wording in at least one original message.
eligible_runs = runs[
    (runs["mode"] == "live") &
    (runs["level"] == "short_summary") &
    (runs["eligible_answer_messages"] > 0)
].copy()

# Determine whether reference wording
# appears anywhere in transmitted messages.
eligible_runs["answer_status"] = (
    eligible_runs["any_sent_answer"].map({
        True: "reference_wording_present",
        False: "reference_wording_absent"
    })
)

relationship = eligible_runs.groupby([
    "setting", "answer_status"
]).agg(
    runs=("run_id", "count"),
    exact_match=("em", "mean"),
    f1=("f1", "mean"),
    semantic_accuracy=(
        "answer_semantic_similarity", "mean"
    )
).reset_index()

relationship.to_csv(
    OUTPUT_DIR / "retention_accuracy_relationship.csv",
    index=False
)

print("\n--- Reference Wording vs. Answer Accuracy ---")
print(relationship.round(4).to_string(index=False))

# ------------------------------------------
# 5. Exploratory Correlations
# ------------------------------------------

correlation_metrics = [
    "byte_retention",
    "mean_semantic_retention",
    "mean_numerical_retention",
    "mean_entity_retention",
    "answer_retention_rate",
    "em",
    "f1",
    "answer_semantic_similarity"
]

live_compressed = runs[
    (runs["mode"] == "live") &
    (runs["level"] == "short_summary")
]

correlations = live_compressed[
    correlation_metrics
].corr(method="spearman")

correlations.to_csv(
    OUTPUT_DIR / "retention_correlations.csv"
)

print("\n--- Spearman Correlations with Answer Performance ---")

print(correlations[[
    "em",
    "f1",
    "answer_semantic_similarity"
]].round(4).to_string())

# Pooled correlations mix single- and multi-agent runs, which differ
# in both retention and accuracy, so repeat them within each setting.
by_setting = []

for setting, group in live_compressed.groupby("setting"):
    corr = group[correlation_metrics].corr(method="spearman")

    for metric in correlation_metrics[:5]:
        by_setting.append({
            "setting": setting,
            "metric": metric,
            "n_runs": int(group[[metric, "em"]].dropna().shape[0]),
            "spearman_em": corr.loc[metric, "em"],
            "spearman_f1": corr.loc[metric, "f1"],
            "spearman_answer_similarity":
                corr.loc[metric, "answer_semantic_similarity"],
        })

by_setting = pd.DataFrame(by_setting)

by_setting.to_csv(
    OUTPUT_DIR / "retention_correlations_by_setting.csv",
    index=False
)

print("\n--- Spearman Correlations Within Each Setting ---")
print(by_setting.round(4).to_string(index=False))

print("\nInformation retention summaries saved!")
