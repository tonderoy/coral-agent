from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

# ------------------------------------------
# 1. Load and Merge Experimental Data
# ------------------------------------------

semantic = pd.read_csv(
    OUTPUT_DIR / "semantic_accuracy.csv"
)

crypto = pd.read_csv(
    ROOT / "crypto" / "overhead_by_run.csv"
)

semantic = semantic[
    semantic["mode"] == "live"
].copy()

print("Live semantic runs:", len(semantic))
print("Cryptographic runs:", len(crypto))

assert semantic["run_id"].is_unique
assert crypto["run_id"].is_unique
assert set(semantic["run_id"]) == set(crypto["run_id"])

df = semantic.merge(
    crypto,
    on="run_id",
    suffixes=("", "_crypto"),
    validate="one_to_one"
)

assert len(df) == 400

# Confirm that experimental metadata agrees

for column in ["setting", "complexity", "level"]:
    assert (
        df[column] == df[f"{column}_crypto"]
    ).all(), f"Mismatch in {column}"

for column in ["em", "f1"]:
    assert np.allclose(
        df[column],
        df[f"{column}_crypto"],
        atol=0.000051,
        rtol=0
    ), f"Mismatch in {column}"

print("Successfully matched all", len(df), "runs.")

# Independently verify payload measurements
# against the original message logs.

import json

with open(
    ROOT / "logs" / "messages.jsonl",
    encoding="utf-8"
) as f:
    messages = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

live_messages = pd.DataFrame([
    {
        "run_id": m["run_id"],
        "payload_check": len(m["sent"].encode("utf-8"))
    }
    for m in messages
    if m["mode"] == "live"
])

payload_check = live_messages.groupby("run_id").agg(
    payload_check=("payload_check", "sum"),
    message_count_check=("payload_check", "size")
).reset_index()

df = df.merge(
    payload_check,
    on="run_id",
    validate="one_to_one"
)

assert len(df) == 400
assert (df["payload"] == df["payload_check"]).all()
assert (df["msgs"] == df["message_count_check"]).all()

print("Payload bytes and message counts verified.")

# ------------------------------------------
# 2. Calculate Per-Run Overhead
# ------------------------------------------

for scheme in ["ed25519", "mldsa44"]:

    df[f"{scheme}_overhead_bytes"] = (
        df[f"{scheme}_bytes"] - df["payload"]
    )

    df[f"{scheme}_overhead_pct"] = (
        df[f"{scheme}_overhead_bytes"]
        / df["payload"].replace(0, np.nan)
        * 100
    )

    df[f"{scheme}_sign_verify_ms"] = (
        df[f"{scheme}_sign_ms"]
        + df[f"{scheme}_verify_ms"]
    )

df["pq_additional_bytes"] = (
    df["mldsa44_bytes"] - df["ed25519_bytes"]
)

df["pq_size_multiplier"] = (
    df["mldsa44_bytes"]
    / df["ed25519_bytes"].replace(0, np.nan)
)

df.to_csv(
    OUTPUT_DIR / "combined_efficiency_by_run.csv",
    index=False
)

# ------------------------------------------
# 3. Aggregate by Experimental Condition
# ------------------------------------------

group_columns = [
    "setting",
    "complexity",
    "level"
]

rows = []

def safe_divide(numerator, denominator):
    return (
        numerator / denominator
        if denominator > 0
        else np.nan
    )

for key, group in df.groupby(group_columns):

    setting, complexity, level = key

    runs = len(group)
    correct = group["em"].sum()
    f1_total = group["f1"].sum()
    semantic_total = group["semantic_similarity"].sum()

    payload_total = group["payload"].sum()

    row = {
        "setting": setting,
        "complexity": complexity,
        "level": level,
        "runs": runs,
        "correct_answers": correct,
        "em_accuracy": group["em"].mean(),
        "mean_f1": group["f1"].mean(),
        "mean_semantic_similarity":
            group["semantic_similarity"].mean(),
        "messages_per_task": group["msgs"].mean(),
        "payload_total_bytes": payload_total,
        "payload_bytes_per_task":
            payload_total / runs,
        "payload_bytes_per_correct_answer":
            safe_divide(payload_total, correct)
    }

    for scheme in ["ed25519", "mldsa44"]:

        total = group[f"{scheme}_bytes"].sum()

        row[f"{scheme}_total_bytes"] = total

        row[f"{scheme}_bytes_per_task"] = (
            total / runs
        )

        row[f"{scheme}_overhead_bytes_per_task"] = (
            (total - payload_total) / runs
        )

        row[f"{scheme}_overhead_pct"] = (
            safe_divide(
                total - payload_total,
                payload_total
            ) * 100
        )

        row[f"{scheme}_bytes_per_correct_answer"] = (
            safe_divide(total, correct)
        )

        row[f"{scheme}_bytes_per_f1_unit"] = (
            safe_divide(total, f1_total)
        )

        row[f"{scheme}_bytes_per_semantic_unit"] = (
            safe_divide(total, semantic_total)
        )

        row[f"{scheme}_sign_verify_ms_per_task"] = (
            group[f"{scheme}_sign_verify_ms"].mean()
        )

    row["pq_size_multiplier"] = safe_divide(
        row["mldsa44_total_bytes"],
        row["ed25519_total_bytes"]
    )

    rows.append(row)

summary = pd.DataFrame(rows)

assert len(summary) == 8
assert (summary["runs"] == 50).all()

summary.to_csv(
    OUTPUT_DIR / "combined_efficiency_by_condition.csv",
    index=False
)

print("\n--- Combined Efficiency by Condition ---")

display_columns = [
    "setting",
    "complexity",
    "level",
    "em_accuracy",
    "mean_semantic_similarity",
    "payload_bytes_per_task",
    "ed25519_bytes_per_task",
    "mldsa44_bytes_per_task",
    "ed25519_bytes_per_correct_answer",
    "mldsa44_bytes_per_correct_answer"
]

print(
    summary[display_columns]
    .round(3)
    .to_string(index=False)
)

# ------------------------------------------
# 4. Compression Savings
# ------------------------------------------

full = summary[
    summary["level"] == "full"
].copy()

compressed = summary[
    summary["level"] == "short_summary"
].copy()

comparison = full.merge(
    compressed,
    on=["setting", "complexity"],
    suffixes=("_full", "_compressed"),
    validate="one_to_one"
)

savings_rows = []

for _, row in comparison.iterrows():

    result = {
        "setting": row["setting"],
        "complexity": row["complexity"],
        "em_change_pp": (
            row["em_accuracy_compressed"]
            - row["em_accuracy_full"]
        ) * 100,
        "semantic_similarity_change": (
            row["mean_semantic_similarity_compressed"]
            - row["mean_semantic_similarity_full"]
        ),
        "message_count_change_pct": (
            1 - safe_divide(
                row["messages_per_task_compressed"],
                row["messages_per_task_full"]
            )
        ) * -100
    }

    for scheme in ["payload", "ed25519", "mldsa44"]:

        for metric in [
            "bytes_per_task",
            "bytes_per_correct_answer"
        ]:

            column = f"{scheme}_{metric}"

            result[f"{column}_savings_pct"] = (
                1 - safe_divide(
                    row[f"{column}_compressed"],
                    row[f"{column}_full"]
                )
            ) * 100

    # Compare compressed post-quantum communication
    # with uncompressed classical communication.

    result["compressed_pq_vs_full_ed_multiplier"] = (
        safe_divide(
            row["mldsa44_bytes_per_task_compressed"],
            row["ed25519_bytes_per_task_full"]
        )
    )

    result["compressed_pq_vs_full_ed_correct_multiplier"] = (
        safe_divide(
            row["mldsa44_bytes_per_correct_answer_compressed"],
            row["ed25519_bytes_per_correct_answer_full"]
        )
    )

    savings_rows.append(result)

savings = pd.DataFrame(savings_rows)

savings.to_csv(
    OUTPUT_DIR / "combined_compression_savings.csv",
    index=False
)

print("\n--- Compression Savings ---")
print(savings.round(3).to_string(index=False))

# ------------------------------------------
# 5. Overall Signature Scheme Comparison
# ------------------------------------------

overall_rows = []

for scheme in ["ed25519", "mldsa44"]:

    total = df[f"{scheme}_bytes"].sum()

    overall_rows.append({
        "scheme": scheme,
        "runs": len(df),
        "total_bytes": total,
        "bytes_per_task": total / len(df),
        "bytes_per_correct_answer":
            safe_divide(total, df["em"].sum()),
        "bytes_per_f1_unit":
            safe_divide(total, df["f1"].sum()),
        "bytes_per_semantic_unit":
            safe_divide(
                total,
                df["semantic_similarity"].sum()
            ),
        "sign_verify_ms_per_task":
            df[f"{scheme}_sign_verify_ms"].mean()
    })

overall = pd.DataFrame(overall_rows)

overall.to_csv(
    OUTPUT_DIR / "combined_signature_comparison.csv",
    index=False
)

print("\n--- Overall Signature Comparison ---")
print(overall.round(3).to_string(index=False))

# ------------------------------------------
# 6. Visualization Setup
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


summary["label"] = (
    summary["setting"].map({
        "single_agent": "Single-agent",
        "multi_agent": "Multi-agent"
    })
    + "\n"
    + summary["complexity"].map({
        "single_step": "Single-step",
        "multi_step": "Multi-step"
    })
    + "\n"
    + summary["level"].map({
        "full": "Full",
        "short_summary": "Compressed"
    })
)

x = np.arange(len(summary))
width = 0.25

# ------------------------------------------
# Figure 1: Communication Cost per Task
# ------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    x - width,
    summary["payload_bytes_per_task"],
    width,
    label="Unsigned payload",
    color=GREEN
)

ax.bar(
    x,
    summary["ed25519_bytes_per_task"],
    width,
    label="Ed25519",
    color=BLUE
)

ax.bar(
    x + width,
    summary["mldsa44_bytes_per_task"],
    width,
    label="ML-DSA-44",
    color=ORANGE
)

ax.set_xticks(x)
ax.set_xticklabels(summary["label"], fontsize=9)
ax.set_ylabel("Mean bytes per task")
ax.set_title(
    "Communication Cost by Signature Scheme and Condition"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    ncol=3,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "combined_bytes_per_task"
)

# ------------------------------------------
# Figure 2: Bytes per Correct Answer
# ------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    x - width,
    summary["payload_bytes_per_correct_answer"],
    width,
    label="Unsigned payload",
    color=GREEN
)

ax.bar(
    x,
    summary["ed25519_bytes_per_correct_answer"],
    width,
    label="Ed25519",
    color=BLUE
)

ax.bar(
    x + width,
    summary["mldsa44_bytes_per_correct_answer"],
    width,
    label="ML-DSA-44",
    color=ORANGE
)

ax.set_xticks(x)
ax.set_xticklabels(summary["label"], fontsize=9)
ax.set_ylabel("Bytes per exact-match correct answer")

ax.set_title(
    "Communication Efficiency Adjusted for Answer Accuracy"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    ncol=3,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "combined_bytes_per_correct_answer"
)

# ------------------------------------------
# Figure 3: Compression Savings
# ------------------------------------------

labels = (
    savings["setting"].map({
        "single_agent": "Single-agent",
        "multi_agent": "Multi-agent"
    })
    + "\n"
    + savings["complexity"].map({
        "single_step": "Single-step",
        "multi_step": "Multi-step"
    })
)

x = np.arange(len(savings))

fig, ax = plt.subplots(figsize=(10, 6))

for offset, scheme, label, color in [
    (-width, "payload", "Unsigned payload", GREEN),
    (0, "ed25519", "Ed25519", BLUE),
    (width, "mldsa44", "ML-DSA-44", ORANGE)
]:

    values = savings[
        f"{scheme}_bytes_per_task_savings_pct"
    ]

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.1f}%" for v in values],
        padding=3,
        fontsize=9
    )

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Reduction in bytes per task (%)")
ax.set_title("Communication Savings from Semantic Compression")

ax.margins(y=0.18)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "combined_compression_savings"
)

# ------------------------------------------
# Figure 4: Can Compression Offset PQ Cost?
# ------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

values = savings[
    "compressed_pq_vs_full_ed_multiplier"
]

bars = ax.bar(
    labels,
    values,
    color=ORANGE,
    width=0.55
)

ax.axhline(
    1,
    color=BLUE,
    linestyle="--",
    label="Uncompressed Ed25519 baseline"
)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}x" for v in values],
    padding=5
)

ax.set_ylim(0, max(values.max(), 1) * 1.25)

ax.set_ylabel("Communication cost ratio")

ax.set_title(
    "Compressed ML-DSA-44 vs. Uncompressed Ed25519"
)

ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "combined_pq_offset"
)

print("\nCombined efficiency analysis complete!")
