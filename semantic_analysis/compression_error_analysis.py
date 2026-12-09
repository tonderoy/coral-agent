import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

# Load existing analysis datasets
accuracy = pd.read_csv(
    OUTPUT_DIR / "semantic_accuracy.csv"
)

retention = pd.read_csv(
    OUTPUT_DIR / "information_retention.csv"
)

# Load original message logs
with open(ROOT / "logs" / "messages.jsonl",
          encoding="utf-8") as f:
    messages = [json.loads(line) for line in f]

# Restrict to live experiments
live = accuracy[accuracy["mode"] == "live"].copy()

keys = ["task_id", "setting", "complexity"]

full = live[live["level"] == "full"]
compressed = live[live["level"] == "short_summary"]

# Match full and compressed experiments
pairs = full.merge(
    compressed,
    on=keys,
    suffixes=("_full", "_compressed"),
    validate="one_to_one"
)

# Identify degraded and improved outcomes
failures = pairs[
    (pairs["em_full"] == 1) &
    (pairs["em_compressed"] == 0)
].copy()

improvements = pairs[
    (pairs["em_full"] == 0) &
    (pairs["em_compressed"] == 1)
].copy()

print("Matched pairs:", len(pairs))
print("Degraded outcomes:", len(failures))
print("Improved outcomes:", len(improvements))

# ------------------------------------------
# Extract evidence for qualitative review
# ------------------------------------------

records = []

for case_id, (_, case) in enumerate(
    failures.iterrows(), start=1
):

    run_id = case["run_id_compressed"]

    case_retention = retention[
        retention["run_id"] == run_id
    ]

    changed = case_retention[
        case_retention["message_changed"]
    ]

    eligible = changed[
        changed["original_has_answer"]
    ]

    case_messages = [
        m for m in messages
        if m["run_id"] == run_id
    ]

    full_messages = [
        m for m in messages
        if m["run_id"] == case["run_id_full"]
    ]

    changed_messages = [
        m for m in case_messages
        if m["original"] != m["sent"]
    ]

    records.append({
        "case_id": case_id,
        "task_id": case["task_id"],
        "setting": case["setting"],
        "complexity": case["complexity"],

        "question": case["question_full"],
        "gold": case["gold_full"],

        "full_run_id": case["run_id_full"],
        "compressed_run_id": run_id,

        "full_prediction": case["prediction_full"],
        "compressed_prediction":
            case["prediction_compressed"],

        "full_semantic_similarity":
            case["semantic_similarity_full"],

        "compressed_semantic_similarity":
            case["semantic_similarity_compressed"],

        "compressed_f1": case["f1_compressed"],

        "mean_message_similarity":
            changed["semantic_retention"].mean(),

        "mean_numerical_retention":
            changed["numerical_retention"].mean(),

        "mean_entity_retention":
            changed["entity_retention"].mean(),

        "reference_wording_original":
            bool(case_retention["original_has_answer"].any()),

        "reference_wording_sent":
            bool(case_retention["sent_has_answer"].any()),

        "reference_messages_lost":
            int((eligible["answer_retained"] == 0).sum()),

        "lost_numbers":
            " | ".join(changed["lost_numbers"].astype(str)),

        "lost_entities":
            " | ".join(changed["lost_entities"].astype(str)),

        "full_messages": json.dumps(
            full_messages, ensure_ascii=False
        ),

        "compressed_run_messages": json.dumps(
            case_messages, ensure_ascii=False
        ),

        "changed_messages": json.dumps(
            changed_messages, ensure_ascii=False
        ),

        "compressed_raw_output":
            case["raw_output_compressed"],

        "human_correctness": "",
        "error_category": "",
        "secondary_error_category": "",
        "compression_attribution": "",
        "review_notes": "",
        "review_status": "pending"
    })

review = pd.DataFrame(records)

# Export complete review dataset
review.to_csv(
    OUTPUT_DIR / "compression_error_review.csv",
    index=False
)

# Export improved cases separately
improvements.to_csv(
    OUTPUT_DIR / "compression_improved_cases.csv",
    index=False
)

# Export a compact version for easier review
compact_columns = [
    "case_id",
    "setting",
    "complexity",
    "question",
    "gold",
    "full_prediction",
    "compressed_prediction",
    "compressed_semantic_similarity",
    "reference_wording_original",
    "reference_wording_sent",
    "reference_messages_lost",
    "human_correctness",
    "error_category",
    "secondary_error_category",
    "compression_attribution",
    "review_notes",
    "review_status"
]

review[compact_columns].to_csv(
    OUTPUT_DIR / "compression_error_review_compact.csv",
    index=False
)

# ------------------------------------------
# Preliminary statistics
# ------------------------------------------

print("\n--- Failures by Experimental Condition ---")

print(
    review.groupby([
        "setting", "complexity"
    ]).size().to_string()
)

print("\n--- Improved Cases by Condition ---")

print(
    improvements.groupby([
        "setting", "complexity"
    ]).size().to_string()
)

print("\n--- Reference Wording in Failure Cases ---")

print(
    review.groupby([
        "reference_wording_original",
        "reference_wording_sent"
    ]).size().to_string()
)

print("\n--- Compressed Answer Semantic Similarity ---")

print(
    review["compressed_semantic_similarity"]
    .describe().round(4).to_string()
)

print("\n--- First Five Cases ---")

print(
    review[[
        "case_id",
        "question",
        "full_prediction",
        "compressed_prediction",
        "compressed_semantic_similarity"
    ]].head().to_string(index=False)
)

print("\nCompression error review files generated!")
