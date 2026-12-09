from pathlib import Path
import pandas as pd

# Locate results directory
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

# Load semantic similarity results
df = pd.read_csv(OUTPUT_DIR / "semantic_accuracy.csv")

# Identify answers that failed exact match
failed = df[
    (df["em"] == 0) &
    (df["semantic_similarity"].notna())
].copy()

# Record total failed experimental runs
total_failed_runs = len(failed)

# Remove repeated question-answer combinations
# for manual validation only
failed = failed.drop_duplicates(
    subset=["question", "gold", "prediction"]
).copy()

print(f"Total failed runs: {total_failed_runs}")
print(f"Unique failed answer combinations: {len(failed)}")

# Identify high-similarity answers that failed EM
high_similarity = failed.nlargest(
    10, "semantic_similarity"
).copy()

high_similarity["sample_category"] = "high_similarity"

# Identify low-similarity answers that failed EM
low_similarity = failed.nsmallest(
    10, "semantic_similarity"
).copy()

low_similarity["sample_category"] = "low_similarity"

# Identify moderate-similarity answers
failed["distance_from_middle"] = (
    failed["semantic_similarity"] - 0.5
).abs()

moderate_similarity = failed.nsmallest(
    10, "distance_from_middle"
).copy()

moderate_similarity["sample_category"] = "moderate_similarity"

# Combine all validation examples
validation = pd.concat(
    [
        high_similarity,
        moderate_similarity,
        low_similarity
    ],
    ignore_index=True
)

# Select relevant columns for manual review
columns = [
    "run_id",
    "sample_category",
    "setting",
    "complexity",
    "level",
    "mode",
    "question",
    "gold",
    "prediction",
    "em",
    "f1",
    "semantic_similarity"
]

validation = validation[columns].copy()

# Add columns for human evaluation
validation["human_correctness"] = ""
validation["error_category"] = ""
validation["review_notes"] = ""

# Save manual validation dataset
validation.to_csv(
    OUTPUT_DIR / "semantic_validation.csv",
    index=False
)

print(f"Total exact-match failures: {len(failed)}")
print(f"Validation examples selected: {len(validation)}")

print("\n--- Validation Sample Summary ---")
print(
    validation.groupby("sample_category")
    ["semantic_similarity"]
    .agg(["count", "min", "max", "mean"])
    .round(4)
    .to_string()
)

print("\n--- Top 5 High-Similarity EM Failures ---")

for _, row in high_similarity.head(5).iterrows():
    print("\nQuestion:", row["question"])
    print("Reference:", row["gold"])
    print("Prediction:", row["prediction"])
    print(f"F1: {row['f1']:.4f}")
    print(f"Similarity: {row['semantic_similarity']:.4f}")

print("\nValidation dataset saved successfully!")
