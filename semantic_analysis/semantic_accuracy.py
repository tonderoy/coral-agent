import json
from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer

# Locate project directory and experimental results
ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "logs" / "results.jsonl"

# Create output directory
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load experimental records
with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

print(f"Total experimental runs: {len(records)}")

# Load pretrained Sentence-BERT model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Store semantic scoring results
results = []

for i, record in enumerate(records):
    prediction = record["prediction"]
    references = record["gold"]

    # Calculate similarity against all accepted answers
    if prediction and references:
        embeddings = model.encode(
            [prediction] + references
        )

        scores = model.similarity(
            embeddings[0], embeddings[1:]
        )

        # Keep the highest similarity score
        semantic_score = scores.max().item()
    else:
        semantic_score = None

    # Preserve existing experimental data
    result = record.copy()
    result["semantic_similarity"] = semantic_score
    results.append(result)

    # Display progress every 50 runs
    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{len(records)} runs")

# Convert results into a table
df = pd.DataFrame(results)

# Save results to CSV
output_file = OUTPUT_DIR / "semantic_accuracy.csv"
df.to_csv(output_file, index=False)

print("\nAnalysis complete!")
print(f"Results saved to: {output_file}")
print(f"Mean semantic similarity: "
      f"{df['semantic_similarity'].mean():.4f}")
