import json
import re
import numpy as np
import pandas as pd
import spacy

from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer

# ------------------------------------------
# Setup
# ------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading models...")

nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load message logs
with open(ROOT / "logs" / "messages.jsonl",
          encoding="utf-8") as f:
    messages = [json.loads(line) for line in f]

# Load experimental results
with open(ROOT / "logs" / "results.jsonl",
          encoding="utf-8") as f:
    results = [json.loads(line) for line in f]

results_by_id = {
    r["run_id"]: r for r in results
}

# Load existing semantic accuracy scores
accuracy = pd.read_csv(
    OUTPUT_DIR / "semantic_accuracy.csv"
)

similarity_by_id = dict(zip(
    accuracy["run_id"],
    accuracy["semantic_similarity"]
))

print(f"Loaded {len(messages)} messages")
print(f"Loaded {len(results)} experimental results")

# ------------------------------------------
# Text Processing
# ------------------------------------------

def clean_text(text):
    return re.sub(
        r"\[Doc\s+\d+\]", "", text or ""
    ).strip()


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def contains_answer(text, answer):
    normalized_text = normalize_text(text)
    normalized_answer = normalize_text(answer)

    if not normalized_answer:
        return False

    return (
        f" {normalized_answer} "
        in f" {normalized_text} "
    )


# ------------------------------------------
# Numerical Retention
# ------------------------------------------

def extract_numbers(text):
    return set(re.findall(
        r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%)?",
        text
    ))


# ------------------------------------------
# Named Entity Retention
# ------------------------------------------

@lru_cache(maxsize=5000)
def extract_entities(text):
    doc = nlp(text)

    return {
        ent.text.lower().strip()
        for ent in doc.ents
        if ent.label_ in {
            "PERSON", "ORG", "GPE", "LOC",
            "FAC", "NORP", "EVENT", "PRODUCT",
            "WORK_OF_ART", "LAW"
        }
    }


def retention(original_items, sent_items):
    if not original_items:
        return None

    return len(
        original_items & sent_items
    ) / len(original_items)


# ------------------------------------------
# Semantic Retention
# ------------------------------------------

# Split long messages into token chunks to
# avoid silently truncating their contents.

tokenizer = model.tokenizer

CHUNK_SIZE = (
    model.max_seq_length
    - tokenizer.num_special_tokens_to_add(pair=False)
    - 8
)


@lru_cache(maxsize=5000)
def message_embedding(text):

    if not text.strip():
        return None

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    chunks = [
        token_ids[i:i + CHUNK_SIZE]
        for i in range(0, len(token_ids), CHUNK_SIZE)
    ]

    chunk_texts = [
        tokenizer.decode(
            chunk,
            skip_special_tokens=True
        )
        for chunk in chunks
    ]

    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # Weight each chunk by its token count
    weights = [len(chunk) for chunk in chunks]

    combined = np.average(
        embeddings,
        axis=0,
        weights=weights
    )

    norm = np.linalg.norm(combined)

    if norm == 0:
        return None

    return combined / norm


def semantic_retention(original, sent):

    if not original.strip() or not sent.strip():
        return None

    # Identical messages need no model inference
    if original == sent:
        return 1.0

    original_embedding = message_embedding(original)
    sent_embedding = message_embedding(sent)

    if original_embedding is None or sent_embedding is None:
        return None

    return float(np.clip(
        np.dot(original_embedding, sent_embedding),
        -1.0,
        1.0
    ))


# ------------------------------------------
# Process All Messages
# ------------------------------------------

records = []
unmatched_messages = 0

print("\nStarting information retention analysis...")

for i, message in enumerate(messages, start=1):

    run_id = message["run_id"]
    result = results_by_id.get(run_id)

    if result is None:
        unmatched_messages += 1
        continue

    original = clean_text(message["original"])
    sent = clean_text(message["sent"])

    # Word and byte retention
    words_original = message["words_original"]
    words_sent = message["words_sent"]

    word_retention = (
        words_sent / words_original
        if words_original > 0 else None
    )

    bytes_original = len(
        message["original"].encode("utf-8")
    )

    bytes_sent = len(
        message["sent"].encode("utf-8")
    )

    byte_retention = (
        bytes_sent / bytes_original
        if bytes_original > 0 else None
    )

    # Numerical retention
    original_numbers = extract_numbers(original)
    sent_numbers = extract_numbers(sent)

    number_score = retention(
        original_numbers, sent_numbers
    )

    # Named entity retention
    original_entities = extract_entities(original)
    sent_entities = extract_entities(sent)

    entity_score = retention(
        original_entities, sent_entities
    )

    # Semantic retention
    semantic_score = semantic_retention(
        original, sent
    )

    # Reference answer retention
    gold_answers = result["gold"]

    original_matches = [
        answer for answer in gold_answers
        if contains_answer(original, answer)
    ]

    sent_matches = [
        answer for answer in gold_answers
        if contains_answer(sent, answer)
    ]

    original_has_answer = bool(original_matches)
    sent_has_answer = bool(sent_matches)

    answer_retained = (
        int(sent_has_answer)
        if original_has_answer else None
    )

    # Store all measurements
    records.append({
        "run_id": run_id,
        "task_id": message["task_id"],
        "setting": message["setting"],
        "complexity": message["complexity"],
        "level": message["level"],
        "mode": message["mode"],
        "step": message["step"],
        "sender": message["sender"],
        "receiver": message["receiver"],
        "replayed": message["replayed"],

        "message_changed":
            message["original"] != message["sent"],

        "words_original": words_original,
        "words_sent": words_sent,
        "word_retention": word_retention,

        "word_reduction":
            1 - word_retention
            if word_retention is not None else None,

        "bytes_original": bytes_original,
        "bytes_sent": bytes_sent,
        "byte_retention": byte_retention,

        "numerical_retention": number_score,
        "original_number_count": len(original_numbers),

        "retained_numbers": json.dumps(
            sorted(original_numbers & sent_numbers)
        ),

        "lost_numbers": json.dumps(
            sorted(original_numbers - sent_numbers)
        ),

        "entity_retention": entity_score,
        "original_entity_count": len(original_entities),

        "retained_entities": json.dumps(
            sorted(original_entities & sent_entities)
        ),

        "lost_entities": json.dumps(
            sorted(original_entities - sent_entities)
        ),

        "semantic_retention": semantic_score,

        "original_has_answer": original_has_answer,
        "sent_has_answer": sent_has_answer,
        "answer_retained": answer_retained,

        "original_answer_matches": json.dumps(
            original_matches
        ),

        "sent_answer_matches": json.dumps(
            sent_matches
        ),

        "question": result["question"],
        "gold": json.dumps(gold_answers),
        "prediction": result["prediction"],
        "em": result["em"],
        "f1": result["f1"],

        "answer_semantic_similarity":
            similarity_by_id.get(run_id),

        "replay_diverged":
            result.get("replay_diverged")
    })

    if i % 100 == 0 or i == len(messages):
        print(
            f"Processed {i}/{len(messages)} messages"
        )

# ------------------------------------------
# Export Results
# ------------------------------------------

df = pd.DataFrame(records)

output_file = (
    OUTPUT_DIR / "information_retention.csv"
)

df.to_csv(output_file, index=False)

# ------------------------------------------
# Preliminary Summary
# ------------------------------------------

print("\n--- Processing Summary ---")
print("Messages processed:", len(df))
print("Unmatched messages:", unmatched_messages)
print("Unique runs:", df["run_id"].nunique())

print("\n--- Message Counts by Condition ---")

print(df.groupby([
    "mode", "setting", "level"
]).size().to_string())

# Only changed messages for preliminary
# compression-specific statistics
changed = df[df["message_changed"]].copy()

print("\n--- Changed Messages ---")
print("Total:", len(changed))

metrics = [
    "word_retention",
    "byte_retention",
    "numerical_retention",
    "entity_retention",
    "semantic_retention",
    "answer_retained"
]

print("\n--- Mean Retention: Changed Messages ---")
print(changed[metrics].mean().round(4).to_string())

print("\n--- Valid Observations per Metric ---")
print(changed[metrics].count().to_string())

print("\n--- Reference Answer Retention ---")

eligible = changed[
    changed["original_has_answer"]
]

print("Eligible messages:", len(eligible))

print(
    "Reference wording retained:",
    int((eligible["answer_retained"] == 1).sum())
)

print(
    "Reference wording lost:",
    int((eligible["answer_retained"] == 0).sum())
)

print(f"\nResults saved to: {output_file}")
print("Information retention analysis complete!")
