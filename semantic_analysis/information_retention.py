import json
import re
import spacy
from pathlib import Path

# Locate project directory
ROOT = Path(__file__).resolve().parent.parent

# Load English named entity recognition model
nlp = spacy.load("en_core_web_sm")

# Load message logs
with open(ROOT / "logs" / "messages.jsonl",
          encoding="utf-8") as f:
    messages = [json.loads(line) for line in f]

# Select our Newton compressed message
message = next(
    m for m in messages
    if m["run_id"] == "89b65a00c4494abcb05a780f7dd56253"
)

# Remove document identifiers to avoid counting
# metadata such as [Doc 0] as factual information
def clean_text(text):
    return re.sub(r"\[Doc\s+\d+\]", "", text).strip()

original = clean_text(message["original"])
sent = clean_text(message["sent"])

# Extract numerical values
def extract_numbers(text):
    return set(re.findall(
        r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%)?",
        text
    ))

# Extract named entities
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

# Calculate retention
def retention(original_items, sent_items):
    if not original_items:
        return None

    return len(
        original_items & sent_items
    ) / len(original_items)

# Extract information from both messages
original_numbers = extract_numbers(original)
sent_numbers = extract_numbers(sent)

original_entities = extract_entities(original)
sent_entities = extract_entities(sent)

# Calculate word retention
word_retention = (
    message["words_sent"] / message["words_original"]
)

# Display results
print("Total logged messages:", len(messages))

print("\n--- Word Retention ---")
print("Original words:", message["words_original"])
print("Sent words:", message["words_sent"])
print(f"Word retention: {word_retention:.2%}")
print(f"Word reduction: {1 - word_retention:.2%}")

print("\n--- Numerical Retention ---")
print("Original numbers:", sorted(original_numbers))
print("Sent numbers:", sorted(sent_numbers))
print("Retained numbers:",
      sorted(original_numbers & sent_numbers))
print("Lost numbers:",
      sorted(original_numbers - sent_numbers))
print("Numerical retention:",
      retention(original_numbers, sent_numbers))

print("\n--- Named Entity Retention ---")
print("Original entities:", sorted(original_entities))
print("Sent entities:", sorted(sent_entities))
print("Retained entities:",
      sorted(original_entities & sent_entities))
print("Lost entities:",
      sorted(original_entities - sent_entities))
print("Newly detected entities:",
      sorted(sent_entities - original_entities))
print("Entity retention:",
      retention(original_entities, sent_entities))

# ------------------------------------------
# Semantic Retention
# ------------------------------------------

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    [original, sent],
    convert_to_tensor=True
)

semantic_retention = model.similarity(
    embeddings[0], embeddings[1]
).item()

print("\n--- Semantic Retention ---")
print(f"Message similarity: {semantic_retention:.4f}")

# ------------------------------------------
# Reference Answer Retention
# ------------------------------------------

# Load experimental results
with open(ROOT / "logs" / "results.jsonl",
          encoding="utf-8") as f:
    results = [json.loads(line) for line in f]

# Match message to its experimental result
result = next(
    r for r in results
    if r["run_id"] == message["run_id"]
)

# Normalize text for literal answer matching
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

# Retrieve accepted reference answers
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

# Only measure retention if the original
# message contained an accepted answer
if original_has_answer:
    answer_retained = int(sent_has_answer)
else:
    answer_retained = None

print("\n--- Reference Answer Retention ---")
print("Question:", result["question"])
print("Reference answers:", gold_answers)
print("Original matches:", original_matches)
print("Sent matches:", sent_matches)
print("Original contains answer:", original_has_answer)
print("Sent contains answer:", sent_has_answer)
print("Answer retained:", answer_retained)

print("\n--- Final Answer Performance ---")
print("Prediction:", result["prediction"])
print("Exact match:", result["em"])
print("F1:", result["f1"])
