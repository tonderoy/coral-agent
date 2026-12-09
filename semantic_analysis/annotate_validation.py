from pathlib import Path
import pandas as pd

# Locate validation dataset
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "semantic_analysis" / "results"

df = pd.read_csv(OUTPUT_DIR / "semantic_validation.csv")

# Proposed annotations:
# (correctness, category, explanation)

annotations = [
    # HIGH SIMILARITY
    ("correct", "formatting_difference",
     "Same date expressed in a different format."),

    ("correct", "paraphrase",
     "Preserves the starch production mechanism."),

    ("correct", "morphological_variation",
     "Pluralization does not change essential meaning."),

    ("correct", "combined_references",
     "Combines accepted references but omits the US qualifier."),

    ("correct", "shortened_name",
     "Identifies the same person without the middle name."),

    ("correct", "numerical_equivalence",
     "Digit and written number express the same value."),

    ("correct", "additional_detail",
     "Contains the reference date; additional year requires verification."),

    ("correct", "terminological_variation",
     "Preserves the requested film genre."),

    ("correct", "terminological_variation",
     "Preserves the requested film genre."),

    ("correct", "shortened_entity_name",
     "Uses a shortened form of the reference company name."),

    # MODERATE SIMILARITY
    ("correct", "alternate_name",
     "Appears to identify the same person using a common name."),

    ("correct", "terminological_variation",
     "Identifies the chemical element requested."),

    ("partially_correct", "incomplete_date",
     "Provides a year but omits the requested day and month."),

    ("partially_correct", "missing_requested_term",
     "Describes construction without explicitly naming it."),

    ("correct", "additional_detail",
     "Includes the reference year and distinguishes novel and film."),

    ("incorrect", "date_mismatch",
     "Does not match the reference year; source verification needed."),

    ("incorrect", "date_mismatch",
     "Does not match the reference year; source verification needed."),

    ("incorrect", "incorrect_year",
     "Predicted founding year differs from the reference."),

    ("incorrect", "entity_mismatch",
     "Identifies a different entity from the reference."),

    ("uncertain", "additional_entity",
     "Includes Argentina but adds Brazil; source verification needed."),

    # LOW SIMILARITY
    ("incorrect", "answer_not_found",
     "Fails to provide the requested alternative name."),

    ("incorrect", "answer_not_found",
     "Fails to identify the Silk Road."),

    ("incorrect", "empty_answer",
     "No substantive prediction is present."),

    ("incorrect", "answer_not_found",
     "Fails to identify the architectural style."),

    ("incorrect", "wrong_answer_type",
     "Identifies a person instead of the requested pageant."),

    ("incorrect", "answer_not_found",
     "Fails to identify the alternative starch production method."),

    ("incorrect", "answer_not_found",
     "Fails to identify the alternative starch production method."),

    ("partially_correct", "missing_essential_detail",
     "Discusses gravity but omits the larger-distance condition."),

    ("incorrect", "answer_not_found",
     "Fails to identify the requested title."),

    ("partially_correct", "missing_essential_detail",
     "Describes rejection but omits the biblical inerrancy rationale.")
]

# Verify dataset size and order before applying labels
expected_ids = [
    "f5984620709d477eac9a3876458e2388",
    "97bdc177af0e4d6bb7bc836f94d2c2a5",
    "71cd05c36a84499c9fe2bec447187c9d",
    "60ef83402fd94b5a9173309376c46c37",
    "26525dbe1b754ce196bee941d42d6edd",
    "116fe2d59bc04b9893f1c16b9ca87d7e",
    "920119f4c50b4f888cbd15923c10119f",
    "369233d1243943f3b4f0fa05406f5e43",
    "7ba1333f90bd4543b577aa9cf9af2942",
    "a6beb9f84d04473aa55b548233080d67",
    "b5c5dce8043c4ba098f28adf56f4c6e6",
    "ceb39920207747cb833ececfad259cec",
    "7daa151cb24b49c68e8d8449a9bc9f3a",
    "85d9f4eaf0ba48ca9e46a8c8f6ca42e0",
    "fbb9705104ce467aa68164f1b10861fd",
    "e97e6c7857f64627b95e726acea4ffaf",
    "68072d4b77ca45599706d98f79801b12",
    "4bfd8a9fc1084c718248b9501d19dd7f",
    "1f1ffa4580934d13a7515d03ee3f8db7",
    "c65064b494974b7ab31aacfce7ba002a",
    "d52b8e02dd804f23aa35174497757913",
    "bcb3f281ea0e436bb2a0c00a9d1dcb12",
    "43065531ae7b4125a46886979307a412",
    "d758d13a6bab430c83205d45a28d0ced",
    "1c676889e86b4c688018f21977f2a688",
    "3c6f8af4a2ff4d7585d837b052a55ca1",
    "ab741c21754a426b80122d4e9a274e08",
    "89b65a00c4494abcb05a780f7dd56253",
    "5b9608a8c200470a9d54e7a23a7313cf",
    "585ed78a759847049191af5e3ca96d57"
]

assert len(df) == len(annotations), "Annotation count mismatch."
assert df["run_id"].tolist() == expected_ids, "Dataset order mismatch."

# Apply proposed annotations
df["proposed_correctness"] = [a[0] for a in annotations]
df["error_category"] = [a[1] for a in annotations]
df["review_notes"] = [a[2] for a in annotations]

# Document annotation provenance
df["annotation_source"] = "AI-assisted"
df["review_status"] = "pending_human_review"

# Flag examples requiring additional verification
df["requires_source_verification"] = False
df.loc[
    [3, 6, 10, 14, 15, 16, 18, 19],
    "requires_source_verification"
] = True

# Save separately to preserve original dataset
output_file = OUTPUT_DIR / "semantic_validation_annotated.csv"
df.to_csv(output_file, index=False)

# Summarize proposed correctness
print("\n--- Overall Proposed Correctness ---")
print(df["proposed_correctness"].value_counts())

print("\n--- Correctness by Similarity Group ---")
print(pd.crosstab(
    df["sample_category"],
    df["proposed_correctness"]
))

print("\n--- Answer Difference Categories ---")
print(df["error_category"].value_counts())

print("\n--- Examples Requiring Source Verification ---")
print(df["requires_source_verification"].sum())

print(f"\nAnnotated dataset saved to: {output_file}")
