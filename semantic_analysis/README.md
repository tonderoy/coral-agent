
# Semantic Compression and Post-Quantum Security Analysis

## Overview

This directory contains the semantic accuracy, information retention,
compression error, and combined cryptographic efficiency analyses for
the CY5120 project:

**Evaluating Semantic Compression and Post-Quantum Security in
Multi-Agent AI Communication**

The analysis evaluates the trade-offs between communication
compression, answer quality, information preservation, and
post-quantum digital signature overhead.

## Dataset

The experimental dataset consists of:

- 400 live experimental runs
- 200 replay experimental runs
- 600 total experimental runs
- 2,070 logged messages
- 1,089 messages modified through compression
- 200 matched full/compressed live-run pairs

The experiments compare single-agent and multi-agent architectures
across single-step and multi-step questions, using full communication
and short-summary communication.

## Research Objectives

1. Evaluate semantic answer accuracy beyond exact match and F1.
2. Quantify information retention under semantic compression.
3. Identify and categorize potential compression-related failures.
4. Evaluate communication efficiency when incorporating Ed25519
   and ML-DSA-44 digital signatures.

## Environment and Dependencies

The analysis was developed using Python 3.13.

Primary dependencies:

| Package | Version |
|---|---|
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| sentence-transformers | 6.3.0 |
| spaCy | 3.8.18 |
| en_core_web_sm | 3.8.0 |

The sentence embedding model is `all-MiniLM-L6-v2`.

From the repository root, install the required packages:

    python -m pip install -r semantic_analysis/requirements.txt
    python -m spacy download en_core_web_sm

The embedding model is downloaded when first initialized.
The requirements file records primary dependencies rather than
a complete environment lockfile.

## Input Files

The analysis uses the following existing project files:

- `logs/results.jsonl`: Experimental results and answer predictions.
- `logs/messages.jsonl`: Original and transmitted messages.
- `data/tasks.json`: Benchmark questions and source documents.
- `crypto/overhead_by_run.csv`: Per-run cryptographic overhead.

Run the analysis scripts from the repository root.

## Analysis Pipeline

### 1. Answer Similarity (semantic similarity to the reference)

Scripts:

- `semantic_accuracy.py`
- `analyze_semantic_accuracy.py`
- `plot_semantic_accuracy.py`
- `validate_semantic_accuracy.py`
- `annotate_validation.py`

Answer predictions and accepted reference answers are encoded using
the all-MiniLM-L6-v2 sentence embedding model.

For questions with multiple accepted references, the maximum cosine
similarity between the prediction and the reference embeddings is
used as the semantic similarity score.

Semantic similarity is evaluated alongside exact match and F1. It is a
similarity score, not an accuracy: every prediction receives a score,
including answers such as "Not found in documents", and the validation
below shows that mid-range scores (about 0.45-0.55) mix correct and
incorrect answers. Report it as a supplementary measure next to EM and
F1, not as a replacement accuracy. Script and file names keep the
original `semantic_accuracy` naming.

A targeted sample of 30 exact-match failures was selected across
high, moderate, and low semantic similarity ranges. AI-assisted
annotations were subsequently reviewed by a human researcher,
with additional source-review decisions recorded.

Because the sample is stratified by similarity band rather than drawn
at random, it shows what each band contains but cannot estimate how
often exact match misjudges answers across all runs. The compression
error review (section 3) covers every lost answer and is the better
source for overall rates.

### 2. Information Retention

Scripts:

- `information_retention.py`
- `batch_information_retention.py`
- `analyze_information_retention.py`
- `plot_information_retention.py`

Original and transmitted messages are compared using:

- Word retention
- UTF-8 byte retention
- Numerical information retention
- Named entity retention
- Semantic similarity
- Literal reference-answer retention

Numerical retention measures the proportion of distinct numerical
expressions preserved in the transmitted message.

Named entity retention uses spaCy named entity recognition to
identify and compare selected entity types.

Message-level semantic similarity uses chunked sentence embeddings
to accommodate longer messages.

Literal answer retention measures whether accepted reference-answer
wording remains present after compression. It does not capture
every possible paraphrase.

Retention metrics are aggregated by experimental condition,
communication channel, architecture, and individual run.

Associations between retention and answer accuracy are evaluated
using descriptive comparisons and Spearman correlations. Pooled
correlations mix single- and multi-agent runs, which differ in both
retention and accuracy, so they are also computed within each setting
(`results/retention_correlations_by_setting.csv`). Answer retention
stays correlated with EM within each setting (Spearman 0.53
multi-agent, 0.66 single-agent).

### 3. Compression Error Analysis

Scripts:

- `compression_error_analysis.py`
- `summarize_compression_errors.py`

Full and compressed live runs are paired using task ID,
architecture, and question complexity.

Candidate compression failures are defined as pairs in which
the full run achieves exact match and the compressed run does not.

Each candidate is evaluated for semantic correctness, error category,
and plausible compression attribution.

Error categories include:

- Evaluation mismatch
- Contextual information loss
- Named entity loss
- Missing key fact
- Numerical information loss
- Upstream evidence missing
- Answer specificity
- Reasoning or extraction failure
- Information distortion

The annotation process combines AI-assisted preliminary
classification, human review, and source-review decisions.

Compression attribution is categorized as plausible, not applicable,
not supported, or uncertain. These categories do not establish
causality.

### 4. Combined Cryptographic Efficiency

Script:

- `combined_efficiency.py`

Semantic accuracy and information retention results are evaluated
alongside the cryptographic overhead measurements for Ed25519
and ML-DSA-44.

The analysis includes:

- Unsigned payload bytes per task
- Signed communication bytes per task
- Signed communication bytes per exact-match-correct answer
- Compression-related communication savings
- Relative post-quantum signature overhead
- Signing and verification processing time

Signed communication sizes represent complete serialized signed
envelopes, rather than raw signature sizes alone.

Bytes per correct answer are calculated by dividing aggregate
communication bytes by the number of exact-match-correct answers
within each experimental condition.

The cryptographic measurements are based on offline processing
of recorded messages, not live signed network communication.

### 5. Final Annotation Results

Script:

- `finalize_annotation_results.py`

This script generates final summary tables and figures using the
human-approved annotation classifications.

The original, AI-annotated, human-reviewed, and finalized datasets
are retained to preserve the annotation audit trail.

Final annotation files:

- `results/compression_error_review_final.csv`
- `results/semantic_validation_final.csv`

Final annotation summaries and figures use the `final_` prefix.

## Recommended Execution Order

From the repository root:

    python semantic_analysis/semantic_accuracy.py
    python semantic_analysis/analyze_semantic_accuracy.py
    python semantic_analysis/plot_semantic_accuracy.py
    python semantic_analysis/validate_semantic_accuracy.py
    python semantic_analysis/annotate_validation.py

    python semantic_analysis/batch_information_retention.py
    python semantic_analysis/analyze_information_retention.py
    python semantic_analysis/plot_information_retention.py

    python semantic_analysis/compression_error_analysis.py
    python semantic_analysis/combined_efficiency.py

    python semantic_analysis/finalize_annotation_results.py

The `information_retention.py` script is an initial single-message
demonstration of the retention methodology.

The `summarize_compression_errors.py` script generates preliminary
annotation summaries. Final reporting should use the outputs from
`finalize_annotation_results.py`.

The human-reviewed and finalized annotation CSVs are retained as
research artifacts. Their classifications are not automatically
reproduced by the computational pipeline.

## Key Findings

### Answer Similarity

Mean semantic similarity for live experimental runs:

| Architecture | Complexity | Full | Compressed |
|---|---|---:|---:|
| Single-agent | Single-step | 0.9234 | 0.7196 |
| Single-agent | Multi-step | 0.9011 | 0.7574 |
| Multi-agent | Single-step | 0.8508 | 0.8337 |
| Multi-agent | Multi-step | 0.8504 | 0.8527 |

Single-agent conditions exhibited larger decreases in semantic
similarity under the tested compression configurations.

### Information Retention

Mean retention across modified messages in live experiments:

| Metric | Single-agent | Multi-agent |
|---|---:|---:|
| Word retention | 16.97% | 39.80% |
| Numerical retention | 38.86% | 82.97% |
| Named entity retention | 24.07% | 60.37% |
| Semantic similarity | 0.7990 | 0.8825 |
| Literal answer retention | 34.47% | 80.92% |

Retention metrics use eligible messages as their denominators.
Sample sizes vary across metrics.

Literal reference-answer retention exhibited a stronger observed
association with answer accuracy than general message similarity
or numerical and named entity retention.

### Compression Error Analysis

Of the 200 matched live-run pairs:

- 35 changed from exact-match correct to incorrect.
- 5 changed from exact-match incorrect to correct.
- 160 retained their original exact-match outcome.

Final human-reviewed classifications of the 35 candidate failures:

| Classification | Count | Percentage |
|---|---:|---:|
| Correct | 13 | 37.14% |
| Partially correct | 7 | 20.00% |
| Incorrect | 15 | 42.86% |

Thirteen apparent failures were categorized as evaluation mismatches.
Compression was considered a plausible contributor in 18 cases.

### Semantic Similarity Validation

| Similarity group | Correct | Partial | Incorrect |
|---|---:|---:|---:|
| High | 10 | 0 | 0 |
| Moderate | 4 | 3 | 3 |
| Low | 0 | 2 | 8 |
| Total | 14 | 5 | 11 |

The targeted validation sample demonstrates that embedding
similarity can identify semantically equivalent answers missed
by exact match.

However, moderate similarity scores include both correct and
incorrect answers, supporting the use of semantic similarity
as a complementary rather than standalone evaluation metric.

### Cryptographic Efficiency

Across the four live experimental condition comparisons:

- Unsigned payload bytes per task decreased by 50.7–60.0%.
- Ed25519 signed bytes per task decreased by 10.1–48.0%.
- ML-DSA-44 signed bytes per task increased by 8.9–76.6%.
- ML-DSA-44 bytes per exact-match-correct answer increased
  by 8.9–137.7%.

Compressed conditions generated more messages, increasing the
cumulative cost of per-message signatures.

Under the tested configurations, semantic compression did not
offset ML-DSA-44 signed communication overhead.

## Results Directory

The `results/` directory contains:

- Per-run semantic accuracy measurements
- Message-level information retention measurements
- Condition-level and architecture-level summaries
- Retention and accuracy correlations
- Compression error annotation datasets
- Semantic validation annotation datasets
- Combined cryptographic efficiency measurements. Signature sizes
  are deterministic; sign and verify times depend on the machine and
  come from `crypto/overhead_by_run.csv` (the run behind the paper's
  Table 5).
- Final summary tables
- Figures in PNG and PDF formats

Preliminary annotation outputs are retained for reproducibility.
Use the finalized annotation outputs for reporting final findings.

## Limitations

- Semantic similarity does not independently establish factual
  correctness.
- The semantic validation sample was deliberately selected and
  is not representative of all experimental runs.
- Some validation examples contain near-duplicate answers.
- Numerical and named entity retention are lexical or
  model-dependent approximations of information preservation.
- Literal reference-answer retention may miss valid paraphrases.
- Message-level retention and answer accuracy associations do
  not establish causation.
- Answer-containing messages may include intermediate reasoning
  or answers, complicating interpretation of retention as a
  predictor of final accuracy.
- Single-agent and multi-agent conditions use different
  communication structures and compression intensities.
- Only two communication levels were evaluated; an optimal
  compression threshold cannot be established.
- Replay experiments are not independent replications of
  the complete live experimental design.
- Annotation judgments were AI-assisted and reviewed by a
  human researcher rather than independently assessed by
  multiple blinded annotators.
- Some benchmark questions and reference answers contain
  ambiguities or incomplete information.
- Cryptographic overhead measurements are based on offline
  signed envelopes and exclude network transport overhead.
- Reported comparisons are descriptive and do not establish
  statistical significance.

## Conclusion

Semantic compression introduces trade-offs between communication
efficiency, information preservation, and answer accuracy.

The tested multi-agent configurations retained more information
and exhibited smaller reductions in semantic answer similarity
than the tested single-agent configurations.

Although compression reduced unsigned communication payloads,
increased message counts and post-quantum signature overhead
limited its effectiveness in reducing total signed communication.

These results highlight the importance of evaluating compression,
semantic correctness, communication architecture, and cryptographic
overhead jointly.