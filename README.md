# Multi-Agent Context Testbed

A testbed built on **Microsoft Agent Framework** (Python) for measuring how the amount of
context passed between AI agents affects task accuracy. Agents retrieve information,
delegate subtasks and return a final answer; a **message interception layer** sits between
them, applies a communication level to every message, logs every exchange, and can
**replay** a task with the original messages held constant.

This is Task 1 of the project. It supports Objectives 1 and 4, and is designed so that
other tasks can plug in their own message transformations (compression methods, message
signing, and so on) at a single point.

---

## Contents

1. [What the testbed does](#1-what-the-testbed-does)
2. [Experimental design](#2-experimental-design)
3. [Project structure](#3-project-structure)
4. [Setup](#4-setup)
5. [Running the experiment](#5-running-the-experiment)
6. [How the pieces fit together](#6-how-the-pieces-fit-together)
7. [Output files](#7-output-files)
8. [Extending the testbed](#8-extending-the-testbed)
9. [Reproducibility](#9-reproducibility)
10. [Known caveats](#10-known-caveats)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. What the testbed does

- Builds a **fixed set of 100 question-answering tasks** with verifiable answers.
- Runs each task in two agent setups: a **single agent** and a **multi-agent team**.
- Passes every inter-agent message through a **MessageBus**, which applies a
  **communication level** (currently: full context or short summary).
- **Logs every message**: the original text, what the receiver actually got, sender,
  receiver, and word counts.
- **Replays** tasks using the logged full-context messages, so the effect of a
  transformation can be measured with upstream content held constant.
- **Scores** answers (exact match, F1) and produces **analysis tables** with paired
  significance tests.

## 2. Experimental design

A 2 × 2 × 2 design, run live and as a controlled replay.

| Factor | Levels |
|---|---|
| Task complexity | `single_step` (SQuAD v1.1: one paragraph holds the answer) · `multi_step` (HotpotQA distractor: two linked paragraphs, the second found via a bridge entity in the first) |
| Agent setting | `single_agent` (one agent with a search tool) · `multi_agent` (Orchestrator delegates to a Retriever and a Solver) |
| Communication level | `full` (message unchanged) · `short_summary` (compressed by a separate summarizer) |
| Mode | `live` (agents run normally) · `replay` (frozen full-context messages are reused, then transformed) |

**The two setups**

- **Single agent:** one agent with the `retrieve` tool searches, reads and answers.
  There are no agent-to-agent messages, so the communication level is applied to the
  retrieved passages it receives.
- **Multi agent:** the **Orchestrator** receives the question but cannot see any
  documents. It calls the **Retriever** (which has the `retrieve` tool) and the
  **Solver** (no tools) through two delegation tools, `ask_retriever` and `ask_solver`.
  Sub-agents are stateless: everything they know arrives through messages.

**The short-summary level** uses a dedicated Summarizer agent with a fixed prompt at
temperature 0. It compresses each message to 15% of its word count (minimum 15 words);
messages already at or under that length pass unchanged. The summarizer does not see the
question (query-agnostic summary).

## 3. Project structure

```
mas-context-testbed/
├── .env                      Azure credentials (never commit)
├── requirements.txt          Packages
├── requirements.lock.txt     Exact versions used in the reported run
├── src/
│   ├── __init__.py
│   ├── config.py             Shared settings, paths, model client factory
│   ├── data.py               Builds/loads the fixed task set (data/tasks.json)
│   ├── retrieval.py          Deterministic BM25 search over a task's documents
│   ├── agents.py             Single-agent and multi-agent setups, prompts
│   ├── levels.py             Communication levels (Transformer)
│   ├── intercept.py          MessageBus: interception, logging, replay
│   └── scoring.py            Answer parsing, exact match, F1
├── run_experiments.py        Runs tasks × settings × levels (live or replay)
├── check_progress.py         Confirms every experimental cell is complete
├── analyze.py                Produces the analysis tables (CSV)
├── smoke_test.py             Check: model connection
├── try_tool.py               Check: agent tool calling
├── try_agents.py             Check: prints every inter-agent message
├── try_levels.py             Check: summary compression and fact survival
├── try_intercept.py          Check: logging and replay
├── data/tasks.json           The frozen task set
├── logs/                     messages.jsonl, results.jsonl (created on first run)
└── analysis/                 CSV tables (created by analyze.py)
```

## 4. Setup

### Requirements

- Python 3.10 or higher (developed on 3.13)
- An **Azure OpenAI** resource with a deployed **non-reasoning chat model** (for example
  gpt-4.1-mini). Reasoning models (o-series, GPT-5 reasoning variants) reject the
  `temperature` setting, which the experiment requires.

### Install

```bash
cd mas-context-testbed
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt
```

Use `requirements.lock.txt` to reproduce the exact environment of the reported run, or
`requirements.txt` for the latest versions. Agent Framework releases often; if you use
newer versions, check that the smoke test and `try_agents.py` still behave as expected.

### Credentials

Create a file named `.env` in the project root:

```
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_DEPLOYMENT_NAME=your-deployment-name
# Optional: a separate deployment for the summarizer (defaults to the one above)
# AZURE_OPENAI_SUMMARY_DEPLOYMENT_NAME=...
```

- The endpoint is the **plain base address** of the resource, with nothing after the
  domain. The code appends `/openai/v1/` itself.
- The deployment name is the name in the **Deployments** list, not the model name.
- **Never commit `.env`.** Add it to `.gitignore`.

### Check the connection

```bash
python smoke_test.py
```

Expected: a one-sentence answer naming Canberra.

### Running modules

Files inside `src/` use package imports, so run them as modules from the project root:

```bash
python -m src.data        # builds data/tasks.json and prints examples
python -m src.retrieval   # prints retrieval quality (no model calls)
```

Scripts in the project root (`run_experiments.py`, `try_*.py`, ...) run directly. In
PyCharm, set the run configuration's working directory to the project root.

## 5. Running the experiment

| Step | Command | What it does |
|---|---|---|
| Build tasks | `python -m src.data` | Creates `data/tasks.json` (once). |
| Pilot | `python run_experiments.py --mode live --limit 4` | 4 tasks per complexity × 2 settings × 2 levels = 32 runs. |
| Pilot replay | `python run_experiments.py --mode replay --limit 4` | 16 replay runs. |
| Full live run | `caffeinate -i python run_experiments.py --mode live` | 400 runs. `caffeinate -i` keeps a Mac awake. |
| Full replay | `caffeinate -i python run_experiments.py --mode replay` | 200 runs. Requires the full live run first. |
| Check completeness | `python check_progress.py` | Expect 12 cells × 50 = 600 runs. |
| Analysis | `python analyze.py` | Prints five tables and saves them to `analysis/`. |

**Options for `run_experiments.py`**

- `--mode live|replay`: replay runs the summary level using frozen full-context messages.
  The frozen messages come from the most recent full-context live run of each task and
  setting that finished without an error in `results.jsonl`; crashed or interrupted runs
  are never replayed.
- `--limit N`: use only the first N tasks of each complexity.
- `--settings single_agent multi_agent`: run only the listed settings.

**Runs are resumable.** Finished runs are skipped, and failed runs (for example rate
limits) are retried, so after any interruption just run the same command again.

**Before a real run**, move pilot logs aside so they don't mix with real data:

```bash
mv logs logs_pilot
```

## 6. How the pieces fit together

```
tasks.json ──► agents.py ──► every inter-agent message ──► MessageBus.pass_message()
                                                               │
                                       ┌───────────────────────┼─────────────────────┐
                                       ▼                       ▼                     ▼
                              frozen original?          Transformer(level)      write log line
                              (replay mode)             full / short_summary    messages.jsonl
                                                               │
                                                               ▼
                                                    receiver gets "sent" text
```

**The channel interface.** All agent code talks to a *channel* with one method:

```python
async def pass_message(sender, receiver, content=None, produce=None) -> str
```

- `content` is the message text when it already exists (requests, retrieved passages).
- `produce` is a function that creates the message (replies). Passing a function lets the
  channel skip running the receiver in replay mode when a frozen reply exists.
- The return value is what the receiver actually gets.

`agents.py` provides `DirectChannel` (passes messages unchanged, no logging) for quick
tests; `intercept.py` provides `MessageBus` (levels, logging, replay) for experiments.
Because both share the interface, **agent code never changes** when the channel does.

**Delegation** (`agents.delegate`) sends the request through the channel, runs the
receiver on what it received, and sends the reply back through the channel. In the
multi-agent setup, both directions are transformed.

**Building a setup:**

```python
from src.agents import BUILDERS
from src.intercept import MessageBus
from src.levels import Transformer
from src.config import MESSAGES_LOG, RUN_OPTIONS

bus = MessageBus("short_summary", Transformer("short_summary"), MESSAGES_LOG, mode="live")
bus.start_task(task, "multi_agent")
system = BUILDERS["multi_agent"](task, bus)
result = await system.entry.run(f"Question: {task['question']}", options=RUN_OPTIONS)
print(result.text, bus.stats(), system.retrieval_calls)
```

## 7. Output files

### `logs/messages.jsonl`: one line per inter-agent message

| Field | Meaning |
|---|---|
| `run_id` | Unique ID of one run of one task (links to `results.jsonl`) |
| `ts` | Timestamp |
| `mode`, `level`, `setting`, `complexity`, `task_id` | The run's condition |
| `step` | Position of the message in the run (0, 1, 2, ...) |
| `sender`, `receiver` | e.g. `Orchestrator` → `Retriever`; single agent: `RetrievalTool` → `Agent` |
| `original` | The full text the sender produced |
| `sent` | What the receiver actually got |
| `words_original`, `words_sent` | Word counts |
| `replayed` | Whether `original` came from the frozen log |

### `logs/results.jsonl`: one line per finished run

| Field | Meaning |
|---|---|
| `task_id`, `complexity`, `setting`, `level`, `mode` | The condition |
| `model`, `summary_model` | Deployments used |
| `question`, `gold`, `prediction`, `raw_output` | The question, accepted answers, parsed answer, full reply |
| `em`, `f1` | Exact match (0/1) and token F1 (0–1) |
| `n_searches`, `all_gold_retrieved` | Retrieval behaviour in this run; whether every gold document was found |
| `retrieved_doc_ids` | Every document id returned by a search in this run |
| `frozen_run_id` | Replay only: the `run_id` of the full-context run whose messages were reused |
| `seconds`, `error` | Duration; error message if the run failed |
| `run_id`, `n_messages`, `n_replayed`, `words_original`, `words_sent`, `replay_diverged` | Totals from the MessageBus |

Both files are append-only. When a run is repeated, analysis uses the **latest
successful** row for each `(task_id, setting, level, mode)`.

### `analysis/`: tables from `analyze.py`

| File | Content |
|---|---|
| `1_cells.csv` | Per cell: n, EM, F1, retrieval success, messages, words sent, compression, divergence |
| `2_paired_live.csv` | Full vs short summary (live), paired by task: EM/F1 change, McNemar exact test, Holm-adjusted p, F1 bootstrap 95% CI, loss attribution |
| `3_paired_replay.csv` | Same, using replay runs |
| `4_paired_replay_no_diverged.csv` | Replay excluding diverged tasks |
| `5_paired_live_short_answers.csv` | Sensitivity analysis excluding gold answers over 5 words |

## 8. Extending the testbed

There are two natural extension points: **the Transformer** (what happens to a message's
content) and **the MessageBus** (anything else that should happen to every message, such
as signing or timing).

### 8.1 Adding a communication level (e.g. a new compression method)

1. In `src/levels.py`, add the level's name to `LEVELS`:
   ```python
   LEVELS = ("full", "short_summary", "my_method")
   ```
2. Handle it in `Transformer`. Set up anything it needs in `__init__`, and transform the
   text in `__call__`:
   ```python
   async def __call__(self, text: str) -> str:
       if self.level == "full":
           return text
       if self.level == "my_method":
           return my_compress(text)          # must return a string
       ...
   ```
3. Run a manipulation check (adapt `try_levels.py`) to measure achieved compression and
   whether key facts survive, before running the full experiment.
4. Update the runner and the analysis, which currently name the summary level directly:
   - In `run_experiments.py`, replay mode runs only `("short_summary",)`. Change it to
     every non-full level: `tuple(l for l in LEVELS if l != "full")`.
   - In `analyze.py`, `paired_table` compares `full` against `"short_summary"`. Make the
     compared level a parameter and produce one table per level.

The receiving agent must get **text**. If a method produces something else (for example
an embedding vector), add a decoding step inside the Transformer that turns it back into
text the agent can read, and document that choice: it shapes the results.

### 8.2 Adding per-message processing (e.g. signing and verification)

Anything that should happen to every message regardless of level belongs in
`MessageBus.pass_message()` in `src/intercept.py`, right after the transformation. A
sketch, with `sign` and `verify` standing in for the scheme being tested:

```python
sent = await self.transform(original)

t0 = time.perf_counter()
signature = sign(sent.encode("utf-8"))              # sender side
sign_ms = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
valid = verify(sent.encode("utf-8"), signature)     # receiver side
verify_ms = (time.perf_counter() - t0) * 1000
```

Then add the new values to `record` before it is written:

```python
record["signature_bytes"] = len(signature)
record["sign_ms"] = sign_ms
record["verify_ms"] = verify_ms
record["valid"] = valid
```

Each line of `messages.jsonl` then holds the message's communication level, word counts
and signing cost together, ready to compare across levels. If the scheme should be a
factor in the experiment, pass it to `MessageBus` as a constructor argument, write it into
the log record, and add it to the result row and the resume key in `run_experiments.py`.

### 8.3 Changing agents or prompts

All prompts are named constants at the top of `src/agents.py`. To add a setup, write a
`build_<name>(task, channel) -> AgentSystem` function and register it in `BUILDERS`; the
runner picks it up automatically. Route every inter-agent message through
`channel.pass_message` (or `delegate`) so it is transformed and logged. `analyze.py`
loops over a fixed `SETTINGS` tuple, so add the new setup's name there too.

## 9. Reproducibility

Settings that define the reported experiment:

| Setting | Value | Where |
|---|---|---|
| Tasks | 50 SQuAD v1.1 + 50 HotpotQA distractor (validation), seed 42, 10 docs per task | `config.py`, `data/tasks.json` |
| Retrieval | BM25, k1 = 1.5, b = 0.75, top 3 | `retrieval.py` |
| Decoding | temperature 0 for every agent and the summarizer | `config.py` |
| Summary | 15% of words, minimum 15, query-agnostic, fixed prompt | `levels.py` |
| Model | `<deployment name and version, e.g. gpt-4.1-mini (2025-04-14)>` | Azure Foundry portal |
| Packages | exact versions | `requirements.lock.txt` |

- `data/tasks.json` is the definitive task set; delete it only to rebuild deliberately.
- Temperature 0 minimizes but does not eliminate run-to-run variation on hosted models.
- Archive `data/`, `logs/` and `analysis/` with the code: the logs are the raw data and
  cannot be regenerated exactly.

## 10. Known caveats

- **Single-agent framing.** In the single-agent setting the level is applied to retrieved
  passages, not to messages between agents. Present those results as "compressing
  retrieved context".
- **Unequal compression across settings.** In the reported run, single-agent messages were
  compressed to about 17% of their length and multi-agent messages to about 40%, because
  the Retriever's reports are already focused and short messages pass unchanged. Compare
  settings with this in mind.
- **Replay retrieval.** In replay mode, the Retriever does not run when a frozen reply is
  reused, so a replay row's own `all_gold_retrieved` misses that evidence. `analyze.py`
  corrects this: it takes retrieval from the frozen run, exactly for replays that did not
  diverge and as an upper bound (frozen or live) for diverged ones. The row's own value is
  kept as `all_gold_retrieved_live`.
- **Diverged replays.** A replay diverges when the agents take a different path from the
  logged run. Excluding diverged tasks (table 4) biases toward smaller effects, since they
  tend to be the tasks most affected; table 3 is the main replay result.
- **Fact-survival check is a lower bound.** `try_levels.py` checks whether the gold answer
  string survives a summary; a paraphrased fact counts as lost.
- **Power.** 50 tasks per cell detects only fairly large effects. Report effect sizes with
  confidence intervals alongside p-values.

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `404 Resource not found` | Endpoint in `.env` must be the plain base address; the client uses `base_url=f"{endpoint}/openai/v1/"`. Check the deployment name. |
| `temperature is not supported with this model` | A reasoning model is deployed. Deploy a non-reasoning model (e.g. gpt-4.1-mini). |
| `401` | Key and endpoint come from different resources. Copy both from the same Keys and Endpoint page. |
| `ImportError: cannot import name 'Agent'` | Old Agent Framework preview: `pip install -U agent-framework`. |
| `ImportError: attempted relative import` | Run `src` files as modules: `python -m src.<name>`. |
| `ModuleNotFoundError: No module named 'src'` | Run from the project root; check `src/__init__.py` exists. |
| `429` rate limit | Rerun the same command (finished runs are skipped); raise the deployment's tokens-per-minute limit. |
| Error responses mention the Responses API | Switch `OpenAIChatClient` to `OpenAIChatCompletionClient` in `config.py`. |
