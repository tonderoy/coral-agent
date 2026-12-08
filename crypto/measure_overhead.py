"""Replay every logged agent message through signer.py and measure the real
cost of signing with Ed25519 vs ML-DSA-44.

Usage (from the coral-agent folder):
    python crypto/measure_overhead.py logs/messages.jsonl logs/results.jsonl

Uses the live runs (full context and short summary, 400 runs).
Writes crypto/overhead_by_cell.csv and crypto/overhead_by_run.csv.
"""
import json
import os
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signer import SCHEMES, new_agent_keys, wrap, unwrap  # noqa: E402

msg_path, res_path = sys.argv[1], sys.argv[2]
out_dir = os.path.dirname(os.path.abspath(__file__))

messages = [json.loads(l) for l in open(msg_path, encoding="utf-8") if l.strip()]
results = {r["run_id"]: r for r in (json.loads(l) for l in open(res_path, encoding="utf-8") if l.strip())}
live = [m for m in messages if m["mode"] == "live"]

# One key pair per agent role per scheme, as in a real deployment
senders = sorted({m["sender"] for m in live})
keys = {s: {name: new_agent_keys(name) for name in SCHEMES} for s in senders}

runs = defaultdict(lambda: {"msgs": 0, "payload": 0,
                            **{f"{n}_{k}": 0.0 for n in SCHEMES for k in ("bytes", "sign_ms", "verify_ms")}})
seq = defaultdict(int)
rejected = 0
for m in sorted(live, key=lambda m: (m["run_id"], m["ts"])):
    text = m["sent"]
    r = runs[m["run_id"]]
    r["msgs"] += 1
    r["payload"] += len(text.encode("utf-8"))
    seq[(m["run_id"], m["sender"])] += 1
    n = seq[(m["run_id"], m["sender"])]
    for name in SCHEMES:
        priv, pub = keys[m["sender"]][name]
        t0 = time.perf_counter()
        env = wrap(m["sender"], text, priv, name, n)
        t1 = time.perf_counter()
        ok = unwrap(env, {m["sender"]: pub}, {m["sender"]: n - 1}) == text
        t2 = time.perf_counter()
        rejected += not ok
        r[f"{name}_bytes"] += len(env.encode("utf-8"))
        r[f"{name}_sign_ms"] += (t1 - t0) * 1000
        r[f"{name}_verify_ms"] += (t2 - t1) * 1000

# Per-run table
run_rows = []
for run_id, r in runs.items():
    res = results[run_id]
    run_rows.append({"run_id": run_id, "setting": res["setting"], "complexity": res["complexity"],
                     "level": res["level"], "em": res["em"], "f1": res["f1"], **r})
with open(os.path.join(out_dir, "overhead_by_run.csv"), "w", encoding="utf-8") as f:
    cols = list(run_rows[0].keys())
    f.write(",".join(cols) + "\n")
    for row in run_rows:
        f.write(",".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in row.values()) + "\n")

# Per-cell summary
cells = defaultdict(list)
for row in run_rows:
    cells[(row["setting"], row["complexity"], row["level"])].append(row)

header = ["setting", "complexity", "level", "runs", "msgs_per_task", "payload_B_per_task",
          "ed25519_B_per_task", "mldsa44_B_per_task", "ed25519_overhead_pct", "mldsa44_overhead_pct",
          "mldsa44_sign_verify_ms_per_task", "em_accuracy", "mldsa44_B_per_correct_answer", "payload_B_per_correct_answer"]
lines = [",".join(header)]
print(f"{'Cell':<38}{'msgs':>6}{'payload B':>11}{'Ed25519 B':>11}{'ML-DSA B':>10}{'PQ ovh':>9}{'EM':>6}{'PQ B/correct':>14}")
for key in sorted(cells):
    rows = cells[key]
    nrun, correct = len(rows), sum(r["em"] for r in rows)
    mean = lambda k: statistics.mean(r[k] for r in rows)
    pay, ed, pq = mean("payload"), mean("ed25519_bytes"), mean("mldsa44_bytes")
    tot = lambda k: sum(r[k] for r in rows)
    vals = [*key, nrun, round(mean("msgs"), 2), round(pay), round(ed), round(pq),
            round((ed - pay) / pay * 100, 1), round((pq - pay) / pay * 100, 1),
            round(mean("mldsa44_sign_ms") + mean("mldsa44_verify_ms"), 2), round(correct / nrun, 3),
            round(tot("mldsa44_bytes") / correct) if correct else "", round(tot("payload") / correct) if correct else ""]
    lines.append(",".join(map(str, vals)))
    label = f"{key[0]} / {key[1]} / {key[2]}"
    print(f"{label:<38}{vals[4]:>6}{vals[5]:>11,}{vals[6]:>11,}{vals[7]:>10,}{vals[9]:>8}%{vals[11]:>6}{vals[12]:>14,}")
with open(os.path.join(out_dir, "overhead_by_cell.csv"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\nMessages signed and verified: {sum(r['msgs'] for r in runs.values())} x 2 schemes, rejected: {rejected}")
print("Saved crypto/overhead_by_cell.csv and crypto/overhead_by_run.csv")
