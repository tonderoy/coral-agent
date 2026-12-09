"""Step 10: tables and qualitative examples for the paper.

Writes to tables/:
  tables.md            every table in Markdown (paste into Word / Google Docs)
  tables.tex           the same tables in LaTeX (booktabs)
  error_analysis.csv   every answer lost to summarizing, with a heuristic category
  examples.md          worked examples: the message before and after summarizing

    python make_tables.py

Run analyze.py and crypto/measure_overhead.py first so the inputs are current.
"""
import csv
import json
import re

from analyze import cell_table, load_results, paired_table
from src.config import MESSAGES_LOG, MODEL_DEPLOYMENT, PROJECT_ROOT, RUN_OPTIONS, SUMMARY_DEPLOYMENT
from src.levels import MIN_SUMMARY_WORDS, SUMMARY_RATIO
from src.retrieval import B, K1, TOP_K
from src.config import N_DOCS_PER_TASK, N_PER_TYPE, SEED
from src.scoring import f1, normalize

OUT_DIR = PROJECT_ROOT / "tables"
CRYPTO = PROJECT_ROOT / "crypto"
GROUPS = [("single_agent", "single_step"), ("single_agent", "multi_step"),
          ("multi_agent", "single_step"), ("multi_agent", "multi_step")]
NAME = {"single_agent": "Single agent", "multi_agent": "Multi-agent",
        "single_step": "single-step", "multi_step": "multi-step",
        "full": "Full", "short_summary": "Summary", "live": "Live", "replay": "Replay"}
NOT_FOUND = re.compile(r"\b(not (found|specified|stated|available|mentioned|provided|given)|"
                       r"no (information|answer)|unknown|cannot be determined)\b", re.I)


# ---------- output helpers ----------
def md_table(title: str, note: str, header: list[str], rows: list[list]) -> str:
    lines = [f"### {title}", "", note, "", "| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def tex_escape(v) -> str:
    return (str(v).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("Δ", r"$\Delta$")
            .replace("−", "$-$").replace("±", r"$\pm$").replace("<", r"$<$"))


def tex_table(title: str, label: str, header: list[str], rows: list[list]) -> str:
    cols = "l" + "r" * (len(header) - 1)
    body = "\n".join("  " + " & ".join(tex_escape(v) for v in r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{tex_escape(title)}}}\n"
            f"\\label{{tab:{label}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
            f"  {' & '.join(tex_escape(h) for h in header)} \\\\\n\\midrule\n{body}\n"
            f"\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def p_fmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def signed(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


# ---------- tables ----------
def table_settings():
    rows = [
        ["Model (agents and summarizer)", f"{MODEL_DEPLOYMENT} / {SUMMARY_DEPLOYMENT}"],
        ["Decoding", f"temperature {RUN_OPTIONS['temperature']}"],
        ["Tasks", f"{N_PER_TYPE} SQuAD v1.1 (single-step) + {N_PER_TYPE} HotpotQA distractor "
                  f"(multi-step), seed {SEED}"],
        ["Documents per task", f"{N_DOCS_PER_TASK} (gold + distractors)"],
        ["Retrieval", f"BM25, top-{TOP_K}, k1 = {K1}, b = {B}"],
        ["Short-summary level", f"{SUMMARY_RATIO:.0%} of words, minimum {MIN_SUMMARY_WORDS}; "
                                "query-agnostic"],
        ["Conditions", "2 settings × 2 complexities × 2 levels; live and replay"],
        ["Runs", "600 (400 live, 200 replay), 0 errors"],
        ["Signature schemes", "Ed25519 (classical), ML-DSA-44 (post-quantum, FIPS 204)"],
    ]
    return ("Experimental settings", "settings",
            "Fixed across all conditions.", ["Parameter", "Value"], rows)


def table_cells(results):
    rows = []
    for c in cell_table(list(results.values())):
        rows.append([
            f"{NAME[c['mode']]} · {NAME[c['level']]} · {NAME[c['setting']]}, {NAME[c['complexity']]}",
            c["n"], f"{c['EM']:.2f}", f"{c['F1']:.2f}", f"{c['all_gold_retrieved']:.2f}",
            f"{c['messages_per_task']:.1f}", f"{c['words_sent_per_task']:.0f}",
            f"{c['compression']:.2f}",
            f"{c['diverged']:.2f}" if c["mode"] == "replay" else "–",
        ])
    return ("Results per condition", "cells",
            "Gold retrieved = share of tasks where every gold document was retrieved (replay: "
            "from the frozen run). Compression = words sent / words originally produced.",
            ["Condition", "n", "EM", "F1", "Gold retrieved", "Msgs/task", "Words sent/task",
             "Compression", "Diverged"], rows)


def table_paired(results):
    rows = []
    for mode in ("live", "replay"):
        for r in paired_table(results, mode):
            rows.append([
                f"{NAME[mode]} · {NAME[r['setting']]}, {NAME[r['complexity']]}",
                r["n_pairs"], f"{r['EM_full']:.2f}", f"{r['EM_summary']:.2f}",
                signed(r["EM_change"]), f"{r['lost_b']} / {r['gained_c']}",
                p_fmt(r["mcnemar_p"]), p_fmt(r["holm_p"]),
                f"{signed(r['F1_change'])} [{signed(r['F1_CI_low'])}, {signed(r['F1_CI_high'])}]",
            ])
    return ("Full context vs short summary, paired by task", "paired",
            "Lost / gained = tasks correct only with full context / only with the summary. "
            "McNemar exact test; Holm adjustment within each mode (4 tests). "
            "F1 change with 95% bootstrap CI (10,000 resamples).",
            ["Comparison", "Pairs", "EM full", "EM summary", "Δ EM", "Lost / gained",
             "p", "p (Holm)", "Δ F1 [95% CI]"], rows)


def table_overhead():
    with open(CRYPTO / "overhead_by_cell.csv", encoding="utf-8") as f:
        data = {(r["setting"], r["complexity"], r["level"]): r for r in csv.DictReader(f)}
    rows = []
    for level in ("full", "short_summary"):
        for key in GROUPS:
            r = data[(*key, level)]
            rows.append([
                f"{NAME[level]} · {NAME[key[0]]}, {NAME[key[1]]}",
                r["msgs_per_task"], f"{int(r['payload_B_per_task']):,}",
                f"{int(r['ed25519_B_per_task']):,}", f"{int(r['mldsa44_B_per_task']):,}",
                f"{float(r['ed25519_overhead_pct']):,.0f}%", f"{float(r['mldsa44_overhead_pct']):,.0f}%",
                r["mldsa44_sign_verify_ms_per_task"],
            ])
    return ("Cost of signing every message, per task", "overhead",
            "Live runs; each message wrapped in a signed JSON envelope with a sequence number "
            "(replay protection). Overhead relative to the message text.",
            ["Condition", "Msgs/task", "Text B", "Ed25519 B", "ML-DSA-44 B",
             "Ed25519 overhead", "ML-DSA-44 overhead", "ML-DSA-44 sign+verify ms"], rows)


def table_primitives():
    with open(CRYPTO / "signature_benchmark.csv", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    rows = [[r["Scheme"], r["Message"], r["Msg B"], r["Sig B"], r["PubKey B"],
             f"{float(r['Keygen ms']):.3f}", f"{float(r['Sign ms']):.3f}",
             f"{float(r['Verify ms']):.3f}", f"{float(r['Overhead %']):,.1f}%"] for r in data]
    return ("Signature scheme micro-benchmark", "primitives",
            "Median of 200 repetitions on one machine (record which). Overhead = signature "
            "bytes / message bytes.",
            ["Scheme", "Message", "Msg B", "Sig B", "Public key B", "Keygen ms", "Sign ms",
             "Verify ms", "Overhead"], rows)


# ---------- error analysis ----------
def classify(prediction: str, golds: list[str]) -> str:
    """Heuristic only: verify each row by hand before reporting the counts."""
    if NOT_FOUND.search(prediction):
        return "fact missing"
    p = normalize(prediction)
    numbers = lambda t: set(re.findall(r"\d+", t.replace(",", "")))
    if numbers(prediction) and any(numbers(prediction) == numbers(g) for g in golds):
        return "paraphrase / format"      # e.g. "Over 70" for "more than 70"
    if f1(prediction, golds) >= 0.5 or any(normalize(g) in p or p in normalize(g) for g in golds if p):
        return "paraphrase / format"
    return "wrong fact"


def error_analysis(results):
    lost = []
    for (task_id, setting, level, mode), full in results.items():
        if (level, mode) != ("full", "live") or full["em"] != 1:
            continue
        for summary_mode in ("live", "replay"):
            s = results.get((task_id, setting, "short_summary", summary_mode))
            if s and s["em"] == 0:
                lost.append({
                    "mode": summary_mode, "setting": setting, "complexity": full["complexity"],
                    "task_id": task_id, "question": full["question"],
                    "gold": " | ".join(full["gold"]), "full_prediction": full["prediction"],
                    "summary_prediction": s["prediction"],
                    "category_heuristic": classify(s["prediction"], full["gold"]),
                    "summary_run_id": s["run_id"],
                })
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lost[0]))
        writer.writeheader()
        writer.writerows(lost)

    cats = ["fact missing", "wrong fact", "paraphrase / format"]
    rows = []
    for mode in ("live", "replay"):
        for setting in ("single_agent", "multi_agent"):
            sub = [r for r in lost if r["mode"] == mode and r["setting"] == setting]
            rows.append([f"{NAME[mode]} · {NAME[setting]}", len(sub),
                         *[sum(r["category_heuristic"] == c for r in sub) for c in cats]])
    table = ("Why answers were lost to summarizing", "errors",
             "Tasks correct with full context but wrong with the summary. Categories are "
             "assigned by a keyword/overlap heuristic: check every row of error_analysis.csv "
             "by hand before reporting. Paraphrase / format losses are scoring artifacts of "
             "exact match, not lost information.",
             ["Comparison", "Lost", "Fact missing", "Wrong fact", "Paraphrase / format"], rows)
    return table, lost


# ---------- worked examples ----------
def messages_by_run() -> dict:
    runs = {}
    with open(MESSAGES_LOG, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            runs.setdefault(m["run_id"], []).append(m)
    return runs


def clip(text: str, around: str | None, width: int = 450) -> str:
    """A window of the text centred on the gold answer, if present."""
    text = " ".join(text.split())
    i = text.lower().find(around.lower()) if around else -1
    if len(text) <= width:
        return text
    start = max(0, i - width // 2) if i >= 0 else 0
    piece = text[start:start + width]
    return ("…" if start else "") + piece + ("…" if start + width < len(text) else "")


def examples(lost, per_setting: int = 2) -> str:
    runs = messages_by_run()
    out = ["# Worked examples: what summarizing removed", "",
           "Live runs where the full-context run was correct, the summary run was wrong, and a "
           "message in the summary run contained the gold answer before summarizing but not "
           "after. Text is from the message log (SQuAD / HotpotQA passages, CC BY-SA 4.0).", ""]
    for setting in ("single_agent", "multi_agent"):
        out.append(f"## {NAME[setting]}\n")
        shown = 0
        priority = {"fact missing": 0, "wrong fact": 1}
        candidates = sorted((r for r in lost if r["mode"] == "live" and r["setting"] == setting
                             and r["category_heuristic"] in priority),
                            key=lambda r: priority[r["category_heuristic"]])
        for row in candidates:
            golds = row["gold"].split(" | ")
            for m in runs.get(row["summary_run_id"], []):
                hit = next((g for g in golds if g.lower() in m["original"].lower()), None)
                if hit and hit.lower() not in m["sent"].lower() and m["sent"] != m["original"]:
                    out += [
                        f"### {row['task_id']} ({NAME[row['complexity']]})", "",
                        f"- **Question:** {row['question']}",
                        f"- **Gold answer:** {row['gold']}",
                        f"- **Full-context answer:** {row['full_prediction']} (correct)",
                        f"- **Summary answer:** {row['summary_prediction']} (wrong)",
                        f"- **Message:** {m['sender']} → {m['receiver']}, "
                        f"{m['words_original']} words → {m['words_sent']} words", "",
                        "**Before summarizing** (excerpt around the gold answer):", "",
                        f"> {clip(m['original'], hit)}", "",
                        "**After summarizing** (what the receiver got):", "",
                        f"> {clip(m['sent'], None)}", "",
                    ]
                    shown += 1
                    break
            if shown >= per_setting:
                break
        if not shown:
            out.append("_No example where the gold answer was dropped by the summary._\n")
    return "\n".join(out)


def main():
    results = load_results()
    error_table, lost = error_analysis(results)
    tables = [table_settings(), table_cells(results), table_paired(results),
              error_table, table_overhead(), table_primitives()]

    md = ["# Tables", "", "Generated by make_tables.py from the result logs.", ""]
    tex = ["% Generated by make_tables.py. Needs \\usepackage{booktabs}.", ""]
    for n, (title, label, note, header, rows) in enumerate(tables, 1):
        md.append(md_table(f"Table {n}. {title}", note, header, rows))
        tex.append(tex_table(title, label, header, rows))
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (OUT_DIR / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    (OUT_DIR / "examples.md").write_text(examples(lost), encoding="utf-8")

    print(f"Wrote {len(tables)} tables, {len(lost)} lost answers, examples:")
    for name in ("tables.md", "tables.tex", "error_analysis.csv", "examples.md"):
        print(f"  tables/{name}")


if __name__ == "__main__":
    main()
