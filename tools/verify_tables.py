#!/usr/bin/env python3
"""Recompute the paper's result tables from the raw logs under experiments/.

Usage:  python3 tools/verify_tables.py [--paper-tabs DIR]

For every run this reads only the files under its `logs/` and `metrics/` directories:

  - a run that was resumed after preemption ("-aml-" training run with committed checkpoints): the metrics
    files of the attempts on the lineage of the final model, and of each only the steps it contributed
    (see tools/lineage.py);
  - any other run: the platform log of the last attempt.

A table row is the evaluation with the highest task score (the first one on ties); the "Base Model" row
is the mean over the runs of the table of their step-0 evaluation. Where a recomputed value differs from
the paper table, the script prints both.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lineage as lineage_module  # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
STEP = re.compile(r"step:(\d+) - (.+)")
ENVS = {"agentic": ("alfworld", "sokoban", "webshop"), "aime": ("aime2024", "aime2025", "aime2026")}


def grab(body, key):
    m = re.search(re.escape(key) + r":(?:np\.float64\(|np\.int64\()?([-+0-9.eE]+)", body)
    return float(m.group(1)) if m else None


def point(get, has):
    """One evaluation record from a metric lookup, or None if the line holds no validation result."""
    def env(name, kind):
        for n in (8, 4, 2, 1):
            key = f"val-core/{name}/acc/mean@{n}" if kind == "mean" else f"val-core/{name}/acc/best@{n}/mean"
            value = get(key)
            if value is not None:
                return value
        return None

    if has("val-core/countdown/acc/mean@8"):
        acc, best, parts = get("val-core/countdown/acc/mean@8"), get("val-core/countdown/acc/best@8/mean"), {}
    else:
        family = next((f for f, names in ENVS.items() if any(has(f"val-core/{n}/acc/mean@") for n in names)), None)
        if family is None:
            return None
        means = [env(n, "mean") for n in ENVS[family]]
        bests = [env(n, "best") for n in ENVS[family]]
        parts = dict(zip(ENVS[family], means))
        means, bests = [v for v in means if v is not None], [v for v in bests if v is not None]
        acc = statistics.mean(means) if means else None
        best = statistics.mean(bests) if bests else None
    return dict(acc=acc, best=best, parts=parts, nll=get("val/ood_nll_raw"), dnll=get("val/ood_delta_nll"),
                dcal=get("val/ood_delta_cal_nll"), sgap=get("val/ood_sharpening_gap"))


def read_metrics(path, evals, train, keep=None):
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        data = record.get("data") or record
        step = int(record["step"])
        if keep is not None and step not in keep:
            continue

        def get(key, data=data):
            value = data.get(key)
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        found = point(get, lambda prefix, data=data: any(k.startswith(prefix) for k in data))
        if found:
            evals[step] = found
        if get("actor/grad_norm") is not None:
            train[step] = get("actor/grad_norm")


def read_log(path, evals, train):
    for line in open(path, errors="replace"):
        m = STEP.search(line)
        if not m:
            continue
        step, body = int(m.group(1)), m.group(2)
        found = point(lambda key: grab(body, key), lambda prefix: prefix + ("" if prefix.endswith("@") else ":") in body
                      if prefix.endswith("mean@8") else prefix in body)
        if found:
            evals[step] = found
        norm = grab(body, "actor/grad_norm")
        if norm is not None and "critic/score/mean:" in body:
            train[step] = norm


def lineage_evaluations(run_dir):
    """Evaluations on the trajectory of the final model only."""
    evals, train, sources = {}, {}, []
    resumable = sorted(glob.glob(os.path.join(run_dir, "metrics", "*-aml-*")))
    resumable = [r for r in resumable if os.path.exists(os.path.join(r, "checkpoints.json"))]
    if resumable:
        for root in resumable:
            found, owner = lineage_module.lineage(root)
            for index, attempt in enumerate(found):
                keep = {step for step, who in owner.items() if who == index}
                if keep:
                    sources.append(f"{os.path.relpath(attempt['path'], run_dir)} steps {min(keep)}-{max(keep)}")
                    read_metrics(attempt["path"], evals, train, keep)
        return evals, train, sources
    logs = os.path.join(run_dir, "logs")
    first, retry = os.path.join(logs, "std_log_process_0.txt"), os.path.join(logs, "retry_001", "std_log_process_0.txt")
    path = retry if os.path.exists(retry) else first
    sources.append(os.path.relpath(path, run_dir))
    read_log(path, evals, train)
    return evals, train, sources


def evaluations(run_dir, rule="lineage"):
    """step -> evaluation record, plus the list of sources used."""
    return lineage_evaluations(run_dir)


def ppl(nll):
    return math.exp(nll) if nll is not None else None


def summarize(run_dir, rule):
    evals, train, sources = evaluations(run_dir, rule)
    steps = sorted(evals)
    scored = [s for s in steps if evals[s]["acc"] is not None]
    best_step = max(scored, key=lambda s: (round(evals[s]["acc"] * 100, 2), -s)) if scored else None
    base = evals.get(0)
    return dict(steps=steps, best_step=best_step, best=evals.get(best_step), last=evals.get(steps[-1]) if steps else None,
                base=base, sources=sources, last_step=steps[-1] if steps else None, n_train=len(train))


def cells(tex):
    """Rows of a paper table: label -> list of numbers in that row."""
    rows = {}
    for line in open(tex, encoding="utf8"):
        if "&" not in line or "\\\\" not in line:
            continue
        label = re.sub(r"~?\\citep\{[^}]*\}", "", line.split("&")[0]).strip()
        body = re.sub(r"\\(?:textbf|mathbf)\{([^}]*)\}", r"\1", "&".join(line.split("&")[1:]))
        numbers = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", body)]
        if numbers:
            rows[label] = numbers
    return rows


TABLES = {
    "countdown_35b": ("countdown_35b.tex", "pass_best_dppl", {
        "GRPO": "grpo", "GRPO\\norecomp": "grpo-norecomp", "GSPO": "gspo", "SC": "sc", "TIS-SC": "tis-sc", "BPO": "bpo",
        "\\Ours\\ (Ours)": "npo"}),
    "aime_35b": ("aime_35b.tex", "parts_mean_dppl", {
        "GRPO": "grpo", "GRPO\\norecomp": "grpo-norecomp", "GSPO": "gspo", "GSPO\\norecomp": "gspo-norecomp", "SC": "sc",
        "TIS-SC": "tis-sc", "BPO": "bpo", "\\Ours\\ (Ours)": "npo"}),
    "agentic_35b": ("agentic_35b.tex", "parts_mean_dppl", {
        "GRPO": "grpo", "GSPO": "gspo", "SC": "sc", "TIS-SC": "tis-sc", "BPO": "bpo", "\\Ours\\ (Ours)": "npo"}),
    "ablation_2b": ("sync_ablation.tex", "pass_best_dppl", {
        "$\\beta{=}0.96,\\ \\alpha{=}0.90$": "npo-b0.96-a0.90", "$\\beta{=}0.999,\\ \\alpha{=}0.90$": "npo-b0.999-a0.90",
        "$\\beta{=}0.99,\\ \\alpha{=}0.50$": "npo-b0.99-a0.50", "$\\beta{=}0.99,\\ \\alpha{=}0.99$": "npo-b0.99-a0.99",
        "\\Ours\\ ($\\beta{=}0.99,\\ \\alpha{=}0.90$)": "npo-b0.99-a0.90"}),
    "agentic_2b": ("agentic_main.tex", "parts_mean_dppl", {
        "GRPO": "grpo", "GSPO": "gspo", "SC": "sc", "TIS-SC": "tis-sc", "BPO": "bpo", "\\Ours\\ (Ours)": "npo"}),
}


def row_values(kind, record, base_nll):
    dppl = ppl(record["nll"]) - ppl(base_nll) if record["nll"] is not None and base_nll is not None else None
    if kind == "pass_best_dppl":
        return [record["acc"] * 100, record["best"] * 100, dppl]
    return [v * 100 for v in record["parts"].values()] + [record["acc"] * 100, dppl]


def compare(rule, tabs):
    """Print one comparison; return (rows that differ, rows checked, {(group, row): values})."""
    mismatches = checked = 0
    values = {}
    for group, (tex, kind, mapping) in TABLES.items():
        paper = cells(os.path.join(tabs, tex))
        print(f"\n== {group}  ({tex})")
        summaries = {slug: summarize(os.path.join(HERE, group, slug), rule) for slug in mapping.values()}
        for label, slug in mapping.items():
            s = summaries[slug]
            got = row_values(kind, s["best"], s["base"]["nll"] if s["base"] else None)
            want = paper.get(label)
            ok = want is not None and len(want) == len(got) and all(
                g is not None and abs(round(g, 2) - w) < 0.006 for g, w in zip(got, want))
            checked += 1
            mismatches += not ok
            values[group, slug] = (s["best_step"], [None if g is None else round(g, 2) for g in got])
            shown = " ".join("   n/a" if g is None else f"{g:7.2f}" for g in got)
            print(f"  {'ok ' if ok else 'DIFF'} {slug:20s} best@step {s['best_step']:>3} of {s['last_step']:>3}  recomputed [{shown}]"
                  + ("" if ok else f"  paper {want}"))
        # Base row: mean of the step-0 evaluations of the runs in the table.
        bases = [s["base"] for s in summaries.values() if s["base"]]
        if kind == "pass_best_dppl":
            got = [statistics.mean(b["acc"] for b in bases) * 100, statistics.mean(b["best"] for b in bases) * 100]
        else:
            names = list(bases[0]["parts"])
            got = [statistics.mean(b["parts"][n] for b in bases) * 100 for n in names]
            got.append(statistics.mean(b["acc"] for b in bases) * 100)
        want = paper.get("Base Model ($\\pi_0$)", [])[:len(got)]
        ok = len(want) == len(got) and all(abs(round(g, 2) - w) < 0.006 for g, w in zip(got, want))
        checked += 1
        mismatches += not ok
        values[group, "base"] = (0, [round(g, 2) for g in got])
        print(f"  {'ok ' if ok else 'DIFF'} base (mean of {len(bases)} step-0 evals)       recomputed ["
              + " ".join(f"{g:7.2f}" for g in got) + "]" + ("" if ok else f"  paper {want}"))
    return mismatches, checked, values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper-tabs", default=os.path.join(HERE, "paper_tables"))
    args = parser.parse_args()
    mismatches, checked, _ = compare("lineage", args.paper_tabs)
    print(f"\n{checked - mismatches} of {checked} table rows reproduced from the raw logs; {mismatches} differ.")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
