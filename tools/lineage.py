#!/usr/bin/env python3
"""For each resumable run, reconstruct which attempt produced each training step.

A resumable run ("<algo>-<task>-aml-<id>") can be executed by several attempts after preemptions.
Every attempt writes its own metrics file (one per head node) and commits checkpoints. An attempt
that resumes from the committed checkpoint of step S continues with step S+1, so the lineage of the
final model is:

    last attempt  <- the attempt that committed the checkpoint it resumed from  <- ...

This script reads metrics/<run>/blobs.json, checkpoints.json and the metrics files, prints every
attempt with its steps and evaluations, and marks the steps that lie on the lineage of the final
model. Evaluations of the same step by attempts that are NOT on the lineage are listed too: they
come from a different trajectory.
"""
import glob
import json
import os
import sys

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
FAMILIES = (("countdown",), ("aime2024", "aime2025", "aime2026"), ("alfworld", "sokoban", "webshop"))


def score(data):
    for family in FAMILIES:
        values = []
        for name in family:
            value = next((data[k] for n in (8, 4, 2, 1) if (k := f"val-core/{name}/acc/mean@{n}") in data), None)
            values.append(value)
        if all(v is not None for v in values):
            return 100 * sum(values) / len(values)
    return None


def attempts(run_dir):
    """Attempts of one training run, oldest first: node id, steps, evaluations, last write time."""
    info = json.load(open(os.path.join(run_dir, "blobs.json")))
    found = []
    for blob in info["blobs"]:
        if not blob["name"].endswith("/metrics/metrics.jsonl"):
            continue
        path = os.path.join(run_dir, blob["name"][len(info["prefix"]) + 1:])
        rows = [json.loads(line) for line in open(path, errors="replace") if line.strip()]
        steps = [int(r["step"]) for r in rows]
        if not steps:  # an attempt that was preempted before its first logged step
            continue
        evals = {int(r["step"]): score(r.get("data") or r) for r in rows if score(r.get("data") or r) is not None}
        found.append(dict(node=blob["name"].split("/nodes/")[1].split("/")[0], written=blob["mtime"],
                          first=min(steps), last=max(steps), evals=evals, path=path))
    return sorted(found, key=lambda a: a["written"])


def lineage(run_dir):
    """(attempts, {step: attempt index}) for the steps on the path to the final model."""
    found = attempts(run_dir)
    checkpoints = json.load(open(os.path.join(run_dir, "checkpoints.json")))
    committed_by = {c["step"]: set(c["nodes"]) for c in checkpoints}
    owner, index = {}, len(found) - 1
    while index >= 0:
        attempt = found[index]
        for step in range(attempt["first"], attempt["last"] + 1):
            owner.setdefault(step, index)
        resumed_from = attempt["first"] - 1
        if attempt["first"] == 0 or resumed_from not in committed_by:
            break
        # The attempt that wrote the checkpoint is the one whose head node is among the nodes that committed it.
        index = next((i for i, a in enumerate(found) if a["node"] in committed_by[resumed_from]), -1)
    return found, owner


def main():
    off_lineage = 0
    for run_dir in sorted(glob.glob(os.path.join(HERE, "*", "*", "metrics", "*-aml-*"))):
        found, owner = lineage(run_dir)
        print(f"\n{os.path.relpath(run_dir, HERE)}")
        for i, a in enumerate(found):
            on = sorted(s for s, o in owner.items() if o == i)
            span = f"{on[0]}-{on[-1]}" if on else "none"
            evals = " ".join(f"{s}:{v:.2f}{'' if owner.get(s) == i else '*'}" for s, v in sorted(a["evals"].items()))
            off_lineage += sum(1 for s in a["evals"] if owner.get(s) != i)
            print(f"  attempt {i}  node {a['node'][:10]}  written {a['written'][:16]}  steps {a['first']}-{a['last']}"
                  f"  on final lineage: {span}\n      evaluations (step:score, * = not on the final lineage): {evals}")
    print(f"\n{off_lineage} evaluations were produced by attempts that are not on the lineage of their run's final model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
