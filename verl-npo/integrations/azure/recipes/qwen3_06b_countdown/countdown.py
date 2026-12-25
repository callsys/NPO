# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Countdown: reach a target from four numbers with + - * /.

The problem generator, the prompt and the reward rule are ported from the Score Centering
reference code (github.com/martin-marek/score-centering, envs/countdown.py, MIT License,
Copyright (c) 2026 Martin Marek), so the same seed yields the same problems as the paper.

This file is both the data generator (run it as a script) and the verl custom reward
function (``reward.custom_reward_function.path``).
"""

import argparse
import ast
import operator
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

DATA_SOURCE = "countdown"
OPERATIONS = ("+", "-", "*", "/")
SYSTEM_PROMPT = (
    "You are a helpful assistant. You first thinks about the reasoning process in the mind "
    "and then provides the user with the answer."
)
_ALLOWED = re.compile(r"^[\d\s+\-*/()]+$")
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _build_random_expr(rng, numbers, operations):
    """Combine ``numbers`` pairwise in random order and operations -> (Fraction value, expression)."""
    items = [(Fraction(n), str(n)) for n in numbers]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        av, ae = items[i]
        bv, be = items[j]
        op = rng.choice(operations)
        if op == "/" and bv == 0:
            op = "+"
        val = {"+": av + bv, "-": av - bv, "*": av * bv, "/": (av / bv if bv != 0 else av)}[op]
        items = [items[k] for k in range(len(items)) if k not in (i, j)]
        items.append((val, f"({ae} {op} {be})"))
    return items[0]


def generate(rng, num_operands=4, min_number=1, max_number=100, max_target=1000, max_tries=5000):
    """One solvable instance; re-rolls until the expression is a positive integer in range."""
    for _ in range(max_tries):
        numbers = [rng.randint(min_number, max_number) for _ in range(num_operands)]
        val, exp = _build_random_expr(rng, numbers, list(OPERATIONS))
        if val.denominator == 1 and 1 <= val <= max_target:
            return {"numbers": numbers, "target": int(val), "solution": exp[1:-1] if exp[0] == "(" else exp}
    raise RuntimeError("no in-range integer target found")


def instruction(numbers, target):
    return (
        f" Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic "
        "operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. "
        "And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."
    )


def _eval_countdown_ast(node, used_numbers):
    """Evaluate a restricted arithmetic AST using exact Fractions and collect integer literals."""
    if isinstance(node, ast.Expression):
        return _eval_countdown_ast(node.body, used_numbers)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used_numbers.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_countdown_ast(node.operand, used_numbers))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_countdown_ast(node.left, used_numbers)
        right = _eval_countdown_ast(node.right, used_numbers)
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("Unsupported syntax in countdown expression")


def solved(completion, numbers, target):
    """True iff the last <answer> is a + - * / expression using every integer once that equals the target."""
    answers = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    expr = answers[-1].strip() if answers else None
    if expr is None or not _ALLOWED.match(expr) or "**" in expr or "//" in expr:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
        used = []
        value = _eval_countdown_ast(tree, used)
    except Exception:
        return False
    if Counter(used) != Counter(int(n) for n in numbers):
        return False
    return value == Fraction(target)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """verl reward: +1 solved, -1 otherwise (the paper's R in {-1, +1}); ``acc`` is the 0/1 accuracy."""
    correct = solved(solution_str or "", extra_info["numbers"], int(extra_info["target"]))
    return {"score": 1.0 if correct else -1.0, "acc": correct}


def rows(dataset_size=20_000, seed=0, num_operands=4, max_number=100, max_target=1000):
    rng = random.Random(seed)
    result = []
    for index in range(dataset_size):
        problem = generate(rng, num_operands=num_operands, max_number=max_number, max_target=max_target)
        result.append(
            {
                "data_source": DATA_SOURCE,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction(problem["numbers"], problem["target"])},
                ],
                "ability": "countdown",
                "reward_model": {"style": "rule", "ground_truth": problem["solution"]},
                "extra_info": {"index": str(index), "numbers": problem["numbers"], "target": problem["target"]},
            }
        )
    return result


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-size", type=int, default=20_000)
    parser.add_argument("--eval-size", type=int, default=64, help="held-out problems, taken from the front")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-operands", type=int, default=4, help="number of operands per puzzle (e.g. 5 or 6 for Hard Countdown)")
    parser.add_argument("--max-number", type=int, default=100, help="maximum operand value")
    parser.add_argument("--max-target", type=int, default=1000, help="maximum target value")
    args = parser.parse_args()
    data = rows(
        args.dataset_size,
        args.seed,
        num_operands=args.num_operands,
        max_number=args.max_number,
        max_target=args.max_target,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # The problems are i.i.d., so holding out the first ones is the paper's shuffled split.
    pq.write_table(pa.Table.from_pylist(data[: args.eval_size]), out / "eval.parquet")
    pq.write_table(pa.Table.from_pylist(data[args.eval_size :]), out / "train.parquet")
    print(
        f"Wrote {len(data) - args.eval_size} train and {args.eval_size} eval problems "
        f"(num_operands={args.num_operands}, max_number={args.max_number}, max_target={args.max_target}) to {out}"
    )


if __name__ == "__main__":
    main()
