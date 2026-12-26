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
"""The Countdown problem generator and scorer."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples/npo_trainer/countdown.py"
_spec = importlib.util.spec_from_file_location("npo_countdown", SCRIPT)
countdown = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(countdown)


def test_problems_are_seeded_and_solvable():
    first, again = countdown.rows(200, seed=0), countdown.rows(200, seed=0)
    assert first == again and first != countdown.rows(200, seed=1)
    for row in first:
        info = row["extra_info"]
        assert len(info["numbers"]) == 4 and all(1 <= n <= 100 for n in info["numbers"]) and 1 <= info["target"] <= 1000
        answer = f"<think>x</think><answer>{row['reward_model']['ground_truth']}</answer>"
        assert countdown.compute_score("countdown", answer, None, info) == {"score": 1.0, "acc": True}
        assert [m["role"] for m in row["prompt"]] == ["system", "user"]
        assert (
            str(info["numbers"]) in row["prompt"][1]["content"] and str(info["target"]) in row["prompt"][1]["content"]
        )


def test_the_paper_setting_uses_five_operands():
    for row in countdown.rows(50, seed=0, num_operands=5):
        info = row["extra_info"]
        assert len(info["numbers"]) == 5
        answer = f"<answer>{row['reward_model']['ground_truth']}</answer>"
        assert countdown.compute_score("countdown", answer, None, info)["acc"]


@pytest.mark.parametrize(
    "answer,correct",
    [
        ("<answer>(3 + 4) * (5 - 2)</answer>", True),
        ("<answer>1</answer><answer> (3 + 4) * (5 - 2) </answer>", True),  # the last answer counts
        ("<answer>21</answer>", False),  # the bare target does not use the numbers
        ("<answer>(3 + 4) * (5 - 2) + 2 - 2</answer>", False),  # a number used twice
        ("<answer>(3 + 4) * 3</answer>", False),  # numbers not all used
        ("<answer>3 ** 4 // 5 - 2</answer>", False),
        ("<answer>__import__('os')</answer>", False),
        ("<answer>(3 + 4 * (5 - 2</answer>", False),
        ("(3 + 4) * (5 - 2)", False),
        ("", False),
    ],
)
def test_reward_rule(answer, correct):
    result = countdown.compute_score("countdown", answer, None, {"numbers": [3, 4, 5, 2], "target": 21})
    assert result == {"score": 1.0 if correct else -1.0, "acc": correct}


def test_reward_rejects_decimal_concatenation_and_division_by_zero():
    wrong = {"score": -1.0, "acc": False}
    info = {"numbers": [1, 2, 5, 4], "target": 10}
    assert countdown.compute_score("countdown", "<answer>1.2 * 5 + 4</answer>", None, info) == wrong
    info = {"numbers": [1, 2, 2, 5, 4], "target": 10}
    assert countdown.compute_score("countdown", "<answer>1 / (2 - 2) + 5 + 4</answer>", None, info) == wrong


def test_data_files(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(tmp_path), "--dataset-size", "300"], check=True)
    train, held_out = pq.read_table(tmp_path / "train.parquet"), pq.read_table(tmp_path / "eval.parquet")
    assert (train.num_rows, held_out.num_rows) == (236, 64)

    def prompts(table):
        return {row["prompt"][1]["content"] for row in table.to_pylist()}

    assert train.to_pylist()[0] == countdown.rows(300)[64] and not prompts(train) & prompts(held_out)
