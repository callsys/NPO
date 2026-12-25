"""verl reward entry point for DAPO train and AIME validation."""
import re

from verl.utils.reward_score.math_dapo import compute_score as score_math


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    final = solution_str.rsplit('</think>', 1)[-1]
    if '<think>' in final:
        final = ''
    result = score_math(final, ground_truth)
    pred = result['pred']
    if data_source in ('aime2024', 'aime2025', 'aime2026') and isinstance(pred, str) and re.fullmatch(r'[0-9]{1,3}', pred):
        correct = int(pred) == int(ground_truth)
        result.update(score=1.0 if correct else -1.0, acc=correct)
    return result
