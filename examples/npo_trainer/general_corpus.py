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
"""General-text corpus for the perplexity monitor ``trainer.general_nll`` (verl/utils/general_nll.py).

Nine domains (701 documents total: 61 Wikipedia + 80 each for educational web, general web, books,
scientific, biomedical, news, code and non-math chat). Nothing is stored in verl: a single 1.5 MB
Parquet file of raw text and chat turns is downloaded on demand from the Hugging Face Hub at a
pinned revision into ``HF_HOME`` and tokenized with the trained model's tokenizer.

    python3 examples/npo_trainer/general_corpus.py     # pre-fetch into HF_HOME ahead of training

Training calls ``build_corpus`` on rank 0 of the trainer; with the file in a cache shared by the
trainer nodes, it needs no network access during training.
"""

from __future__ import annotations

DATASET_REPO = "callsys/npo-general-ppl"
DATASET_FILE = "data/eval.parquet"
DATASET_REVISION = "6d5dc2d9b3112dc79643930312a1a4485ea583e2"


def fetch_corpus_parquet(
    repo: str = DATASET_REPO,
    filename: str = DATASET_FILE,
    revision: str = DATASET_REVISION,
) -> str:
    """Download the Parquet file into the Hugging Face cache if needed and return its local path."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def build_corpus(tokenizer, docs_per_domain: int = 80, max_tokens: int = 512) -> list[dict]:
    """Load the nine-domain corpus from Hugging Face and tokenize it with ``tokenizer``.

    Each returned item has:
      - domain: str
      - sample_id: str
      - input_ids: list[int]
      - loss_start: int  (1 for raw text; len(prompt) for chat so only assistant tokens are scored)
    """
    import pyarrow.parquet as pq

    rows = pq.read_table(fetch_corpus_parquet()).to_pylist()
    items: list[dict] = []
    counts: dict[str, int] = {}

    for row in rows:
        domain = row["domain"]
        if counts.get(domain, 0) >= docs_per_domain:
            continue
        user_prompt = row.get("user_prompt") or ""
        if user_prompt:
            try:
                prompt_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_prompt}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=True,
                )
            except TypeError:
                prompt_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_prompt}],
                    add_generation_prompt=True,
                    tokenize=True,
                )
            prompt_ids = (
                prompt_ids["input_ids"]
                if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "keys")
                else list(prompt_ids)
            )
            asst_ids = tokenizer.encode(row["assistant_text"], add_special_tokens=False)
            if len(prompt_ids) >= max_tokens - 1 or not asst_ids:
                continue
            input_ids = (list(prompt_ids) + asst_ids)[:max_tokens]
            loss_start = len(prompt_ids)
        else:
            input_ids = tokenizer.encode(row["text"], add_special_tokens=False)[:max_tokens]
            if len(input_ids) < 2:
                continue
            loss_start = 1
        items.append(
            {
                "domain": domain,
                "sample_id": row["sample_id"],
                "input_ids": input_ids,
                "loss_start": loss_start,
            }
        )
        counts[domain] = counts.get(domain, 0) + 1

    return items


if __name__ == "__main__":
    print(fetch_corpus_parquet())
