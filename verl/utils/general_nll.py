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
"""General-text perplexity of the policy during training (``trainer.general_nll``).

RL post-training can degrade a model outside the training task. This monitor scores the trainer's
current weights on a fixed corpus of general text with every validation and reports

    val-aux/general_nll        mean over domains of the mean over documents of the per-token NLL
    val-aux/general_ppl        exp of it
    val-aux/general_nll_delta  its difference to the first evaluation of the run

verl ships no corpus. ``trainer.general_nll.corpus_file`` names a Python file that defines
``build_corpus(tokenizer, docs_per_domain=..., max_tokens=...)`` and returns a list of documents
``{"domain": str, "input_ids": list[int], "loss_start": int}``; positions from ``loss_start`` on are
scored. examples/npo_trainer/general_corpus.py downloads one from the Hugging Face Hub.
"""

import importlib.util
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

BATCH_SIZE = 4


def load_corpus(corpus_file: str, tokenizer, docs_per_domain: int, max_tokens: int) -> list[dict]:
    spec = importlib.util.spec_from_file_location("general_nll_corpus", corpus_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_corpus(tokenizer, docs_per_domain=docs_per_domain, max_tokens=max_tokens)


class GeneralNLLEvaluator:
    """Scores a causal LM on a fixed corpus; the documents are split over the distributed ranks.

    Args:
        tokenizer: Tokenizer of the model, passed to ``build_corpus``.
        corpus_file: Python file defining ``build_corpus``.
        docs_per_domain: Documents taken from every domain.
        max_tokens: Tokens per document.
        items: The corpus itself, instead of ``corpus_file``.
    """

    def __init__(self, tokenizer, corpus_file=None, docs_per_domain=80, max_tokens=512, items=None):
        if items is None:
            distributed = dist.is_available() and dist.is_initialized()
            error = None
            if not distributed or dist.get_rank() == 0:
                try:
                    items = load_corpus(corpus_file, tokenizer, docs_per_domain, max_tokens)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            if distributed:  # rank 0 builds the corpus, every rank scores its share
                payload = [items, error]
                dist.broadcast_object_list(payload, src=0)
                items, error = payload
            if error is not None:
                raise RuntimeError(f"Failed to load general_nll corpus from {corpus_file!r}: {error}")
        self.items = [doc for doc in items if len(doc["input_ids"]) > max(int(doc.get("loss_start", 1)), 1)]
        if not self.items:
            raise ValueError("general_nll corpus contains no scorable documents.")
        self.baseline = None

    @torch.no_grad()
    def evaluate(
        self, module: torch.nn.Module, device, autocast_dtype: torch.dtype = torch.bfloat16
    ) -> dict[str, float]:
        """Return the metrics above for the current weights of ``module``."""
        was_training = module.training
        module.eval()
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world = dist.get_world_size() if distributed else 1

        # Every rank runs the same number of forward passes, as a sharded module requires: a short
        # share is filled with document 0, which is then not scored.
        num_items = len(self.items)
        local = [rank + i * world for i in range(math.ceil(num_items / world))]
        device = torch.device(device)
        doc_nlls: dict[str, list[float]] = {}
        try:
            for start in range(0, len(local), BATCH_SIZE):
                indices = local[start : start + BATCH_SIZE]
                docs = [self.items[index if index < num_items else 0] for index in indices]
                lengths = [len(doc["input_ids"]) for doc in docs]
                input_ids = torch.zeros((len(docs), max(lengths)), dtype=torch.long, device=device)
                attention_mask = torch.zeros_like(input_ids)
                for row, doc in enumerate(docs):
                    input_ids[row, : lengths[row]] = torch.tensor(doc["input_ids"], dtype=torch.long, device=device)
                    attention_mask[row, : lengths[row]] = 1
                use_autocast = device.type == "cuda" and autocast_dtype != torch.float32
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
                    logits = module(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                for row, (index, doc, length) in enumerate(zip(indices, docs, lengths, strict=True)):
                    first = max(int(doc.get("loss_start", 1)), 1)
                    if index >= num_items or first >= length:
                        continue
                    log_probs = F.log_softmax(logits[row, first - 1 : length - 1].float(), dim=-1)
                    nll = -log_probs.gather(-1, input_ids[row, first:length].unsqueeze(-1)).mean()
                    doc_nlls.setdefault(str(doc.get("domain", "general")), []).append(nll.item())
                del logits
        finally:
            module.train(was_training)

        domain_stats = {domain: (sum(values), len(values)) for domain, values in doc_nlls.items()}
        if distributed:
            gathered = [None] * world
            dist.all_gather_object(gathered, domain_stats)
            domain_stats = {}
            for part in gathered:
                for domain, (total, count) in part.items():
                    prev_total, prev_count = domain_stats.get(domain, (0.0, 0))
                    domain_stats[domain] = (prev_total + total, prev_count + count)
        nll = sum(total / count for total, count in domain_stats.values()) / len(domain_stats)
        if self.baseline is None:
            self.baseline = nll
        return {
            "val-aux/general_nll": nll,
            "val-aux/general_ppl": math.exp(min(nll, 50.0)),
            "val-aux/general_nll_delta": nll - self.baseline,
        }
