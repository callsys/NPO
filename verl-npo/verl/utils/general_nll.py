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
"""General-text negative log-likelihood of the policy, evaluated on the live actor during training.

The corpus is built by ``build_corpus(tokenizer, docs_per_domain=..., max_tokens=...)`` of the Python
file given as ``trainer.general_nll.corpus_file``; it returns a list of documents
``{"domain": str, "input_ids": list[int], "loss_start": int}``. Rank 0 builds it once and broadcasts
it, the documents are split over the data-parallel ranks, and each document is scored by FP32
teacher forcing on the positions from ``loss_start``.

``val/ood_nll_raw`` is the mean over domains of the mean over documents of the per-token NLL of a
document. ``val/ood_delta_nll`` is its difference to the first evaluation of the run.
"""

import importlib.util
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def load_corpus(corpus_file, tokenizer, docs_per_domain, max_tokens):
    spec = importlib.util.spec_from_file_location("general_nll_corpus", corpus_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_corpus(tokenizer, docs_per_domain=docs_per_domain, max_tokens=max_tokens)


class GeneralNLLEvaluator:
    def __init__(self, tokenizer, corpus_file=None, docs_per_domain=40, max_tokens=512, items=None):
        if items is None:
            distributed = dist.is_available() and dist.is_initialized()
            if not distributed or dist.get_rank() == 0:
                items = load_corpus(corpus_file, tokenizer, docs_per_domain, max_tokens)
            if distributed:
                payload = [items]
                dist.broadcast_object_list(payload, src=0)
                items = payload[0]
        self.items = items
        self.baseline = None

    @torch.no_grad()
    def evaluate(self, module, device):
        was_training = module.training
        module.eval()
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world = dist.get_world_size() if distributed else 1

        # Every FSDP2 rank must run the same number of forward passes (each forward all-gathers the
        # parameters), so the shard of a rank is padded with document 0, which is then not scored.
        n_items = len(self.items)
        per_rank = math.ceil(n_items / max(world, 1))
        local_indices = [rank + i * world for i in range(per_rank)]

        doc_nlls = {}
        total_tokens = 0
        dev = torch.device(device)
        eval_bsz = 4
        try:
            for b_start in range(0, len(local_indices), eval_bsz):
                chunk_indices = local_indices[b_start : b_start + eval_bsz]
                chunk_items = [self.items[idx if idx < n_items else 0] for idx in chunk_indices]
                chunk_real = [idx < n_items for idx in chunk_indices]
                lens = [len(it["input_ids"]) for it in chunk_items]
                max_len = max(lens)

                # Right-pad with 0 and pass attention_mask so causal attention on real tokens is exact.
                bsz = len(chunk_items)
                ids_batch = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
                attn_batch = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
                for j, it in enumerate(chunk_items):
                    seq = it["input_ids"]
                    ids_batch[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    attn_batch[j, : len(seq)] = 1

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = module(input_ids=ids_batch, attention_mask=attn_batch, use_cache=False)

                for j, (it, is_real, seq_len) in enumerate(zip(chunk_items, chunk_real, lens, strict=True)):
                    if not is_real or seq_len <= 1:
                        continue
                    start = max(0, int(it.get("loss_start", 1)) - 1)
                    if start >= seq_len - 1:
                        continue
                    doc_logits = out.logits[j, start : seq_len - 1, :].float()
                    doc_targets = ids_batch[j, start + 1 : seq_len]
                    log_probs = F.log_softmax(doc_logits, dim=-1)
                    tok_nll = -log_probs.gather(-1, doc_targets.unsqueeze(-1)).squeeze(-1)
                    doc_nlls.setdefault(str(it.get("domain", "general")), []).append(float(tok_nll.mean().item()))
                    total_tokens += int(doc_targets.numel())
                del out, ids_batch, attn_batch
        finally:
            if was_training:
                module.train()

        if distributed:
            count = torch.tensor([float(total_tokens)], dtype=torch.float64, device=device)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            total_tokens = int(count.item())
            gathered = [None] * world
            dist.all_gather_object(gathered, doc_nlls)
            merged = {}
            for part in gathered:
                for domain, values in part.items():
                    merged.setdefault(domain, []).extend(values)
        else:
            merged = doc_nlls

        nll = sum(sum(v) / max(len(v), 1) for v in merged.values()) / max(len(merged), 1)
        if self.baseline is None:
            self.baseline = nll
        return {
            "val/ood_nll_raw": round(nll, 6),
            "val/ood_ppl_raw": round(math.exp(min(nll, 50.0)), 4),
            "val/ood_delta_nll": round(nll - self.baseline, 6),
            "val/ood_num_domains": float(len(merged)),
            "val/ood_num_tokens": float(total_tokens),
        }
