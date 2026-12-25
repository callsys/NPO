"""Online multi-domain general-corpus NLL evaluator for Base Capability tracking.

Reuses the exact stratified 9-domain pretraining & general corpus
(wikipedia, fineweb_edu, c4_web, books_pg19, science_arxiv, biomed_pubmed, news_cnn, code, chat_nonmath)
and temperature-calibration logic from ``ood_nll.py``, but runs directly on the live
FSDP2/HF actor module during training validation steps (no checkpoint disk reload).

Rank 0 builds/broadcasts the tokenized corpus once at init, shards documents across
data-parallel ranks, evaluates logits with FP32 teacher-forcing NLL, and returns
ready-to-log scalar metrics:
  - val/ood_nll_raw
  - val/ood_delta_nll
  - val/ood_nll_cal
  - val/ood_delta_cal_nll
  - val/ood_best_tau
  - val/ood_sharpening_gap
  - val/ood_entropy
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _fit_tau_from_histograms(
    logits_list: list[torch.Tensor],
    targets_list: list[torch.Tensor],
    dp_group=None,
    comm_device: torch.device | str | None = None,
) -> tuple[float, float]:
    """Golden-section search for global optimal temperature tau > 0 across DP ranks."""

    eval_device = (
        torch.device(comm_device)
        if comm_device is not None
        else (torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu"))
    )

    def eval_tau(tau: float) -> float:
        inv_tau = 1.0 / tau
        local_loss = 0.0
        local_tokens = 0
        for logits, targets in zip(logits_list, targets_list, strict=True):
            # Stream any CPU-spilled BF16 doc logits onto GPU one doc at a time so tau search stays fast (<1s).
            l_dev = logits.to(device=eval_device, non_blocking=True) if logits.device != eval_device else logits
            t_dev = targets.to(device=eval_device, non_blocking=True) if targets.device != eval_device else targets
            local_loss += float(F.cross_entropy(l_dev.float() * inv_tau, t_dev, reduction="sum").item())
            local_tokens += int(t_dev.numel())
        if dist.is_available() and dist.is_initialized():
            buf = torch.tensor([local_loss, float(local_tokens)], dtype=torch.float64, device=eval_device)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=dp_group)
            local_loss, local_tokens = float(buf[0].item()), int(buf[1].item())
        return local_loss / max(local_tokens, 1)

    lo, hi = -1.5, 2.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = eval_tau(math.exp(c))
    fd = eval_tau(math.exp(d))
    for _ in range(18):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = eval_tau(math.exp(c))
        else:
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = eval_tau(math.exp(d))
    best_log_tau = 0.5 * (lo + hi)
    best_tau = round(math.exp(best_log_tau), 4)
    best_nll = eval_tau(best_tau)
    return best_tau, best_nll


class OnlineNLLEvaluator:
    """Stateful online multi-domain NLL evaluator living inside the actor worker."""

    def __init__(
        self,
        tokenizer,
        docs_per_domain: int = 40,
        max_tokens: int = 512,
        items: list[dict[str, Any]] | None = None,
    ):
        self.docs_per_domain = int(docs_per_domain)
        self.max_tokens = int(max_tokens)
        self.items: list[dict[str, Any]] = items if items is not None else self._load_corpus(tokenizer)
        self.baseline: dict[str, float] | None = None

    def _load_corpus(self, tokenizer) -> list[dict[str, Any]]:
        from integrations.azure.recipes.qwen3_06b_countdown.ood_nll import build_corpus

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            payload = [build_corpus(tokenizer, docs_per_domain=self.docs_per_domain, max_tokens=self.max_tokens)] if rank == 0 else [None]
            dist.broadcast_object_list(payload, src=0)
            return payload[0]
        return build_corpus(tokenizer, docs_per_domain=self.docs_per_domain, max_tokens=self.max_tokens)

    @torch.no_grad()
    def evaluate(self, module: torch.nn.Module, device: torch.device | str) -> dict[str, float]:
        """Run teacher-forcing evaluation on the live module and return scalar metrics."""
        was_training = module.training
        module.eval()

        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

        # Pad shard length so every FSDP2 rank runs the exact same number of forward passes
        # (FSDP2 all-gathers parameters on every forward call, so rank forward counts MUST match).
        n_items = len(self.items)
        per_rank = math.ceil(n_items / max(world, 1))
        local_indices = [rank + i * world for i in range(per_rank)]

        raw_doc_nlls_by_domain: dict[str, list[float]] = {}
        ent_doc_by_domain: dict[str, list[float]] = {}
        logits_cache: list[torch.Tensor] = []
        targets_cache: list[torch.Tensor] = []
        total_raw_loss = 0.0
        total_tokens = 0

        dev = torch.device(device)
        is_cuda = dev.type == "cuda"
        eval_bsz = 4
        # Keep BF16 logits on GPU during tau search (up to 6 GB/rank) for ~1000x faster tau fitting;
        # fall back to CPU automatically if the eval corpus is unusually large.
        max_gpu_cache_bytes = 6 * (1024**3)
        gpu_cache_bytes = 0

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

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=is_cuda):
                    out = module(input_ids=ids_batch, attention_mask=attn_batch, use_cache=False)

                for j, (it, is_real, seq_len) in enumerate(zip(chunk_items, chunk_real, lens, strict=True)):
                    if not is_real or seq_len <= 1:
                        continue
                    start = max(0, int(it.get("loss_start", 1)) - 1)
                    if start >= seq_len - 1:
                        continue
                    doc_logits_raw = out.logits[j, start : seq_len - 1, :]
                    doc_targets = ids_batch[j, start + 1 : seq_len]
                    doc_logits_f32 = doc_logits_raw.float()

                    log_probs = F.log_softmax(doc_logits_f32, dim=-1)
                    probs = log_probs.exp()
                    tok_nll = -log_probs.gather(-1, doc_targets.unsqueeze(-1)).squeeze(-1)
                    tok_ent = -(probs * log_probs).sum(dim=-1)

                    dom = str(it.get("domain", "general"))
                    raw_doc_nlls_by_domain.setdefault(dom, []).append(float(tok_nll.mean().item()))
                    ent_doc_by_domain.setdefault(dom, []).append(float(tok_ent.mean().item()))

                    total_raw_loss += float(tok_nll.sum().item())
                    total_tokens += int(doc_targets.numel())

                    if is_cuda and (gpu_cache_bytes + doc_logits_raw.numel() * 2) <= max_gpu_cache_bytes:
                        cached_l = doc_logits_raw.detach().to(dtype=torch.bfloat16).contiguous()
                        cached_t = doc_targets.detach().contiguous()
                        gpu_cache_bytes += cached_l.numel() * cached_l.element_size()
                    else:
                        cached_l = doc_logits_raw.detach().to(device="cpu", dtype=torch.bfloat16)
                        cached_t = doc_targets.detach().cpu()
                    logits_cache.append(cached_l)
                    targets_cache.append(cached_t)
                del out, ids_batch, attn_batch
        finally:
            if was_training:
                module.train()

        # Fit global calibrated temperature tau* directly on GPU-cached BF16 logits (<50ms vs ~70s on CPU);
        # pass `device` (CUDA under NCCL) for scalar all_reduce communication.
        best_tau, cal_nll_token = _fit_tau_from_histograms(logits_cache, targets_cache, comm_device=device)
        logits_cache.clear()
        targets_cache.clear()

        # Aggregate raw token NLL & domain macro means across ranks
        if dist.is_available() and dist.is_initialized():
            tbuf = torch.tensor([total_raw_loss, float(total_tokens)], dtype=torch.float64, device=device)
            dist.all_reduce(tbuf, op=dist.ReduceOp.SUM)
            total_raw_loss, total_tokens = float(tbuf[0].item()), int(tbuf[1].item())

            gathered_raw = [None] * world
            gathered_ent = [None] * world
            dist.all_gather_object(gathered_raw, raw_doc_nlls_by_domain)
            dist.all_gather_object(gathered_ent, ent_doc_by_domain)
            merged_raw: dict[str, list[float]] = {}
            merged_ent: dict[str, list[float]] = {}
            for d_raw, d_ent in zip(gathered_raw, gathered_ent, strict=True):
                for k, vs in d_raw.items():
                    merged_raw.setdefault(k, []).extend(vs)
                for k, vs in d_ent.items():
                    merged_ent.setdefault(k, []).extend(vs)
        else:
            merged_raw = raw_doc_nlls_by_domain
            merged_ent = ent_doc_by_domain

        raw_nll_token = total_raw_loss / max(total_tokens, 1)
        raw_macro_doc = sum(sum(v) / max(len(v), 1) for v in merged_raw.values()) / max(len(merged_raw), 1)
        ent_macro_doc = sum(sum(v) / max(len(v), 1) for v in merged_ent.values()) / max(len(merged_ent), 1)
        sharpening_gap = max(0.0, raw_nll_token - cal_nll_token)

        if self.baseline is None:
            self.baseline = {
                "raw_macro_doc": raw_macro_doc,
                "cal_nll_token": cal_nll_token,
                "ent_macro_doc": ent_macro_doc,
            }

        return {
            "val/ood_nll_raw": round(raw_macro_doc, 6),
            "val/ood_ppl_raw": round(math.exp(min(raw_macro_doc, 50.0)), 4),
            "val/ood_delta_nll": round(raw_macro_doc - self.baseline["raw_macro_doc"], 6),
            "val/ood_nll_cal": round(cal_nll_token, 6),
            "val/ood_ppl_cal": round(math.exp(min(cal_nll_token, 50.0)), 4),
            "val/ood_delta_cal_nll": round(cal_nll_token - self.baseline["cal_nll_token"], 6),
            "val/ood_best_tau": round(best_tau, 4),
            "val/ood_sharpening_gap": round(sharpening_gap, 6),
            "val/ood_entropy": round(ent_macro_doc, 6),
            "val/ood_delta_entropy": round(ent_macro_doc - self.baseline["ent_macro_doc"], 6),
            "val/ood_num_domains": float(len(merged_raw)),
            "val/ood_num_tokens": float(total_tokens),
        }
