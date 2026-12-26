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
"""NPO statistics on the sampler's top-k + tail partition.

The KL and the variance are exact on the recorded partition; they are the
full-vocabulary quantities only when that partition retains all positive sampler
categories individually.
"""

import math

import torch
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from verl.utils import tensordict_utils as tu
from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor
from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss


# Tokens per chunk of the full-vocabulary workspace; its intermediates are recomputed in backward.
KL_CHUNK_SIZE = 256


@torch.no_grad()
def update_anchor(policy: torch.nn.Module, anchor: torch.nn.Module, slow: dict, beta: float, alpha: float) -> None:
    """Nesterov anchor, after an optimizer step of the policy.

        m   <- beta * m + (1 - beta) * theta        slow average, kept in FP32 in ``slow``
        phi <- alpha * theta + (1 - alpha) * m      anchor, written to the parameters of ``anchor``

    ``slow`` starts as the anchor's parameters, i.e. the initial policy.
    """
    theta = dict(policy.named_parameters())
    phis = dict(anchor.named_parameters())
    if theta.keys() != phis.keys() or any(theta[name].shape != phi.shape for name, phi in phis.items()):
        raise ValueError("The NPO anchor must have the parameters of the policy, with the same names and shapes.")
    for name, phi in phis.items():
        value = theta[name].data.to(device=phi.device, dtype=torch.float32)
        if name not in slow:
            slow[name] = phi.data.detach().float().clone()
        m = slow[name] = slow[name].to(device=phi.device)
        m.mul_(beta).add_(value, alpha=1.0 - beta)
        phi.data.copy_(m.mul(1.0 - alpha).add(value, alpha=alpha).to(dtype=phi.dtype))


def validate_npo_anchor_model(module: torch.nn.Module) -> None:
    """Reject dropout that would change the policy between eval and train forwards."""
    for path, child in module.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            raise ValueError(f"NPO requires zero dropout: {path}.p={child.p}.")
        # HF attention commonly applies functional dropout using this numeric
        # attribute, rather than a registered nn.Dropout child.
        for name, value in vars(child).items():
            if "dropout" in name and isinstance(value, float | int) and value != 0:
                raise ValueError(f"NPO requires zero dropout: {path}.{name}={value}.")


def _capturing_anchor(data: TensorDict) -> bool:
    """True for the no-grad forward of the anchor that precedes the updates of a rollout."""
    capture = tu.get_non_tensor_data(data=data, key="npo_capture_reference", default=False)
    if capture and torch.is_grad_enabled():
        raise RuntimeError("NPO anchor capture requires a no-grad forward.")
    return bool(capture)


def _partition_kl(
    student_head_log_probs: torch.Tensor,
    student_tail_log_prob: torch.Tensor,
    teacher_head_log_probs: torch.Tensor,
    teacher_tail_mass: torch.Tensor,
) -> torch.Tensor:
    """KL on a shared head-plus-tail partition, with an accurately computed log tail.

    The "teacher" is the sampler and the "student" the policy (or the anchor). The student's tail
    is a logsumexp over its actual tail logits, which preserves arbitrarily small tails; no epsilon
    floor changes the objective. The caller supplies a normalized, frozen sampler partition. The
    reduction is accumulated in FP64. Zero sampler categories contribute zero, including an empty
    tail for a full head.
    """
    log_p = teacher_head_log_probs.detach().double()
    p = log_p.exp()
    positive = p > 0
    log_ratio = torch.where(positive, log_p, 0.0) - torch.where(positive, student_head_log_probs.double(), 0.0)
    tail = teacher_tail_mass.detach().double()
    tail_log_ratio = tail.clamp_min(torch.finfo(torch.float64).tiny).log() - torch.where(
        tail > 0, student_tail_log_prob.double(), 0.0
    )
    return (p * log_ratio).sum(-1) + tail * tail_log_ratio


def _kl_chunk(logits, ids, sampler_log_probs, sampler_tail, sampled_ids, anchor_head=None, anchor_tail=None):
    # The full-vocabulary workspace is at least FP32, while small reductions
    # and residuals use FP64. Preserve FP64 logits for independent gradient tests.
    no_grad_path = (not torch.is_grad_enabled()) or (not logits.requires_grad)
    if no_grad_path:
        work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits.clone()
        work.sub_(work.max(-1, keepdim=True).values)
        log_z = work.logsumexp(-1).double()
        head = work.gather(-1, ids).double() - log_z.unsqueeze(-1)
        sampled_log_probs = work.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).double() - log_z
        if ids.shape[-1] == work.shape[-1]:
            log_tail = torch.zeros_like(log_z)
            student_tail = torch.zeros_like(log_z)
        else:
            work.scatter_(-1, ids, float("-inf"))
            log_tail = work.logsumexp(-1).double() - log_z
            student_tail = log_tail.double().exp()
    else:
        work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        work = work - work.max(-1, keepdim=True).values.detach()
        log_z = work.logsumexp(-1).double()
        head = work.gather(-1, ids).double() - log_z.unsqueeze(-1)
        sampled_log_probs = work.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).double() - log_z
        if ids.shape[-1] == work.shape[-1]:
            # Avoid logsumexp of an all -inf tensor, whose backward is undefined.
            log_tail = torch.zeros_like(log_z)
            student_tail = torch.zeros_like(log_z)
        else:
            tail_logits = work.scatter(-1, ids, float("-inf"))
            log_tail = tail_logits.logsumexp(-1).double() - log_z
            student_tail = log_tail.double().exp()
    kl = _partition_kl(head, log_tail, sampler_log_probs, sampler_tail)
    if anchor_head is None:
        return kl, student_tail, sampled_log_probs, head, log_tail

    # Var_{v~mu}(log pi(v) - log anchor(v)) over the head tokens and the tail bucket.
    w_head = sampler_log_probs.detach().double().exp()
    w_tail = sampler_tail.detach().double()
    pos_h = w_head > 0
    dh = torch.where(pos_h, head - anchor_head.detach().double(), 0.0)
    pos_t = w_tail > 0
    dt = torch.where(pos_t, log_tail - anchor_tail.detach().double(), 0.0)
    mean_d = (w_head * dh).sum(-1) + w_tail * dt
    ch = torch.where(pos_h, dh - mean_d.unsqueeze(-1), 0.0)
    ct = torch.where(pos_t, dt - mean_d, 0.0)
    rb_var = (w_head * ch.square()).sum(-1) + w_tail * ct.square()
    return kl, student_tail, sampled_log_probs, rb_var


def npo_topk_tail_kl(
    logits: torch.Tensor,
    sampler_ids: torch.Tensor,
    sampler_log_probs: torch.Tensor,
    support_complete: torch.Tensor | None = None,
    chunk_size: int = KL_CHUNK_SIZE,
    sampled_ids: torch.Tensor | None = None,
    return_head_tail: bool = False,
    anchor_head_log_probs: torch.Tensor | None = None,
    anchor_tail_log_prob: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-token KL and diagnostics from full logits and frozen sampler heads.

    ``logits`` is (N, V), and the head tensors are (N, K). A coverage receipt can
    establish that the sampler has no tail even when K < V. This does NOT restrict
    or renormalize the current policy to the sampler's support.

    Recorded FP32 probabilities may sum slightly above one. Complete heads, and
    incomplete heads exceeding one only within the provider's 1e-5 tolerance, are
    normalized in FP64. Return that log normalizer so the sampled sampler logprob
    receives the SAME correction inside NPO. Larger discrepancies fail explicitly.

    With the anchor's head and tail log-probabilities, also return ``npo_rb_var``,
    the variance under the sampler of the log-ratio of the policy to the anchor.
    """
    if chunk_size <= 0 or not isinstance(chunk_size, int):
        raise ValueError("npo_kl_chunk_size must be a positive integer.")
    if logits.ndim != 2 or sampler_ids.ndim != 2 or sampler_ids.shape != sampler_log_probs.shape:
        raise ValueError("NPO requires logits (N,V) and matching sampler heads (N,K).")
    n, vocab = logits.shape
    k = sampler_ids.shape[-1]
    if sampler_ids.shape[0] != n or not 0 < k <= vocab:
        raise ValueError("NPO sampler head shape does not match the logits.")
    if sampled_ids is None:
        sampled_ids = sampler_ids[:, 0]
    if sampled_ids.shape != (n,) or ((sampled_ids < 0) | (sampled_ids >= vocab)).any():
        raise ValueError("NPO sampled token IDs must contain one in-vocabulary ID per row.")
    sampled_ids = sampled_ids.long()
    ids = sampler_ids.long()
    if ((ids < 0) | (ids >= vocab)).any():
        raise ValueError("NPO sampler token IDs must be inside the vocabulary.")
    ordered = ids.sort(-1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("NPO sampler head IDs must be unique.")
    log_mu = sampler_log_probs.detach().double()
    if torch.isnan(log_mu).any() or torch.isposinf(log_mu).any():
        raise ValueError("NPO sampler log probabilities must be finite or -inf.")
    log_mass = log_mu.logsumexp(-1)
    if not torch.isfinite(log_mass).all() or (log_mass > math.log1p(1e-5)).any():
        raise ValueError("NPO sampler head must have positive mass and mass <= 1 (within 1e-5).")
    complete = torch.full((n,), k == vocab, dtype=torch.bool, device=logits.device)
    if support_complete is not None:
        if support_complete.shape != (n,) or support_complete.dtype != torch.bool:
            raise ValueError("NPO support coverage must contain one bool per logits row.")
        complete = complete | support_complete
    if (complete & (log_mass.exp() - 1).abs().gt(1e-5)).any():
        raise ValueError("A complete sampler head must contain unit probability mass.")
    normalizer = torch.where(complete | (log_mass > 0), log_mass, 0.0)
    log_mu = log_mu - normalizer.unsqueeze(-1)
    mu_tail = torch.where(complete | (log_mass > 0), 0.0, -torch.expm1(log_mass))

    if (anchor_head_log_probs is None) != (anchor_tail_log_prob is None):
        raise ValueError("NPO needs both the anchor head and the anchor tail log-probabilities.")
    compute_rb = anchor_head_log_probs is not None
    if compute_rb and (anchor_head_log_probs.shape != (n, k) or anchor_tail_log_prob.shape != (n,)):
        raise ValueError("NPO anchor head/tail shapes do not match sampler partition.")

    kls, tails, sampled, heads, log_tails, rb_vars = [], [], [], [], [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        args = (logits[start:end], ids[start:end], log_mu[start:end], mu_tail[start:end], sampled_ids[start:end])
        if compute_rb:
            args = args + (anchor_head_log_probs[start:end], anchor_tail_log_prob[start:end])
        # Recompute the large vocabulary intermediates in backward, rather than
        # retaining a full softmax and masked tail for every chunk in the batch.
        if torch.is_grad_enabled() and logits.requires_grad:
            out = checkpoint(_kl_chunk, *args, use_reentrant=False)
        else:
            out = _kl_chunk(*args)
        if compute_rb:
            kl, tail, log_prob, rb_var = out
            rb_vars.append(rb_var)
        else:
            kl, tail, log_prob, head, log_tail = out
            if return_head_tail:
                # Preserve FP64 for FP64 oracle tests; cast to FP32 for BF16/FP16/FP32 training.
                store_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
                heads.append(head.detach().to(store_dtype))
                log_tails.append(log_tail.detach().to(store_dtype))
        kls.append(kl)
        tails.append(tail.detach())
        sampled.append(log_prob)
    empty = logits.sum(-1, dtype=torch.float64) * 0 if not kls else None
    result = {
        "npo_kl": torch.cat(kls) if kls else empty,
        "npo_log_probs": torch.cat(sampled) if sampled else empty,
        "npo_sampler_log_normalizer": normalizer,
        "npo_sampler_tail_mass": mu_tail,
        "npo_train_tail_mass": torch.cat(tails) if tails else empty.detach(),
        "npo_sampler_mass_renormalized": normalizer.ne(0).double(),
    }
    if return_head_tail:
        empty_head = logits.new_zeros((0, k), dtype=torch.float32)
        empty_tail = logits.new_zeros((0,), dtype=torch.float32)
        result["npo_head_log_probs"] = torch.cat(heads) if heads else empty_head
        result["npo_tail_log_prob"] = torch.cat(log_tails) if log_tails else empty_tail
    if compute_rb:
        result["npo_rb_var"] = torch.cat(rb_vars) if rb_vars else empty
    return result


def npo_logits_processor(student_logits: torch.Tensor, data: TensorDict, config: ActorConfig):
    """Use SC's prediction-row-aligned sampler payload, including Ulysses padding."""
    if "rollout_topk_ids" not in data or "rollout_topk_log_probs" not in data:
        raise RuntimeError("npo requires recorded sampler top-k probabilities.")
    ids = data["rollout_topk_ids"].values().unsqueeze(0)
    log_mu = data["rollout_topk_log_probs"].values().unsqueeze(0)
    receipt = data.get("rollout_support_complete")
    complete = (
        receipt.values().unsqueeze(0)
        if receipt is not None
        else torch.zeros(ids.shape[:2], dtype=torch.bool, device=ids.device)
    )
    real_rows = torch.ones(ids.shape[:2], dtype=torch.bool, device=ids.device)
    # Match the engine's next-token labels BEFORE SP slicing. Boundary rows are
    # excluded by the response mask, so rolling across packed sequences is safe.
    sampled_ids = data["input_ids"].values().roll(-1).unsqueeze(0)
    capture = _capturing_anchor(data)

    anchor_head = None
    anchor_tail = None
    if not capture:
        if "npo_ref_head_log_probs" not in data or "npo_ref_tail_log_prob" not in data:
            raise RuntimeError("npo requires the frozen anchor head/tail log probs of this rollout.")
        anchor_head = data["npo_ref_head_log_probs"].values().unsqueeze(0).double()
        anchor_tail = data["npo_ref_tail_log_prob"].values().unsqueeze(0).double()

    if get_ulysses_sequence_parallel_world_size() > 1:
        ids = slice_input_tensor(ids, dim=1)
        log_mu = slice_input_tensor(log_mu, dim=1)
        complete = slice_input_tensor(complete, dim=1)
        real_rows = slice_input_tensor(real_rows, dim=1)
        sampled_ids = slice_input_tensor(sampled_ids, dim=1)
        if anchor_head is not None:
            anchor_head = slice_input_tensor(anchor_head, dim=1)
            anchor_tail = slice_input_tensor(anchor_tail, dim=1)
    # Ulysses pads with zeros; repeated ID 0 and logprob 0 are not a distribution.
    # Replace only those dummy rows. The engine removes them after its SP gather.
    k = ids.shape[-1]
    ids = torch.where(real_rows.unsqueeze(-1), ids, torch.arange(k, device=ids.device, dtype=ids.dtype))
    log_mu = torch.where(real_rows.unsqueeze(-1), log_mu, -math.log(k))
    complete = complete | ~real_rows
    if anchor_head is not None:
        anchor_head = torch.where(real_rows.unsqueeze(-1), anchor_head, -math.log(k))
        anchor_tail = torch.where(real_rows, anchor_tail, 0.0)
    outputs = npo_topk_tail_kl(
        student_logits.squeeze(0),
        ids.squeeze(0),
        log_mu.squeeze(0),
        complete.squeeze(0),
        sampled_ids=sampled_ids.squeeze(0),
        return_head_tail=capture,
        anchor_head_log_probs=anchor_head.squeeze(0) if anchor_head is not None else None,
        anchor_tail_log_prob=anchor_tail.squeeze(0) if anchor_tail is not None else None,
    )
    if capture:
        # Sufficient statistics of the anchor for this rollout. The sampled log-probability and
        # the KL stay in FP64 and share the training hook's normalizer; head and tail are FP32.
        return {
            "npo_ref_log_probs": outputs["npo_log_probs"].detach().unsqueeze(0),
            "npo_ref_kl": outputs["npo_kl"].detach().unsqueeze(0),
            "npo_ref_head_log_probs": outputs["npo_head_log_probs"].detach().unsqueeze(0),
            "npo_ref_tail_log_prob": outputs["npo_tail_log_prob"].detach().unsqueeze(0),
        }
    return {name: value.unsqueeze(0) for name, value in outputs.items()}


def npo_ppo_loss(
    config: ActorConfig,
    model_output=None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """FSDP logits hook followed by the NPO loss."""
    if student_logits is not None:
        if data_format != "thd":
            raise NotImplementedError("npo currently requires the thd logits layout.")
        return npo_logits_processor(student_logits, data, config)
    if _capturing_anchor(data):
        # The logits hook is needed during inference, but advantages and the
        # loss are not: this pass precedes all optimizer updates.
        return model_output["npo_ref_kl"].values().new_zeros(()), {}
    if "npo_kl" not in model_output or "npo_log_probs" not in model_output:
        raise RuntimeError("npo logits hook did not run; use the v1 FSDP trainer with fused kernels disabled.")
    # Share the exact same row normalizer and precision as the KL head/tail.
    # Independent BF16 sampled logprobs can otherwise accumulate a large bias
    # in a long trajectory even when the head KL itself was computed accurately.
    model_output = {**model_output, "log_probs": model_output["npo_log_probs"]}
    return ppo_loss(config, model_output, data, dp_group)
