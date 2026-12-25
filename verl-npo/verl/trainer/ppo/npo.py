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
"""NPO trajectory residual with sampler top-k + one aggregate tail KL.

This retains the squared residual, not the practical NPO weight approximation.
The KL is exact on the recorded partition; it is full-vocabulary KL only when
that partition retains all positive sampler categories individually.
"""

import math

import torch
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from verl.trainer.distillation.tail_kl import compute_logspace_topk_tail_kl
from verl.utils import tensordict_utils as tu
from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor
from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss


def validate_npo_anchor_model(module: torch.nn.Module) -> None:
    """Reject dropout that would change the policy between eval and train forwards."""
    for path, child in module.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            raise ValueError(f"NPO trainer anchor requires zero dropout: {path}.p={child.p}.")
        # HF attention commonly applies functional dropout using this numeric
        # attribute, rather than a registered nn.Dropout child.
        for name, value in vars(child).items():
            if "dropout" in name and isinstance(value, float | int) and value != 0:
                raise ValueError(f"NPO trainer anchor requires zero dropout: {path}.{name}={value}.")


def _capture_prefix(data: TensorDict, config: ActorConfig) -> str | None:
    """Validate frozen-statistics inference and identify its output namespace."""
    anchor = tu.get_non_tensor_data(data=data, key="npo_capture_anchor", default=False)
    reference = tu.get_non_tensor_data(data=data, key="npo_capture_reference", default=False)
    if anchor and reference:
        raise RuntimeError("NPO local-anchor and reference capture must use separate forwards.")
    if anchor:
        if config.policy_loss.npo_anchor != "trainer" or torch.is_grad_enabled():
            raise RuntimeError("NPO anchor capture requires trainer-anchor mode and a no-grad forward.")
        return "npo_anchor"
    if reference:
        if config.policy_loss.npo_anchor_mix >= 1 or torch.is_grad_enabled():
            raise RuntimeError("NPO reference capture requires npo_anchor_mix < 1 and a no-grad forward.")
        return "npo_ref"
    return None


def _kl_chunk(
    logits,
    ids,
    sampler_log_probs,
    sampler_tail,
    sampled_ids,
    anchor_head=None,
    anchor_tail=None,
    ref_head=None,
    ref_tail=None,
    rb_mode: str = "none",
    alpha: float = 1.0,
):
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
            has_tail = False
        else:
            work.scatter_(-1, ids, float("-inf"))
            log_tail = work.logsumexp(-1).double() - log_z
            student_tail = log_tail.double().exp()
            has_tail = True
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
            has_tail = False
        else:
            tail_logits = work.scatter(-1, ids, float("-inf"))
            log_tail = tail_logits.logsumexp(-1).double() - log_z
            student_tail = log_tail.double().exp()
            has_tail = True
    kl = compute_logspace_topk_tail_kl(head, log_tail, sampler_log_probs, sampler_tail)
    if rb_mode == "none":
        return kl, student_tail, sampled_log_probs, head, log_tail

    def _partition_var(w_head, w_tail, target_head, target_tail):
        pos_h = w_head > 0
        dh = torch.where(pos_h, head - target_head.detach().double(), 0.0)
        pos_t = w_tail > 0
        dt = torch.where(pos_t, log_tail - target_tail.detach().double(), 0.0)
        mean_d = (w_head * dh).sum(-1) + w_tail * dt
        ch = torch.where(pos_h, dh - mean_d.unsqueeze(-1), 0.0)
        ct = torch.where(pos_t, dt - mean_d, 0.0)
        return (w_head * ch.square()).sum(-1) + w_tail * ct.square()

    log_p = sampler_log_probs.detach().double()
    p = log_p.exp()
    tail = sampler_tail.detach().double()

    if rb_mode in ("token_rb", "token_rb_he", "token_rb_soft_he", "token_rb_ada"):
        rb_reg = _partition_var(p, tail, anchor_head, anchor_tail)
    elif rb_mode in ("token_rb_pi0_fisher", "token_rb_combo"):
        # Clean local-anchor Fisher curvature: Var_{pi_0}(log(pi / pi_0)) on the top-k + tail partition.
        anc_h_p = anchor_head.detach().double().exp()
        anc_t_p = anchor_tail.detach().double().exp() if has_tail else torch.zeros_like(log_z)
        anc_norm = (anc_h_p.sum(-1) + anc_t_p).clamp_min(1e-12)
        anc_h_p = anc_h_p / anc_norm.unsqueeze(-1)
        anc_t_p = anc_t_p / anc_norm
        rb_reg = _partition_var(anc_h_p, anc_t_p, anchor_head, anchor_tail)
    elif rb_mode == "token_rb_fisher":
        # alpha * Var_mu(log(pi/pi_0)) + (1 - alpha) * Var_{pi_ref}(log(pi/pi_ref))
        var_mu = _partition_var(p, tail, anchor_head, anchor_tail)
        ref_p_head = ref_head.detach().double().exp()
        ref_p_tail = ref_tail.detach().double().exp() if has_tail else torch.zeros_like(log_z)
        ref_norm = (ref_p_head.sum(-1) + ref_p_tail).clamp_min(1e-12)
        ref_p_head = ref_p_head / ref_norm.unsqueeze(-1)
        ref_p_tail = ref_p_tail / ref_norm
        var_ref = _partition_var(ref_p_head, ref_p_tail, ref_head, ref_tail)
        rb_reg = alpha * var_mu + (1.0 - alpha) * var_ref
    elif rb_mode == "token_rb_rkl":
        # 2 * D_KL(pi_theta || pi_anchor) on the shared head+tail partition so dividing by 2 gives the KL.
        pi_head = head.exp()
        rkl_head = (pi_head * (head - anchor_head.detach().double())).sum(-1)
        if has_tail:
            rkl_tail = student_tail * (log_tail - anchor_tail.detach().double())
        else:
            rkl_tail = torch.zeros_like(log_z)
        rb_reg = 2.0 * (rkl_head + rkl_tail)
    elif rb_mode == "token_rb_fkl":
        # Mode-covering Forward KL (arXiv:2509.07430): 2 * D_KL(pi_anchor || pi_theta) on the partition.
        anc_h_lp = anchor_head.detach().double()
        anc_h_p = anc_h_lp.exp()
        fkl_head = (anc_h_p * (anc_h_lp - head)).sum(-1)
        if has_tail:
            anc_t_lp = anchor_tail.detach().double()
            anc_t_p = anc_t_lp.exp()
            fkl_tail = anc_t_p * (anc_t_lp - log_tail)
        else:
            fkl_tail = torch.zeros_like(log_z)
        rb_reg = 2.0 * (fkl_head + fkl_tail)
    elif rb_mode == "token_rb_js":
        # Jensen-Shannon divergence (arXiv:2509.07430): 4 * JS(pi_theta || pi_anchor) so 2nd-order matches Var/2.
        anc_h_lp = anchor_head.detach().double()
        pi_h = head.exp()
        anc_h_p = anc_h_lp.exp()
        log_m_h = torch.logaddexp(head, anc_h_lp) - math.log(2.0)
        js_h = 0.5 * (pi_h * (head - log_m_h) + anc_h_p * (anc_h_lp - log_m_h)).sum(-1)
        if has_tail:
            anc_t_lp = anchor_tail.detach().double()
            anc_t_p = anc_t_lp.exp()
            log_m_t = torch.logaddexp(log_tail, anc_t_lp) - math.log(2.0)
            js_t = 0.5 * (student_tail * (log_tail - log_m_t) + anc_t_p * (anc_t_lp - log_m_t))
        else:
            js_t = torch.zeros_like(log_z)
        rb_reg = 4.0 * (js_h + js_t)
    elif rb_mode == "token_rb_chi2":
        # Chi-square f-divergence (arXiv:2605.06977): sum_v pi_0,v * (pi_v / pi_0,v - 1)^2 = sum_v pi_v^2 / pi_0,v - 1.
        # Clamp log-ratio at 10 for numerical safety during extreme steps.
        anc_h_lp = anchor_head.detach().double()
        anc_h_p = anc_h_lp.exp()
        ratio_h = (head - anc_h_lp).clamp(max=10.0).exp()
        chi2_h = (anc_h_p * (ratio_h - 1.0).square()).sum(-1)
        if has_tail:
            anc_t_lp = anchor_tail.detach().double()
            anc_t_p = anc_t_lp.exp()
            ratio_t = (log_tail - anc_t_lp).clamp(max=10.0).exp()
            chi2_t = anc_t_p * (ratio_t - 1.0).square()
        else:
            chi2_t = torch.zeros_like(log_z)
        rb_reg = chi2_h + chi2_t
    elif rb_mode == "token_probl2":
        # Probability-space L2 Bregman divergence (GBMPO): sum_v (pi_v - pi_0,v)^2 on the partition.
        pi_head = head.exp()
        anc_head_p = anchor_head.detach().double().exp()
        l2_head = (pi_head - anc_head_p).square().sum(-1)
        if has_tail:
            anc_tail_p = anchor_tail.detach().double().exp()
            l2_tail = (student_tail - anc_tail_p).square()
        else:
            l2_tail = torch.zeros_like(log_z)
        rb_reg = l2_head + l2_tail
    else:
        raise ValueError(f"Unknown rb_mode: {rb_mode!r}")

    return kl, student_tail, sampled_log_probs, rb_reg


def npo_topk_tail_kl(
    logits: torch.Tensor,
    sampler_ids: torch.Tensor,
    sampler_log_probs: torch.Tensor,
    support_complete: torch.Tensor | None = None,
    chunk_size: int = 256,
    sampled_ids: torch.Tensor | None = None,
    return_head_tail: bool = False,
    anchor_head_log_probs: torch.Tensor | None = None,
    anchor_tail_log_prob: torch.Tensor | None = None,
    ref_head_log_probs: torch.Tensor | None = None,
    ref_tail_log_prob: torch.Tensor | None = None,
    rb_mode: str = "none",
    alpha: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute per-token KL and diagnostics from full logits and frozen sampler heads.

    ``logits`` is (N, V), and the head tensors are (N, K). A coverage receipt can
    establish that the sampler has no tail even when K < V. This does NOT restrict
    or renormalize the current policy to the sampler's support.

    Recorded FP32 probabilities may sum slightly above one. Complete heads, and
    incomplete heads exceeding one only within the provider's 1e-5 tolerance, are
    normalized in FP64. Return that log normalizer so the sampled sampler logprob
    receives the SAME correction inside NPO. Larger discrepancies fail explicitly.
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

    if rb_mode == "none" and anchor_head_log_probs is not None and anchor_tail_log_prob is not None:
        rb_mode = "token_rb"
    compute_rb = rb_mode != "none"
    if compute_rb:
        if anchor_head_log_probs is None or anchor_tail_log_prob is None:
            raise ValueError(f"rb_mode={rb_mode!r} requires anchor_head_log_probs and anchor_tail_log_prob.")
        if anchor_head_log_probs.shape != (n, k) or anchor_tail_log_prob.shape != (n,):
            raise ValueError("NPO RB anchor head/tail shapes do not match sampler partition.")
        if rb_mode == "token_rb_fisher":
            if ref_head_log_probs is None or ref_tail_log_prob is None:
                raise ValueError("token_rb_fisher requires ref_head_log_probs and ref_tail_log_prob.")
            if ref_head_log_probs.shape != (n, k) or ref_tail_log_prob.shape != (n,):
                raise ValueError("NPO RB ref head/tail shapes do not match sampler partition.")

    kls, tails, sampled, heads, log_tails, rb_vars = [], [], [], [], [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        if compute_rb:
            r_head = ref_head_log_probs[start:end] if ref_head_log_probs is not None else None
            r_tail = ref_tail_log_prob[start:end] if ref_tail_log_prob is not None else None
            args = (
                logits[start:end],
                ids[start:end],
                log_mu[start:end],
                mu_tail[start:end],
                sampled_ids[start:end],
                anchor_head_log_probs[start:end],
                anchor_tail_log_prob[start:end],
                r_head,
                r_tail,
                rb_mode,
                alpha,
            )
            if torch.is_grad_enabled() and logits.requires_grad:
                kl, tail, log_prob, rb_var = checkpoint(_kl_chunk, *args, use_reentrant=False)
            else:
                kl, tail, log_prob, rb_var = _kl_chunk(*args)
            rb_vars.append(rb_var)
        else:
            args = (logits[start:end], ids[start:end], log_mu[start:end], mu_tail[start:end], sampled_ids[start:end])
            # Recompute the large vocabulary intermediates in backward, rather than
            # retaining a full softmax and masked tail for every chunk in the batch.
            if torch.is_grad_enabled() and logits.requires_grad:
                kl, tail, log_prob, head, log_tail = checkpoint(_kl_chunk, *args, use_reentrant=False)
            else:
                kl, tail, log_prob, head, log_tail = _kl_chunk(*args)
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
        # Coarse sampler entropy H(mu) over the top-k head + 1 tail bucket for token_rb_he gating.
        p_head = log_mu.exp()
        ent_head = -(torch.where(p_head > 0, p_head * log_mu, 0.0)).sum(-1)
        ent_tail = -torch.where(mu_tail > 0, mu_tail * mu_tail.clamp_min(1e-30).log(), 0.0)
        result["npo_sampler_entropy"] = (ent_head + ent_tail).detach()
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
    prefix = _capture_prefix(data, config)
    scope = config.policy_loss.get("npo_scope", "sequence")
    rb_scopes = (
        "token_rb",
        "token_rb_fisher",
        "token_rb_rkl",
        "token_rb_fkl",
        "token_rb_js",
        "token_rb_chi2",
        "token_rb_he",
        "token_rb_soft_he",
        "token_rb_ada",
        "token_rb_pi0_fisher",
        "token_rb_combo",
        "token_probl2",
    )
    is_rb = scope in rb_scopes
    alpha = config.policy_loss.get("npo_anchor_mix", 1.0)

    anchor_head = None
    anchor_tail = None
    ref_head = None
    ref_tail = None
    if is_rb and prefix is None:
        pure_ref_single_anchor = alpha == 0.0 and scope == "token_rb"
        if pure_ref_single_anchor:
            if "npo_ref_head_log_probs" not in data or "npo_ref_tail_log_prob" not in data:
                raise RuntimeError(f"{scope} with npo_anchor_mix == 0 requires frozen ref head/tail log probs.")
            anchor_head = data["npo_ref_head_log_probs"].values().unsqueeze(0).double()
            anchor_tail = data["npo_ref_tail_log_prob"].values().unsqueeze(0).double()
        else:
            if "npo_anchor_head_log_probs" not in data or "npo_anchor_tail_log_prob" not in data:
                raise RuntimeError(f"{scope} requires frozen npo_anchor_head_log_probs and npo_anchor_tail_log_prob.")
            anchor_head = data["npo_anchor_head_log_probs"].values().unsqueeze(0)
            anchor_tail = data["npo_anchor_tail_log_prob"].values().unsqueeze(0)
            if alpha < 1:
                if "npo_ref_head_log_probs" not in data or "npo_ref_tail_log_prob" not in data:
                    raise RuntimeError(f"{scope} with npo_anchor_mix < 1 requires frozen ref head/tail log probs.")
                ref_head = data["npo_ref_head_log_probs"].values().unsqueeze(0)
                ref_tail = data["npo_ref_tail_log_prob"].values().unsqueeze(0)
                if scope != "token_rb_fisher":
                    # Combine dual anchors in log-space: alpha * log pi_0 + (1 - alpha) * log pi_ref.
                    anchor_head = alpha * anchor_head.double() + (1.0 - alpha) * ref_head.double()
                    anchor_tail = alpha * anchor_tail.double() + (1.0 - alpha) * ref_tail.double()
                    ref_head = None
                    ref_tail = None

    if get_ulysses_sequence_parallel_world_size() > 1:
        ids = slice_input_tensor(ids, dim=1)
        log_mu = slice_input_tensor(log_mu, dim=1)
        complete = slice_input_tensor(complete, dim=1)
        real_rows = slice_input_tensor(real_rows, dim=1)
        sampled_ids = slice_input_tensor(sampled_ids, dim=1)
        if anchor_head is not None:
            anchor_head = slice_input_tensor(anchor_head, dim=1)
            anchor_tail = slice_input_tensor(anchor_tail, dim=1)
        if ref_head is not None:
            ref_head = slice_input_tensor(ref_head, dim=1)
            ref_tail = slice_input_tensor(ref_tail, dim=1)
    # Ulysses pads with zeros; repeated ID 0 and logprob 0 are not a distribution.
    # Replace only those dummy rows. The engine removes them after its SP gather.
    k = ids.shape[-1]
    ids = torch.where(real_rows.unsqueeze(-1), ids, torch.arange(k, device=ids.device, dtype=ids.dtype))
    log_mu = torch.where(real_rows.unsqueeze(-1), log_mu, -math.log(k))
    complete = complete | ~real_rows
    if anchor_head is not None:
        anchor_head = torch.where(real_rows.unsqueeze(-1), anchor_head, -math.log(k))
        anchor_tail = torch.where(real_rows, anchor_tail, 0.0)
    if ref_head is not None:
        ref_head = torch.where(real_rows.unsqueeze(-1), ref_head, -math.log(k))
        ref_tail = torch.where(real_rows, ref_tail, 0.0)
    outputs = npo_topk_tail_kl(
        student_logits.squeeze(0),
        ids.squeeze(0),
        log_mu.squeeze(0),
        complete.squeeze(0),
        chunk_size=config.policy_loss.npo_kl_chunk_size,
        sampled_ids=sampled_ids.squeeze(0),
        return_head_tail=(is_rb and prefix is not None),
        anchor_head_log_probs=anchor_head.squeeze(0) if anchor_head is not None else None,
        anchor_tail_log_prob=anchor_tail.squeeze(0) if anchor_tail is not None else None,
        ref_head_log_probs=ref_head.squeeze(0) if ref_head is not None else None,
        ref_tail_log_prob=ref_tail.squeeze(0) if ref_tail is not None else None,
        rb_mode=scope if (is_rb and prefix is None) else "none",
        alpha=alpha,
    )
    if prefix is not None:
        # Sufficient statistics for the KL-difference form of R01/R02. Retain FP64;
        # sampled probabilities must share exactly the training hook's normalizer.
        captured = {
            f"{prefix}_log_probs": outputs["npo_log_probs"].detach().unsqueeze(0),
            f"{prefix}_kl": outputs["npo_kl"].detach().unsqueeze(0),
        }
        if is_rb:
            captured[f"{prefix}_head_log_probs"] = outputs["npo_head_log_probs"].detach().unsqueeze(0)
            captured[f"{prefix}_tail_log_prob"] = outputs["npo_tail_log_prob"].detach().unsqueeze(0)
        return captured
    return {name: value.unsqueeze(0) for name, value in outputs.items()}


def npo_ppo_loss(
    config: ActorConfig,
    model_output=None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """FSDP logits hook followed by the NPO response-level loss."""
    if student_logits is not None:
        if data_format != "thd":
            raise NotImplementedError("npo currently requires the thd logits layout.")
        return npo_logits_processor(student_logits, data, config)
    prefix = _capture_prefix(data, config)
    if prefix is not None:
        # The logits hook is needed during inference, but advantages and the
        # residual loss are not: this pass precedes all optimizer updates.
        return model_output[f"{prefix}_kl"].values().new_zeros(()), {}
    if "npo_kl" not in model_output or "npo_log_probs" not in model_output:
        raise RuntimeError("npo logits hook did not run; use the v1 FSDP trainer with fused kernels disabled.")
    # Share the exact same row normalizer and precision as the KL head/tail.
    # Independent BF16 sampled logprobs can otherwise accumulate a large bias
    # in a long trajectory even when the head KL itself was computed accurately.
    model_output = {**model_output, "log_probs": model_output["npo_log_probs"]}
    return ppo_loss(config, model_output, data, dp_group)
