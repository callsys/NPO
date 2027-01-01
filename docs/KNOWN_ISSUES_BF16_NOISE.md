# Known Numerical Issue: BF16 Quantization Noise Floor for NPO at Small `‖θ − φ‖`

> **Status:** Documented / Reproducible across frameworks (verified on `miles`, `OpenRLHF`, and real `Qwen2.5-1.5B-Instruct` weights)
> **Date:** 2027-01-01
> **Affected setups:** Any trainer using **BF16 forward parameters** (e.g., FSDP2 `MixedPrecisionPolicy(param_dtype=torch.bfloat16)`, DeepSpeed BF16) when the effective distance between the policy `θ` and Nesterov anchor `φ = α·θ + (1 − α)·m` is much smaller than the BF16 unit in the last place (`ULP ≈ 1.56 × 10⁻⁴` at typical weight scale `|w| ≈ 0.02`).

---

## 1. Symptom

When running NPO (`β = 0.99, α = 0.90`) on `Qwen2.5-1.5B-Instruct` + GSM8K with **1 optimizer step per rollout batch**, **`lr = 1e-6`**, **`weight_decay = 0.017`**, and **FSDP2 BF16 forward** (`keep_fp32_master=True`), NPO exhibits two counter-intuitive regressions relative to TIS-SC:

1. **General-text PPL rises faster than TIS-SC** (opposite of NPO's expected regularization effect):
   - **miles 40GB** (`lukos` NPO vs `lukor` TIS-SC, 9-domain `callsys/npo-general-ppl`, 311,976 tokens, base PPL `9.139386`):
     - Step 30: NPO `9.146772` (`ΔNLL +0.000808`) vs TIS-SC `9.141045` (`ΔNLL +0.000182`, **4.45× worse**)
     - Step 150: NPO `9.148168` (GSM8K `68.80%`) vs TIS-SC `9.147192` (GSM8K `72.29%`)
     - NPO PPL is higher than TIS-SC at **every single checkpoint from step 10 to step 150**, while GSM8K accuracy trails by 3–5 percentage points and `grad_norm` is persistently higher (`0.403` vs `0.353`).
   - **OpenRLHF 40GB** (`lukoo` NPO vs `lukrn` TIS-SC, same `lr = 1e-6`, DeepSpeed BF16):
     - Step 30: NPO `9.148605` vs TIS-SC `9.146317`
     - Step 70: NPO `9.170337` vs TIS-SC `9.150234`
2. **Diagnostic fingerprint in training logs (`train/npo_var`)**:
   - Step 1 (`φ₀ = θ₀`): `npo_var = 3.855e-16`, `npo_log_ratio_abs = 0.0` (exact match).
   - Step 2 (after **a single** `lr = 1e-6` AdamW step): `npo_var` jumps instantaneously to **`6.183e-4`** (`npo_log_ratio_abs = 7.669e-3`), exceeding `2 · KL(μ ‖ π) = 4.776e-4`.
   - Steps 2 → 200: `npo_var` stays completely flat at **`6.1e-4 – 7.0e-4`** instead of growing smoothly as `‖θ_t − φ_t‖²`.

---

## 2. Root Cause: Finite Difference on a Coarse BF16 Grid

This is **not** an algorithm formula bug or a framework porting bug (per-token losses and gradients match the reference `verl` implementation to `0` relative error in FP64/FP32/BF16, and `tie_word_embeddings=True` remains tied under FSDP2).

The root cause is **trainer-side BF16 weight quantization** during the two forward passes (`anchor` vs `policy`):

```text
Policy forward weights :  W_π = bf16(θ_t)
Anchor forward weights :  W_φ = bf16(α·θ_t + (1 − α)·m_t)
```

Even when `θ_t` (FSDP2 FP32 master weights) and `m_t` (CPU FP32 slow average) are maintained in full FP32:

1. For `Qwen2.5-1.5B-Instruct`, typical weight magnitude is `|w| ≈ 0.02`, where **1 BF16 ULP ≈ `1.56 × 10⁻⁴`**.
2. Direct measurement of saved checkpoints (`miles` NPO `v1 → v3`, 20 updates at `lr = 1e-6`) shows total L2 weight drift `‖θ₂₀ − θ₀‖₂ = 0.082056` across 1.777B parameters, i.e., **`RMS(Δθ) = 1.95 × 10⁻⁶`**. With `α = 0.90`, the true anchor offset is **`‖θ − φ‖_RMS ≈ 10⁻⁷ – 10⁻⁶`** — **2 to 3 orders of magnitude smaller than 1 BF16 ULP**.
3. Quantizing two nearly identical FP32 tensors separately to BF16 turns `bf16(θ) − bf16(φ)` into a sparse impulse noise generator:
   - **~99.2% of parameters** stay inside the same BF16 rounding bucket (`bf16(θ) == bf16(φ)` → zero anchor restoring force).
   - **~0.8% of parameters** (~14.7M weights) happen to straddle a BF16 rounding midpoint and jump by `±1 ULP` (`±1.56 × 10⁻⁴`), amplifying their difference by **~150×–1500×** in a direction nearly orthogonal to the true `θ − φ`.
4. **Asymmetric impact of `Var/2` gradient**:
   - The task gradient `-A · h` is zero on all zero-std prompt groups (~55–65% of GSM8K samples).
   - The variance penalty `Var_μ[log π − log φ] / 2` backpropagates on **100% of active tokens**. When `log π − log φ` is dominated by BF16 quantization error, `Var/2` injects a massive, nearly random noise gradient on every token, pushing weights off-direction (`cos(ΔW_NPO, ΔW_TIS) = +0.246` at step 20 despite smaller total norm `0.082` vs `0.095`), slowing task learning and degrading general-text PPL.

### Direct Reproduction on Real `Qwen2.5-1.5B-Instruct` Weights

Loading the exact base `model.safetensors` from `lukos`, applying one synthetic AdamW step of `±1e-6` (`α = 0.90, β = 0.99`, so `|θ₁ − φ₁| ≈ 10⁻⁷`), and comparing FP32 vs BF16 forward passes:

| Metric (`Qwen2.5-1.5B-Instruct`, 1 step at `lr = 1e-6`) | FP32 forward (true NPO) | BF16 forward (FSDP2 default) | Ratio / Effect |
|---|---:|---:|---|
| Parameters where `bf16(θ₁) ≠ bf16(φ₁)` | — | `0.8265%` (`14.69M`) | Sparse `±1 ULP` flips |
| `Var_μ[log π − log φ]` | `6.707 × 10⁻⁷` | **`4.342 × 10⁻³`** | **6,474× inflation** |
| `‖∇_logits (Var / 2)‖` | `3.172 × 10⁻⁵` | **`3.516 × 10⁻³`** | **110.8× noise gradient** |
| `cos(∇_BF16, ∇_FP32)` | `+1.0000` | **`+0.1335`** | **~87% orthogonal noise** |
| Identical weights (`θ₁` vs `θ₁`) max logit diff | `0.0` | `0.0` | Rules out non-determinism |

---

## 3. Why Earlier `verl` Paper Experiments Did Not Expose This

`verl` also uses BF16 forward by default (`mp_param_dtype="bf16"`), and also updates `m` and `φ` after every optimizer step (`npo_ema_update_every=1`). However, three key differences in the paper's `verl` runs kept `‖θ − φ‖` well above the BF16 noise floor:

1. **Multi-minibatch updates per frozen anchor capture (most critical)**:
   In `verl` (`docs/EXPERIMENTS.md`), the anchor `φ` is captured **once per rollout cycle** before the minibatch loop, while the policy executes **16 to 32 consecutive optimizer steps** (`WEIGHT_SYNC_EVERY_UPDATES = 32` in 35B runs, `16` in `agentic_2b`, `4` in `verl_upstream_dapo_aime_35b`) against that same frozen anchor. Even within a single cycle, `θ` moves `16–32 × lr` away from the captured `φ`, so `‖θ − φ‖` is **16×–32× larger** (and true `Var` is **256×–1000× larger**) than in a 1-step-per-rollout loop (`miles` / `OpenRLHF` GSM8K).
   - Indeed, in `verl` logs (`lr = 2e-6`), `npo/behavior_log_ratio_var` rapidly climbs to `0.0336` (~50× above the `6e-4` BF16 floor).
2. **Higher learning rate & longer horizon**:
   The `verl` paper runs used `lr = 2e-6` (35B, 1600–3200 updates) or `lr = 5e-6` (`ablation_2b`, 1600 updates, with `ref.fsdp_config.model_dtype=fp32`), whereas the GSM8K benchmark used `lr = 1e-6` for only 200 single-minibatch steps.
3. **Regime sensitivity**:
   Under strong off-policy / FP4 rollout mismatch in the paper, TIS-SC collapsed completely (`0%` accuracy, `ΔNLL +0.05` to `+0.23`), completely dwarfing small `10⁻³` PPL effects. On mild on-policy/near-on-policy GSM8K (`ΔPPL ~ 0.001–0.01`), TIS-SC stays stable and the BF16 noise floor immediately shows up as a PPL inversion.

> **Note on anchor update frequency:** Updating the anchor every step is **not** wrong by itself — what matters is the **effective distance `‖θ − φ‖` during the policy forward**:
> - In 1-step-per-rollout loops (`num_minibatches_per_capture = 1`), `‖θ − φ‖` is strictly `|(1 − α)(θ − m)|`, which is tiny when `lr = 1e-6` and `α = 0.90`.
> - In multi-minibatch loops (`K` optimizer steps per anchor capture, as in `verl`), step `k` sees `θ_{t+k} − φ_t`, which naturally separates `θ` and `φ` by `k · lr` on top of `(1 − α)(θ_t − m_t)`.

---

## 4. How to Avoid & Fix

### Immediate Mitigations (Configuration Level)
1. **Quick 10-step log check before scaling up:**
   Inspect `train/npo_var` over steps 1–20.
   - **Healthy:** Step 1 is `0`, step 2 is small, and `npo_var` grows smoothly over the first 20–50 steps.
   - **Red flag (BF16 floor hit):** Step 1 is `0`, step 2 jumps straight to `~5e-4 – 1e-3`, and `npo_var` stays flat thereafter (especially if `npo_var > 2 · npo_kl`).
2. **Increase `‖θ − φ‖` above the BF16 ULP:**
   - Use multiple optimizer steps per anchor capture (as in `verl`'s minibatch loop), **or**
   - Lower `npo_alpha` (e.g., `0.50` or `0.0` pure EMA increases `‖θ − φ‖` by 5×–10× and true `Var` by 25×–100×), **or**
   - Use a larger `lr` when appropriate.
3. **Use FP32 trainer forward (`param_dtype = torch.float32`)** for small models (≤ 7B) or whenever `lr ≤ 2e-6` with 1 step per rollout. FP32 ULP (`~2.4 × 10⁻⁹`) eliminates the quantization floor completely.

### Long-Term Infrastructure Fix (Zero-Floor BF16)
1. **Startup guardrail:** Emit a warning in `validate_npo_args` when `param_dtype == bfloat16` and `lr * (1 - npo_alpha) < 1e-6` (with single-step-per-capture loops).
2. **Shared-Base + Delta forward (for large models that require BF16 Tensor Cores):**
   Instead of casting `θ` and `φ` independently to BF16, share a single quantized base `W_base = bf16(φ)` and compute the policy forward as:
   ```text
   y_φ = x @ W_base
   y_π = x @ W_base + x @ bf16(θ − φ)   (accumulated in FP32)
   ```
   Because BF16 has the same 8-bit exponent range as FP32, `bf16(θ − φ)` preserves 7 bits of relative precision on `ΔW ≈ 10⁻⁷` with zero midpoint-flip artifacts, while `W_base` cancels bit-for-bit in `log π − log φ`.
   *(Note: stochastic rounding does **not** fix this because `Var/2` is quadratic in `log π − log φ`, so zero-mean rounding noise still adds a large positive variance bias.)*
