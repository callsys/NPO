# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import math
from dataclasses import is_dataclass
from typing import Any, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf

__all__ = ["omega_conf_to_dataclass", "validate_config"]


def omega_conf_to_dataclass(config: DictConfig | dict, dataclass_type: Optional[type[Any]] = None) -> Any:
    """
    Convert an OmegaConf DictConfig to a dataclass.

    Args:
        config: The OmegaConf DictConfig or dict to convert.
        dataclass_type: The dataclass type to convert to. When dataclass_type is None,
            the DictConfig must contain _target_ to be instantiated via hydra.instantiate API.

    Returns:
        The dataclass instance.
    """
    # Got an empty config
    if not config:
        return dataclass_type if dataclass_type is None else dataclass_type()
    # Got an object
    if not isinstance(config, DictConfig | ListConfig | dict | list):
        return config

    if dataclass_type is None:
        assert "_target_" in config, (
            "When dataclass_type is not provided, config must contain _target_. "
            "See trainer/config/ppo_trainer.yaml algorithm section for an example. "
            f"Got config: {config}"
        )
        from hydra.utils import instantiate

        return instantiate(config, _convert_="partial")

    if not is_dataclass(dataclass_type):
        raise ValueError(f"{dataclass_type} must be a dataclass")
    cfg = OmegaConf.create(config)  # in case it's a dict
    # pop _target_ to avoid hydra instantiate error, as most dataclass do not have _target_
    # Updated (vermouth1992) We add _target_ to BaseConfig so that it is compatible.
    # Otherwise, this code path can't support recursive instantiation.
    # if "_target_" in cfg:
    #     cfg.pop("_target_")
    cfg_from_dataclass = OmegaConf.structured(dataclass_type)
    # let cfg override the existing vals in `cfg_from_dataclass`
    cfg_merged = OmegaConf.merge(cfg_from_dataclass, cfg)
    # now convert to `dataclass_type`
    config_object = OmegaConf.to_object(cfg_merged)
    return config_object


def update_dict_with_config(dictionary: dict, config: DictConfig):
    for key in dictionary:
        if hasattr(config, key):
            dictionary[key] = getattr(config, key)


def _validate_router_replay_config(actor_config: Any, rollout_correction: Any) -> None:
    engine_config = getattr(actor_config, "engine", None)
    router_replay = getattr(engine_config, "router_replay", None)
    if (
        getattr(router_replay, "mode", "disabled") == "R2"
        and rollout_correction
        and rollout_correction.get("bypass_mode", False)
    ):
        raise ValueError(
            "router_replay.mode='R2' requires algorithm.rollout_correction.bypass_mode=False: "
            "R2 records routes while recomputing actor old_log_probs, but bypass mode skips that forward."
        )


def _validate_score_centering_config(config: DictConfig) -> None:
    algorithm_rc = config.algorithm.get("rollout_correction") or {}
    actor_rc = config.actor_rollout_ref.actor.policy_loss.get("rollout_correction") or {}
    if not (algorithm_rc.get("score_centering", False) or actor_rc.get("score_centering", False)):
        return
    if not (algorithm_rc.get("score_centering", False) and actor_rc.get("score_centering", False)):
        raise ValueError(
            "score centering must be enabled on both algorithm.rollout_correction and "
            "actor_rollout_ref.actor.policy_loss.rollout_correction."
        )
    from verl.trainer.config.algorithm import RolloutCorrectionConfig

    # the actor-side mirror is a plain mapping, so run the dataclass checks on it here
    RolloutCorrectionConfig(**actor_rc)
    for key in ("bypass_mode", "loss_type", "rollout_is", "rollout_is_threshold"):
        if actor_rc.get(key) != algorithm_rc.get(key):
            raise ValueError(
                f"score centering requires actor_rollout_ref.actor.policy_loss.rollout_correction.{key} to match "
                f"algorithm.rollout_correction.{key}."
            )
    if not config.trainer.get("use_v1", True):
        raise ValueError("score centering requires the v1 trainer (trainer.use_v1=True).")
    if config.actor_rollout_ref.actor.get("strategy") not in ("fsdp", "fsdp2"):
        raise ValueError("score centering requires actor_rollout_ref.actor.strategy=fsdp or fsdp2.")
    if config.actor_rollout_ref.rollout.get("name") != "vllm":
        raise ValueError("score centering requires actor_rollout_ref.rollout.name=vllm.")
    if not config.actor_rollout_ref.rollout.get("topk_log_probs", 0):
        raise ValueError("score centering requires actor_rollout_ref.rollout.topk_log_probs > 0.")
    if config.actor_rollout_ref.rollout.get("temperature", 1.0) <= 0:
        raise ValueError("score centering requires stochastic training rollouts with temperature > 0.")
    if (config.get("distillation") or {}).get("enabled", False):
        raise ValueError("score centering cannot be combined with distillation.")


def _validate_bpo_npo_config(config: DictConfig) -> None:
    """Keep BPO on the real sampler distribution in both trainer implementations."""
    policy_loss = config.actor_rollout_ref.actor.policy_loss
    alpha = policy_loss.get("npo_anchor_mix", 1.0)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("policy_loss.npo_anchor_mix must be finite and in [0, 1].")
    if alpha < 1:
        if policy_loss.get("loss_mode") != "npo":
            raise ValueError("npo_anchor_mix < 1 requires loss_mode='npo'.")
        if (config.trainer.get("v1") or {}).get("trainer_mode", "sync") not in ("sync", "separate_async"):
            raise ValueError("BPO dual anchor requires trainer.v1.trainer_mode in ('sync', 'separate_async').")
        model = config.actor_rollout_ref.get("model") or {}
        if model.get("use_fused_kernels", False):
            raise ValueError("BPO dual anchor requires model.use_fused_kernels=False for full logits.")
        if (
            (model.get("lora") or {}).get("rank", 0) > 0
            or model.get("lora_rank", 0) > 0
            or model.get("lora_adapter_path") is not None
        ):
            raise ValueError("BPO dual anchor currently requires full fine-tuning with a separate frozen reference.")
        ref = config.actor_rollout_ref.get("ref") or {}
        if ref.get("strategy") not in ("fsdp", "fsdp2"):
            raise ValueError("BPO dual anchor requires a FSDP/FSDP2 reference worker.")
        if ref.get("use_fused_kernels", False):
            raise ValueError("BPO dual anchor requires ref.use_fused_kernels=False for the logits hook.")
        if (ref.get("fsdp_config") or {}).get("pad_to_length", False):
            raise ValueError("BPO dual anchor does not support reference fsdp_config.pad_to_length.")
    anchor = policy_loss.get("npo_anchor", "sampler")
    if anchor not in ("sampler", "trainer"):
        raise ValueError("policy_loss.npo_anchor must be 'sampler' or 'trainer'.")
    if anchor == "trainer":
        if policy_loss.get("loss_mode") != "npo":
            raise ValueError("npo_anchor='trainer' requires loss_mode='npo'.")
        if (config.trainer.get("v1") or {}).get("trainer_mode", "sync") not in ("sync", "separate_async"):
            raise ValueError("BPO trainer anchor requires trainer.v1.trainer_mode in ('sync', 'separate_async').")
    scope = policy_loss.get("npo_scope", "sequence")
    valid_scopes = (
        "sequence",
        "token",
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
        "pmd_mean",
        "rebel",
        "tb_vargrad",
        "klpo",
        "dro_ref",
    )
    if scope not in valid_scopes:
        raise ValueError(f"policy_loss.npo_scope must be one of {valid_scopes}.")
    if scope in (
        "token",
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
    ) and (policy_loss.get("loss_mode") != "npo" or anchor != "trainer"):
        raise ValueError(f"npo_scope={scope!r} requires loss_mode='npo' and npo_anchor='trainer'.")
    if scope == "token_rb_fisher" and alpha >= 1:
        raise ValueError("npo_scope='token_rb_fisher' requires npo_anchor_mix < 1 (frozen ref).")
    if scope in ("tb_vargrad", "klpo", "dro_ref", "pmd_mean", "rebel") and policy_loss.get("loss_mode") != "npo":
        raise ValueError(f"npo_scope={scope!r} requires loss_mode='npo'.")
    algorithm_rc = config.algorithm.get("rollout_correction") or {}
    actor_rc = policy_loss.get("rollout_correction") or {}
    if not (
        policy_loss.get("loss_mode") in ("bpo", "npo")
        or algorithm_rc.get("loss_type") in ("bpo", "npo")
        or actor_rc.get("loss_type") in ("bpo", "npo")
    ):
        return
    residual = (
        any(c.get("loss_type") == "npo" for c in (algorithm_rc, actor_rc))
        or policy_loss.get("loss_mode") == "npo"
    )
    expected_type = "npo" if residual else "bpo"
    if policy_loss.get("loss_mode") not in (("npo",) if residual else ("bpo", "bypass_mode")):
        raise ValueError(f"The loss_mode must match {expected_type!r} (practical BPO also accepts 'bypass_mode').")
    from verl.trainer.config.algorithm import RolloutCorrectionConfig

    corrections = (("algorithm.rollout_correction", algorithm_rc), ("policy_loss.rollout_correction", actor_rc))
    for name, correction in corrections:
        if correction.get("loss_type") != expected_type:
            raise ValueError(f"BPO and NPO require {name}.loss_type={expected_type!r} on both algorithm and actor.")
        RolloutCorrectionConfig(**correction)
    rollout = config.actor_rollout_ref.rollout
    if not rollout.get("calculate_log_probs", False):
        raise ValueError("BPO and NPO require rollout.calculate_log_probs=True to record sampler probabilities.")
    if not rollout.get("do_sample", True) or rollout.get("temperature", 1.0) <= 0:
        raise ValueError("BPO and NPO require stochastic training rollouts with temperature > 0.")
    if rollout.get("name") == "vllm" and rollout.get("logprobs_mode") != "processed_logprobs":
        raise ValueError("BPO and NPO require vLLM rollout.logprobs_mode='processed_logprobs' for the actual sampler.")

    if residual:
        actor = config.actor_rollout_ref.actor
        if not config.trainer.get("use_v1", True) or actor.get("strategy") not in ("fsdp", "fsdp2"):
            raise ValueError("npo requires the v1 FSDP/FSDP2 trainer.")
        if rollout.get("name") != "vllm" or rollout.get("topk_log_probs", 0) <= 0:
            raise ValueError("npo requires vLLM sampler topk_log_probs > 0.")
        if actor.get("use_fused_kernels", False):
            raise ValueError("npo requires use_fused_kernels=False for the logits hook.")
        if (actor.get("fsdp_config") or {}).get("pad_to_length", False):
            raise ValueError("npo does not support fsdp_config.pad_to_length.")
        if (
            actor.get("loss_agg_mode") not in ("token-mean", "seq-mean-token-sum")
            or actor.get("loss_scale_factor") is not None
        ):
            raise ValueError("npo requires token-mean or seq-mean-token-sum without loss_scale_factor.")
        if actor.get("use_kl_loss", False) or config.algorithm.get("use_kl_in_reward", False):
            raise ValueError("npo includes KL inside its residual; disable independent KL penalties.")
        if actor.get("entropy_coeff", 0) != 0:
            raise ValueError("npo currently requires entropy_coeff=0.")
        if (config.get("distillation") or {}).get("enabled", False):
            raise ValueError("npo cannot be combined with distillation.")
        if config.algorithm.get("adv_estimator") not in ("rloo", "rloo_vectorized", "grpo"):
            raise ValueError("npo requires a response-level rloo or grpo advantage.")
        if rollout.get("n", 1) < 2:
            raise ValueError("npo group advantages require rollout.n >= 2.")


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """Validate an OmegaConf DictConfig.

    Args:
        config (DictConfig): The OmegaConf DictConfig to validate.
        use_reference_policy (bool): is ref policy needed
        use_critic (bool): is critic needed
    """
    # number of GPUs total
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

    # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
    # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options.

        Ensures that users don't set both deprecated micro_batch_size and
        the new micro_batch_size_per_gpu parameters simultaneously.

        Args:
            mbs: Deprecated micro batch size parameter value.
            mbs_per_gpu: New micro batch size per GPU parameter value.
            name (str): Configuration section name for error messages.

        Raises:
            ValueError: If both parameters are set or neither is set.
        """
        settings = {
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }

        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"

            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                    f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                )

    # Actor validation done in ActorConfig.__post_init__ and validate()
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor_config.validate(n_gpus, config.data.train_batch_size, config.actor_rollout_ref.model)
    _validate_router_replay_config(actor_config, config.algorithm.get("rollout_correction", None))
    _validate_score_centering_config(config)
    _validate_bpo_npo_config(config)
    if actor_config.loss_agg_mode == "prompt-mean":
        from verl.trainer.ppo.prompt_mean import validate_prompt_mean_config

        validate_prompt_mean_config(config)

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if use_reference_policy:
            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )

        #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if config.algorithm.get("use_kl_in_reward", False) and config.actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    # critic
    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(n_gpus, config.data.train_batch_size)

    if config.data.get("val_batch_size", None) is not None:
        print(
            "WARNING: val_batch_size is deprecated."
            + " Validation datasets are sent to inference engines as a whole batch,"
            + " which will schedule the memory themselves."
        )

    # check eval config
    if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # check LoRA rank in vLLM
    lora_config = config.actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.actor_rollout_ref.rollout.name == "vllm":
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        get_vllm_max_lora_rank(lora_rank)

    print("[validate_config] All configuration checks passed successfully!")
