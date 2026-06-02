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
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import math
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Type
import re

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    #######
    # MODIFIED: use loss_mask directly
    #######
    response_mask = compute_response_mask(data)

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    if "response_mask" in data.batch:
        return data.batch["response_mask"]
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, norm_adv_by_std_in_grpo=True):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data

def group_standardize_1d(scores: torch.Tensor,
                       index: torch.Tensor,
                       epsilon: float = 1e-6,
                       ):
    """
    GRPO-like group standardization for a 1D score tensor.

    Returns:
        standardized_scores: `(torch.Tensor)`
            shape: (bs,)
    """
    from collections import defaultdict
    if isinstance(index, torch.Tensor):
        index = index.detach().cpu().numpy()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        standardized_scores = scores.clone()
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = scores.new_tensor(0.0)
                id2std[idx] = scores.new_tensor(1.0)
            elif len(id2score[idx]) > 1:
                group_scores = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(group_scores)
                id2std[idx] = torch.std(group_scores)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            standardized_scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
    return standardized_scores


def group_standardize_1d_by_mask(
    scores: torch.Tensor,
    index: torch.Tensor,
    normalize_mask: torch.Tensor,
    epsilon: float = 1e-6,
):
    """
    GRPO-like group standardization for a selected subset of a 1D score tensor.

    Only rows with normalize_mask=True are used to compute each uid group's
    mean/std and receive standardized values. Other rows are returned as zero
    because they do not participate in the active Rgain supervision branch.
    """
    from collections import defaultdict
    if isinstance(index, torch.Tensor):
        index = index.detach().cpu().numpy()

    if scores.dim() != 1:
        raise ValueError(f"`scores` must be a 1D tensor, got shape={tuple(scores.shape)}")
    if normalize_mask.shape != scores.shape:
        raise ValueError(
            "`normalize_mask` must have the same shape as `scores`, "
            f"got mask={tuple(normalize_mask.shape)} scores={tuple(scores.shape)}"
        )

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        standardized_scores = scores.new_zeros(scores.shape)
        normalize_mask_list = normalize_mask.detach().cpu().bool().tolist()
        bsz = scores.shape[0]

        for i in range(bsz):
            if normalize_mask_list[i]:
                id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = scores.new_tensor(0.0)
                id2std[idx] = scores.new_tensor(1.0)
            elif len(id2score[idx]) > 1:
                group_scores = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(group_scores)
                id2std[idx] = torch.std(group_scores)
            else:
                raise ValueError(f"no score in prompt index: {idx}")

        for i in range(bsz):
            if normalize_mask_list[i]:
                standardized_scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)

    return standardized_scores


def compute_1D_grpo_advantage(token_level_rewards: torch.Tensor,
                                   index: torch.Tensor,
                                   epsilon: float = 1e-6,
                                   use_adv: bool = True):
    """
    adapted from `core_algos`, but return 1D advantage only.
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs,)
        Returns: `(torch.Tensor)`
            shape: (bs,)
    """
    scores = token_level_rewards.sum(dim=-1)
    from collections import defaultdict
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                if use_adv:
                    id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                if use_adv:
                    id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if use_adv:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
    return scores

@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
    ):
        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.validation_generations_logger = ValidationGenerationsLogger()

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader()

    def _validate_config(self):
        config = self.config
        if self.reward_fn and self.val_reward_fn:
            self.reward_fn.trainer = self
            self.val_reward_fn.trainer = self
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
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

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        standardize_rgain = bool(config.algorithm.standardize_rgain)
        success_weight = float(config.algorithm.memory_rgain_zscore_success_weight)
        wrong_weight = float(config.algorithm.memory_rgain_zscore_wrong_weight)
        rgain_beta = float(config.algorithm.memory_rgain_beta)

        if standardize_rgain:
            assert success_weight != 0.0 or wrong_weight != 0.0, (
                "When `algorithm.standardize_rgain=True`, "
                "at least one of `algorithm.memory_rgain_zscore_success_weight` and "
                "`algorithm.memory_rgain_zscore_wrong_weight` must be non-zero."
            )


        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, \
                "validation gen temperature should be greater than 0 when enabling do_sample"
            
        # TODO: check consistency with implementation in `init_worker`
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True

        if config.recurrent.enable:
            from recurrent.interface import RRegister
            enabled_conf = getattr(config.recurrent, config.recurrent.enable)
            if not self.async_rollout_mode:
                self.recurrent_register = RRegister.from_filename(enabled_conf.path, enabled_conf.name)
            else:
                assert config.actor_rollout_ref.rollout.chat_scheduler == "recurrent.async_utils.ChatCompletionProxy", \
                    "`chat_scheduler` must be set to `recurrent.async_utils.ChatCompletionProxy` when using async rollout in Recurrent RL"
                assert hasattr(enabled_conf, "async_path") and hasattr(enabled_conf, "async_name"), \
                    f"`async_path` and `async_name` must be set in recurrent.{config.recurrent.enable} when using async rollout"
                self.recurrent_register = RRegister.from_filename(enabled_conf.async_path, enabled_conf.async_name)

            conf = dict(enabled_conf.config) if enabled_conf.config is not None else {}
            self.recurrent_config = self.recurrent_register.config_cls(**conf)
        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        if self.config.recurrent.enable:
            self.train_dataset = self.recurrent_register.dataset_cls(
                recurrent_config=self.recurrent_config,
                data_config=self.config.data,
                data_files=self.config.data.train_files,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
        else:    
            from verl.utils.import_utils import load_extern_type
            if "custom_cls" in self.config.data and self.config.data.custom_cls.get("path", None) is not None:
                dataset_cls = load_extern_type(self.config.data.custom_cls.path, self.config.data.custom_cls.name)
                if not issubclass(dataset_cls, Dataset):
                    raise TypeError(f"The custom dataset class '{self.config.data.custom_cls.name}' from '{self.config.data.custom_cls.path}' must inherit from torch.utils.data.Dataset")
            else:
                dataset_cls = RLHFDataset
            self.train_dataset = dataset_cls(
                data_files=self.config.data.train_files,
                tokenizer=self.tokenizer,
                processor=self.processor,
                config=self.config.data,
            )
        assert self.train_dataset.truncation == self.config.data.get(
            'truncation', 'error'
        ), f'dataset truncation {self.train_dataset.truncation} must be the same as config {self.config.data.get("truncation", "error")}'

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(dataset=self.train_dataset,
                                                   batch_size=self.config.data.train_batch_size,
                                                   num_workers=8,
                                                   drop_last=True,
                                                   collate_fn=collate_fn,
                                                   sampler=sampler)
        if self.config.recurrent.enable:
            self.val_dataset = self.recurrent_register.dataset_cls(
                recurrent_config=self.recurrent_config,
                data_config=self.config.data,
                data_files=self.config.data.val_files,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
        else:
            dataset_cls: type[RLHFDataset] # important for static type checking
            self.val_dataset = dataset_cls(
                data_files=self.config.data.val_files,
                tokenizer=self.tokenizer,
                processor=self.processor,
                config=self.config.data,
            )
        # consider the design of single controller with a large val dataset in multi-modal scenarios
        # may lead to oom issues
        val_batch_size = self.config.data.val_batch_size or len(self.val_dataset)
        assert self.val_dataset.truncation == self.config.data.get(
            'truncation', 'error'
        ), f'dataset truncation {self.val_dataset.truncation} must be the same as config {self.config.data.get("truncation", "error")}'

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=8,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _decode_token_ids(self, token_ids, skip_special_tokens: bool, drop_pad: bool = True) -> str:
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()
        elif torch.is_tensor(token_ids):
            token_ids = token_ids.detach().cpu().tolist()

        if not isinstance(token_ids, list):
            token_ids = list(token_ids)

        if drop_pad and self.tokenizer.pad_token_id is not None:
            token_ids = [token_id for token_id in token_ids if token_id != self.tokenizer.pad_token_id]

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def _parse_chat_messages(self, prompt_text_with_special_tokens: str) -> list[dict] | None:
        pattern = re.compile(r"<\|im_start\|>([^\n]+)\n(.*?)(?=<\|im_end\|>)<\|im_end\|>", re.DOTALL)
        messages = []
        for role, content in pattern.findall(prompt_text_with_special_tokens):
            messages.append(
                {
                    "role": role.strip(),
                    "content": content.rstrip("\n"),
                }
            )
        return messages or None

    def _get_validation_sequence_dir(self) -> str:
        dump_dir = self.config.trainer.get("validation_sequence_dir", None)
        if dump_dir:
            return dump_dir

        base_dir = self.config.trainer.get("default_local_dir", None)
        if not base_dir:
            base_dir = os.path.join(".", self.config.trainer.project_name, self.config.trainer.experiment_name)
        return os.path.join(base_dir, "validate_sequence")

    def _get_train_sequence_dir(self) -> str:
        dump_dir = self.config.trainer.get("train_sequence_dir", None)
        if dump_dir:
            return dump_dir

        base_dir = self.config.trainer.get("default_local_dir", None)
        if not base_dir:
            base_dir = os.path.join(".", self.config.trainer.project_name, self.config.trainer.experiment_name)
        return os.path.join(base_dir, "train_sequence")

    def _build_validation_sequence_records(
        self,
        source_batch: DataProto,
        output_gen_batch: DataProto,
        final_mask: torch.BoolTensor,
        sample_index: torch.LongTensor,
        scores: list[float],
        meta_batch: DataProto | None = None,
        max_records: int | None = None,
        reward_sample_details: list[dict] | None = None,
    ) -> list[dict]:
        def _get_non_tensor_array(batch: DataProto | None, key: str):
            if batch is None:
                return None
            value = batch.non_tensor_batch.get(key, None)
            if value is not None:
                return value
            reward_model = batch.non_tensor_batch.get("reward_model", None)
            if isinstance(reward_model, dict):
                return reward_model.get(key, None)
            if isinstance(reward_model, np.ndarray):
                reward_model = reward_model.tolist()
            if isinstance(reward_model, list) and reward_model and isinstance(reward_model[0], dict):
                return [item.get(key, None) for item in reward_model]
            return None

        def _normalize_meta_value(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if torch.is_tensor(value):
                return value.detach().cpu().tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {str(k): _normalize_meta_value(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_normalize_meta_value(item) for item in value]
            return value

        grouped_row_indices: dict[int, list[int]] = defaultdict(list)
        for row_idx, sample_idx in enumerate(sample_index.detach().cpu().tolist()):
            grouped_row_indices[int(sample_idx)].append(row_idx)

        prompt_ids_array = source_batch.non_tensor_batch.get("prompt_ids", None)
        sample_uuid_array = _get_non_tensor_array(meta_batch, "sample_uuid")
        if sample_uuid_array is None:
            sample_uuid_array = _get_non_tensor_array(source_batch, "sample_uuid")
        data_source_array = _get_non_tensor_array(meta_batch, "data_source")
        if data_source_array is None:
            data_source_array = _get_non_tensor_array(source_batch, "data_source")
        ground_truth_array = _get_non_tensor_array(meta_batch, "ground_truth")
        if ground_truth_array is None:
            ground_truth_array = _get_non_tensor_array(source_batch, "ground_truth")

        records = []
        selected_sample_indices = sorted(grouped_row_indices.keys())
        if max_records is not None and max_records >= 0:
            selected_sample_indices = selected_sample_indices[:max_records]
        if reward_sample_details is not None:
            assert len(reward_sample_details) == len(scores), (
                "`reward_sample_details` must align with `scores` and final reward batch rows, "
                f"got {len(reward_sample_details)=}, {len(scores)=}"
            )

        for repeated_sample_idx in selected_sample_indices:
            steps = []
            final_response_text = None

            for turn_idx, row_idx in enumerate(grouped_row_indices[repeated_sample_idx]):
                prompt_ids = output_gen_batch.batch["prompts"][row_idx]
                response_ids = output_gen_batch.batch["responses"][row_idx]
                input_ids = output_gen_batch.batch["input_ids"][row_idx]

                prompt_text_with_special_tokens = self._decode_token_ids(prompt_ids, skip_special_tokens=False)
                prompt_messages = self._parse_chat_messages(prompt_text_with_special_tokens)
                response_text = self._decode_token_ids(response_ids, skip_special_tokens=True)
                full_text = self._decode_token_ids(input_ids, skip_special_tokens=True)

                conversation_messages = None
                if prompt_messages is not None:
                    conversation_messages = deepcopy(prompt_messages)
                    conversation_messages.append({"role": "assistant", "content": response_text})

                is_final = bool(final_mask[row_idx].item())
                if is_final:
                    final_response_text = response_text

                steps.append(
                    {
                        "turn_index": turn_idx,
                        "row_index": int(row_idx),
                        "is_final": is_final,
                        "prompt_text": self._decode_token_ids(prompt_ids, skip_special_tokens=True),
                        "prompt_text_with_special_tokens": prompt_text_with_special_tokens,
                        "prompt_messages": prompt_messages,
                        "response_text": response_text,
                        "full_text": full_text,
                        "conversation_messages": conversation_messages,
                    }
                )

            query_text = None
            if prompt_ids_array is not None:
                query_text = self._decode_token_ids(prompt_ids_array[repeated_sample_idx], skip_special_tokens=True)

            full_context_text = None
            if "context_ids" in source_batch.batch and "context_length" in source_batch.batch:
                context_len = int(source_batch.batch["context_length"][repeated_sample_idx].item())
                context_ids = source_batch.batch["context_ids"][repeated_sample_idx][:context_len]
                full_context_text = self._decode_token_ids(context_ids, skip_special_tokens=True)

            record = {
                "step": int(self.global_steps),
                "repeated_sample_index": int(repeated_sample_idx),
                "score": float(scores[repeated_sample_idx]),
                "sample_uuid": None if sample_uuid_array is None else str(_normalize_meta_value(sample_uuid_array[repeated_sample_idx])),
                "data_source": None if data_source_array is None else _normalize_meta_value(data_source_array[repeated_sample_idx]),
                "ground_truth": None if ground_truth_array is None else _normalize_meta_value(ground_truth_array[repeated_sample_idx]),
                "query": query_text,
                "context": full_context_text,
                "final_response": final_response_text,
                "steps": steps,
            }
            if reward_sample_details is not None:
                record["reward_details"] = _normalize_meta_value(reward_sample_details[repeated_sample_idx])
            records.append(record)

        return records

    def _dump_validation_sequences(self, sequence_records: list[dict], dump_path: str):
        if not sequence_records:
            return

        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")
        with open(filename, "w") as f:
            for record in sequence_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Dumped validation sequences to {filename}", flush=True)
    
    def _get_boxed_ground_truth_text(
        self,
        batch: DataProto,
        sample_i: int
    ) -> str:
        """Get the canonical boxed ground-truth answer text for one sample."""
        
        ground_truth = batch[sample_i].non_tensor_batch["reward_model"]["ground_truth"]
        if isinstance(ground_truth, np.ndarray):
            ground_truth = ground_truth.tolist()
        if isinstance(ground_truth, (list, tuple)):
            if len(ground_truth) == 0:
                raise ValueError(f"empty ground_truth at sample {sample_i}")
            ground_truth = ground_truth[0]
        if ground_truth is None:
            raise ValueError(f"ground_truth is missing at sample {sample_i}")
        return f"\\boxed{{{str(ground_truth).strip()}}}"
    

    def _build_ground_truth_response_batch(self, batch: DataProto) -> DataProto:
        """Rebuild a batch whose response is the canonical ground-truth answer."""
        from recurrent.utils import create_attention_mask, create_position_ids

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id is required to build ground-truth response batch")
        if "prompts" not in batch.batch:
            raise ValueError("ground-truth response batch requires batch.batch['prompts']")

        prompts = batch.batch["prompts"]
        attention_mask = batch.batch["attention_mask"]
        device = prompts.device

        batch_size = prompts.size(0)
        prompt_width = prompts.size(1)
        response_width = batch.batch["responses"].size(1)
        input_width = batch.batch["input_ids"].size(1)
        if input_width != prompt_width + response_width:
            raise ValueError(
                "ground-truth response batch expects input_ids width == prompt width + response width"
            )
        prompts_cpu = prompts.detach().cpu().clone()
        prompt_attention_mask_cpu = attention_mask[:, :prompt_width].detach().cpu().clone()
        response_token_list: list[torch.Tensor] = []

        for i in range(batch_size):
            ground_truth = batch[i].non_tensor_batch["reward_model"]["ground_truth"]
            if isinstance(ground_truth, np.ndarray):
                ground_truth = ground_truth.tolist()
            if isinstance(ground_truth, (list, tuple)):
                if len(ground_truth) == 0:
                    raise ValueError(f"empty ground_truth at sample {i}")
                ground_truth = ground_truth[0]
            if ground_truth is None:
                raise ValueError(f"ground_truth is missing at sample {i}")

            target_text = f"\\boxed{{{str(ground_truth).strip()}}}"
            target_ids = torch.tensor(
                self.tokenizer.encode(target_text, add_special_tokens=False),
                dtype=torch.long,
            )
            response_token_list.append(target_ids)

        responses_cpu = torch.full((batch_size, response_width), pad_token_id, dtype=torch.long)
        input_ids_cpu = torch.full((batch_size, input_width), pad_token_id, dtype=torch.long)
        response_mask_cpu = torch.zeros(
            (batch_size, response_width),
            dtype=batch.batch["response_mask"].dtype,
        )

        for i, response_ids in enumerate(response_token_list):
            response_len = response_ids.numel()
            if response_len > response_width:
                raise ValueError(
                    f"ground-truth response length {response_len} exceeds original padded response width {response_width} at sample {i}"
                )
            input_ids_cpu[i, :prompt_width] = prompts_cpu[i]
            if response_len > 0:
                responses_cpu[i, :response_len] = response_ids
                input_ids_cpu[i, prompt_width:prompt_width + response_len] = response_ids
                response_mask_cpu[i, :response_len] = 1

        attention_mask_cpu = torch.cat([prompt_attention_mask_cpu, response_mask_cpu], dim=-1)
        position_ids_cpu = create_position_ids(attention_mask_cpu)

        new_batch = DataProto.from_dict(
            tensors={
                "input_ids": input_ids_cpu.to(device),
                "attention_mask": attention_mask_cpu.to(device),
                "position_ids": position_ids_cpu.to(device),
                "prompts": prompts_cpu.to(device),
                "responses": responses_cpu.to(device),
                "response_mask": response_mask_cpu.to(device),
            },
            non_tensors=batch.non_tensor_batch,
            meta_info=batch.meta_info,
        )
        new_batch.check_consistency()
        return new_batch

    @staticmethod
    def _to_1d_long_tensor(value, *, name: str) -> torch.Tensor:
        """Convert one token-id container from non_tensor_batch into a 1D LongTensor."""
        if isinstance(value, np.ndarray):
            if value.dtype == object:
                value = value.tolist()
            else:
                return torch.as_tensor(value, dtype=torch.long).flatten()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().to(torch.long).flatten()
        if isinstance(value, (list, tuple)):
            return torch.as_tensor(value, dtype=torch.long).flatten()
        if isinstance(value, (int, np.integer)):
            return torch.tensor([int(value)], dtype=torch.long)
        raise TypeError(f"{name} must be token ids, got {type(value)}")

    def _build_query_pmi_response_batch(
        self,
        batch: DataProto,
        *,
        use_memory: bool,
    ) -> DataProto:
        """Build a log-prob batch whose scored response is the original query."""
        from recurrent.utils import (
            _find_memory_span,
            create_attention_mask,
            create_position_ids,
            pad_tensor_list_to_length,
        )

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id is required to build query-PMI response batch")
        if "input_ids" not in batch.batch:
            raise ValueError("query-PMI response batch requires batch.batch['input_ids']")
        if "prompt_ids" not in batch.non_tensor_batch:
            raise ValueError("query-PMI response batch requires batch.non_tensor_batch['prompt_ids']")

        agent = getattr(self.generation_manager, "agent", None)
        query_template = getattr(agent, "token_query_pmi_template", None)
        if query_template is None:
            raise ValueError("MemoryAgent must define token_query_pmi_template for query-PMI Rgain")

        input_ids = batch.batch["input_ids"]
        device = input_ids.device
        batch_size = input_ids.size(0)
        input_ids_cpu = input_ids.detach().cpu()
        prompt_ids_array = batch.non_tensor_batch["prompt_ids"]

        memory_start_tokens = None
        memory_end_tokens = None
        if use_memory:
            memory_start_tokens, memory_end_tokens = self._get_memory_span_tokens()

        prompt_token_list: list[torch.Tensor] = []
        response_token_list: list[torch.Tensor] = []
        for i in range(batch_size):
            query_ids = self._to_1d_long_tensor(
                prompt_ids_array[i],
                name=f"prompt_ids[{i}]",
            )
            if query_ids.numel() == 0:
                raise ValueError(f"empty query prompt_ids at sample {i}")

            memory_ids = torch.empty(0, dtype=torch.long)
            if use_memory:
                seq_list = input_ids_cpu[i].tolist()
                span = _find_memory_span(seq_list, memory_start_tokens, memory_end_tokens)
                if span is None:
                    raise ValueError(
                        "query-PMI with memory requires a recoverable memory span "
                        f"in final prompt at sample {i}"
                    )
                _, search_from, end = span
                memory_ids = torch.as_tensor(
                    seq_list[search_from:end],
                    dtype=torch.long,
                )

            prompt_token_list.append(query_template.format(memory=memory_ids))
            response_token_list.append(query_ids)

        # Query-PMI log-prob batches only need their own internal padding.
        prompts_cpu = pad_tensor_list_to_length(
            prompt_token_list,
            pad_token_id,
            left_pad=True,
        )
        responses_cpu, response_mask_bool = pad_tensor_list_to_length(
            response_token_list,
            pad_token_id,
            left_pad=False,
            return_mask=True,
        )
        response_mask_dtype = (
            batch.batch["response_mask"].dtype
            if "response_mask" in batch.batch.keys()
            else torch.long
        )
        response_mask_cpu = response_mask_bool.to(dtype=response_mask_dtype)
        input_ids_cpu = torch.cat([prompts_cpu, responses_cpu], dim=-1)
        attention_mask_cpu = create_attention_mask(input_ids_cpu, pad_token_id)
        position_ids_cpu = create_position_ids(attention_mask_cpu)

        new_batch = DataProto.from_dict(
            tensors={
                "input_ids": input_ids_cpu.to(device),
                "attention_mask": attention_mask_cpu.to(device),
                "position_ids": position_ids_cpu.to(device),
                "prompts": prompts_cpu.to(device),
                "responses": responses_cpu.to(device),
                "response_mask": response_mask_cpu.to(device),
            },
            non_tensors=batch.non_tensor_batch,
            meta_info=batch.meta_info,
        )
        new_batch.check_consistency()
        return new_batch

    def _compute_query_pmi_memory_null_gap(
        self,
        batch: DataProto,
    ) -> torch.Tensor:
        """Compute logP(query|memory)-logP(query|empty_memory) for a DataProto slice."""
        with_query_batch = self._build_query_pmi_response_batch(
            batch,
            use_memory=True,
        )
        wo_query_batch = self._build_query_pmi_response_batch(
            batch,
            use_memory=False,
        )

        with_query_raw = with_query_batch
        wo_query_raw = wo_query_batch

        with_query_batch, with_query_pad_size = pad_dataproto_to_divisor(
            with_query_batch,
            self.actor_rollout_wg.world_size,
        )
        wo_query_batch, wo_query_pad_size = pad_dataproto_to_divisor(
            wo_query_batch,
            self.actor_rollout_wg.world_size,
        )

        with_query_log_prob = self.actor_rollout_wg.compute_log_prob(with_query_batch)
        wo_query_log_prob = self.actor_rollout_wg.compute_log_prob(wo_query_batch)

        with_query_log_prob = unpad_dataproto(
            with_query_log_prob,
            with_query_pad_size,
        )
        wo_query_log_prob = unpad_dataproto(
            wo_query_log_prob,
            wo_query_pad_size,
        )

        with_query_logp_seq = masked_mean(
            with_query_log_prob.batch["old_log_probs"],
            mask=with_query_raw.batch["response_mask"].to(
                with_query_log_prob.batch["old_log_probs"].device
            ),
            axis=-1,
        )
        wo_query_logp_seq = masked_mean(
            wo_query_log_prob.batch["old_log_probs"],
            mask=wo_query_raw.batch["response_mask"].to(
                wo_query_log_prob.batch["old_log_probs"].device
            ),
            axis=-1,
        )

        query_logp_gap = (with_query_logp_seq - wo_query_logp_seq).detach()
        return query_logp_gap

    def _get_memory_span_tokens(self) -> tuple[list[int], list[int]]:
        """Get context-aware token markers that bound the memory content in final QA prompts."""
        memory_start_tokens = None
        memory_end_tokens = None

        agent = getattr(self.generation_manager, "agent", None)
        final_template = getattr(agent, "token_final_message_template", None)
        if final_template is not None and "memory" in final_template.keywords:
            memory_kw_idx = final_template.keywords.index("memory")
            memory_start_tokens = final_template.token_sections[memory_kw_idx].tolist()
            memory_end_tokens = final_template.last_section.tolist()
            print(
                "[DEBUG][memory_reward] use context-aware memory span markers "
                "from token_final_message_template",
                flush=True,
            )
        else:
            memory_start_tokens = self.tokenizer.encode("<memory>", add_special_tokens=False)
            memory_end_tokens = self.tokenizer.encode("</memory>", add_special_tokens=False)
            print(
                "[DEBUG][memory_reward] fallback to standalone "
                'encode("<memory>") / encode("</memory>")',
                flush=True,
            )

        return memory_start_tokens, memory_end_tokens
    #################################### END MODIFICATIONS ####################################
    
    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        validation_sequence_records = []
        validation_sequence_save_limit = int(self.config.trainer.get("validation_sequence_save_limit", 32))

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            if not self.config.recurrent.enable:
                input_ids = test_batch.batch['input_ids']
                input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
                sample_inputs.extend(input_texts)
            else:
                ###### ADD
                sample_inputs.extend(test_batch.non_tensor_batch['sample_uuid'])

            ###### ADD
            if self.config.recurrent.enable:
                batch_keys_to_pop, non_tensor_batch_keys_to_pop = self.val_dataset.get_bactch_keys()
            else:
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_inputs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }

            print(f'test_gen_batch meta info: {test_gen_batch.meta_info}')
            ######
            # ADD: no need to padding. indexing is needed.
            ######
            if not self.config.recurrent.enable:
                # pad to be divisible by dp_size
                test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
                if not self.async_rollout_mode:
                    test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
                else:
                    # TODO: Maybe no more padding needed?
                    self.async_rollout_manager.wake_up()
                    test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
                    self.async_rollout_manager.sleep()
                # unpad
                test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            else:
                from recurrent.utils import final_batch
                output_gen_batch, final_mask, sample_index = self.generation_manager.run_llm_loop(test_gen_batch, {})
                test_output_gen_batch = final_batch(output_gen_batch, final_mask, sample_index)

            print('validation generation end')
            
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            if self.config.recurrent.enable and validation_sequence_save_limit > 0 and len(validation_sequence_records) < validation_sequence_save_limit:
                remain = validation_sequence_save_limit - len(validation_sequence_records)
                batch_sequence_records = self._build_validation_sequence_records(
                    source_batch=test_gen_batch,
                    output_gen_batch=output_gen_batch,
                    final_mask=final_mask,
                    sample_index=sample_index,
                    scores=scores,
                    meta_batch=test_batch,
                    max_records=remain,
                )
                validation_sequence_records.extend(batch_sequence_records)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        if self.config.recurrent.enable and validation_sequence_records:
            self._dump_validation_sequences(
                sequence_records=validation_sequence_records,
                dump_path=self._get_validation_sequence_dir(),
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls
            
        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

        if self.config.recurrent.enable:
            if not self.async_rollout_mode:
                from recurrent.generation_manager import LLMGenerationManager
                self.generation_manager = LLMGenerationManager(
                    tokenizer=self.tokenizer,
                    actor_rollout_wg=self.actor_rollout_wg,
                    config=self.recurrent_config,
                    agent_cls=self.recurrent_register.agent_cls,
                )
            else:
                from recurrent.async_generation_manager import AsyncLLMGenerationManager
                self.generation_manager = AsyncLLMGenerationManager(
                    tokenizer=self.tokenizer,
                    async_server=self.async_rollout_manager,
                    config=self.recurrent_config,
                    rollout_config=self.config.actor_rollout_ref.rollout,
                    agent_cls=self.recurrent_register.agent_cls,
                )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)
                # pop those keys for generation
                if "multi_modal_inputs" in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                    )
                ###### ADD
                if self.config.recurrent.enable:
                    batch_keys_to_pop, non_tensor_batch_keys_to_pop = self.train_dataset.get_bactch_keys()
                else:
                    batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                    non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_inputs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )
                is_last_step = self.global_steps >= self.total_training_steps

                ####################
                # original code here

                with _timer('step', timing_raw):
                    with _timer('gen', timing_raw):
                        if not self.config.recurrent.enable:
                            # generate a batch
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            else:
                                self.async_rollout_manager.wake_up()
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                                self.async_rollout_manager.sleep()

                            if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                                with _timer("gen_max", timing_raw):
                                    gen_baseline_batch = deepcopy(gen_batch)
                                    gen_baseline_batch.meta_info["do_sample"] = False
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                                    batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                    batch.batch['reward_baselines'] = reward_baseline_tensor
                                    # del gen_baseline_batch, gen_baseline_output

                            batch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                                    dtype=object)
                            # repeat to align with repeated responses in rollout
                            batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            batch = batch.union(gen_batch_output)

                ####################
                # Below is aLL about agents - the "LLM + forloop"
                ####################
                # with _timer('step', timing_raw):
                        else:
                            if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                                raise NotImplementedError("REMAX is not implemented for recurrent.")
                            batch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                                    dtype=object)
                            # Note that we repeat outside the loop, since the generated responses are not aligned and we cannot
                            # simply union them.
                            # Also, just as what happened in validate, we will always set n=1 in generation_kwargs.
                            batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            gen_batch_output, final_mask, sample_index = self.generation_manager.run_llm_loop(gen_batch, timing_raw)

                            assert final_mask.sum().item() == len(batch.batch), \
                                "The number of final responses should be equal to the number of prompts." \
                                f"{len(batch.non_tensor_batch['uid'])} != {len(batch.batch)}"
                            
                            # This is a simplified diagram to show how sample_index works.
                            # DataProto and 2D tensors represented as a list of samples.

                            # ex. batch = [s1, s2, s3, s4]
                            #     gen_batch = [s1_turn1, s2_turn1, s3_turn1, s4_turn1, s1_turn2, s3_turn2, s3_turn3, s1_final, s2_final, s3_final, s4_final]
                            #     final_mask = [      F,        F,        F,        F,        F,        F,        F,        T,        T,        T,        T]
                            #     sample_index = [    0,        1,        2,        3,        0,        2,        2,        0,        1,        2,        3]
                            
                            # then, batch[sample_index] will be
                            #                 [      s1,       s2,       s3,       s4,       s1,       s3,       s3,       s1,       s2,       s3,       s4]
                            # We map info from original_sample to gen_batch_output now, e.x. in reward computation

                            # Will be used in advantage computation.
                            gen_batch_output.batch['final_mask'] = final_mask
                            gen_batch_output.check_consistency()

                            # padding for forwarding
                            original_batch = batch # keep original info for reward computation
                            batch = gen_batch_output

                            workflow_metrics = gen_batch_output.meta_info.pop("metrics", {})
                            metrics.update(workflow_metrics)
                    ####################
                    if "response_mask" not in batch.batch:
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    #######
                    # MODIFY: we do not want to break the order in batch since we have to maintain `final_mask` and `sample_index`
                    #######
                    if self.config.trainer.balance_batch and not self.config.recurrent.enable:
                        self._balance_batch(batch, metrics=metrics)
                    #######

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            raise NotImplementedError("RM is not implemented for recurrent.")
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)
                        if not self.config.recurrent.enable:
                            if self.config.reward_model.launch_reward_fn_async:
                                future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                            else:
                                reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                        else:
                            from recurrent.utils import (
                                final_batch,indexing_proto,compute_memory_lens,
                                remove_memory_span,build_last_token_reward_tensor,
                                create_attention_mask,create_position_ids,
                                _find_memory_span,
                            )
                            ##### make sure that samples in indexed proto are in same order as original_batch
                            reward_batch = final_batch(batch, final_mask, sample_index).union(original_batch)
                            query_prompt_ids = gen_batch.non_tensor_batch["prompt_ids"]
                            if len(query_prompt_ids) != reward_batch.batch["input_ids"].shape[0]:
                                raise ValueError(
                                    "`gen_batch.non_tensor_batch['prompt_ids']` must align with final reward batch rows, "
                                    f"got {len(query_prompt_ids)=}, reward_batch_rows={reward_batch.batch['input_ids'].shape[0]}"
                                )
                            reward_scalar_metrics = {}
                            reward_tensor, reward_extra_infos_dict = compute_reward(reward_batch, self.reward_fn)
                            reward_batch.non_tensor_batch["prompt_ids"] = query_prompt_ids          # for compute query PMI
                            reward_batch.check_consistency()
                            r_seq_tensor = reward_tensor.sum(dim=-1)
                            outcome_weight = float(self.config.algorithm.get("reward_outcome_weight", 1.0))
                            r_outcome_train_tensor = outcome_weight * r_seq_tensor
                            reward_batch.non_tensor_batch["seq_reward"] = r_seq_tensor.detach().cpu().numpy()
                            # reward_tensor.shape = [Bsz,SeqLen]
                            # we reuse reward_batch to store information;
                            # we reuse reward_tensor to calculate our new reward;
                            #################################### BEGIN MODIFICATIONS ####################################
                            last_memory_only = bool(self.config.algorithm.get("last_memory_only", True))
                            if not last_memory_only:
                                raise NotImplementedError(
                                    "algorithm.last_memory_only=False is not implemented yet."
                                )
                            else:   # mi reward for the last step (qa step with full memory)
                                # Do not rely on standalone encode("<memory>") here.
                                # Tokenization of isolated tags can differ from the same tags inside the
                                # full chat template. Prefer the static template sections that actually
                                # surround {memory} in the final prompt.
                                '''
                                In the final template:
                                <memory>
                                {memory}
                                </memory>
                                and context inside {} are marked as keywords.
                                So we can locate <memory> & </memory> by locating {memory}.
                                '''
                                memory_start_tokens, memory_end_tokens = self._get_memory_span_tokens()
                                reward_batch.non_tensor_batch["memory_len"] = compute_memory_lens(
                                    reward_batch,
                                    memory_start_tokens,
                                    memory_end_tokens,)
                                memory_len_tensor = torch.as_tensor(
                                    reward_batch.non_tensor_batch["memory_len"],
                                    dtype=reward_tensor.dtype,
                                    device=reward_tensor.device,)

                                with _timer("reward_remove_memory", timing_raw):
                                    # question + nullMemory + model's answer
                                    wo_memory_all_samples = remove_memory_span(
                                        reward_batch,
                                        memory_start_tokens=memory_start_tokens,
                                        memory_end_tokens=memory_end_tokens,
                                        pad_token_id=self.tokenizer.pad_token_id,)
                                        
                                # attention_mask and position_ids are rebuilt from padded input_ids inside remove_memory_span.
  
                                # weight for Rgain after standardization and scale
                                rgain_beta = float(self.config.algorithm.memory_rgain_beta)
                                rgain_zscore_success_weight = float(
                                    self.config.algorithm.memory_rgain_zscore_success_weight
                                )
                                rgain_zscore_wrong_weight = float(
                                    self.config.algorithm.memory_rgain_zscore_wrong_weight
                                )
                                standardize_rgain = bool(
                                    self.config.algorithm.standardize_rgain
                                )
                                rgain_pmi_with_query = bool(
                                    self.config.algorithm.get("rgain_pmi_with_query", False)
                                )

                                # compute Rgain on two branches:
                                # correct samples use the current generated response;
                                # wrong samples use the canonical ground-truth answer response.
                                correct_mask = (r_seq_tensor > 0)       # boolean mask
                                rgain_raw_tensor = torch.zeros_like(r_seq_tensor)
                                rgain_raw_memoryNullGap = torch.zeros_like(r_seq_tensor)
                                rgain_raw_query_memoryNullGap = torch.zeros_like(r_seq_tensor)
                                rgain_z_score_tensor = torch.zeros_like(r_seq_tensor)
                                rgain_tensor = torch.zeros_like(r_seq_tensor)
                                success_idx = torch.nonzero(correct_mask, as_tuple=False).squeeze(-1)
                                wrong_idx = torch.nonzero(~correct_mask, as_tuple=False).squeeze(-1)
                                rgain_raw_wrong_memoryNullGap = torch.zeros_like(r_seq_tensor[wrong_idx])
                                if success_idx.numel() + wrong_idx.numel() != correct_mask.numel():
                                    print("[WARNING][memory_reward] success_idx and wrong_idx do not partition the batch.", flush=True)
                                rgain_scaled_z_score_tensor = rgain_tensor.clone()
                                # First compute raw branch PMI without weighting.
                                if rgain_beta == 0.0:
                                    print("[WARNING] rgain_beta is 0.0. We still compute Rgain, log it, but it will not take effect in training as the weight is zero.", flush=True)
                                if (
                                    success_idx.numel() > 0
                                    or wrong_idx.numel() > 0
                                ):
                                    with _timer("reward_Rgain", timing_raw):
                                        # calculate rgain for correct samples
                                        if success_idx.numel() == 0:
                                            print("No correct response in current batch, skip correct-sample Rgain caculation", flush=True)
                                        else:
                                            if rgain_zscore_success_weight == 0:
                                                print("[WARNING] Assign zero weight to success samples Rgain, correct-sample Rgain computation will proceed and log but not take effect in training.", flush=True)
                                            # dim0 size will change: len(success_idx)
                                            with_memory_success = indexing_proto(reward_batch, success_idx)
                                            wo_memory_success = indexing_proto(wo_memory_all_samples, success_idx)

                                            with_memory_success_raw = with_memory_success
                                            wo_memory_success_raw = wo_memory_success

                                            with_memory_success, with_pad_size = pad_dataproto_to_divisor(with_memory_success, self.actor_rollout_wg.world_size)
                                            wo_memory_success, wo_pad_size = pad_dataproto_to_divisor(wo_memory_success, self.actor_rollout_wg.world_size)

                                            with_log_prob = self.actor_rollout_wg.compute_log_prob(with_memory_success)
                                            wo_log_prob = self.actor_rollout_wg.compute_log_prob(wo_memory_success)

                                            with_log_prob = unpad_dataproto(with_log_prob, with_pad_size)
                                            wo_log_prob = unpad_dataproto(wo_log_prob, wo_pad_size)

                                            with_logp_seq = masked_mean(
                                                with_log_prob.batch["old_log_probs"],
                                                mask=with_memory_success_raw.batch["response_mask"].to(with_log_prob.batch["old_log_probs"].device),
                                                axis=-1,
                                            )
                                            wo_logp_seq = masked_mean(
                                                wo_log_prob.batch["old_log_probs"],
                                                mask=wo_memory_success_raw.batch["response_mask"].to(wo_log_prob.batch["old_log_probs"].device),
                                                axis=-1,
                                            )

                                            query_pmi_success_memoryNullGap = self._compute_query_pmi_memory_null_gap(
                                                with_memory_success_raw,
                                            ).to(rgain_raw_tensor.device).detach()
                                            rgain_raw_query_memoryNullGap[success_idx] = query_pmi_success_memoryNullGap

                                            success_memoryNullGap = (
                                                with_logp_seq - wo_logp_seq
                                            ).to(rgain_raw_tensor.device).detach()
                                            rgain_raw_memoryNullGap[success_idx] = success_memoryNullGap
                                            # raw PMI signal for correct responses before weighting
                                            if rgain_pmi_with_query:
                                                print(f"[DEBUG][memory_reward] Using Query PMI for success sample.",flush=True,)
                                                rgain_raw_tensor[success_idx] = query_pmi_success_memoryNullGap
                                            else:
                                                print(f"[DEBUG][memory_reward] Using memoryNullGap PMI for success sample.",flush=True,)
                                                rgain_raw_tensor[success_idx] = success_memoryNullGap

                                        # calculate rgain for wrong samples
                                        if wrong_idx.numel() == 0:
                                            print("No wrong response in current batch, skip wrong-sample Rgain caculation", flush=True)
                                        else:
                                            if rgain_zscore_wrong_weight == 0:
                                                print("[WARNING] Assign zero weight to wrong samples Rgain, wrong-sample Rgain calculation will proceed and log but not take effect in training.", flush=True)
                                            # dim0 size will change: len(wrong_idx)
                                            # question+model memory+model response(wrong response)
                                            original_wrong = indexing_proto(reward_batch, wrong_idx)
                                            # question + memory + correct answer
                                            with_memory_wrong = self._build_ground_truth_response_batch(
                                                original_wrong
                                            )
                                            # question + null Memory + correct answer
                                            wo_memory_wrong = self._build_ground_truth_response_batch(
                                                indexing_proto(wo_memory_all_samples, wrong_idx)
                                            )

                                            with_memory_wrong_raw = with_memory_wrong
                                            wo_memory_wrong_raw = wo_memory_wrong
                                            original_wrong_raw = original_wrong
                                            query_pmi_wrong_memoryNullGap = self._compute_query_pmi_memory_null_gap(
                                                original_wrong_raw,
                                            ).to(rgain_raw_tensor.device).detach()
                                            rgain_raw_query_memoryNullGap[wrong_idx] = query_pmi_wrong_memoryNullGap

                                            with_memory_wrong, with_wrong_pad_size = pad_dataproto_to_divisor(
                                                with_memory_wrong, self.actor_rollout_wg.world_size
                                            )
                                            wo_memory_wrong, wo_wrong_pad_size = pad_dataproto_to_divisor(
                                                wo_memory_wrong, self.actor_rollout_wg.world_size
                                            )

                                            with_wrong_log_prob = self.actor_rollout_wg.compute_log_prob(with_memory_wrong)
                                            wo_wrong_log_prob = self.actor_rollout_wg.compute_log_prob(wo_memory_wrong)

                                            with_wrong_log_prob = unpad_dataproto(with_wrong_log_prob, with_wrong_pad_size)
                                            wo_wrong_log_prob = unpad_dataproto(wo_wrong_log_prob, wo_wrong_pad_size)

                                            with_wrong_logp_seq = masked_mean(
                                                with_wrong_log_prob.batch["old_log_probs"],
                                                mask=with_memory_wrong_raw.batch["response_mask"].to(
                                                    with_wrong_log_prob.batch["old_log_probs"].device
                                                ),
                                                axis=-1,
                                            )
                                            wo_wrong_logp_seq = masked_mean(
                                                wo_wrong_log_prob.batch["old_log_probs"],
                                                mask=wo_memory_wrong_raw.batch["response_mask"].to(
                                                    wo_wrong_log_prob.batch["old_log_probs"].device
                                                ),
                                                axis=-1,
                                            )
                                            
                                            original_wrong, original_pad_size = pad_dataproto_to_divisor(
                                                original_wrong, self.actor_rollout_wg.world_size
                                            )
                                            original_log_prob = self.actor_rollout_wg.compute_log_prob(original_wrong)
                                            original_log_prob = unpad_dataproto(original_log_prob, original_pad_size)
                                            original_logp_seq = masked_mean(
                                                original_log_prob.batch["old_log_probs"],
                                                mask=original_wrong_raw.batch["response_mask"].to(
                                                    original_log_prob.batch["old_log_probs"].device
                                                ),
                                                axis=-1,
                                            )
                                            # raw PMI signal for wrong responses before weighting
                                            rgain_raw_wrong_memoryNullGap = (with_wrong_logp_seq - wo_wrong_logp_seq).to(rgain_raw_tensor.device).detach()
                                            rgain_raw_memoryNullGap[wrong_idx] = rgain_raw_wrong_memoryNullGap
                                            if rgain_pmi_with_query:
                                                print("[DEBUG][memory_reward] Wrong sample: logP(query|memory) - logP(query|null memory) ")
                                                rgain_raw_tensor[wrong_idx] = query_pmi_wrong_memoryNullGap
                                            else:
                                                print("[DEBUG][memory_reward] Wrong sample: logP(gt|q,memory) - logP(gt|q,null memory) ")
                                                rgain_raw_tensor[wrong_idx] = rgain_raw_wrong_memoryNullGap

                                if standardize_rgain:
                                    success_rgain_enabled = rgain_zscore_success_weight != 0.0
                                    wrong_rgain_enabled = rgain_zscore_wrong_weight != 0.0
                                    if success_rgain_enabled and wrong_rgain_enabled:
                                        print("[DEBUG][memory_reward] group standardization for both CORRECT and WRONG sample.")
                                        rgain_z_score_tensor = group_standardize_1d(
                                            scores=rgain_raw_tensor,
                                            index=reward_batch.non_tensor_batch["uid"],
                                        ).to(r_seq_tensor.device).detach()
                                    elif success_rgain_enabled:
                                        print("[DEBUG][memory_reward] group standardization for CORRECT sample only.")
                                        rgain_z_score_tensor = group_standardize_1d_by_mask(
                                            scores=rgain_raw_tensor,
                                            index=reward_batch.non_tensor_batch["uid"],
                                            normalize_mask=correct_mask,
                                        ).to(r_seq_tensor.device).detach()
                                    elif wrong_rgain_enabled:
                                        print("[DEBUG][memory_reward] group standardization for WRONG sample only.")
                                        rgain_z_score_tensor = group_standardize_1d_by_mask(
                                            scores=rgain_raw_tensor,
                                            index=reward_batch.non_tensor_batch["uid"],
                                            normalize_mask=~correct_mask,
                                        ).to(r_seq_tensor.device).detach()
                                    else:
                                        raise ValueError(
                                            "When `standardize_rgain=True`, at least one Rgain branch weight must be non-zero."
                                        )
                                else:
                                    rgain_z_score_tensor = rgain_raw_tensor.clone()

                                # Apply branch-specific scaling first, then a shared global Rgain weight.
                                rgain_tensor[success_idx] = (
                                    rgain_zscore_success_weight * rgain_z_score_tensor[success_idx]
                                ).to(rgain_tensor.device).detach()
                                rgain_tensor[wrong_idx] = (
                                    rgain_zscore_wrong_weight * rgain_z_score_tensor[wrong_idx]
                                ).to(rgain_tensor.device).detach()

                                rgain_scaled_z_score_tensor = rgain_tensor.clone()
                                rgain_tensor = (rgain_beta * rgain_tensor).to(rgain_tensor.device).detach()
                                    
                                rtotal_seq_tensor = r_outcome_train_tensor + rgain_tensor
                                reward_tensor = build_last_token_reward_tensor(
                                    seq_values=rtotal_seq_tensor,
                                    response_mask=reward_batch.batch["response_mask"].to(r_seq_tensor.device),
                                )

                                if reward_extra_infos_dict is None:
                                    reward_extra_infos_dict = {}
                                reward_extra_infos_dict["r_outcome"] = r_seq_tensor.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["r_outcome_train"] = r_outcome_train_tensor.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["r_gain_raw"] = rgain_raw_tensor.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["r_gain_raw_memory_null_gap"] = rgain_raw_memoryNullGap.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["r_gain_raw_query_memory_null_gap"] = rgain_raw_query_memoryNullGap.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["rgain_pmi_with_query"] = [bool(rgain_pmi_with_query)] * int(r_seq_tensor.numel())
                                reward_extra_infos_dict["r_gain"] = rgain_tensor.detach().cpu().numpy().tolist()
                                reward_extra_infos_dict["r_total"] = rtotal_seq_tensor.detach().cpu().numpy().tolist()

                                reward_tensor_seq = reward_tensor.sum(dim=-1)
                                r_outcome_list = r_seq_tensor.detach().cpu().tolist()
                                r_outcome_train_list = r_outcome_train_tensor.detach().cpu().tolist()
                                memory_len_list = memory_len_tensor.detach().cpu().tolist()
                                rgain_raw_list = rgain_raw_tensor.detach().cpu().tolist()
                                rgain_memory_null_gap_list = rgain_raw_memoryNullGap.detach().cpu().tolist()
                                rgain_query_memory_null_gap_list = rgain_raw_query_memoryNullGap.detach().cpu().tolist()
                                rgain_groupnorm_list = rgain_z_score_tensor.detach().cpu().tolist()
                                rgain_scaled_list = rgain_scaled_z_score_tensor.detach().cpu().tolist()
                                rgain_train_list = rgain_tensor.detach().cpu().tolist()
                                rtotal_list = rtotal_seq_tensor.detach().cpu().tolist()
                                reward_tensor_sum_list = reward_tensor_seq.detach().cpu().tolist()
                                correct_list = correct_mask.detach().cpu().tolist()
                                wrong_index_to_local_pos = {
                                    int(global_idx): local_pos
                                    for local_pos, global_idx in enumerate(wrong_idx.detach().cpu().tolist())
                                }
                                wrong_memory_null_gap_list = rgain_raw_wrong_memoryNullGap.detach().cpu().tolist()

                                reward_sample_details = []
                                for row_i in range(len(r_outcome_list)):
                                    is_correct = bool(correct_list[row_i])
                                    if rgain_pmi_with_query:
                                        r_gain_raw_source = "query_memory_null_gap"
                                    elif is_correct:
                                        r_gain_raw_source = "success_memory_null_gap"
                                    else:
                                        r_gain_raw_source = "wrong_memory_null_gap"
                                    sample_reward_detail = {
                                        "is_correct": is_correct,
                                        "branch": "success" if is_correct else "wrong",
                                        "rgain_pmi_with_query": bool(rgain_pmi_with_query),
                                        "r_gain_raw_source": r_gain_raw_source,
                                        "r_outcome": float(r_outcome_list[row_i]),
                                        "r_outcome_train": float(r_outcome_train_list[row_i]),
                                        "memory_len": int(memory_len_list[row_i]),
                                        "answer_rgain_memory_null_gap": float(rgain_memory_null_gap_list[row_i]),
                                        "query_rgain_memory_null_gap": float(rgain_query_memory_null_gap_list[row_i]),
                                        "r_gain_raw": float(rgain_raw_list[row_i]),
                                        "r_gain_groupnorm": float(rgain_groupnorm_list[row_i]),
                                        "r_gain_scaled": float(rgain_scaled_list[row_i]),
                                        "r_gain_train": float(rgain_train_list[row_i]),
                                        "r_total": float(rtotal_list[row_i]),
                                        "reward_tensor_sum": float(reward_tensor_sum_list[row_i]),
                                    }
                                    if not is_correct:
                                        wrong_pos = wrong_index_to_local_pos[row_i]
                                        sample_reward_detail["wrong_rgain_candidates"] = {
                                            "memory_null_gap": float(wrong_memory_null_gap_list[wrong_pos]),
                                            "query_memory_null_gap": float(rgain_query_memory_null_gap_list[row_i]),
                                        }
                                    reward_sample_details.append(sample_reward_detail)

                                # Step-level scalar summaries for later metric logging.
                                reward_scalar_metrics = {
                                    "reward/r_outcome_mean": r_seq_tensor.mean().item(),
                                    "reward/r_outcome_std": r_seq_tensor.std(unbiased=False).item(),
                                    "reward/r_outcome_weight": outcome_weight,
                                    "reward/r_outcome_train_mean": r_outcome_train_tensor.mean().item(),
                                    "reward/r_outcome_train_std": r_outcome_train_tensor.std(unbiased=False).item(),
                                    # raw PMI before any group standardization or branch-specific scaling
                                    "reward/rgain_pmi_with_query": float(rgain_pmi_with_query),
                                    "reward/r_gain_raw_mean": rgain_raw_tensor.mean().item(),
                                    "reward/r_gain_raw_std": rgain_raw_tensor.std(unbiased=False).item(),
                                    # candidate: answer/GT target memory-null gap, regardless of final selection
                                    "reward/r_gain_raw_memoryNullGap_mean": rgain_raw_memoryNullGap.mean().item(),
                                    "reward/r_gain_raw_memoryNullGap_std": rgain_raw_memoryNullGap.std(unbiased=False).item(),
                                    "reward/r_gain_raw_memoryNullGap_success_mean": rgain_raw_memoryNullGap[success_idx].mean().item(),
                                    "reward/r_gain_raw_memoryNullGap_success_std": rgain_raw_memoryNullGap[success_idx].std(unbiased=False).item(),
                                    "reward/r_gain_raw_memoryNullGap_wrong_mean": rgain_raw_memoryNullGap[wrong_idx].mean().item(),
                                    "reward/r_gain_raw_memoryNullGap_wrong_std": rgain_raw_memoryNullGap[wrong_idx].std(unbiased=False).item(),
                                    # candidate: query target memory-null gap, regardless of final selection
                                    "reward/r_gain_raw_query_memoryNullGap_mean": rgain_raw_query_memoryNullGap.mean().item(),
                                    "reward/r_gain_raw_query_memoryNullGap_std": rgain_raw_query_memoryNullGap.std(unbiased=False).item(),
                                    "reward/r_gain_raw_query_memoryNullGap_success_mean": rgain_raw_query_memoryNullGap[success_idx].mean().item(),
                                    "reward/r_gain_raw_query_memoryNullGap_success_std": rgain_raw_query_memoryNullGap[success_idx].std(unbiased=False).item(),
                                    "reward/r_gain_raw_query_memoryNullGap_wrong_mean": rgain_raw_query_memoryNullGap[wrong_idx].mean().item(),
                                    "reward/r_gain_raw_query_memoryNullGap_wrong_std": rgain_raw_query_memoryNullGap[wrong_idx].std(unbiased=False).item(),
                                    # raw PMI for success sample: CE(gt|q,memory) - CE(gt|q,∅)
                                    "reward/r_gain_raw_success_mean": rgain_raw_tensor[success_idx].mean().item(),
                                    "reward/r_gain_raw_success_std": rgain_raw_tensor[success_idx].std(unbiased=False).item(),
                                    # raw PMI for wrong sample: CE(gt|q,memory) - CE(gt|q,∅)
                                    "reward/r_gain_raw_wrong_memoryNullGap_mean": rgain_raw_wrong_memoryNullGap.mean().item(),
                                    "reward/r_gain_raw_wrong_memoryNullGap_std": rgain_raw_wrong_memoryNullGap.std(unbiased=False).item(),
                                    # CE(gt|q,memory) - CE(currect wrong answer|q,memory)
                                    # signal after optional uid-group standardization, before success/wrong scaling
                                    "reward/r_gain_groupnorm_mean": rgain_z_score_tensor.mean().item(),
                                    "reward/r_gain_groupnorm_std": rgain_z_score_tensor.std(unbiased=False).item(),
                                    # signal after success/wrong scaling, before the final global rgain beta
                                    "reward/r_gain_scaled_mean": rgain_scaled_z_score_tensor.mean().item(),
                                    "reward/r_gain_scaled_std": rgain_scaled_z_score_tensor.std(unbiased=False).item(),
                                    "reward/r_gain_scaled_success_mean": rgain_scaled_z_score_tensor[success_idx].mean().item(),
                                    "reward/r_gain_scaled_success_std": rgain_scaled_z_score_tensor[success_idx].std(unbiased=False).item(),
                                    "reward/r_gain_scaled_wrong_mean": rgain_scaled_z_score_tensor[wrong_idx].mean().item(),
                                    "reward/r_gain_scaled_wrong_std": rgain_scaled_z_score_tensor[wrong_idx].std(unbiased=False).item(),
                                    # final rgain after success/wrong scaling and the shared global beta
                                    "reward/r_gain_train_mean": rgain_tensor.mean().item(),
                                    "reward/r_gain_train_std": rgain_tensor.std(unbiased=False).item(),
                                    "reward/r_gain_train_success_mean": rgain_tensor[success_idx].mean().item(),
                                    "reward/r_gain_train_success_std": rgain_tensor[success_idx].std(unbiased=False).item(),
                                    "reward/r_gain_train_wrong_mean": rgain_tensor[wrong_idx].mean().item(),
                                    "reward/r_gain_train_wrong_std": rgain_tensor[wrong_idx].std(unbiased=False).item(),
                                    "reward/r_total_mean": rtotal_seq_tensor.mean().item(),
                                    "reward/r_total_std": rtotal_seq_tensor.std(unbiased=False).item(),
                                    "reward/last_memory_len_mean": memory_len_tensor.mean().item(),
                                    "reward/last_memory_len_std": memory_len_tensor.std(unbiased=False).item(),
                                    "reward/last_memory_len_success_mean": memory_len_tensor[success_idx].mean().item(),
                                    "reward/last_memory_len_success_std": memory_len_tensor[success_idx].std(unbiased=False).item(),
                                    "reward/last_memory_len_wrong_mean": memory_len_tensor[wrong_idx].mean().item(),
                                    "reward/last_memory_len_wrong_std": memory_len_tensor[wrong_idx].std(unbiased=False).item(),
                                    "reward/success_count": int(correct_mask.sum().item()),
                                    "reward/success_rate": correct_mask.float().mean().item(),
                                }
                                metrics.update(reward_scalar_metrics)
                            #################################### END MODIFICATIONS ####################################
                            
                            # pad for log_prob
                            batch, pad_size = pad_dataproto_to_divisor(batch, self.actor_rollout_wg.world_size)

                    # always false
                    # if self.config.recurrent.enable and self.config.algorithm.get("filter_groups", None):  
                    #     # seems that there is no "filter_groups" in config, so this part is not executed.
                    #     # NOTE: When prompts after filtering is less than train batch size,
                    #     # we skip to the next generation batch
                    #     reward_batch.non_tensor_batch["seq_reward"] = reward_tensor.sum(dim=-1).numpy()

                    #     # Collect the sequence reward for each trajectory
                    #     prompt_uid2metric_vals = defaultdict(list)
                    #     for uid, metric_val in zip(reward_batch.non_tensor_batch["uid"], reward_batch.non_tensor_batch["seq_reward"]):
                    #         prompt_uid2metric_vals[uid].append(metric_val)

                    #     prompt_uid2metric_std = {}
                    #     for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                    #         prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                    #     kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                    #     kept_traj_idxs = []
                    #     for idx, traj_from_prompt_uid in enumerate(batch.non_tensor_batch["uid"]):
                    #         if traj_from_prompt_uid in kept_prompt_uids:
                    #             kept_traj_idxs.append(idx)
                    #     kept_traj_idxs = np.array(kept_traj_idxs, dtype=int)

                    #     batch = batch[kept_traj_idxs]
                    #     final_mask = final_mask[kept_traj_idxs]
                    #     sample_index = sample_index[kept_traj_idxs]
                    #     metrics["train/kept_prompts"] = len(kept_prompt_uids)
                    #     metrics["train/kept_samples"] = len(kept_traj_idxs)

                    # recompute old_log_probs
                    # do not using entropy in loss, only use it for tracking
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:       # true
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)


                    with _timer('adv', timing_raw):
                        ###############
                        # ORIGINAL
                        ###############
                        if not self.config.recurrent.enable:
                            # we combine with rule-based rm
                            reward_extra_infos_dict: dict[str, list]
                            if self.config.reward_model.launch_reward_fn_async:
                                reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                            batch.batch["token_level_scores"] = reward_tensor

                            print(f"{list(reward_extra_infos_dict.keys())=}")
                            if reward_extra_infos_dict:
                                batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                            # compute rewards. apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(kl_metrics)
                            else:
                                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                            # compute advantages, executed on the driver process
                            norm_adv_by_std_in_grpo = self.config.algorithm.grpo_use_adv  # GRPO adv standardization factor
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            )
                            #############
                        else:
                            batch = unpad_dataproto(batch, pad_size)
                        
                            if self.use_rm:
                                raise NotImplementedError("RM is not implemented for recurrent.")

                            # Hack compute_advantage function, because it will return a 2D tensor
                            # I'd rather have a 1D adv, manually indexing and then apply it to every non-mask token.
                            # use reward_batch: have to unmask and remask
                            # use batch: incorrect adv
                            if not self.config.algorithm.adv_estimator == AdvantageEstimator.GRPO:
                                raise NotImplementedError("Only GRPO is implemented for recurrent.")
                            advantage_scalar = compute_1D_grpo_advantage(token_level_rewards=reward_tensor, 
                                                                         index=reward_batch.non_tensor_batch['uid'],
                                                                         use_adv=self.config.algorithm.grpo_use_adv)
                            advantage_scalar = advantage_scalar[sample_index]

                            # apply adv to non-mask tokens
                            response_length = batch.batch['responses'].size(-1)
                            eos_mask = batch.batch['response_mask']
                            advantages = advantage_scalar.unsqueeze(-1).tile([1, response_length]) * eos_mask
                            batch.batch['advantages'] = advantages
                            batch.batch['returns'] = advantages                             
                            # turns of a sample will have the same final reward, now we mapping turns to samples
                            batch.batch['token_level_scores'] = reward_tensor[sample_index]

                            if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                                raise NotImplementedError("KL penalty is not implemented for recurrent.")
                            
                            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']


                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        wsz = self.actor_rollout_wg.world_size
                        if self.config.recurrent.enable:
                            ########
                            # ADD: paddding for actor updating.
                            ########
                            if len(batch) % wsz != 0:
                                from recurrent.utils import graceful_padding, indexing_proto
                                padding_index, no_padding_mask = graceful_padding(len(batch), wsz)
                                # use batch[-1] as padding, masked out
                                batch = indexing_proto(batch, padding_index)
                                batch.batch['attention_mask'][~no_padding_mask, :] = 0
                                batch.batch['response_mask'][~no_padding_mask, :] = 0
                                batch.batch['no_padding_mask'] = no_padding_mask
                                batch.meta_info['padded'] = True
                            else:
                                # still need this to activate recurrent-related code in `update_actor`
                                batch.batch['no_padding_mask'] = torch.ones(len(batch), dtype=torch.bool)

                        # update actor
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            print(batch.batch.keys())
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        # log train sequences
                        if self.config.recurrent.enable:
                            train_sequence_save_limit = int(self.config.trainer.get("train_sequence_save_limit", 32))
                            if train_sequence_save_limit > 0:
                                train_sequence_scores = reward_tensor.sum(-1).detach().cpu().tolist()
                                train_sequence_records = self._build_validation_sequence_records(
                                    source_batch=gen_batch,
                                    output_gen_batch=gen_batch_output,
                                    final_mask=final_mask,
                                    sample_index=sample_index,
                                    scores=train_sequence_scores,
                                    meta_batch=reward_batch,
                                    max_records=train_sequence_save_limit,
                                    reward_sample_details=reward_sample_details,
                                )
                                self._dump_validation_sequences(
                                    sequence_records=train_sequence_records,
                                    dump_path=self._get_train_sequence_dir(),
                                )
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                if batch.meta_info.get('padded', False):
                    from recurrent.utils import indexing_proto
                    batch = indexing_proto(batch, batch.batch['no_padding_mask'])
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
