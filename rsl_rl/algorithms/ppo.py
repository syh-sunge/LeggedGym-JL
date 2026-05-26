# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from rsl_rl.algorithms.base_algorithm import BaseAlgorithm
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

# Type aliases for clarity
DeviceType = Union[str, torch.device]
ActorCriticType = ActorCritic  
StorageType = RolloutStorage  

class PPO(BaseAlgorithm):
    """Proximal Policy Optimization algorithm.
    Supports both standard PPO and SPO (Simple Policy Optimization) modes.
    """
    
    actor_critic: ActorCriticType
    storage: Optional[StorageType]
    optimizer: optim.Optimizer
    transition: RolloutStorage.Transition
    
    clip_param: float
    num_learning_epochs: int
    num_mini_batches: int
    value_loss_coef: float
    entropy_coef: float
    gamma: float
    lam: float
    max_grad_norm: float
    use_clipped_value_loss: bool
    
    desired_kl: Optional[float]
    schedule: str
    learning_rate: float
    use_spo: bool
    device: DeviceType
    
    def __init__(
        self,
        actor_critic: ActorCriticType,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        clip_param: float = 0.2,
        gamma: float = 0.998,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "fixed",
        desired_kl: Optional[float] = 0.01,
        use_spo: bool = False,
        device: DeviceType = 'cpu',
    ) -> None:

        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.use_spo = use_spo  

        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None

        # Main optimizer: actor, critic, and base_std only (NOT danger_evaluator)
        self.optimizer = optim.Adam([
            {'params': self.actor_critic.actor.parameters()},
            {'params': self.actor_critic.critic.parameters()},
            {'params': [self.actor_critic.base_std]},
        ], lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        # =====================================================================
        # [专利核心代码 3]：宏观法官 - 初始化拉格朗日乘子
        # =====================================================================
        self.lambda_danger = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        # 降学习率：防止罚单涨得太快淹没奖励
        self.lambda_optimizer = optim.Adam([self.lambda_danger], lr=1e-4)

        # 安全红线：平均危险指数绝不允许超过 0.2 (20%)
        self.danger_limit = 0.2

        # danger_evaluator uses its own optimizer to avoid gradient clipping interference with actor/critic
        self.danger_optimizer = optim.Adam(
            self.actor_critic.danger_evaluator.parameters(), lr=learning_rate
        )

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: Tuple[int, ...],
        critic_obs_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
    ) -> None:
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, 
            critic_obs_shape, action_shape, self.device
        )

    def test_mode(self) -> None:
        self.actor_critic.test()
    
    def train_mode(self) -> None:
        self.actor_critic.train()

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()

        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions
    
    def process_env_step(
        self, 
        rewards: torch.Tensor, 
        dones: torch.Tensor, 
        infos: Dict[str, Any]
    ) -> None:
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1
            )

        assert self.storage is not None  
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        assert self.storage is not None  
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> Tuple[float, float]:
        assert self.storage is not None
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_lambda = 0.0
        mean_danger_score = 0.0
        mean_dynamic_std = 0.0

        generator = self._get_data_generator()
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:

            rl_loss, danger_loss, surrogate_loss, value_loss, constraint_penalty, violation, danger_score, dynamic_std = self._compute_rl_loss(
                obs_batch, critic_obs_batch, actions_batch, target_values_batch,
                advantages_batch, returns_batch, old_actions_log_prob_batch,
                old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch
            )

            # =====================================================================
            # [专利核心代码 4]：交替优化 (大脑更新 vs 法官更新 vs 占卜更新)
            # =====================================================================
            # 阶段 A：更新大脑网络 (Actor & Critic)，不含 danger_evaluator
            self.optimizer.zero_grad()
            rl_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.actor_critic.critic.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_([self.actor_critic.base_std], self.max_grad_norm)
            self.optimizer.step()

            # 阶段 B：独立更新 danger_evaluator，避免梯度截断干扰 actor/critic
            self.danger_optimizer.zero_grad()
            danger_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.danger_evaluator.parameters(), self.max_grad_norm)
            self.danger_optimizer.step()

            # 阶段 C：更新拉格朗日乘子 (Dual Ascent 对偶上升)
            self.lambda_optimizer.zero_grad()
            current_lambda = F.softplus(self.lambda_danger)
            lambda_loss = -(current_lambda * violation.detach())
            lambda_loss.backward()

            # 强行给法官加限制：梯度截断 + 上限截断
            nn.utils.clip_grad_norm_([self.lambda_danger], 1.0)
            self.lambda_optimizer.step()
            self.lambda_danger.data = torch.clamp(self.lambda_danger.data, max=3.0)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_lambda += current_lambda.item()
            mean_danger_score += danger_score.item()
            mean_dynamic_std += dynamic_std.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        self.mean_lambda = mean_lambda / num_updates
        self.mean_danger_score = mean_danger_score / num_updates
        self.mean_dynamic_std = mean_dynamic_std / num_updates

        print(f"Current Lagrangian Multiplier: {self.mean_lambda:.4f}")

        return mean_value_loss, mean_surrogate_loss

    def _get_data_generator(self) -> Iterator[Tuple]:
        assert self.storage is not None  
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        return generator
    
    def _compute_rl_loss(
        self,
        obs_batch: torch.Tensor,
        critic_obs_batch: torch.Tensor,
        actions_batch: torch.Tensor,
        target_values_batch: torch.Tensor,
        advantages_batch: torch.Tensor,
        returns_batch: torch.Tensor,
        old_actions_log_prob_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
        hid_states_batch: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]],
        masks_batch: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
        actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
        value_batch = self.actor_critic.evaluate(
            critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
        )
        mu_batch = self.actor_critic.action_mean
        sigma_batch = self.actor_critic.action_std
        entropy_batch = self.actor_critic.entropy

        self._adjust_learning_rate(sigma_batch, old_sigma_batch, mu_batch, old_mu_batch)

        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate_loss = self._compute_surrogate_loss(ratio, advantages_batch)
        value_loss = self._compute_value_function_loss(value_batch, returns_batch, target_values_batch)

        # =====================================================================
        # 赋予占卜网络真实的物理监督信号 (独立于 actor/critic 训练)
        # =====================================================================

        # 1. 提取真实的物理位姿极限偏差 (观测布局: ... dof_pos dof_vel actions)
        num_actions = actions_batch.shape[1]
        dof_pos_start = obs_batch.shape[1] - 3 * num_actions
        dof_pos_obs = obs_batch[:, dof_pos_start:dof_pos_start + num_actions]
        target_danger = torch.clamp(torch.abs(dof_pos_obs) - 1.5, 0.0, 1.0).detach()

        # 2. 网络评估
        danger_scores = self.actor_critic.danger_evaluator(obs_batch)

        # 3. 逼迫网络学会真正的危险 (MSE)
        danger_loss = F.mse_loss(danger_scores, target_danger)

        # 4. 基于真实越界算罚金
        mean_danger = target_danger.mean()
        violation = mean_danger - self.danger_limit

        current_lambda = F.softplus(self.lambda_danger)
        constraint_penalty = current_lambda.detach() * violation * 0.01

        # 5. RL loss (不含 danger_loss，danger_loss 由独立 optimizer 处理)
        rl_loss = (surrogate_loss
                   + self.value_loss_coef * value_loss
                   - self.entropy_coef * entropy_batch.mean()
                   + constraint_penalty)

        mean_danger_score = danger_scores.mean().detach()
        mean_dynamic_std = sigma_batch.mean().detach()

        return rl_loss, danger_loss, surrogate_loss, value_loss, constraint_penalty, violation, mean_danger_score, mean_dynamic_std
    
    def _compute_surrogate_loss(self, ratio: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        if self.use_spo:  
            surrogate_loss = -(
                torch.squeeze(advantages) * ratio -
                torch.abs(torch.squeeze(advantages)) * torch.pow(ratio - 1.0, 2) / (2.0 * self.clip_param)
            ).mean()
        else:  
            surrogate = -torch.squeeze(advantages) * ratio
            surrogate_clipped = -torch.squeeze(advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        return surrogate_loss
    
    def _adjust_learning_rate(
        self,
        sigma_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
        mu_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
    ) -> None:
        if self.desired_kl is not None and self.schedule == 'adaptive':
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.e-5) + 
                    (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / 
                    (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1
                )
                kl_mean = torch.mean(kl)

                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.learning_rate
    
    def _compute_value_function_loss(
        self,
        value_batch: torch.Tensor, 
        returns_batch: torch.Tensor, 
        target_values_batch: torch.Tensor,  
    ) -> torch.Tensor:
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns_batch - value_batch).pow(2).mean()
        return value_loss