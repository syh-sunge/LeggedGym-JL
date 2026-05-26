# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

# 总结：数据流是怎么走的？
# 输入：机器人现在的姿态 obs。
# Actor：obs  神经网络  动作均值 mean。
# Noise：mean + std 随机采样  最终发给电机的指令 action。实现了rl的探索
# Critic：obs  神经网络  分数 V。
# 训练过程：如果 V 变高了，就奖励刚才产生这个 action 的神经网络参数。

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.nn.modules import rnn


class ActorCritic(nn.Module):
    is_recurrent: bool = False
    
    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: List[int] = [256, 256, 256],
        critic_hidden_dims: List[int] = [256, 256, 256],
        activation: str = 'elu',
        init_noise_std: float = 1.0,
        clip_actions: float = 100.0,
        **kwargs: Any
    ) -> None:
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super().__init__()

        activation = get_activation(activation)

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs

        # =====================================================================
        # 1. Actor 网络 (负责输出期望动作 mean)
        # =====================================================================
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        actor_layers.append(nn.Hardtanh(max_val=clip_actions, min_val=-clip_actions))
        self.actor = nn.Sequential(*actor_layers)

        # =====================================================================
        # 2. Critic 网络 (负责输出状态估值 V)
        # =====================================================================
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        # =====================================================================
        # [专利核心代码 1]：微观防爆 - 态势感知与危险评估网络 (Danger Evaluator)
        # =====================================================================
        self.danger_evaluator = nn.Sequential(
            nn.Linear(mlp_input_dim_a, 64),
            nn.ELU(),
            nn.Linear(64, num_actions),
            nn.Sigmoid()  # 强行压缩到 [0, 1]，代表当前每个关节的危险概率
        )
        
        # 基础探索方差 (取代原本固定的 self.std)
        self.base_std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution: Optional[Normal] = None
        Normal.set_default_validate_args = False
        
        # 压缩系数：最高压缩掉 50% 的方差，给初期的狗子留点探索的活路
        self.compression_factor = 0.2

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        print(f"Danger Evaluator: {self.danger_evaluator}")

    @staticmethod
    def init_weights(sequential: nn.Sequential, scales: List[float]) -> None:
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def reset(self, dones: Optional[torch.Tensor] = None) -> None:
        pass

    def forward(self) -> None:
        raise NotImplementedError
    
    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev
    
    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)
    
    @property
    def std(self) -> torch.Tensor:
        return self.base_std

    # =====================================================================
    # [专利核心代码 2]：雅可比流形方差投影 (动态生成方差)
    # =====================================================================
    def update_distribution(self, observations: torch.Tensor) -> None:
        mean = self.actor(observations)
        
        # 1. 评估危险指数
        danger_scores = self.danger_evaluator(observations)
        
        # 2. 动态压缩方差 (增加 clamp 防止方差过小导致 NaN 崩溃)
        dynamic_std = torch.clamp(self.base_std * (1.0 - self.compression_factor * danger_scores.detach()), min=0.05)
        
        # 3. 生成属于当前状态的专属高斯分布
        self.distribution = Normal(mean, mean*0. + dynamic_std)

    def act(self, observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.update_distribution(observations)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        value = self.critic(critic_observations)
        return value

def get_activation(act_name: str) -> Optional[nn.Module]:
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None

def init_orhtogonal(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, 0.01)
        m.bias.data.fill_(0.)

def init_normal(module: nn.Module) -> None:
    if type(module) == nn.Linear:
        nn.init.normal_(module.weight, mean=0, std=0.01)
        nn.init.zeros_(module.bias)

def init_constant(module: nn.Module) -> None:
    if type(module) == nn.Linear:
        nn.init.constant_(module.weight, 1)
        nn.init.zeros_(module.bias)

def init_xavier(module: nn.Module) -> None:
    if type(module) == nn.Linear:
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)