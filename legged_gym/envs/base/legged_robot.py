from __future__ import annotations

from legged_gym import *
from time import time
import numpy as np
import os

import torch
from torch import Tensor
from typing import Tuple, Dict, List, Callable, Optional, Union, Any

from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.math_utils import wrap_to_pi, torch_rand_float, quat_apply
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg

# Type aliases for common tensor types
ObsBuf = Tensor  # Shape: (num_envs, obs_dim)
Action = Tensor  # Shape: (num_envs, num_actions)
Reward = Tensor  # Shape: (num_envs,)
EnvIds = Tensor  # Shape: (num_reset_envs,) - integer tensor of environment indices


class LeggedRobot(BaseTask):
    #初始化环境，为神经网络训练做好准备
    def __init__(
        self,
        cfg: LeggedRobotCfg,
        sim_params: dict[str, Any],
        sim_device: str | int,
        headless: bool
    ) -> None:
        """Initialize the legged robot environment.
        
        Parses the configuration, creates the simulation environment (including terrain
        and robot instances), and initializes PyTorch buffers for training.
        """
        # === CONFIG VALIDATION ===
        assert hasattr(cfg, 'env'), (
            f"Config missing required 'env' section. "
            f"Check that cfg is a valid LeggedRobotCfg instance. "
            f"Got type: {type(cfg).__name__}"
        )
        assert hasattr(cfg.env, 'num_observations'), (
            f"Config.env missing 'num_observations'. "
            f"Required for observation buffer allocation. "
            f"Available env attributes: {dir(cfg.env)}"
        )
        assert hasattr(cfg.env, 'num_actions'), (
            f"Config.env missing 'num_actions'. "
            f"Required for action buffer allocation. "
            f"Available env attributes: {dir(cfg.env)}"
        )
        assert cfg.env.num_observations > 0, (
            f"Config.env.num_observations must be positive, got {cfg.env.num_observations}. "
            f"Update your config to specify a valid observation dimension."
        )
        assert cfg.env.num_actions > 0, (
            f"Config.env.num_actions must be positive, got {cfg.env.num_actions}. "
            f"Update your config to specify a valid action dimension."
        )
        assert hasattr(cfg, 'normalization'), (
            f"Config missing 'normalization' section. "
            f"Required for observation/action scaling. "
            f"Check cfg.normalization configuration."
        )
        assert hasattr(cfg.normalization, 'clip_observations'), (
            f"Config.normalization missing 'clip_observations'. "
            f"Required for observation clipping. "
            f"Add: cfg.normalization.clip_observations = 100.0"
        )
        assert hasattr(cfg.normalization, 'clip_actions'), (
            f"Config.normalization missing 'clip_actions'. "
            f"Required for action clipping. "
            f"Add: cfg.normalization.clip_actions = 100.0"
        )
        
        self.cfg: LeggedRobotCfg = cfg
        self.init_done: bool = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, sim_device, headless)
        
        # === SIMULATOR INITIALIZATION VALIDATION ===
        assert hasattr(self, 'num_envs'), (
            "Simulator initialization failed: 'num_envs' not set. "
            "Check that BaseTask.__init__() was called and simulator created environments."
        )
        assert self.num_envs > 0, (
            f"Invalid num_envs: {self.num_envs}. "
            f"Simulator must create at least one environment."
        )
        assert hasattr(self, 'num_actions'), (
            f"'num_actions' not set. "
            f"Expected cfg.env.num_actions={cfg.env.num_actions}. "
            f"Check simulator initialization."
        )
        assert hasattr(self, 'num_obs'), (
            f"'num_obs' not set. "
            f"Expected cfg.env.num_observations={cfg.env.num_observations}. "
            f"Check simulator initialization."
        )
        
        # 创建数据缓存区
        self._init_buffers()
        # 注册所有的reward函数
        self._prepare_reward_function()
        self.init_done = True

    #接收算法生成的动作，驱动g1的电机，返回观测值和奖励
    def step(self, actions: Action) -> Tuple[ObsBuf, ObsBuf | None, Reward, Tensor, Dict[str, Any]]:
        # === ACTION SHAPE VALIDATION ===
        expected_shape = (self.num_envs, self.num_actions)
        assert actions.shape == expected_shape, (
            f"Action shape mismatch: expected {expected_shape}, got {actions.shape}. "
            f"Actions must have shape (num_envs={self.num_envs}, num_actions={self.num_actions}). "
            f"Check your policy output or action preprocessing."
        )
        assert actions.dtype == torch.float32, (
            f"Actions must be float32, got {actions.dtype}. "
            f"Convert with: actions = actions.float()"
        )

        #进行动作预处理 将神经网络的输出映射到真实关节
        actions = self._pre_sim_step(actions)

        #simulator.step将动作传给底层的物理引擎，驱动g1的电机
        self.simulator.step(actions)

        # 把“物理状态” → “RL需要的数据”
        self.post_physics_step()

        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        #特权观察值也进行数值截断，将数值严格限制在[-clip_obs, clip_obs]范围内
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(
                self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    #在物理引擎完成一次动作后调用 负责处理所有的逻辑判断和数据更新
    def post_physics_step(self) -> None:
        self.episode_length_buf += 1
        self.common_step_counter += 1

        #通知底层仿真器完成了一步物理仿真，进行同步更新
        self.simulator.post_physics_step() 
        self._post_physics_step_callback()  

        # compute observations, rewards, resets, ...
        #判别与奖惩
        self.check_termination() # 检查机器人是否死了
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids) # 将死掉的机器人重开
        self.simulator.update_sensors() # 用来生成obs
        self.compute_observations()  #生成下一帧的输入
        
        if self.debug:
            self.simulator.draw_debug_vis()

    #检查终止条件并且更新缓冲区
    def check_termination(self) -> None:
        # if the dim of link_contact_forces is 4, then it has history (IsaacLab). shape [N, T, B, 3] (N: num_envs, T: history length, B: number of links with contact sensors)
        if len(self.simulator.link_contact_forces.shape) == 4:
            self.terminated_bodies_force_norm = torch.max(torch.norm(self.simulator.link_contact_forces[:, :, self.simulator.termination_contact_indices, :], dim=-1), dim=1)[0]
            self.penalized_bodies_force_norm = torch.max(torch.norm(self.simulator.link_contact_forces[:, :, self.simulator.penalized_contact_indices, :], dim=-1), dim=1)[0]
            self.feet_force_norm = torch.max(torch.norm(self.simulator.link_contact_forces[:, :, self.simulator.feet_contact_indices, :], dim=-1), dim=1)[0]
            self.feet_max_force_z = torch.max(self.simulator.link_contact_forces[:, :, self.simulator.feet_contact_indices, 2], dim=1)[0]
        else:
            self.terminated_bodies_force_norm = torch.norm(self.simulator.link_contact_forces[:, self.simulator.termination_contact_indices, :], dim=-1)
            self.penalized_bodies_force_norm = torch.norm(self.simulator.link_contact_forces[:, self.simulator.penalized_contact_indices, :], dim=-1)
            self.feet_force_norm = torch.norm(self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, :], dim=-1)
            self.feet_max_force_z = self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2]
        fail_buf = torch.any(self.terminated_bodies_force_norm > 10.0, dim=1)
        
        fail_buf |= self.simulator.projected_gravity[:, 2] > self.cfg.env.max_projected_gravity
        
        self.fail_buf += fail_buf
        self.time_out_buf = self.episode_length_buf > self.max_episode_length  # no terminal reward for time-outs
        
        self.reset_buf = (
            (self.fail_buf > self.cfg.env.fail_to_terminal_time_s / self.dt)
            | self.time_out_buf
        )

    #更新终止条件并重置缓冲区，为env_ids收尸
    def reset_idx(self, env_ids: EnvIds) -> None:
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length ==0):
            self._update_command_curriculum(env_ids)

        #状态重置
        self._resample_commands(env_ids)
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self.simulator.reset_idx(env_ids) #将上述重置的数据写入物理仿真引擎

        # reset buffers 重置缓存区
        self.llast_actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.actions[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.fail_buf[env_ids] = 0

        # fill extras
        # 数据统计
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(
                self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(
                self.simulator.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

    #计算奖励根据配置中定义的奖励函数和权重计算每个环境的奖励值，并更新奖励缓冲区和累计奖励统计。
    def compute_reward(self) -> None:
        self.rew_buf[:] = 0. # 每一帧都重新计算
        # 遍历所有的reward项 ：reward = 多个子 reward 的加权和
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination(
            ) * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    # def compute_reward(self):

    #     # =========================
    #     # 初始化
    #     # =========================
    #     self.rew_buf[:] = 0.0

    #     obs = self.obs_buf

    #     base_ang_vel = obs[:, 0:3]
    #     projected_gravity = obs[:, 3:6]
    #     commands = obs[:, 6:9]

    #     # ⚠️ 目前没有真实速度（临时方案）
    #     lin_vel_x = commands[:, 0]

    #     actions = obs[:, -12:]

    #     # =========================
    #     # 1️⃣ tracking（降低权重，避免恒大）
    #     # =========================
    #     rew_tracking_lin = torch.exp(-(lin_vel_x - commands[:, 0])**2 / 0.5)
    #     rew_tracking_ang = torch.exp(-(commands[:, 2] - base_ang_vel[:, 2])**2 / 0.5)

    #     # =========================
    #     # 2️⃣ forward（核心驱动）
    #     # =========================
    #     rew_forward = lin_vel_x

    #     # 停着惩罚（加强）
    #     rew_stand = (torch.abs(lin_vel_x) < 0.1).float() * (-0.5)

    #     # =========================
    #     # 3️⃣ 姿态（加强约束）
    #     # =========================
    #     rew_orientation = -torch.sum(projected_gravity[:, :2]**2, dim=1)

    #     # =========================
    #     # 4️⃣ 平滑（更重要）
    #     # =========================
    #     rew_action_rate = -torch.sum((actions - self.last_actions)**2, dim=1)

    #     # =========================
    #     # 5️⃣ torque（加强）
    #     # =========================
    #     if hasattr(self, "torques"):
    #         rew_torques = -torch.sum(self.torques**2, dim=1)
    #     else:
    #         rew_torques = 0.0

    #     # =========================
    #     # 🔥 汇总（重新平衡）
    #     # =========================
    #     self.rew_buf += 1.0 * rew_tracking_lin
    #     self.rew_buf += 0.3 * rew_tracking_ang
    #     self.rew_buf += 0.5 * rew_forward

    #     self.rew_buf += 2.0 * rew_stand   # ❗ 强惩罚停着

    #     self.rew_buf += 0.5 * rew_orientation

    #     self.rew_buf += -0.01 * rew_action_rate
    #     self.rew_buf += -0.0005 * rew_torques

    #     # =========================
    #     # 🔥 关键：归一化（避免reward过大）
    #     # =========================
    #     self.rew_buf /= 3.0

    #     return self.rew_buf


    # 感知系统 ：负责把物理引擎中的复杂的原始数据转换为神经网络可以理解的特征向量（生成obs）
    def compute_observations(self) -> None:
        # 普通观测：机器人通过传感器可以获得的数据
        self.obs_buf = torch.cat((self.simulator.base_lin_vel * self.obs_scales.lin_vel,                    # 3 基座线速度
                                    self.simulator.projected_gravity,                                         # 3 重力投影
                                    self.simulator.base_ang_vel * self.obs_scales.ang_vel,                   # 3 基座角速度
                                    self.commands[:, :3] * self.commands_scale,                   # 3 命令：用户期望的x速度 y速度和偏航角速度
                                    (self.simulator.dof_pos - self.simulator.default_dof_pos) 
                                      * self.obs_scales.dof_pos, # num_dofs 关节位置相对于默认位置的偏差
                                    self.simulator.dof_vel * self.obs_scales.dof_vel,                         # num_dofs 关节速度
                                    self.actions                                                    # num_actions 上一次动作
                                    ), dim=-1)
        # 高度采样
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.simulator.base_pos[:, 2].unsqueeze(
                1) - 0.5 - self.simulator.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            self.obs_buf = torch.cat((self.obs_buf, heights), dim=-1)

        # === OBSERVATION BUFFER VALIDATION ===
        assert self.obs_buf.shape[1] == self.num_obs, (
            f"Observation buffer size mismatch: expected {self.num_obs}, got {self.obs_buf.shape[1]}. "
            f"Check compute_observations() implementation matches cfg.env.num_observations. "
        )

        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - \
                             1) * self.noise_scale_vec

        # 特权观测
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.cat(
                (
                    self.simulator.base_lin_vel * self.obs_scales.lin_vel,
                    self.simulator.base_ang_vel * self.obs_scales.ang_vel,
                    self.simulator.projected_gravity,
                    self.commands[:, :3] * self.commands_scale,
                    (self.simulator.dof_pos - self.simulator.default_dof_pos) * \
                     self.obs_scales.dof_pos,
                    self.simulator.dof_vel * self.obs_scales.dof_vel,
                    self.actions,
                    self.last_actions,
                    self.simulator.dr_friction_values,        # 1
                    self.simulator.dr_added_base_mass,        # 1
                    self.simulator.dr_base_com_bias,          # 3
                    self.simulator.dr_rand_push_vels[:, :2],  # 2
                ),
                dim=-1,
            )
            if self.cfg.terrain.measure_heights:
                heights = torch.clip(self.simulator.base_pos[:, 2].unsqueeze(
                    1) - 0.5 - self.simulator.measured_heights, -1, 1.) * self.obs_scales.height_measurements
                self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, heights), dim=-1)

    def set_viewer_camera(self, pos: np.ndarray, lookat: np.ndarray) -> None:
        self.simulator.set_viewer_camera(eye=pos, target=lookat)

    # ------------- Callbacks (Protected Function) --------------
    
    def _pre_sim_step(self, actions: Action) -> Action:
        # 动作裁减：将神经网络输出的动作限制在一定范围内
        clip_actions = self.cfg.normalization.clip_actions
        actions = torch.clip(
            actions, -clip_actions, clip_actions).to(self.device)
        
        # update history of actions
        self.llast_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.actions[:] = actions[:]
        if not self.debug and not self.headless:
            pos = self.simulator.base_pos[0].cpu().numpy() + np.array(self.cfg.viewer.pos)
            lookat = self.simulator.base_pos[0].cpu().numpy() + np.array(self.cfg.viewer.lookat)
            self.set_viewer_camera(pos, lookat)
        
        return actions
    
    def _update_terrain_curriculum(self, env_ids: EnvIds) -> None:
        if not self.init_done:
            return
        distance = torch.norm(
            self.simulator.base_pos[env_ids, :2] - self.simulator.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.simulator._terrain.env_length / 2
        move_down = (distance < torch.norm(
            self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        
        self.simulator.update_terrain_curriculum(env_ids, move_up, move_down)
    
    def _reset_dofs(self, env_ids: EnvIds) -> None:
        dof_pos = torch.zeros((len(env_ids), self.num_actions), dtype=torch.float, 
                              device=self.device, requires_grad=False)
        dof_vel = torch.zeros((len(env_ids), self.num_actions), dtype=torch.float, 
                              device=self.device, requires_grad=False)
        dof_pos[:, :] = self.simulator.default_dof_pos[:] + \
            torch_rand_float(-0.2, 0.2, (len(env_ids), self.num_actions), self.device)
        self.simulator.reset_dofs(env_ids, dof_pos, dof_vel)
    
    def _reset_root_states(self, env_ids: EnvIds) -> None:
        if self.simulator.custom_origins:
            base_pos = self.simulator.base_init_pos.reshape(1, -1).repeat(len(env_ids), 1)
            base_pos += self.simulator.env_origins[env_ids]
            base_pos[:, :2] += torch_rand_float(-0.5, 0.5, (len(env_ids), 2), device=self.device) 
        else:
            base_pos = self.simulator.base_init_pos.reshape(1, -1).repeat(len(env_ids), 1)
            base_pos += self.simulator.env_origins[env_ids]
        base_quat = self.simulator.base_init_quat.reshape(1, -1).repeat(len(env_ids), 1)
        base_lin_vel = torch_rand_float(-0.5, 0.5, (len(env_ids), 3), self.device)
        base_ang_vel = torch_rand_float(-0.5, 0.5, (len(env_ids), 3), self.device)
        self.simulator.reset_root_states(env_ids, 
                                         base_pos, 
                                         base_quat, 
                                         base_lin_vel, 
                                         base_ang_vel)

    def _post_physics_step_callback(self) -> None:
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.simulator.base_quat, self.forward_vec)
            self.heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(
                0.5 * wrap_to_pi(self.commands[:, 3] - self.heading), self.cfg.commands.ranges.ang_vel_yaw[0], 
                                                                 self.cfg.commands.ranges.ang_vel_yaw[1])

        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self.simulator.push_robots()
        if self.cfg.domain_rand.push_links and (self.common_step_counter % self.cfg.domain_rand.push_links_interval == 0):
            self.simulator.push_links()
    
    def _resample_commands(self, env_ids: EnvIds) -> None:
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids),1), self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids),1), self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        
        if np.random.rand() < self.cfg.commands.zero_cmd_prob:
            self.commands[env_ids, :3] *= 0.0  
        
        self.commands[env_ids, :3] *= (torch.norm(
            self.commands[env_ids, :3], dim=1) > 0.2).unsqueeze(1)

    def _update_command_curriculum(self, env_ids: EnvIds) -> None:
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > \
                self.cfg.commands.curriculum_threshold * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(
                self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(
                self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)

    def _get_noise_scale_vec(self) -> Tensor:
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * \
            noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * \
            noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.  # commands
        noise_vec[12:24] = noise_scales.dof_pos * \
            noise_level * self.obs_scales.dof_pos
        noise_vec[24:36] = noise_scales.dof_vel * \
            noise_level * self.obs_scales.dof_vel
        noise_vec[36:48] = 0.  # previous actions
        if self.cfg.terrain.measure_heights:
            noise_vec[48:235] = noise_scales.height_measurements * noise_level * self.obs_scales.height_measurements
        return noise_vec

    # ----------------------------------------
    def _init_buffers(self) -> None:
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec()
        self.forward_vec = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=torch.float
        )
        self.forward_vec[:, 0] = 1.0
        self.fail_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device, requires_grad=False)
        
        assert hasattr(self.cfg.commands, 'num_commands'), (
            f"Config.commands missing 'num_commands'. "
        )
        self.commands = torch.zeros(
            (self.num_envs, self.cfg.commands.num_commands), device=self.device, dtype=torch.float)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
                                           device=self.device, dtype=torch.float,
                                           requires_grad=False)
        
        self.actions = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device, dtype=torch.float)
        self.last_actions = torch.zeros_like(self.actions)
        self.llast_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)  
        
        assert hasattr(self.simulator, 'feet_indices'), (
            "Simulator missing 'feet_indices' attribute."
        )
        assert len(self.simulator.feet_indices) > 0, (
            f"Simulator.feet_indices is empty. "
        )
        self.feet_air_time = torch.zeros(
            (self.num_envs, len(self.simulator.feet_indices)), device=self.device, dtype=torch.float)
        self.last_contacts = torch.zeros((self.num_envs, len(self.simulator.feet_indices)), device=self.device, dtype=torch.int)

    def _prepare_reward_function(self) -> None:
        assert len(self.reward_scales) > 0, (
            "No reward scales defined in config. "
        )
        
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale ==0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name =="termination":
                continue
            self.reward_names.append(name)
            method_name = '_reward_' + name
            
            assert hasattr(self, method_name), (
                f"Reward function '{method_name}' not found for reward scale '{name}'."
            )
            self.reward_functions.append(getattr(self, method_name))

        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def _parse_cfg(self, cfg: LeggedRobotCfg) -> None:
        assert hasattr(cfg, 'sim')
        assert hasattr(cfg.sim, 'dt')
        assert hasattr(cfg, 'control')
        assert hasattr(cfg.control, 'decimation')
        assert cfg.sim.dt > 0
        assert cfg.control.decimation >= 1
        
        self.dt = self.cfg.sim.dt * self.cfg.control.decimation
        self.debug = self.cfg.env.debug
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', "trimesh"]:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
        self.cfg.domain_rand.push_links_interval = np.ceil(self.cfg.domain_rand.push_links_interval_s / self.dt)
        
    # ------------ reward functions----------------
    def _reward_lin_vel_z(self) -> Reward:
        return torch.square(self.simulator.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> Reward:
        return torch.sum(torch.square(self.simulator.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> Reward:
        return torch.sum(torch.square(self.simulator.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> Reward:
        base_height = torch.mean(self.simulator.base_pos[:, 2].unsqueeze(
            1) - self.simulator.measured_heights, dim=1)
        rew = torch.square(base_height - self.cfg.rewards.base_height_target)
        return rew

    def _reward_torques(self) -> Reward:
        return torch.sum(torch.square(self.simulator.torques), dim=1)

    def _reward_dof_vel(self) -> Reward:
        return torch.sum(torch.square(self.simulator.dof_vel), dim=1)
    
    def _reward_dof_power(self) -> Reward:
        return torch.sum(torch.abs(self.simulator.torques * self.simulator.dof_vel), dim=1)

    def _reward_dof_acc(self) -> Reward:
        return torch.sum(torch.square((self.simulator.last_dof_vel - 
                                       self.simulator.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self) -> Reward:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_action_smoothness(self) -> Reward:
        action_smoothness_cost = torch.sum(torch.square(
            self.actions - 2*self.last_actions + self.llast_actions), dim=-1)
        return action_smoothness_cost

    def _reward_collision(self) -> Reward:
        rew = torch.sum(1.*(self.penalized_bodies_force_norm > 10.0), dim=1)
        return rew

    def _reward_termination(self) -> Reward:
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self) -> Reward:
        out_of_limits = -(self.simulator.dof_pos - self.simulator.dof_pos_limits[:, 0]).clip(max=0.)  
        out_of_limits += (self.simulator.dof_pos - self.simulator.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_torque_limits(self) -> Reward:
        return torch.sum((torch.abs(self.simulator.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self) -> Reward:
        lin_vel_error = torch.sum(torch.square(
            self.commands[:, :2] - self.simulator.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self) -> Reward:
        ang_vel_error = torch.square(
            self.commands[:, 2] - self.simulator.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self) -> Reward:
        contact = self.feet_max_force_z > 10.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - self.cfg.rewards.feet_air_time_threshold) * first_contact, dim=1)
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.2
        self.feet_air_time *= ~contact_filt
        return rew_airTime

    def _reward_feet_swing_height(self) -> Reward:
        contacts = self.feet_max_force_z > 10.0
        swing_mask = ~contacts
        foot_height_error = torch.clip(
            self.cfg.rewards.feet_swing_height_target -
            self.simulator.feet_pos[:, :, 2], min=0.
        )
        return torch.sum(foot_height_error * swing_mask, dim=1)

    def _reward_dof_vel_stand_still(self) -> Reward:
        return torch.sum(torch.abs(self.simulator.dof_vel), dim=1) * (torch.norm(self.commands[:, :3], dim=1) < 0.2)

    def _reward_dof_pos_stand_still(self) -> Reward:
        return torch.sum(torch.square(self.simulator.dof_pos - self.simulator.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :3], dim=1) < 0.2)
    
    def _reward_feet_contact_stand_still(self) -> Reward:
        contacts = self.feet_max_force_z > 10.0
        full_contact = torch.sum(1.*contacts, dim=1)==len(self.simulator.feet_contact_indices)
        return 1.0 * full_contact * (torch.norm(self.commands[:, :3], dim=1) < 0.2)
    
    def _reward_dof_close_to_default(self) -> Reward:
        return torch.sum(torch.square(self.simulator.dof_pos - self.simulator.default_dof_pos), dim=1)
    
    def _reward_dof_close_to_default_stand_still(self) -> Reward:
        return torch.sum(torch.square(self.simulator.dof_pos - self.simulator.default_dof_pos), dim=1) \
                * (torch.norm(self.commands[:, :3], dim=1) < 0.2)

    def _reward_foot_clearance(self) -> Reward:
        foot_vel_xy_norm = torch.norm(self.simulator.feet_vel[:, :, :2], dim=-1)
        clearance_error = torch.sum(
            foot_vel_xy_norm * torch.square(
                self.simulator.feet_pos[:, :, 2] -
                self.cfg.rewards.foot_clearance_target -
                self.cfg.rewards.foot_height_offset
            ), dim=-1
        )
        return torch.exp(-clearance_error / self.cfg.rewards.foot_clearance_tracking_sigma)
    
    def _reward_foot_landing_vel(self) -> Reward:
        z_vels = self.simulator.feet_vel[:, :, 2]
        contacts = self.feet_max_force_z > 10.0
        about_to_land = ((self.simulator.feet_pos[:, :, 2] -
                          self.cfg.rewards.foot_height_offset) <
                         self.cfg.rewards.about_landing_threshold) & (~contacts) & (z_vels < 0.0)
        landing_z_vels = torch.where(
            about_to_land, z_vels, torch.zeros_like(z_vels))
        reward = torch.sum(torch.square(landing_z_vels), dim=1)
        return reward
    
    def _reward_keep_balance(self) -> Reward:
        return torch.ones(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
    
    def _reward_foot_acc(self) -> Reward:
        foot_acc = (self.simulator.feet_vel - self.simulator.last_feet_vel) / self.dt
        return torch.sum(torch.square(foot_acc), dim=(1, 2))
    
    def _reward_feet_slip(self) -> Reward:
        foot_vel_xy_norm = torch.norm(self.simulator.feet_vel[:, :, :2], dim=-1)
        contacts = self.feet_max_force_z > 10.0
        slip_penalty = torch.sum(foot_vel_xy_norm * contacts, dim=1)
        return slip_penalty
    
    def _reward_no_fly(self) -> Reward:
        contacts = self.feet_max_force_z > 10.0
        single_contact = torch.sum(1.*contacts, dim=1)==1
        return 1.*single_contact
    
    def _reward_feet_stumble(self):
        if len(self.simulator.link_contact_forces.shape) == 4:
            feet_max_norm_xy = torch.max(torch.norm(self.simulator.link_contact_forces[:, :, self.simulator.feet_contact_indices, :2], dim=-1), dim=1)[0]
            feet_max_force_z = torch.max(torch.abs(self.simulator.link_contact_forces[:, :, self.simulator.feet_contact_indices, 2]), dim=1)[0]
        else:
            feet_max_norm_xy = torch.norm(self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, :2], dim=-1)
            feet_max_force_z = torch.abs(self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, 2])

        rew = torch.any(feet_max_norm_xy > 4 *feet_max_force_z, dim=1)
        return rew.float()
    
    # =====================================================================
    # [修复] 新加的奖励函数：惩罚脚部接触力过大（修复了提取接触力的变量名）
    # =====================================================================
    def _reward_feet_contact_forces(self):
        # 必须使用 self.simulator.link_contact_forces
        if len(self.simulator.link_contact_forces.shape) == 4:
            foot_forces = torch.max(torch.norm(self.simulator.link_contact_forces[:, :, self.simulator.feet_contact_indices, :], dim=-1), dim=1)[0]
        else:
            foot_forces = torch.norm(self.simulator.link_contact_forces[:, self.simulator.feet_contact_indices, :], dim=-1)
        
        # 设定一个安全阈值
        max_force_limit = 300.0
        
        # 截断，只惩罚超出红线的部分
        excess_force = torch.clip(foot_forces - max_force_limit, min=0.)
        
        return torch.sum(excess_force, dim=1)