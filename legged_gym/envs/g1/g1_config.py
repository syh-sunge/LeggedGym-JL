from legged_gym import *
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfgPPO
from legged_gym.envs.base.common_cfgs import G1Flat12DofCommonCfg


class G1RoughCfg(G1Flat12DofCommonCfg):

    # #强行覆盖继承的dt和decimation
    # class sim(G1Flat12DofCommonCfg.sim):
    #     dt = 0.002
    
    # class control(G1Flat12DofCommonCfg.control):
    #     decimation = 10

    # 解开注释，换成中庸之道
    class sim(G1Flat12DofCommonCfg.sim):
        dt = 0.004  # 比 0.005 稳，比 0.002 快一倍
    
    class control(G1Flat12DofCommonCfg.control):
        decimation = 5  # 0.004 * 5 = 0.02秒，保持 50Hz 大脑频率不变

    class env(G1Flat12DofCommonCfg.env):
        num_observations = 47
        num_privileged_obs = 50
        num_actions = 12

    class domain_rand(G1Flat12DofCommonCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.1, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1., 3.]
        push_robots = True
        push_interval_s = 5
        max_push_vel_xy = 1.5

    class rewards(G1Flat12DofCommonCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.78

        class scales(G1Flat12DofCommonCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            # orientation = -1.0
            base_height = -10.0
            #加大关节加速度惩罚
            # dof_acc = -2.5e-7
            dof_acc = -1.0e-6
            #加大关节位置惩罚
            # dof_vel = -1e-3
            dof_vel = -2e-3
            feet_air_time = 0.0
            collision = 0.0
            #动作变化率惩罚，鼓励动作平滑
            # action_rate = -0.01
            action_rate = -0.02
            dof_pos_limits = -5.0
            alive = 0.15
            hip_pos = -1.0
            contact_no_vel = -0.2
            feet_swing_height = -20.0
            contact = 0.18
            # # 激活我们刚刚手写的接触力惩罚（负数越小惩罚越狠）
            # feet_contact_forces = -0.01
            # 1. 强迫它挺直腰板！(惩罚身体在XY轴的倾斜角度)
            orientation = -5.0 
            
            # 2. 强迫它保持初始的优雅站姿！(惩罚关节过度偏离默认角度)
            # 这一项极其重要！能解决各种“内八字”、“外八字”、“罗圈腿”！
            dof_pos = -0.5 
            
            # 3. 强迫它把脚抬起来！(如果你发现它在地上摩擦)
            # 注意：这个通常需要配合 target_feet_height 一起用
            # feet_swing_height = -20.0


# class G1RoughCfgPPO(LeggedRobotCfgPPO):
#     class policy:
#         init_noise_std = 0.8
#         actor_hidden_dims = [32]
#         critic_hidden_dims = [32]
#         activation = 'elu'
#         rnn_type = 'lstm'
#         rnn_hidden_size = 64
#         rnn_num_layers = 1

#     class algorithm(LeggedRobotCfgPPO.algorithm):
#         entropy_coef = 0.01

#     class runner(LeggedRobotCfgPPO.runner):
#         policy_class_name = "ActorCriticRecurrent"
#         max_iterations = 10000
#         run_name = ''
#         experiment_name = 'g1'

class G1RoughCfgPPO(LeggedRobotCfgPPO):
    class policy:
        init_noise_std = 0.5
        actor_hidden_dims = [32]
        critic_hidden_dims = [32]
        activation = 'elu'
        # 删掉或者注释掉下面这三行！不要用 LSTM 了！
        # rnn_type = 'lstm'
        # rnn_hidden_size = 64
        # rnn_num_layers = 1

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        # 【最关键的一步】把 Recurrent 去掉！
        policy_class_name = "ActorCritic" 
        max_iterations = 10000
        run_name = ''
        experiment_name = 'g1'