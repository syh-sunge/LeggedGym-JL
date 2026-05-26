from typing import Dict, List, Tuple
from .base_config import BaseConfig

# Type aliases for common config patterns
RewardScales = Dict[str, float]
PDGains = Dict[str, float]

class LeggedRobotCfg(BaseConfig):
    class env:
        num_envs: int = 4096 # 并行环境数量
        num_observations: int = 48 # 观测向量的大小 
        num_privileged_obs: int = None # 如果不为 None，step() 将返回 priviledge_obs_buf (用于不对称训练的 critic 观测)。 
                                           # 否则返回 None 
        num_actions: int = 12 # 动作向量的大小
        send_timeouts: bool = True # 向算法发送超时信息
        episode_length_s: int = 20 # 回合长度（秒）
        env_spacing: float = 2.0 # 场景中环境之间的间距，仅适用于平面
        fail_to_terminal_time_s: float = 0.1 # 失败状态导致环境重置前的时间，参考 https://github.com/limxdynamics/tron1-rl-isaacgym/tree/master
        debug: bool = False # 在模拟器中启用调试绘制
        debug_draw_height_points_around_base: bool = False # 获取基座周围的高度测量值
        debug_draw_height_points_around_feet: bool = False # 获取足端周围的高度测量值 (每个足端周围 9 个点，参见 terrain.measured_points_x/y)
        debug_draw_terrain_height_points: bool = False # 绘制地形的所有高度点
        debug_draw_terrain_edge_points: bool = False # 绘制地形的边缘点，可用于奖励设计
        debug_draw_key_body_points: bool = False # 绘制模仿任务的关键身体点
        debug_draw_depth_images: bool = False # 绘制来自深度相机传感器的深度图像
        max_projected_gravity: float = -0.1 # z 轴允许的最大投影重力
        
    class terrain:
        
        # heightfield 使用高度样本网格来表示地形，会创建大量点
        # trimesh 直接创建地形网格，与 heightfield 相比减少了三角形数量
        mesh_type: str = 'plane' # plane (平面), heightfield (高度场), trimesh (三角网格)
        simplify_mesh: bool = True # 是否通过合并共面三角形来简化网格，仅适用于 trimesh
        plane_length: float = 200.0 # [m]. 平面大小默认 200x200x10
        horizontal_scale: float = 0.1 # [m] x 和 y 方向高度样本之间的距离
        vertical_scale: float = 0.005 # [m] z 方向高度样本之间的距离
        border_size: int = 5 # [m] 地形周围边界的长度
        border_height: float = 1.0 # [m] 地形周围边界的高度
        curriculum: bool = False # 是否使用地形课程学习，从简单地形开始并逐渐增加难度
        static_friction: float = 1.0 # 地形的静态摩擦系数
        dynamic_friction: float = 1.0 # 地形的动态摩擦系数
        restitution: float = 0.0 # 地形的恢复系数
        # 仅限粗糙地形：
        # 获取足端周围的地形高度信息 (默认：足端周围 9 个点)，measure_
        # x  x   x
        # x F(x) x
        # x  x   x (x: 高度点, F: 足端位置)
        obtain_terrain_info_around_feet: bool = False
        measure_heights: bool = False # 获取高度测量值
        # 基座周围采样高度的位置 (相对于机器人基座)
        measured_points_x: List[float] = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m 矩形 (不含中心线)
        measured_points_y: List[float] = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        selected: bool = False # 选择单一地形类型并传递所有参数
        terrain_kwargs = None # 所选地形的参数字典
        max_init_terrain_level: int = 1 # 初始课程等级
        terrain_length: float = 6.0 # [m] 每个子地形的长度，X 方向
        terrain_width: float = 6.0 # [m] 每个子地形的宽度，Y 方向
        platform_size: float = 3.0 # [m] 每个子地形中心的平坦平台大小
        num_rows: int = 4  # 地形行数 (等级)，X 方向
        num_cols: int = 4  # 地形列数 (类型)，Y 方向
        # 地形类型：[平滑坡道, 随机均匀, 上楼梯, 下楼梯, 离散高度]
        terrain_proportions: List[float] = [0.1, 0.1, 0.35, 0.25, 0.2]
        # 地形参数的难度缩放，实际参数将在 make_terrain() 函数中通过 difficulty 变量评估得出
        terrain_curriculum_difficulty: Dict[str, str] = {
            "slope": "difficulty * 0.4", # 最大坡度（弧度），将乘以课程难度
            "step_height": "0.05 + 0.2 * difficulty", 
            "discrete_height": "0.05 + 0.2 * difficulty",
            "stepping_stones_params": {
                "stone_length": "np.random.uniform(1.6, 2.0)",
                "stone_width": "np.random.uniform(1.0, 2.0)",
                "stone_distance_x": "0.1 + 0.8 * difficulty",
                "stone_distance_y": "np.random.uniform(0.3, 0.5)",
                "max_height": "0"
            },
            "gap_size": "0.1 + difficulty * 0.8",
            "pit_depth": "0.1 + 0.6 * difficulty",
        }
        # 仅限 trimesh：
        slope_treshold: float = 0.75 # 超过此阈值的坡度将被校正为垂直表面

    class init_state:
        pos: List[float] = [0.0, 0.0, 1.0] # x,y,z [m]
        # [惯例] 调用模拟器的 reset_root_states() 时，输入的四元数格式为 gym 格式 [x,y,z,w]
        # 如果需要，模拟器会将其转换为兼容格式。
        rot: List[float] = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [四元数]，gym(xyzw) 与 genesis/isaaclab(wxyz) 的四元数序列定义不同
        lin_vel: List[float] = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel: List[float] = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        # 初始状态随机化
        roll_random_scale: float = 0.0
        pitch_random_scale: float = 0.0
        yaw_random_scale: float = 0.0
        default_joint_angles: Dict[str, float] = { # 动作 = 0.0 时的目标角度
            "joint_a": 0.0, 
            "joint_b": 0.0}
    
    class control:
        control_type: str = 'P' # P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness: Dict[str, float] = {'joint_a': 10.0, 'joint_b': 15.0}  # [N*m/rad]
        damping: Dict[str, float] = {'joint_a': 1.0, 'joint_b': 1.5}     # [N*m*s/rad] 阻尼
        # 动作缩放：目标角度 = actionScale * action + defaultAngle
        action_scale: float = 0.5
        dt: float =  0.02 # 控制频率 50Hz
        # 抽取率（Decimation）：每个策略周期内模拟器物理步进的次数
        decimation: int = 4
    
    class asset:
        # 通用设置
        name: str = None
        file: str = "" # 机器人的 URDF 文件路径，用于 IsaacGym 和 IsaacLab
        xml_file: str = "" # 机器人的 XML 文件路径，用于 Genesis
        # 足端身体名称，包含此子字符串的身体将被视为足部
        foot_name: str = ""
        key_bodies: List[str] = [] # 模仿任务中需要追踪的重要身体部件列表
        penalize_contacts_on: List[str] = [] # 惩罚与包含这些子字符串的链接（Links）发生的接触
        terminate_after_contacts_on: List[str] = [] # 与这些链接发生接触后终止 episode
        fix_base_link = False    # 将基座链接固定到世界坐标系
        obtain_link_contact_states = False # 是否获取特定链接的接触状态，这些信息可用于特权策略
        contact_state_link_names = ["thigh", "calf", "foot"]
        base_link_name = "" # 基座链接的全名
        self_collisions: int = 0 # 1 为禁用，0 为启用...位过滤（bitwise filter）
        dof_names: List[str] = ["joint_a", "joint_b"] # 指定动作和观测中自由度（DOF）的顺序
        dof_armature: List[float] = [0.0] # 每个自由度的电枢（Armature）
        # 用于 Genesis
        links_to_keep: List[str] = []  # 由于固定关节而不被合并的链接
        dof_vel_limits: List[float] = [] # 弧度/秒，从 URDF 获取
        # 用于 IsaacGym 和 IsaacLab
        disable_gravity: bool = False
        collapse_fixed_joints: bool = True # 合并由固定关节连接的身体。可以通过添加 " <... dont_collapse=\"true\">" 来保留特定的固定关节
        default_dof_drive_mode = 3   # 参见 GymDofDriveModeFlags (0-无, 1-位置目标, 2-速度目标, 3-力矩/努力)
        replace_cylinder_with_capsule = False # 将碰撞圆柱体替换为胶囊体，可以使仿真更快/更稳定
        flip_visual_attachments = False # 某些 .obj 网格必须从 y-up 翻转为 z-up
        density: float = 0.001
        angular_damping: float = 0.0
        linear_damping: float = 0.0
        max_angular_velocity: float = 1000.0
        max_linear_velocity: float = 1000.0
        armature: float = 0.0
        thickness: float = 0.01

    class rewards:
        class scales:
            termination: float = -0.0
            tracking_lin_vel: float = 0.0 # 线速度追踪得分
            tracking_ang_vel: float = 0.0 # 角速度追踪得分
            lin_vel_z: float = 0.0 # z 轴线速度惩罚
            ang_vel_xy: float = 0.0 # xy 轴角速度惩罚
            orientation: float = -0.0
            torques: float = 0.0 # 力矩功耗惩罚
            dof_vel: float = -0.0
            dof_acc: float = 0.0 # 关节加速度惩罚
            base_height: float = -0.0 
            feet_air_time: float = 0.0 # 足端滞空时间奖励
            collision: float = 0.0 # 碰撞惩罚
            feet_stumble: float = -0.0 
            action_rate: float = 0.0 # 动作变化率惩罚
            dof_pos_stand_still: float = -0.0
        
        only_positive_rewards: bool = True
        tracking_sigma: float = 0.25 # 追踪奖励 = exp(-error^2/sigma)
        soft_dof_pos_limit: float = 1.0 # URDF 限制的百分比，超出此限制的值将被惩罚
        soft_dof_vel_limit: float = 1.0
        soft_torque_limit: float = 1.0
        base_height_target: float = 1.0
        foot_clearance_target: float = 0.04 # 期望的足端离地高度 [m]
        foot_height_offset: float = 0.0     # 地面上方足端坐标原点的高度 [m]
        foot_clearance_tracking_sigma: float = 0.01
        feet_air_time_threshold: float = 0.3 # 足端滞空最低时间阈值 [s]，低于此值无奖励
        feet_swing_height_target: float = 0.05 # 摆动相期望足端高度 [m]
    
    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4 # 默认：lin_vel_x, lin_vel_y, ang_vel_yaw, heading (在 heading 模式下角速度由航向误差重新计算)
        resampling_time = 10. # 指令更改前的时间 [s]
        heading_command = True # 如果为 True：从航向误差计算角速度指令
        curriculum_threshold = 0.8 # 课程学习阈值，如果追踪奖励高于此阈值，则增加指令范围
        zero_cmd_prob = 0.4    # 重采样指令时采样零指令的概率，以鼓励机器人学习静止行为
        class ranges:
            lin_vel_x: List[float] = [-1.0, 1.0] # 最小值 最大值 [m/s]
            lin_vel_y: List[float] = [-1.0, 1.0]   # 最小值 最大值 [m/s]
            ang_vel_yaw: List[float] = [-1.0, 1.0]    # 最小值 最大值 [rad/s]
            heading: List[float] = [-3.14, 3.14]
    
    class domain_rand:
        # 随机化刚体摩擦力
        randomize_friction: bool = True
        friction_range: List[float] = [0.5, 1.25]
        # 随机化恢复系数
        randomize_restitution: bool = False
        restitution_range: List[float] = [0.0, 0.5]
        # 随机化基座链接质量
        randomize_base_mass: bool = True
        added_mass_range: List[float] = [-1.0, 1.0]
        # 对基座链接施加随机速度扰动
        push_robots: bool = True
        push_interval_s: int = 15
        max_push_vel_xy: float = 1.0
        # 随机化质心 (CoM) 位置以模拟建模误差
        randomize_com_displacement: bool = True
        com_pos_x_range: List[float] = [-0.01, 0.01]
        com_pos_y_range: List[float] = [-0.01, 0.01]
        com_pos_z_range: List[float] = [-0.01, 0.01]
        # 对动作施加随机延迟以模拟控制循环中的延迟
        randomize_ctrl_delay: bool = False
        ctrl_delay_step_range: List[int] = [0, 1] # 控制步数
        # 按比例因子随机化 PD 增益
        randomize_pd_gain: bool = False
        kp_range: List[float] = [0.8, 1.2]
        kd_range: List[float] = [0.8, 1.2]
        # ! 在 Genesis 中随机化关节电枢/摩擦/阻尼需要批量处理自由度/链接信息，
        # ! 这会大大降低仿真速度。
        # ! 建议保持为 False。如果需要，请在 IsaacGym 和 IsaacLab 中使用。
        randomize_joint_armature: bool = False
        joint_armature_range: List[float] = [0.0, 0.05]  # [N*m*s/rad]
        randomize_joint_friction: bool = False
        joint_friction_range: List[float] = [0.0, 0.1]
        randomize_joint_damping: bool = False
        joint_damping_range: List[float] = [0.0, 1.0]
        # 对机器人的链接施加随机推力
        push_links: bool = False
        max_push_force: float = 10.0 # [N], 施加到每个链接的随机推力的最大量级
        push_links_interval_s: float = 15.0 # 随机推力之间的时间间隔
        # 随机化相机相对于固定位置的位置
        randomize_camera_pos: bool = False
        camera_com_displacement_range: List[float] = [0.01, 0.01, 0.01] # [m], 相机位置沿 x, y, z 轴的随机位移
        # 随机化相机的朝向
        randomize_camera_euler: bool = False
        camera_euler_range: List[float] = [0.1, 0.1, 0.1] # [rad], 随机化相机的滚转角、俯仰角、偏航角
        
    class normalization:
        class obs_scales:
            lin_vel: float = 1.0
            ang_vel: float = 0.25
            dof_pos: float = 1.0
            dof_vel: float = 0.05
            height_measurements: float = 2.0
            depth_image: float = 2.0 # 将范围从 [-0.5, 0.5] 缩放到 [-1.0, 1.0]
            actions: float = 1.0
        clip_observations: float = 100.0
        clip_actions: float = 100.0

    class noise:
        add_noise: bool = True
        noise_level: float = 1.0 # 缩放其他噪声值
        class noise_scales:
            dof_pos: float = 0.01
            dof_vel: float = 0.5
            lin_vel: float = 0.1
            ang_vel: float = 0.2
            gravity: float = 0.05
            height_measurements: float = 0.1
    
    # CaT (Constraints as Termination) 的约束配置
    class constraints:
        class limits:
            pass
        
    # 查看器相机设置：
    class viewer:
        ref_env: int = 0
        pos: List[float] = [2.0, 2.0, 1.0]       # [m], 相对于机器人位置
        lookat: List[float] = [0.0, 0.0, 0.0]  # [m], 相对于机器人位置
        rendered_envs_idx: List[int] = [i for i in range(5)]  # [Genesis] 需要渲染的环境索引（非 headless 模式下）
    
    # 传感器配置：
    class sensor:
        add_depth: bool = False
        class depth_camera_config:
            num_sensors: int = 1         # 深度相机数量，目前仅支持 1 个
            num_history: int = 1         # 深度图像的历史帧数
            near_clip: float = 0.1         # 深度相机的近裁剪面距离
            far_clip: float = 5.0          # 深度相机的远裁剪面距离
            near_plane: float = 0.1        # 深度相机的近平面
            far_plane: float = 10.0        # 深度相机的远平面
            resolution: Tuple[int, int] = (60, 80)   # (高度, 宽度)
            horizontal_fov_deg: int = 75 # 水平视场角（度）
            pos: Tuple[float, float, float] = (0.3, 0.0, 0.1)
            euler: Tuple[float, float, float] = (0.0, 1.57, 0.0)     # (滚转, 俯仰, 偏航) 弧度，符合 Warp Camera 惯例
            decimation: int = 5           # 深度图像更新的抽取步数，相对于控制步长
            # 仅用于 Warp
            calculate_depth: bool = True
            segmentation_camera: bool = False
            return_pointcloud: bool = False
            pointcloud_in_world_frame: bool = False

    class sim:
        # 通用
        dt: float = 0.005                 # 200 Hz
        substeps: int = 1
        # 用于 Genesis
        max_collision_pairs = 100  # 更多的碰撞对将占用更多 GPU 内存并减慢仿真速度
        IK_max_targets = 2         # 更少的 IK 目标将减少内存占用
        # 用于 IsaacGym
        gravity: List[float] = [0.0, 0.0, -9.81]  # [m/s^2]
        up_axis: int = 1  # 0 是 y, 1 是 z
        use_gpu_pipeline: bool = True

        # PhysX 引擎参数，仅用于 IsaacGym
        class physx:
            use_gpu: bool = True
            num_subscenes: int = 0
            num_threads: int = 10
            solver_type: int = 1  # 0: pgs, 1: tgs
            num_position_iterations: int = 4
            num_velocity_iterations: int = 0
            contact_offset: float = 0.01  # [m]
            rest_offset: float = 0.0   # [m]
            bounce_threshold_velocity: float = 0.5 # 0.5 [m/s]
            max_depenetration_velocity: float = 1.0
            max_gpu_contact_pairs: int = 2**23 # 2**24 -> 8000 个环境以上时需要
            default_buffer_size_multiplier: int = 5
            contact_collection: int = 2 # 0: 从不, 1: 最后一个子步, 2: 所有子步 (默认=2)
    
class LeggedRobotCfgPPO(BaseConfig):
    seed: int = 1
    runner_class_name: str = 'OnPolicyRunner'
    class policy:
        clip_actions: float = LeggedRobotCfg.normalization.clip_actions
        init_noise_std: float = 1.0
        actor_hidden_dims: List[int] = [512, 256, 128]
        critic_hidden_dims: List[int] = [512, 256, 128]
        activation: str = 'elu' # 可以是 elu, relu, selu, crelu, lrelu, tanh, sigmoid
        # 仅用于 'ActorCriticRecurrent':
        # rnn_type = 'lstm'
        # rnn_hidden_size = 512
        # rnn_num_layers = 1
        
    class algorithm:
        # 训练参数
        value_loss_coef: float = 1.0
        use_clipped_value_loss: bool = True
        clip_param: float = 0.2
        entropy_coef: float = 0.01
        num_learning_epochs: int = 5
        num_mini_batches: int = 4 # mini batch 大小 = 并行环境数量 * 每次迭代步数 / mini batch 数量
        learning_rate: float = 1e-3 # 5e-4
        schedule: str = 'adaptive' # 可以是 adaptive (自适应), fixed (固定)
        gamma: float = 0.99
        lam: float = 0.95
        desired_kl: float = 0.01
        max_grad_norm: float = 1.0
        
        # 是否使用 SPO (Simple Policy Optimization)，参考 https://arxiv.org/abs/2401.16025
        # SPO 在 PPO 的默认参数设置下可能会崩溃，特别是在学习率较高时
        # 已验证 learning_rate=2.5e-4, schedule='fixed' 是可行的
        use_spo: bool = False 

    class runner:
        policy_class_name: str = 'ActorCritic'
        algorithm_class_name: str = 'PPO'
        num_steps_per_env: int = 24 # 每次迭代中每个环境的步数
        max_iterations: int = 1500 # 策略更新的总次数

        # 日志记录
        sync_wandb: bool = False  # 是否同步日志到 wandb
        save_interval: int = 50 # 每隔这么多迭代检查并保存模型
        experiment_name: str = 'test'
        run_name: str = ''
        # 加载与恢复
        resume: bool = False
        load_run: int = -1 # -1 = 最后一次运行
        checkpoint: int = -1 # -1 = 最后保存的模型
        resume_path: str = None # 从 load_run 和 checkpoint 更新而来
