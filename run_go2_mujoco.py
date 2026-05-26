import mujoco
import mujoco.viewer
import numpy as np
import torch
import time
import argparse
import sys

# ====================== Go2 policy joint order ======================
# Must match Go2FlatCommonCfg.asset.dof_names in legged_gym/envs/base/common_cfgs.py.
# unitree_mujoco qpos joint order is FL, FR, RL, RR, while actuator order is
# FR, FL, RR, RL. Build all indices by name so these XML orders cannot leak into
# the policy observation/action order.
POLICY_DOF_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
ACTUATOR_NAMES = [name[:-len("_joint")] for name in POLICY_DOF_NAMES]

NUM_ACTIONS = 12
NUM_OBS = 48

# 训练参数 (与 go2_config.py 一致)
ACTION_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
ANG_VEL_SCALE = 0.25
LIN_VEL_SCALE = 2.0
KP = 20.0
KD = 0.5
DEFAULT_DOF_POS = np.array([0., 0.8, -1.5, 0., 0.8, -1.5,
                            0., 0.8, -1.5, 0., 0.8, -1.5], dtype=np.float64)

CMD_SCALE = np.array([1.0, 1.0, 0.25], dtype=np.float32)


def get_projected_gravity(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    mat = mat.reshape(3, 3)
    gravity = np.array([0.0, 0.0, -1.0])
    return mat.T @ gravity


def build_mujoco_indices(model):
    qpos_idx = []
    qvel_idx = []
    actuator_idx = []

    for name in POLICY_DOF_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(f"Missing joint in MuJoCo model: {name}")
        qpos_idx.append(int(model.jnt_qposadr[joint_id]))
        qvel_idx.append(int(model.jnt_dofadr[joint_id]))

    for name in ACTUATOR_NAMES:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise RuntimeError(f"Missing actuator in MuJoCo model: {name}")
        actuator_idx.append(int(actuator_id))

    return qpos_idx, qvel_idx, actuator_idx


def print_mujoco_order(model, qpos_idx, qvel_idx, actuator_idx):
    print("Policy DOF order and MuJoCo addresses:")
    for i, name in enumerate(POLICY_DOF_NAMES):
        print(
            f"  {i:2d} {name:15s} qpos={qpos_idx[i]:2d} "
            f"qvel={qvel_idx[i]:2d} actuator={actuator_idx[i]:2d}"
        )


def get_dof_pos(data, qpos_idx):
    return np.array([data.qpos[i] for i in qpos_idx], dtype=np.float64)


def get_dof_vel(data, qvel_idx):
    return np.array([data.qvel[i] for i in qvel_idx], dtype=np.float64)


def get_base_ang_vel_body(data):
    body_rot = data.qpos[3:7].copy()
    mujoco.mju_negQuat(body_rot, body_rot)
    base_ang_vel_body = np.zeros(3)
    mujoco.mju_rotVecQuat(base_ang_vel_body, data.qvel[3:6], body_rot)
    return base_ang_vel_body


def build_obs_go2(data, last_action, command, qpos_idx, qvel_idx):
    """go2.py 覆写了 compute_observations，顺序为:
    [base_lin_vel(3), cmd(3), gravity(3), ang_vel(3), dof_pos_diff(12), dof_vel(12), action(12)]
    """
    obs = np.concatenate([
        np.zeros(3, dtype=np.float64),                                  # 3 unavailable in deployment
        command * CMD_SCALE,                                            # 3
        get_projected_gravity(data.qpos[3:7]),                          # 3
        get_base_ang_vel_body(data) * ANG_VEL_SCALE,                    # 3
        (get_dof_pos(data, qpos_idx) - DEFAULT_DOF_POS) * DOF_POS_SCALE, # 12
        get_dof_vel(data, qvel_idx) * DOF_VEL_SCALE,                    # 12
        last_action,                                                    # 12
    ]).astype(np.float32)
    return np.clip(obs, -100.0, 100.0)


def build_obs_base(data, last_action, command, qpos_idx, qvel_idx):
    """base legged_robot.py 的顺序:
    [base_lin_vel(3), gravity(3), ang_vel(3), cmd(3), dof_pos_diff(12), dof_vel(12), action(12)]
    """
    obs = np.concatenate([
        np.zeros(3, dtype=np.float64),                                  # 3 unavailable in deployment
        get_projected_gravity(data.qpos[3:7]),                          # 3
        get_base_ang_vel_body(data) * ANG_VEL_SCALE,                    # 3
        command * CMD_SCALE,                                            # 3
        (get_dof_pos(data, qpos_idx) - DEFAULT_DOF_POS) * DOF_POS_SCALE, # 12
        get_dof_vel(data, qvel_idx) * DOF_VEL_SCALE,                    # 12
        last_action,                                                    # 12
    ]).astype(np.float32)
    return np.clip(obs, -100.0, 100.0)


def apply_action(data, target_dof_pos, qpos_idx, qvel_idx, actuator_idx):
    dof_pos = get_dof_pos(data, qpos_idx)
    dof_vel = get_dof_vel(data, qvel_idx)
    for i in range(NUM_ACTIONS):
        tau = KP * (target_dof_pos[i] - dof_pos[i]) - KD * dof_vel[i]
        data.ctrl[actuator_idx[i]] = tau


class KeyboardController:
    def __init__(self):
        self.vx = 0.5
        self.vy = 0.0
        self.vyaw = 0.0

    def key_callback(self, keycode):
        step = 0.1
        yaw_step = 0.3
        key = chr(keycode).lower() if 0 < keycode < 256 else ''

        if key == 'w':
            self.vx = min(self.vx + step, 1.2)
        elif key == 's':
            self.vx = max(self.vx - step, -0.5)
        elif key == 'a':
            self.vy = min(self.vy + step, 0.5)
        elif key == 'd':
            self.vy = max(self.vy - step, -0.5)
        elif key == 'q':
            self.vyaw = min(self.vyaw + yaw_step, 1.0)
        elif key == 'e':
            self.vyaw = max(self.vyaw - yaw_step, -1.0)
        elif key == 'r':
            self.vx = 0.5
            self.vy = 0.0
            self.vyaw = 0.0
        elif key == ' ':
            self.vx = 0.0
            self.vy = 0.0
            self.vyaw = 0.0

    def get_command(self):
        return np.array([self.vx, self.vy, self.vyaw], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='/home/syh/go2_deploy_python/models/513model.pt')
    parser.add_argument('--xml', type=str, default='/home/syh/unitree_mujoco/unitree_robots/go2/scene.xml')
    parser.add_argument('--obs_order', type=str, default='go2', choices=['go2', 'base'],
                        help='go2: base_lin_vel,cmd,gravity,ang_vel,... | base: base_lin_vel,gravity,ang_vel,cmd,...')
    parser.add_argument('--kp', type=float, default=20.0)
    parser.add_argument('--kd', type=float, default=0.5)
    args = parser.parse_args()

    global KP, KD
    KP = args.kp
    KD = args.kd

    build_obs = build_obs_go2 if args.obs_order == 'go2' else build_obs_base

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002
    control_decimation = 10
    qpos_idx, qvel_idx, actuator_idx = build_mujoco_indices(model)
    print_mujoco_order(model, qpos_idx, qvel_idx, actuator_idx)

    print(f"Loading policy from: {args.model}")
    policy = torch.jit.load(args.model)
    policy.eval()

    last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
    kbd = KeyboardController()

    data.qpos[qpos_idx] = DEFAULT_DOF_POS
    mujoco.mj_forward(model, data)

    viewer = mujoco.viewer.launch_passive(
        model, data, key_callback=kbd.key_callback)

    print("\n" + "=" * 50)
    print("Go2 MuJoCo 键盘控制")
    print("=" * 50)
    print("  W/S: 前进/后退    A/D: 左移/右移")
    print("  Q/E: 左转/右转    R:   重置指令")
    print("  空格: 急停")
    print(f"  obs_order={args.obs_order}  kp={KP}  kd={KD}")
    print("=" * 50 + "\n")

    time.sleep(1.0)
    step_counter = 0

    while viewer.is_running():
        step_start = time.time()

        if step_counter % control_decimation == 0:
            command = kbd.get_command()
            obs = build_obs(data, last_action, command, qpos_idx, qvel_idx)
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)

            with torch.no_grad():
                action = policy(obs_tensor)[0].numpy()
                action = np.clip(action, -100.0, 100.0)

            last_action = action.copy()
            target_dof_pos = DEFAULT_DOF_POS + action * ACTION_SCALE

            if step_counter % 500 == 0:
                np.set_printoptions(precision=3, suppress=True)
                print(f"cmd: vx={command[0]:.2f} vy={command[1]:.2f} vyaw={command[2]:.2f}  "
                      f"| base_h={data.qpos[2]:.3f}  "
                      f"| dof[0:3]={get_dof_pos(data, qpos_idx)[:3] - DEFAULT_DOF_POS[:3]}")

        apply_action(data, target_dof_pos, qpos_idx, qvel_idx, actuator_idx)
        mujoco.mj_step(model, data)
        step_counter += 1

        viewer.sync()
        elapsed = time.time() - step_start
        if elapsed < model.opt.timestep:
            time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
