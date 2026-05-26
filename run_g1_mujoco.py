import mujoco
import mujoco.viewer
import numpy as np
import torch
import time

# ================= 1. 填写你的模型和策略路径 =================
# XML_PATH = "/home/syh/LeggedGym-JL/resources/robots/unitree_robotics/g1_description/g1_12dof.xml" 
XML_PATH = "/home/syh/LeggedGym-JL/resources/robots/unitree_robotics/g1_description/g1_12dof_scene.xml"
# 假设你训练了 5000 次迭代
POLICY_PATH = "/home/syh/LeggedGym-JL/logs/g1/Apr28_16-03-41_/Apr28_16-03-41__ite-1.pt"

    
# ================= 2. 参数配方 =================
NUM_ACTIONS = 12    
NUM_OBS = 47        # 绝对正确的 47 维！

ACTION_SCALE = 0.25 
KP = 40.0           
KD = 1.0            
SCALE_LIN_VEL = 2.0
SCALE_ANG_VEL = 0.25
SCALE_DOF_POS = 1.0
SCALE_DOF_VEL = 0.05
DEFAULT_DOF_POS = np.zeros(NUM_ACTIONS) # 记得去查一下填进来

def get_projected_gravity(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    mat = mat.reshape(3, 3)
    gravity = np.array([0.0, 0.0, -1.0])
    return mat.T @ gravity

def get_observations(data, last_action, command):
    # 1. 获取物理引擎的基础数据
    qpos = data.qpos[7:7+NUM_ACTIONS] 
    qvel = data.qvel[6:6+NUM_ACTIONS] 
    quat = data.qpos[3:7] 
    ang_vel = data.qvel[3:6] 
    
    # 2. 计算各个组件
    base_lin_vel = np.zeros(3) * SCALE_LIN_VEL 
    base_ang_vel = ang_vel * SCALE_ANG_VEL
    proj_gravity = get_projected_gravity(quat)
    
    # 【核心修改】：把命令砍掉 1 维变成 2 维，完美凑齐 47 维！
    # 如果你发现机器人动作极其怪异，可以尝试改成 proj_gravity[:2] 而保留命令的 3 维
    cmds = command[:2] * SCALE_LIN_VEL 
    
    dof_pos_scaled = (qpos - DEFAULT_DOF_POS) * SCALE_DOF_POS
    dof_vel_scaled = qvel * SCALE_DOF_VEL
    
    # 3. 严格拼接 (3 + 3 + 3 + 2 + 12 + 12 + 12 = 47维)
    obs_list = [
        base_lin_vel,    # 3
        proj_gravity,    # 3
        base_ang_vel,    # 3
        cmds,            # 2
        dof_pos_scaled,  # 12
        dof_vel_scaled,  # 12
        last_action      # 12
    ]
    
    obs = np.concatenate(obs_list).astype(np.float32)
    return torch.from_numpy(obs).unsqueeze(0)

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002 # 500Hz
    control_decimation = 10    # 控制频率 50Hz
    
    policy = torch.jit.load(POLICY_PATH)
    policy.eval()

    last_action = np.zeros(NUM_ACTIONS)
    command = np.array([0.5, 0.0]) # 给出 2 维测试指令

    with mujoco.viewer.launch_passive(model, data) as viewer:
        step_counter = 0

        time.sleep(3.0)

        while viewer.is_running():
            step_start = time.time()
            
            if step_counter % control_decimation == 0:
                obs = get_observations(data, last_action, command)
                with torch.no_grad():
                    action = policy(obs)[0].numpy()
                    action = np.clip(action, -0.1, 0.1)
                last_action = action.copy()
                
                target_dof_pos = action * ACTION_SCALE + DEFAULT_DOF_POS
            
            # PD 控制器
            tau = KP * (target_dof_pos - data.qpos[7:7+NUM_ACTIONS]) - KD * data.qvel[6:6+NUM_ACTIONS]
            data.ctrl[:NUM_ACTIONS] = tau
            
            mujoco.mj_step(model, data)
            step_counter += 1
            
            viewer.sync()
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

if __name__ == "__main__":
    main()
