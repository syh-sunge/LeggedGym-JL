# LeggedGym-JL

LeggedGym-JL 是我用于腿式机器人强化学习实验的个人研究分支，重点围绕 Go2/G1 的训练、仿真迁移和改进 PPO 算法展开。当前代码主要服务于从仿真训练到 MuJoCo 验证、再到后续 sim2real 部署的实验流程。

## 主要方向

- 多仿真器训练：支持 Genesis、IsaacGym、IsaacLab 的环境入口。
- Go2 sim2real 路线：保持训练观测、奖励设计和 MuJoCo 部署侧的一致性。
- JL-PPO 实验：在 `rsl_rl` 中保留并继续开发改进 PPO 相关逻辑。
- 机器人环境扩展：包含 Go2、G1、K1、TRON1 等任务配置。
- MuJoCo 验证脚本：提供 Go2/G1 的本地策略加载和可视化运行脚本。

## 目录结构

```text
legged_gym/
  envs/          机器人环境与任务配置
  scripts/       训练、回放、参考动作处理入口
  simulator/     Genesis / IsaacGym / IsaacLab 适配层
  utils/         task registry、terrain、数学工具等
rsl_rl/          PPO、Actor-Critic、Runner 等训练代码
resources/       机器人模型、地形与参考动作资源
run_go2_mujoco.py
run_g1_mujoco.py
```

## 环境安装

建议使用独立 Python 环境。根据使用的仿真器选择对应安装项：

```bash
pip install -e ".[genesis]"
```

或：

```bash
pip install -e ".[isaacgym]"
```

或：

```bash
pip install -e ".[isaaclab]"
```

## 选择仿真器

运行前通过环境变量选择后端：

```bash
export SIMULATOR=genesis
```

可选值：

- `genesis`
- `isaacgym`
- `isaaclab`

也可以使用仓库中的 `switch_simulator.sh` 辅助切换。

## 训练

示例：训练 Go2 基础任务。

```bash
python -m legged_gym.scripts.train --task=go2 --headless
```

示例：指定并行环境数和训练迭代数。

```bash
python -m legged_gym.scripts.train --task=go2 --headless --num_envs=4096 --max_iterations=1500
```

## 回放

```bash
python -m legged_gym.scripts.play --task=go2 --headless
```

如果需要加载指定 checkpoint，可使用：

```bash
python -m legged_gym.scripts.play --task=go2 --load_run=<run_dir> --ckpt=<iteration>
```

## 已注册任务

常用任务包括：

- `go2`
- `go2_wtw`
- `go2_ts`
- `go2_ee`
- `go2_cts`
- `go2_dreamwaq`
- `go2_cat`
- `go2_ts_depth`
- `go2_nav`
- `g1`
- `g1_deepmimic`
- `k1`
- `k1_amp`

完整注册列表见 `legged_gym/envs/__init__.py`。

## MuJoCo 验证

Go2 策略可通过：

```bash
python run_go2_mujoco.py --model <policy.pt> --xml <scene.xml>
```

G1 策略可通过：

```bash
python run_g1_mujoco.py
```

Go2 当前部署观测约定为 48 维：

```text
[base_lin_vel(3)=0, command(3), projected_gravity(3), base_ang_vel(3), dof_pos_diff(12), dof_vel(12), last_action(12)]
```

训练侧和部署侧应保持该顺序一致。

## 注意事项

- 修改观测维度时，需要同步更新环境、噪声向量、策略输入维度和部署侧观测构造。
- Genesis 使用 XML 模型路径，配置中需要提供 `xml_file`。
- IsaacGym reset 后读取刚体状态前需要执行 simulator forward。
- IsaacLab 的部分 domain randomization 张量需要放在 CPU。
- `terrain.curriculum=True` 与 `terrain.selected=True` 不应同时启用。

## 当前目标

本仓库当前重点不是做通用框架展示，而是作为个人实验代码库，围绕 JL-PPO、Go2 运动控制、sim2sim 和 sim2real 迁移持续迭代。
