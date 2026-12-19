"""
env_a1.py —— Rudin et al. 2021《Learning to Walk in Minutes》核心机制的最小复刻环境

所有超参都对照官方仓库（02_官方代码/legged_gym）校准：
  默认关节角      legged_gym/envs/a1/a1_config.py      init_state.default_joint_angles
  PD 控制律       legged_gym/envs/base/legged_robot.py  _compute_torques()   kp=20, kd=0.5, action_scale=0.25, decimation=4
  观测项          legged_gym/envs/base/legged_robot.py  compute_observations()  → 48 维
  观测缩放        legged_gym/envs/base/legged_robot_config.py  normalization.obs_scales
  奖励项          legged_robot_config.py  rewards.scales + a1_config 的覆盖（torques=-0.0002, dof_pos_limits=-10）
  只有正奖励      only_positive_rewards = True（负的总奖励被截断为 0）

规模上的差异（必须如实说明）：论文在 Isaac Gym 用 4096 个并行环境、GPU 上训 20 分钟；
本机是 MuJoCo + Python 循环，只能开几十个环境，训练步数少 2~3 个量级，
所以目标是"跑通机制并看到学习曲线"，而不是复现论文里的高速奔跑指标。
"""
import os
import re
import numpy as np
import mujoco

# ---------------------------------------------------------------- 与 legged_gym A1 配置对齐的超参
SIM_DT = 0.005          # a1_config: dt = 0.005
DECIMATION = 4          # a1_config: decimation = 4  -> 控制频率 50 Hz
CTRL_DT = SIM_DT * DECIMATION
STIFFNESS = 20.0        # a1_config: stiffness = 20.0
DAMPING = 0.5           # a1_config: damping = 0.5
ACTION_SCALE = 0.25     # a1_config: action_scale = 0.25
TORQUE_LIMIT = 33.5     # Unitree A1 关节峰值力矩

NUM_DOFS = 12
NUM_ACT = 12
# 3(线速度) + 3(角速度) + 3(重力投影) + 3(指令) + 12(关节角) + 12(关节速) + 12(上一步动作)
NUM_OBS = 48

RESET_HEIGHT = 0.26     # 官方 init_state.pos.z = 0.42，但 MuJoCo Menagerie 的 A1 默认姿态下
                        # 站立高度只有约 0.22，从 0.42 复位等于每回合先自由落体 0.2 m，
                        # 落地冲击会让回合长度卡在 30 步以内 —— 所以这里改成略高于静谧平衡高度
BASE_HEIGHT_TARGET = 0.25   # a1_config: rewards.base_height_target

# 默认关节角，顺序对应 a1.xml 的 FR, FL, RR, RL（每条腿 hip / thigh / calf）
#   a1_config: FL/RL hip=+0.1, FR/RR hip=-0.1；thigh 前腿 0.8、后腿 1.0；calf 全部 -1.5
DEFAULT_DOF_ANGLES = np.array([
    -0.1, 0.8, -1.5,    # FR
    0.1, 0.8, -1.5,     # FL
    -0.1, 1.0, -1.5,    # RR
    0.1, 1.0, -1.5,     # RL
], dtype=np.float64)


def build_torque_model(xml_path):
    """把 a1.xml 的执行器整段换成力矩马达（<motor>），并生成带地面的场景文件。

    两个坑（调试时实际踩到的）：
      1) a1.xml 里执行器是 <position kp="100">位置伺服，且默认类带 ctrlrange（关节角范围）。
         只把标签名换成 motor，力矩会被 ctrlrange 卡在 [-1.05, 4.19] 这类范围里，机器人直接软塌；
         所以整段重写执行器，ctrlrange 设成 ±33.5 N·m。
      2) a1.xml 没有地面，直接用会让机器人穿过地板掉下去，必须用 scene.xml 里的 plane。
    返回：可加载的 scene_torque.xml
    """
    folder = os.path.dirname(xml_path)
    robot_out = os.path.join(folder, "a1_torque.xml")
    scene_out = os.path.join(folder, "scene_torque.xml")

    if not os.path.exists(robot_out):
        with open(xml_path, "r", encoding="utf-8") as f:
            txt = f.read()
        joints = re.findall(r'<position [^>]*joint="([^"]+)"', txt)
        motors = "\n".join(
            f'    <motor name="{j}" joint="{j}" ctrlrange="{-TORQUE_LIMIT} {TORQUE_LIMIT}"/>'
            for j in joints)
        txt = re.sub(r"<actuator>.*?</actuator>", f"  <actuator>\n{motors}\n  </actuator>", txt, flags=re.S)
        with open(robot_out, "w", encoding="utf-8") as f:
            f.write(txt)

    if not os.path.exists(scene_out):
        with open(os.path.join(folder, "scene.xml"), "r", encoding="utf-8") as f:
            scene_txt = f.read()
        scene_txt = scene_txt.replace('<include file="a1.xml"/>', '<include file="a1_torque.xml"/>')
        with open(scene_out, "w", encoding="utf-8") as f:
            f.write(scene_txt)

    return scene_out


def quat_to_proj_gravity(q):
    """世界系重力方向 [0,0,-1] 转到机体系 = 观测里的 projected_gravity。直立时约 (0,0,-1)。"""
    w, x, y, z = q
    return np.array([
        2.0 * (w * y - x * z),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ])


def quat_rotate_inverse(q, v):
    """世界系向量转到机体系：v_body = R(q)^T * v"""
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return R.T @ v


class A1Env:
    """单环境。多环境并行由 train.py 用 Python 循环驱动。"""

    def __init__(self, xml_path, seed=0, episode_s=15.0):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = SIM_DT
        self.rng = np.random.default_rng(seed)
        self.episode_steps = int(episode_s / CTRL_DT)
        assert self.model.nu == NUM_DOFS, f"执行器数量应为 12，实际 {self.model.nu}"

        # 脚底球 geom（calf 上的 sphere）
        self.foot_geoms = []
        for g in range(self.model.ngeom):
            body = self.model.body(self.model.geom_bodyid[g]).name
            if body.endswith("_calf") and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                self.foot_geoms.append(g)
        assert len(self.foot_geoms) == 4, f"没找到 4 个脚底 geom，实际 {len(self.foot_geoms)}"

        # 惩罚/终止相关 geom
        self.trunk_geoms = [g for g in range(self.model.ngeom)
                            if self.model.geom_bodyid[g] == self.model.body("trunk").id]
        self.leg_geoms = [g for g in range(self.model.ngeom)
                          if self.model.body(self.model.geom_bodyid[g]).name.endswith(("_thigh", "_calf"))
                          and g not in self.foot_geoms]

        self.cmd_enabled = False
        self.cmd_scale = 1.0
        self.reset()

    # ------------------------------------------------------------ 接触
    def _contacts(self):
        """返回：每只脚是否触地、非脚部位触地数量（thigh/calf/trunk）、躯干是否触地。"""
        foot_touch = np.zeros(4, dtype=bool)
        bad = 0
        base_touch = False
        for c in range(self.data.ncon):
            g1, g2 = self.data.contact[c].geom1, self.data.contact[c].geom2
            if g1 in self.foot_geoms:
                foot_touch[self.foot_geoms.index(g1)] = True
            elif g2 in self.foot_geoms:
                foot_touch[self.foot_geoms.index(g2)] = True
            elif g1 in self.trunk_geoms or g2 in self.trunk_geoms:
                base_touch = True
                bad += 1
            elif g1 in self.leg_geoms or g2 in self.leg_geoms:
                bad += 1
        return foot_touch, bad, base_touch

    def _foot_heights(self):
        return np.array([self.data.geom_xpos[g][2] for g in self.foot_geoms])

    # ------------------------------------------------------------ 观测（48 维，与官方一致）
    def _observations(self):
        q = self.data.qpos[3:7]
        lin_vel = quat_rotate_inverse(q, self.data.qvel[0:3])
        ang_vel = self.data.qvel[3:6]
        proj_g = quat_to_proj_gravity(q)
        dof_pos = self.data.qpos[7:19]
        dof_vel = self.data.qvel[6:18]
        obs = np.concatenate([
            lin_vel * 2.0,                                  # obs_scales.lin_vel = 2.0
            ang_vel * 0.25,                                 # obs_scales.ang_vel = 0.25
            proj_g,
            self.commands * np.array([2.0, 2.0, 0.25]),     # commands_scale
            (dof_pos - DEFAULT_DOF_ANGLES) * 1.0,           # obs_scales.dof_pos = 1.0
            dof_vel * 0.05,                                 # obs_scales.dof_vel = 0.05
            self.last_action,
        ])
        return np.clip(obs, -100.0, 100.0)

    # ------------------------------------------------------------ 重置
    def reset(self):
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[0:3] = [0.0, 0.0, RESET_HEIGHT]
        # 姿态扰动（yaw 随机，roll/pitch 小幅）
        roll, pitch, yaw = (self.rng.uniform(-0.05, 0.05),
                            self.rng.uniform(-0.05, 0.05),
                            self.rng.uniform(-3.14, 3.14))
        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        self.data.qpos[3:7] = [cr * cp * cy + sr * sp * sy,
                               sr * cp * cy - cr * sp * sy,
                               cr * sp * cy + sr * cp * sy,
                               cr * cp * sy - sr * sp * cy]
        self.data.qpos[7:19] = DEFAULT_DOF_ANGLES + self.rng.uniform(-0.1, 0.1, NUM_DOFS)
        self.data.qvel[6:18] = self.rng.uniform(-0.1, 0.1, NUM_DOFS)
        mujoco.mj_forward(self.model, self.data)

        self.commands = self._sample_commands() if self.cmd_enabled else np.zeros(3)
        self.last_action = np.zeros(NUM_ACT)
        self.last_dof_vel = np.zeros(NUM_DOFS)
        self.air_time = np.zeros(4)
        self.steps = 0
        return self._observations()

    def _sample_commands(self):
        """指令课程：速度指令按比例缩放，横向/转向范围小于前后。"""
        return self.cmd_scale * np.array([
            self.rng.uniform(-1.0, 1.0),    # vx
            self.rng.uniform(-0.3, 0.3),    # vy
            self.rng.uniform(-0.8, 0.8),    # yaw rate
        ])

    def v_body_x(self):
        q = self.data.qpos[3:7]
        return float(quat_rotate_inverse(q, self.data.qvel[0:3])[0])

    # ------------------------------------------------------------ 一步
    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        q_target = DEFAULT_DOF_ANGLES + ACTION_SCALE * action

        # ---- 核心：PD 位置目标控制律（与官方 _compute_torques 完全同式）----
        q = self.data.qpos[7:19]
        qd = self.data.qvel[6:18]
        tau = STIFFNESS * (q_target - q) - DAMPING * qd
        self.data.ctrl[:] = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)

        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data)

        reward = self._reward(action)
        obs = self._observations()
        self.steps += 1

        _, _, base_touch = self._contacts()
        terminated = bool(base_touch or self.data.qpos[2] < 0.12
                          or not np.isfinite(self.data.qpos).all())
        truncated = self.steps >= self.episode_steps

        self.last_action = action
        self.last_dof_vel = qd
        return obs, float(reward), terminated, truncated

    # ------------------------------------------------------------ 奖励（official scales）
    def _reward(self, action):
        q = self.data.qpos[3:7]
        qd_dof = self.data.qvel[6:18]
        ang_vel = self.data.qvel[3:6]
        v_body = quat_rotate_inverse(q, self.data.qvel[0:3])
        proj_g = quat_to_proj_gravity(q)
        tau = self.data.ctrl
        dof_pos = self.data.qpos[7:19]

        r = 0.0
        # tracking_lin_vel = 1.0, sigma=0.25
        r += 1.0 * np.exp(-np.sum((self.commands[:2] - v_body[:2]) ** 2) / 0.25)
        # tracking_ang_vel = 0.5
        r += 0.5 * np.exp(-(self.commands[2] - ang_vel[2]) ** 2 / 0.25)
        # lin_vel_z = -2.0
        r -= 2.0 * v_body[2] ** 2
        # ang_vel_xy = -0.05
        r -= 0.05 * np.sum(ang_vel[:2] ** 2)
        # orientation = 0（A1 未覆盖，默认 0）
        # torques = -0.0002（a1_config 覆盖）
        r -= 0.0002 * np.sum(tau ** 2)
        # dof_acc = -2.5e-7（用差分近似）
        acc = (qd_dof - self.last_dof_vel) / CTRL_DT
        r -= 2.5e-7 * np.sum(acc ** 2)
        # dof_pos_limits = -10（软限位：关节进入行程两端 10% 区域才罚，按 a1.xml 真实关节范围）
        lower = np.array([-0.802851, -1.0472, -2.69653] * 4)
        upper = np.array([0.802851, 4.18879, -0.916298] * 4)
        margin = 0.1 * (upper - lower)
        over = np.clip(dof_pos - (upper - margin), 0.0, None) + np.clip((lower + margin) - dof_pos, 0.0, None)
        r -= 10.0 * np.sum(over ** 2)
        # action_rate = -0.01
        r -= 0.01 * np.sum((action - self.last_action) ** 2)
        # feet_air_time = 1.0（鼓励抬腿，摆动相 0.5 s 左右）
        foot_touch, bad, _ = self._contacts()
        self.air_time = np.where(foot_touch, self.air_time + CTRL_DT, 0.0)
        landed = foot_touch & (self.air_time > 0.0)
        r += 1.0 * np.sum(np.clip(self.air_time - 0.5, 0.0, 1.0) * landed)
        # collision = -1：大腿/小腿或躯干触地
        r -= 1.0 * bad

        # only_positive_rewards = True：总奖励截断到非负
        return max(r, 0.0) * CTRL_DT
