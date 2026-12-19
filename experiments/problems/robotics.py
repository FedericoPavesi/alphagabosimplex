"""
Robotic multi-task control (Sec. 5.4, App. E): an RB-Y1 humanoid in MuJoCo reaches two targets with its hands while
avoiding a cylindrical obstacle. Four elementary controllers (posture, right reach, left reach, obstacle repulsion)
are combined with time-varying weights alpha(t) = sum_k pi_k psi_k(t) / sum_k psi_k(t) (Eq. 38), where each column
pi_k lies on Delta^3. The search space is the product of K = 10 simplices Delta^3. The objective is the loss phi of
Eq. 39 (terminal errors, collisions and integral costs), to be minimized.

The RB-Y1 MuJoCo model comes from the rby1-sdk repository: run experiments/robotics/get_rby1_model.sh or set
`model_path` / $RBY1_MODEL_PATH to models/rby1a/mujoco/model.xml.
"""

import os
import time
from pathlib import Path

import numpy as np

from alphagabo import Simplex
from problems import Problem

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "robotics" / "rby1-sdk" / "models" / "rby1a" / "mujoco" / "model.xml"

EE_BODY_NAME_R = "EE_BODY_R"
EE_BODY_NAME_L = "EE_BODY_L"

TASK_POSTURE, TASK_ATT_R, TASK_ATT_L, TASK_REP = 0, 1, 2, 3

WALL_TIMEOUT = 300.0  # seconds per rollout
BAD_PHI = 1e12        # loss returned when the simulation diverges

EXCLUDED_REPULSION_BODIES = {"world", "base", "wheel_r", "wheel_l", "obstacle_col_1"}
EXCLUDED_ATTRACTION_BODIES = {"world", "base", "wheel_r", "wheel_l", "obstacle_col_1"}
EXCLUDED_POSTURE_BODIES = {
    "link_right_arm_0", "link_right_arm_1", "link_right_arm_2", "link_right_arm_3", "link_right_arm_4",
    "link_right_arm_5", "link_right_arm_6", "FT_SENSOR_R", "EE_BODY_R", "ee_finger_r1", "ee_finger_r2",
    "link_left_arm_0", "link_left_arm_1", "link_left_arm_2", "link_left_arm_3", "link_left_arm_4",
    "link_left_arm_5", "link_left_arm_6", "FT_SENSOR_L", "EE_BODY_L", "ee_finger_l1", "ee_finger_l2",
}
EXCLUDED_COLLISION_BODIES = {"base", "wheel_r", "wheel_l"}

# Simulation parameters used for the results of the paper
PAPER_PARAMETERS = dict(
    KP_IK=350.0, KD_JOINT_IK=30.0, T_controller=30.0, T_total=35.0, sigma_rbf=2.0, simulator_timestep=0.008,
    repulsion_distance=0.05, repulsion_eta=0.00003, terminal_position_weight=10.0, terminal_posture_weight=1.0,
    LAMBDA_TERMINAL=10.0, collision_time_weight=10.0, collision_force_weight=1.0, LAMBDA_INTEGRAL=1e-3,
    attraction_weight=1.0, torque_weight=1e-3, posture_weight=10.0,
)


class TaskWeights:
    """alpha(t) = sum_k pi_k psi_k(t) / sum_k psi_k(t) with Gaussian RBFs psi_k (Eq. 38); constant after the last center."""

    def __init__(self, mu, sigma, pi_matrix):
        self.mu = np.array(mu)
        self.sigma = np.array(sigma)
        self.pi_matrix = np.array(pi_matrix)

    def value(self, t):
        if t >= self.mu[-1]:
            return self.pi_matrix[-1, :]
        # Element-wise evaluation (not vectorized) to reproduce the paper's rollouts to the last bit: the simulation is
        # chaotic and a 1-ulp difference in a weight changes the final loss.
        phi = np.array([np.exp(-0.5 * ((t - m) / s) ** 2) for m, s in zip(self.mu, self.sigma)])
        return (phi @ self.pi_matrix) / np.sum(phi)


def _build_model(mujoco, model_path, x_target_R, x_target_L):
    """RB-Y1 model with the cylindrical obstacle (pillar in front of the robot) and the two target sites."""
    spec = mujoco.MjSpec.from_file(str(model_path))
    world = spec.worldbody
    body = world.add_body(name="obstacle_col_1", pos=[0.4, 0.0, 1])
    body.add_geom(name="obstacle_col_1_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.08, 1, 0.2],
                  rgba=[1, 0, 0, 1], contype=1, conaffinity=1, friction=[1.0, 0.5, 0.5])
    world.add_site(name="ee_target_site_R", pos=x_target_R.tolist(), size=[0.03, 0.03, 0.03], rgba=[0, 0, 1, 1],
                   type=mujoco.mjtGeom.mjGEOM_SPHERE)
    world.add_site(name="ee_target_site_L", pos=x_target_L.tolist(), size=[0.03, 0.03, 0.03], rgba=[0, 1, 0, 1],
                   type=mujoco.mjtGeom.mjGEOM_SPHERE)
    return spec.compile()


def _repulsive_force(x, cyl_center, radius=0.08, d0=0.25, eta=50.0):
    """Khatib-style repulsion from the axis of a vertical cylinder (zero beyond distance d0 from its surface)."""
    dx, dy = x[0] - cyl_center[0], x[1] - cyl_center[1]
    r = np.sqrt(dx * dx + dy * dy)
    d = r - radius
    if d >= d0 or r < 1e-6:
        return np.zeros(3)
    n = np.array([dx, dy, 0.0]) / r
    return eta * (1.0 / max(d, 1e-4) - 1.0 / d0) / (d * d + 1e-6) * n


def simulate(pi_matrix, model_path, use_viewer=False, verbose=False, KP_IK=150.0, KD_JOINT_IK=30.0,
             T_controller=30.0, T_total=35.0, sigma_rbf=2.0, simulator_timestep=0.008, repulsion_distance=0.05,
             repulsion_eta=0.0003, terminal_posture_weight=1.0, terminal_position_weight=10.0,
             collision_time_weight=1.0, collision_force_weight=1.0, LAMBDA_TERMINAL=1.0, LAMBDA_INTEGRAL=1e-2,
             attraction_weight=1.0, torque_weight=1e-3, posture_weight=10.0):
    """
    Roll out the multi-task controller with weights given by `pi_matrix` (K x 4, rows on Delta^3) and return phi.
    """
    import mujoco
    if use_viewer:
        os.environ.setdefault("MUJOCO_GL", "glfw")
        import mujoco.viewer

    n_steps = pi_matrix.shape[0]
    weights = TaskWeights(np.linspace(0, T_controller, n_steps), [sigma_rbf] * n_steps, pi_matrix)

    # Targets relative to the initial right-hand position
    tmp_model = mujoco.MjModel.from_xml_path(str(model_path))
    tmp_data = mujoco.MjData(tmp_model)
    mujoco.mj_forward(tmp_model, tmp_data)
    x_init = tmp_data.xpos[mujoco.mj_name2id(tmp_model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY_NAME_R)].copy()
    x_target_R = x_init + np.array([0.6, 0.2, 0.5])
    x_target_L = x_target_R.copy()
    x_target_L[2] += 0.15
    x_target_L[1] += 0.05

    model = _build_model(mujoco, model_path, x_target_R, x_target_L)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model.opt.timestep = simulator_timestep

    viewer = None
    if use_viewer:
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0, 0, 0.6]
        viewer.cam.distance = 4.5
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -20

    qpos_map, dof_map, act_map = {}, {}, {}
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        qpos_map[name] = model.jnt_qposadr[j]
        dof_map[name] = model.jnt_dofadr[j]
    for a in range(model.nu):
        act_map[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a][0])] = a
    posture_ref = {j: data.qpos[adr] for j, adr in qpos_map.items()}

    ee_body_id_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY_NAME_R)
    ee_body_id_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY_NAME_L)
    obstacle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_col_1_geom")

    jacp_att_R, jacp_att_L = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    jacp_rep_link, jacr_dummy = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    joint_info = {}
    for jname in act_map:
        body_id = model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)]
        joint_info[jname] = dict(dof=dof_map[jname],
                                 body_name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
                                 geoms=[gid for gid in range(model.ngeom) if model.geom_bodyid[gid] == body_id])

    def body_of_geom(gid):
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid])

    posture_cost = attraction_cost = torque_cost = 0.0
    collision_time = collision_force_cost = 0.0
    wall_start = time.time()

    while data.time < T_total:
        tau_cmd = np.zeros(model.nu)
        alpha = weights.value(data.time) if data.time <= T_controller else weights.value(T_controller)

        # Repulsion torques (once per step)
        tau_rep_total = np.zeros(model.nv)
        for info in joint_info.values():
            if info["body_name"] in EXCLUDED_REPULSION_BODIES:
                continue
            for gid in info["geoms"]:
                f_rep = _repulsive_force(data.geom_xpos[gid], data.geom_xpos[obstacle_geom_id], radius=0.08,
                                         d0=repulsion_distance, eta=repulsion_eta)
                if np.linalg.norm(f_rep) < 1e-6:
                    continue
                mujoco.mj_jacGeom(model, data, jacp_rep_link, jacr_dummy, gid)
                tau_rep_total += KP_IK * (jacp_rep_link.T @ f_rep)

        # Weighted controllers
        for jname, act_id in act_map.items():
            info = joint_info[jname]
            dof = info["dof"]
            if dof < 0:
                continue
            q = data.qpos[qpos_map[jname]]
            dq = data.qvel[dof]

            if info["body_name"] not in EXCLUDED_POSTURE_BODIES:
                qdes = posture_ref[jname]
                tau = KP_IK * (qdes - q) - KD_JOINT_IK * dq
                tau += data.qfrc_bias[dof]
                tau_cmd[act_id] += alpha[TASK_POSTURE] * tau
                posture_cost += abs(q - qdes) * model.opt.timestep

            if info["body_name"] not in EXCLUDED_ATTRACTION_BODIES:
                mujoco.mj_jacBody(model, data, jacp_att_R, jacr_dummy, ee_body_id_R)
                mujoco.mj_jacBody(model, data, jacp_att_L, jacr_dummy, ee_body_id_L)
                fR = x_target_R - data.xpos[ee_body_id_R]
                fL = x_target_L - data.xpos[ee_body_id_L]
                tau_R = KP_IK * (jacp_att_R.T @ fR) - KD_JOINT_IK * dq
                tau_L = KP_IK * (jacp_att_L.T @ fL) - KD_JOINT_IK * dq
                tau_R += data.qfrc_bias[dof]
                tau_L += data.qfrc_bias[dof]
                tau_cmd[act_id] += alpha[TASK_ATT_R] * tau_R[dof]
                tau_cmd[act_id] += alpha[TASK_ATT_L] * tau_L[dof]
                attraction_cost += (np.linalg.norm(fR) + np.linalg.norm(fL)) * model.opt.timestep

            tau_rep = tau_rep_total - KD_JOINT_IK * dq
            tau_rep += data.qfrc_bias[dof]
            tau_cmd[act_id] += alpha[TASK_REP] * tau_rep[dof]

        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        # Divergence and wall-clock guards
        diverged = not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.qacc).all())
        if diverged or time.time() - wall_start > WALL_TIMEOUT:
            if viewer is not None:
                viewer.close()
            if verbose:
                print("Simulation diverged or exceeded the wall-clock timeout: phi =", BAD_PHI)
            return BAD_PHI
        if viewer is not None:
            viewer.sync()

        torque_cost += tau_cmd @ tau_cmd * model.opt.timestep

        # Collisions (contacts with base and wheels are ignored)
        valid_contacts = [i for i in range(data.ncon)
                          if body_of_geom(data.contact[i].geom1) not in EXCLUDED_COLLISION_BODIES
                          and body_of_geom(data.contact[i].geom2) not in EXCLUDED_COLLISION_BODIES]
        if valid_contacts:
            collision_time += model.opt.timestep
        for i in valid_contacts:
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f)
            collision_force_cost += f[0] * model.opt.timestep  # normal force

    if viewer is not None:
        viewer.close()

    err_R = np.linalg.norm(x_target_R - data.xpos[ee_body_id_R]) ** 2
    err_L = np.linalg.norm(x_target_L - data.xpos[ee_body_id_L]) ** 2
    err_posture = 0.0
    for jname in act_map:
        info = joint_info[jname]
        if info["dof"] < 0 or info["body_name"] in EXCLUDED_POSTURE_BODIES:
            continue
        err_posture += abs(data.qpos[qpos_map[jname]] - posture_ref[jname])

    terminal_total_error = terminal_position_weight * (err_R + err_L) + terminal_posture_weight * err_posture
    phi = LAMBDA_TERMINAL * terminal_total_error + \
        collision_time_weight * collision_time + \
        collision_force_weight * collision_force_cost + \
        LAMBDA_INTEGRAL * (posture_weight * posture_cost +
                           attraction_weight * attraction_cost +
                           torque_weight * torque_cost)
    if verbose:
        print(f"terminal error {terminal_total_error:.4f} | collision time {collision_time:.3f} s | "
              f"collision force {collision_force_cost:.4f} | posture {posture_cost:.4f} | "
              f"attraction {attraction_cost:.4f} | torque {torque_cost:.4f} | phi {phi:.6f}")
    return float(phi)


class RoboticsProblem(Problem):
    name = "robotics"
    maximize = False

    def __init__(self, n_rbfs=10, model_path=None, verbose=False, **simulation_parameters):
        self.model_path = Path(model_path or os.environ.get("RBY1_MODEL_PATH") or DEFAULT_MODEL)
        if not self.model_path.exists():
            raise FileNotFoundError(f"RB-Y1 MuJoCo model not found: {self.model_path}. "
                                    "Run experiments/robotics/get_rby1_model.sh (see the README).")
        unknown = set(simulation_parameters) - set(PAPER_PARAMETERS)
        if unknown:
            raise ValueError(f"Unknown robotics parameters: {sorted(unknown)}")
        self.n_rbfs = n_rbfs
        self.domain = [Simplex(4)] * n_rbfs
        self.verbose = verbose
        self.parameters = {**PAPER_PARAMETERS, **simulation_parameters}

    def __call__(self, z):
        pi_matrix = np.asarray(z, dtype=float).reshape(self.n_rbfs, 4)
        return simulate(pi_matrix, self.model_path, verbose=self.verbose, **self.parameters)
