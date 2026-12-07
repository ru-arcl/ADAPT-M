"""LIBERO vec-env for residual RFT.

Exposes the SAME interface the RoboTwin actor uses, so sac_actor / ppo_actor can
drive LIBERO with only an `--env_type libero` branch:

  builder  make_libero_train_envs(...) -> (env, init_obs, instruction, scheduler, seeds)
  env.reset_episode_all(seeds) -> list[obs]      (one dict per parallel env)
  env.step(actions)            -> (next_obs_list, raw_reward[np], done[np], info)

obs schema (matches the actor's generic _obs_to_qpos_pil):
  obs["observation"][cam]["rgb"]   HWC uint8, already rotated 180 (OpenVLA / SFT convention)
  obs["joint_action"]["vector"]    robot0_joint_pos (7,)
cameras = ["agentview", "eye_in_hand"]  (matches the 2-view LIBERO SFT loader).

Single LIBERO task, `env_num` parallel single-process OffScreenRenderEnv instances
with varied init states. Run in the `libero-clean` conda env.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch as _torch

# LIBERO's get_task_init_states() calls torch.load() without weights_only=False, which
# fails on torch>=2.6 (numpy pickled globals). Patch torch.load to default weights_only=False.
_ORIG_TORCH_LOAD = _torch.load
def _torch_load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*a, **k)
_torch.load = _torch_load_compat

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

LIBERO_CAMERAS = ["agentview", "eye_in_hand"]
_DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]


def _raw_to_obs(raw, rotate_180=True):
    """LIBERO env obs dict -> actor-contract obs dict."""
    agent = np.asarray(raw["agentview_image"], dtype=np.uint8)
    wrist = np.asarray(raw["robot0_eye_in_hand_image"], dtype=np.uint8)
    if rotate_180:
        agent = agent[::-1, ::-1].copy()
        wrist = wrist[::-1, ::-1].copy()
    return {
        "observation": {"agentview": {"rgb": agent}, "eye_in_hand": {"rgb": wrist}},
        "joint_action": {"vector": np.asarray(raw["robot0_joint_pos"], dtype=np.float32)},
    }


def shape_step_rewards(raw_reward, steps, max_steps, base_penalty, success_reward, fail_penalty):
    """LIBERO reward shaping (mirrors the RoboTwin shaper's contract).

    success -> success_reward; timeout w/o success -> fail_penalty; else base_penalty.
    """
    raw = np.asarray(raw_reward, dtype=np.float32).reshape(-1)
    out = np.full(raw.shape[0], float(base_penalty), dtype=np.float32)
    for i, r in enumerate(raw):
        if r >= 1.0 - 1e-6:
            out[i] = float(success_reward)
        elif steps >= max_steps - 1:
            out[i] = float(fail_penalty)
    return out


class LiberoSeedScheduler:
    """Samples init-state indices for each parallel env."""

    def __init__(self, n_init: int, base_seed: int = 0):
        self.n_init = max(1, int(n_init))
        self.rng = np.random.RandomState(int(base_seed))

    def sample_batch(self, n: int):
        return [int(self.rng.randint(0, self.n_init)) for _ in range(int(n))]


class LiberoVecEnv:
    """N single-process OffScreenRenderEnv instances for one LIBERO task."""

    def __init__(self, task, init_states, env_num, resolution=256, max_steps=300,
                 rotate_180=True, settle_steps=10):
        self.task = task
        self.init_states = init_states
        self.env_num = int(env_num)
        self.rotate_180 = rotate_180
        self.max_steps = int(max_steps)
        self.settle_steps = int(settle_steps)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.envs = [
            OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
            for _ in range(self.env_num)
        ]
        for i, e in enumerate(self.envs):
            e.seed(i)
        self._done = [True] * self.env_num
        self._t = [0] * self.env_num
        self._last_obs = [None] * self.env_num

    def reset_episode_all(self, seeds):
        obs_list = []
        for ei, e in enumerate(self.envs):
            e.reset()
            idx = int(seeds[ei]) % len(self.init_states)
            e.set_init_state(self.init_states[idx])
            raw = None
            for _ in range(self.settle_steps):
                raw, _, _, _ = e.step(_DUMMY_ACTION)
            self._done[ei] = False
            self._t[ei] = 0
            o = _raw_to_obs(raw, self.rotate_180)
            self._last_obs[ei] = o
            obs_list.append(o)
        return obs_list

    def step(self, actions):
        """actions: (env_num, 7) denormalized. Returns (obs_list, reward[np], done[np], info)."""
        actions = np.asarray(actions, dtype=np.float32)
        reward = np.zeros(self.env_num, dtype=np.float32)
        done = np.zeros(self.env_num, dtype=bool)
        info = [{} for _ in range(self.env_num)]
        obs_list = []
        for ei, e in enumerate(self.envs):
            if self._done[ei]:
                reward[ei] = 0.0
                done[ei] = True
                obs_list.append(self._last_obs[ei])
                continue
            raw, r, d, inf = e.step(actions[ei].tolist())
            self._t[ei] += 1
            success = bool(r >= 1.0 - 1e-6) or bool(inf.get("success", False))
            reward[ei] = 1.0 if success else 0.0
            term = bool(d) or success or (self._t[ei] >= self.max_steps)
            done[ei] = term
            self._done[ei] = term
            info[ei] = {"success": success}
            o = _raw_to_obs(raw, self.rotate_180)
            self._last_obs[ei] = o
            obs_list.append(o)
        return obs_list, reward, done, info

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass


def make_libero_train_envs(libero_task_id, env_num, resolution=256, seed=0,
                           max_steps=300, suite_name="libero_spatial"):
    """Returns (env, init_obs, instruction, seed_scheduler, seeds) — actor contract."""
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(int(libero_task_id))
    init_states = suite.get_task_init_states(int(libero_task_id))
    env = LiberoVecEnv(task, init_states, env_num, resolution=resolution, max_steps=max_steps)
    scheduler = LiberoSeedScheduler(n_init=len(init_states), base_seed=seed)
    seeds = scheduler.sample_batch(env_num)
    init_obs = env.reset_episode_all(seeds)
    instruction = task.language
    return env, init_obs, instruction, scheduler, seeds
