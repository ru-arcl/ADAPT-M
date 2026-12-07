"""Standalone smoke for LiberoVecEnv: build -> reset -> step random actions.
Validates the obs schema + reward/done the actor relies on. Run in libero-clean on a GPU:
  MUJOCO_GL=egl PYTHONPATH=<repo> python -m rl.env._libero_env_smoke
"""
import numpy as np
from rl.env.libero_vec_env import make_libero_train_envs, shape_step_rewards

env, init_obs, instr, sched, seeds = make_libero_train_envs(
    libero_task_id=0, env_num=2, resolution=256, seed=0, max_steps=20)
print(f"[smoke] instruction='{instr}' env_num={env.env_num} n_init_obs={len(init_obs)} seeds={seeds}")
o0 = init_obs[0]
assert set(o0.keys()) == {"observation", "joint_action"}, o0.keys()
cams = list(o0["observation"].keys())
print(f"[smoke] cameras={cams}")
agv = o0["observation"]["agentview"]["rgb"]
qp = o0["joint_action"]["vector"]
print(f"[smoke] agentview rgb {agv.shape} {agv.dtype} | eye_in_hand {o0['observation']['eye_in_hand']['rgb'].shape} | qpos {qp.shape} {qp.dtype}")
assert agv.dtype == np.uint8 and agv.shape == (256, 256, 3)
assert qp.shape == (7,)

for t in range(6):
    acts = (np.random.randn(env.env_num, 7).astype(np.float32) * 0.1)
    obs, r, d, info = env.step(acts)
    print(f"[smoke] step {t}: reward={r.tolist()} done={d.tolist()} success={[i.get('success') for i in info]}")

sr = shape_step_rewards(r, steps=19, max_steps=20, base_penalty=-0.001, success_reward=1.0, fail_penalty=-1.0)
print(f"[smoke] shaped_rewards@timeout={sr.tolist()}")
env.close()
print("[smoke] LIBERO ENV SMOKE OK")
