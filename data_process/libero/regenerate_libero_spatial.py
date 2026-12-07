"""One-click LIBERO-Spatial data prep: raw demos -> cleaned SFT/RFT training data + stats.

Pipeline (per task), the OpenVLA "regenerate" flow:
  raw  <task>_demo.hdf5
    --> replay each demo in the LIBERO sim, drop no-op transitions, keep only
        successful demos, render obs at <resolution>px
  --> cleaned <task>_demo.hdf5 with groups:
        data/demo_i/actions                 (T, 7)
        data/demo_i/states, robot_states, rewards, dones
        data/demo_i/obs/joint_states        (T, 7)
        data/demo_i/obs/gripper_states, ee_states, ee_pos, ee_ori
        data/demo_i/obs/agentview_rgb       (T, res, res, 3) uint8
        data/demo_i/obs/eye_in_hand_rgb     (T, res, res, 3) uint8
Then computes <out_dir>/libero_spatial_stats.pkl (action/joint mean/std/max/min)
over the cleaned data.

The output dir is directly consumable by
`datasets.dataset_libero_spatial.LiberoSpatialMultiTaskDataset` (SFT) and by the
LIBERO RFT env (rl/env/libero_vec_env.py). Task ids follow the LIBERO benchmark
order (== datasets.dataset_libero_spatial.LIBERO_SPATIAL_TASKS).

Run in the `libero-clean` conda env (has `libero` + sim deps):
  MUJOCO_GL=egl python data_process/libero/regenerate_libero_spatial.py \
    --raw_dir /path/to/dataset/LIBERO_data/libero_spatial \
    --out_dir /path/to/dataset/LIBERO_data_adaptm/libero_spatial \
    [--tasks 0 1 2] [--max_demos_per_task N] [--resolution 256] [--overwrite]
"""

import argparse
import json
import os
import pickle

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import h5py
import numpy as np
import robosuite.utils.transform_utils as T
import tqdm
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = "libero_spatial"
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]


def is_noop(action, prev_action=None, threshold=1e-4):
    """No-op = all non-gripper dims ~0 AND gripper unchanged vs previous step."""
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1]


def make_env(task, resolution):
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(0)  # seed affects object positions even with fixed init state
    return env


def regenerate_task(task, raw_dir, out_dir, resolution, max_demos):
    """Replay + clean one task's demos -> cleaned HDF5. Returns (n_replayed, n_success, n_noops)."""
    raw_path = os.path.join(raw_dir, f"{task.name}_demo.hdf5")
    assert os.path.exists(raw_path), f"raw demo not found: {raw_path}"
    out_path = os.path.join(out_dir, f"{task.name}_demo.hdf5")

    env = make_env(task, resolution)
    n_replay = n_success = n_noops = 0
    with h5py.File(raw_path, "r") as fr, h5py.File(out_path, "w") as fw:
        orig = fr["data"]
        grp = fw.create_group("data")
        demo_keys = sorted(orig.keys(), key=lambda s: int(s.split("_")[1]))
        if max_demos:
            demo_keys = demo_keys[:max_demos]
        for k in tqdm.tqdm(demo_keys, desc=task.name[:40], leave=False):
            d = orig[k]
            orig_actions = d["actions"][()]
            orig_states = d["states"][()]

            env.reset()
            env.set_init_state(orig_states[0])
            obs = None
            for _ in range(10):  # let the scene settle
                obs, _, done, _ = env.step(DUMMY_ACTION)

            states, actions, robot_states = [], [], []
            joint_states, gripper_states, ee_states = [], [], []
            agent_imgs, wrist_imgs = [], []
            done = False
            for action in orig_actions:
                prev = actions[-1] if actions else None
                if is_noop(action, prev):
                    n_noops += 1
                    continue
                if not states:
                    states.append(orig_states[0])
                    robot_states.append(d["robot_states"][0])
                else:
                    states.append(env.sim.get_state().flatten())
                    robot_states.append(np.concatenate(
                        [obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]]))
                actions.append(action)
                gripper_states.append(obs["robot0_gripper_qpos"])
                joint_states.append(obs["robot0_joint_pos"])
                ee_states.append(np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]))))
                agent_imgs.append(obs["agentview_image"])
                wrist_imgs.append(obs["robot0_eye_in_hand_image"])
                obs, _, done, _ = env.step(action.tolist())

            n_replay += 1
            if not done:          # keep successful demos only
                continue
            n_success += 1
            ee = np.stack(ee_states, 0)
            rewards = np.zeros(len(actions), np.uint8); rewards[-1] = 1
            dones = np.zeros(len(actions), np.uint8); dones[-1] = 1
            g = grp.create_group(k)
            og = g.create_group("obs")
            og.create_dataset("joint_states", data=np.stack(joint_states, 0))
            og.create_dataset("gripper_states", data=np.stack(gripper_states, 0))
            og.create_dataset("ee_states", data=ee)
            og.create_dataset("ee_pos", data=ee[:, :3])
            og.create_dataset("ee_ori", data=ee[:, 3:])
            og.create_dataset("agentview_rgb", data=np.stack(agent_imgs, 0))
            og.create_dataset("eye_in_hand_rgb", data=np.stack(wrist_imgs, 0))
            g.create_dataset("actions", data=np.asarray(actions))
            g.create_dataset("states", data=np.stack(states, 0))
            g.create_dataset("robot_states", data=np.stack(robot_states, 0))
            g.create_dataset("rewards", data=rewards)
            g.create_dataset("dones", data=dones)
    env.close()
    return n_replay, n_success, n_noops


def compute_stats(out_dir, task_names, stats_path):
    """action/joint mean/std/max/min over cleaned demos (keys match dataset loader)."""
    acts, qpos, n_eps = [], [], 0
    for tname in task_names:
        with h5py.File(os.path.join(out_dir, f"{tname}_demo.hdf5"), "r") as f:
            for k in f["data"].keys():
                acts.append(np.asarray(f["data"][k]["actions"], np.float32))
                qpos.append(np.asarray(f["data"][k]["obs"]["joint_states"], np.float32))
                n_eps += 1
    acts = np.concatenate(acts, 0); qpos = np.concatenate(qpos, 0)
    stats = {
        "action_mean": acts.mean(0), "action_std": acts.std(0),
        "action_max": acts.max(0), "action_min": acts.min(0),
        "qjoint_mean": qpos.mean(0), "qjoint_std": qpos.std(0),
        "num_action_samples": int(acts.shape[0]), "num_episodes": int(n_eps),
    }
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", required=True, help="dir with raw <task>_demo.hdf5 demos")
    ap.add_argument("--out_dir", required=True, help="output dir for cleaned demos + stats")
    ap.add_argument("--tasks", type=int, nargs="*", default=None,
                    help="task ids to regenerate (LIBERO benchmark order); default = all 10")
    ap.add_argument("--max_demos_per_task", type=int, default=0, help="0 = all demos")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing out_dir files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[SUITE]()
    task_ids = args.tasks if args.tasks is not None else list(range(suite.n_tasks))

    meta, totals = {}, [0, 0, 0]
    task_names = []
    for tid in task_ids:
        task = suite.get_task(tid)
        task_names.append(task.name)
        out_path = os.path.join(args.out_dir, f"{task.name}_demo.hdf5")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[skip] task {tid} {task.name} (exists; use --overwrite)")
            continue
        print(f"[task {tid}] {task.name} -> regenerating")
        nr, ns, nn = regenerate_task(task, args.raw_dir, args.out_dir, args.resolution,
                                     args.max_demos_per_task)
        meta[task.name] = {"task_id": tid, "n_replayed": nr, "n_success": ns, "n_noops": nn}
        totals = [totals[0] + nr, totals[1] + ns, totals[2] + nn]
        print(f"  done: {ns}/{nr} successful demos kept, {nn} no-ops filtered")

    with open(os.path.join(args.out_dir, f"{SUITE}_metainfo.json"), "w") as f:
        json.dump(meta, f, indent=2)

    stats_path = os.path.join(args.out_dir, f"{SUITE}_stats.pkl")
    print(f"[stats] computing over {len(task_names)} tasks -> {stats_path}")
    stats = compute_stats(args.out_dir, task_names, stats_path)
    print(f"[stats] num_episodes={stats['num_episodes']} num_action_samples={stats['num_action_samples']}")
    print(f"[done] replayed={totals[0]} success={totals[1]} noops_filtered={totals[2]}")
    print(f"[done] cleaned data + stats in: {args.out_dir}")


if __name__ == "__main__":
    main()
