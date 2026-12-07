"""PPO-specific shard payload schema (extends SAC payload).

Re-uses sac_io.py for everything else (NormStats, atomic ops, visual quantization,
TASK_NAME_TO_ID, snapshot pub/sub). Only the chunk payload format differs:
PPO needs log_pi_old, value_old, u_old in addition to action/reward/state.
"""
import torch

CHUNK_FORMAT_VERSION = "qwenvl_ppo_chunk_v1"


def make_ppo_chunk_payload(
    rewards, terminals, masks, valids,
    visual_obs_uint8, next_visual_obs_uint8,
    pose_obs, next_pose_obs,
    action_chunk, u_old, log_pi_old, value_old,
    task_id, instruction, mc_returns,
):
    """Build a per-chunk dict suitable for pickle dump.

    Args:
      rewards:   (chunk_size,) float
      terminals: (chunk_size,) float (cumulative done flag)
      masks:     (chunk_size,) float (1 = valid step)
      valids:    (chunk_size,) float (1 = step was actually taken)
      visual_obs_uint8: (num_cam, 3, H, W) uint8 at chunk start
      next_visual_obs_uint8: (num_cam, 3, H, W) uint8 at chunk end
      pose_obs:  (state_dim,) raw qpos at chunk start
      next_pose_obs: (state_dim,) raw qpos at chunk end
      action_chunk: (chunk_size, action_dim) normalized action executed
      u_old:     (chunk_size * action_dim,) pre-tanh sample under old policy
      log_pi_old: scalar — log prob of u_old under old policy
      value_old: scalar — V(s_t) under old critic
      task_id, instruction: book-keeping
      mc_returns: scalar — backfilled at episode end (discounted return from t_start)
    """
    return {
        "rewards": rewards.detach().to(device="cpu", dtype=torch.float32),
        "terminals": terminals.detach().to(device="cpu", dtype=torch.float32),
        "masks": masks.detach().to(device="cpu", dtype=torch.float32),
        "valid": valids.detach().to(device="cpu", dtype=torch.float32),
        "visual_observation": visual_obs_uint8,
        "next_visual_observation": next_visual_obs_uint8,
        "pose_observation": pose_obs.detach().to(device="cpu", dtype=torch.float32),
        "next_pose_observation": next_pose_obs.detach().to(device="cpu", dtype=torch.float32),
        "action_chunk": action_chunk.detach().to(device="cpu", dtype=torch.float32),
        "u_old": u_old.detach().to(device="cpu", dtype=torch.float32),
        "log_pi_old": float(log_pi_old),
        "value_old": float(value_old),
        "task_id": int(task_id),
        "instruction": str(instruction),
        "mc_returns": float(mc_returns),
        "format": CHUNK_FORMAT_VERSION,
    }
