"""SAC RFT agent on top of frozen QwenVL+ACT SFT base.

Key design (mirrors LatentRFTWithResidualHead semantics but for our new stack):

  base policy:       QwenVLActSFTModel (frozen), predicts un-normalized actions
                     of shape (B, chunk_full, action_dim) where chunk_full = 10
                     (the SFT training chunk size). Independent of SAC chunk size.

  residual policy:   small MLP that takes (z, qpos_norm, image_feat_pool,
                     base_action_chunk_flat) and outputs (mu, log_std) for the
                     SAC chunk action delta. Output shape per sample:
                     (chunk_sac * action_dim).

  effective action:  a_pi[t] = base[t][:chunk_sac]
                              + residual_scale * tanh(mu + std * eps)
                     (where eps is unit gaussian; tanh keeps delta bounded)

  Q-functions:       Q(s, a_flat) twin critics. State features = concat(z, qpos,
                     image_feat_pool). Action flat = chunk_sac * action_dim.

  losses:
    - critic:  TD error on Q1, Q2 with target nets (twin min)
    - actor:   -Q(s, a_pi) + alpha * log_pi + bc_weight * MSE(a_pi, a_data)
    - alpha:   -log_alpha * (log_pi.detach() + target_entropy)   [if learn_alpha]
    - calql:   max(0, Q(s, a_rand) - Q(s, a_data))               [optional]

The agent exposes two main entry points:

  get_batch_action(z_inputs, head_image, qpos_norm, task_id) -> (B, chunk_sac, A)
      used by the actor at rollout time. Pure forward, no grad.

  forward(**chunk_batch) -> outputs with .loss
      used by the learner at train time. Combines critic + actor + (alpha) + bc.
"""

import argparse
import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.qwenvl_act_model import QwenVLActSFTModel


@dataclasses.dataclass
class SACConfig:
    chunk_size: int = 2          # SAC chunk (number of actions actor exposes)
    action_dim: int = 14
    state_dim: int = 14          # qpos dim
    z_dim: int = 2048            # VLM hidden state dim (matches Qwen3-VL 2B)
    image_feat_dim: int = 384    # DINOv2-small hidden
    hidden_dim: int = 512
    residual_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    n_residual_layers: int = 3
    n_critic_layers: int = 3
    residual_scale: float = 0.1
    calql_alpha: float = 0.0
    alpha_action_init: float = 0.01
    learn_alpha: bool = False
    target_entropy_coef: float = -1.0   # target_entropy = -coef * chunk_size * action_dim
    log_std_max: float = 0.0
    log_std_min: float = -7.0
    tau: float = 0.005           # target Q soft update rate
    discount: float = 0.99
    bc_weight_init: float = 0.5
    num_qs: int = 2              # 2 = twin SAC


# ---------- small modules ----------

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=3, layer_norm=False, dropout=0.0):
        super().__init__()
        layers = []
        last = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(last, hidden))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = hidden
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResidualHead(nn.Module):
    """Outputs (mu, log_std) for chunk_sac * action_dim residual delta."""

    def __init__(self, cfg: SACConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.z_dim + cfg.state_dim + cfg.image_feat_dim + cfg.chunk_size * cfg.action_dim
        out_dim = 2 * cfg.chunk_size * cfg.action_dim
        self.net = MLP(in_dim, cfg.residual_hidden_dim, out_dim, n_layers=cfg.n_residual_layers,
                       layer_norm=True)
        # bias-init log_std to log(0.135) ≈ -2.0 so initial exploration is small
        with torch.no_grad():
            # zero last layer weights -> mu starts 0
            last = list(self.net.net)[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            last.bias[cfg.chunk_size * cfg.action_dim:].fill_(-2.0)

    def forward(self, z, qpos, image_feat_pool, base_action_flat):
        x = torch.cat([z, qpos, image_feat_pool, base_action_flat], dim=-1)
        out = self.net(x)
        D = self.cfg.chunk_size * self.cfg.action_dim
        mu = out[:, :D]
        log_std = out[:, D:].clamp(self.cfg.log_std_min, self.cfg.log_std_max)
        std = log_std.exp()
        return mu, std, log_std


class Critic(nn.Module):
    """Q(s, a) where state = concat(z, qpos, image_feat_pool), action = flat."""

    def __init__(self, cfg: SACConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.z_dim + cfg.state_dim + cfg.image_feat_dim + cfg.chunk_size * cfg.action_dim
        self.net = MLP(in_dim, cfg.critic_hidden_dim, 1, n_layers=cfg.n_critic_layers,
                       layer_norm=True)

    def forward(self, z, qpos, image_feat_pool, action_flat):
        x = torch.cat([z, qpos, image_feat_pool, action_flat], dim=-1)
        return self.net(x).squeeze(-1)


# ---------- main agent ----------

class QwenVLActSACAgent(nn.Module):
    """SAC agent combining frozen QwenVL+ACT base with trainable residual + critic.

    Note: this module owns ``base_model`` (frozen Qwen+ACT) so a single
    ``state_dict()`` snapshot captures everything needed to rebuild it.
    For storage, ``snapshot_state_dict()`` returns ONLY trainable params.
    """

    def __init__(self,
                 sft_args_path: str,
                 sft_ckpt_path: str,
                 qwen_path: str,
                 dino_path: str,
                 sac_cfg: SACConfig,
                 task_id_for_rl: int = 0,
                 attn_implementation: str = "flash_attention_2"):
        super().__init__()
        self.cfg = sac_cfg
        self.task_id_for_rl = int(task_id_for_rl)

        # --- Load frozen base SFT model ---
        with open(sft_args_path) as f:
            ta = json.load(f)
        # camera set must match how the SFT was trained (see train_sft.py)
        if ta.get("dataset") == "libero_spatial":
            camera_names = ["agentview", "eye_in_hand"]
        elif ta.get("view_mode", "1view") == "1view":
            camera_names = ["head_camera"]
        else:
            camera_names = ["head_camera", "left_hand_camera", "right_hand_camera"]
        self.base_model = QwenVLActSFTModel(
            qwen_path=qwen_path,
            camera_names=camera_names,
            chunk_size=ta["chunk_size"],
            action_dim=ta["action_dim"],
            state_dim=ta["state_dim"],
            hidden_dim=ta["hidden_dim"],
            num_tasks=ta["num_tasks"],
            task_emb_dim=ta["task_emb_dim"],
            image_encoder=ta.get("image_encoder", "dinov2"),
            dino_path=dino_path,
            use_task_prior=bool(ta.get("use_task_prior", 1)),
            attn_implementation=attn_implementation,
        )
        sft_blob = torch.load(sft_ckpt_path, map_location="cpu")
        self.base_model.load_state_dict(sft_blob["trainable_state"], strict=False)
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.base_model.eval()
        self.base_chunk_size = int(ta["chunk_size"])
        self.head_image_size = int(ta.get("head_image_size", 224))
        self.sft_args = ta

        # --- Trainable RL heads ---
        self.residual_policy = ResidualHead(sac_cfg)
        self.qf1 = Critic(sac_cfg)
        self.qf2 = Critic(sac_cfg)
        # target nets: deepcopy + freeze grad
        self.qf1_target = copy.deepcopy(self.qf1)
        self.qf2_target = copy.deepcopy(self.qf2)
        for p in self.qf1_target.parameters():
            p.requires_grad = False
        for p in self.qf2_target.parameters():
            p.requires_grad = False

        # alpha
        log_alpha_init = math.log(max(float(sac_cfg.alpha_action_init), 1e-8))
        self.log_alpha_action = nn.Parameter(torch.tensor(log_alpha_init, dtype=torch.float32))
        self.log_alpha_action.requires_grad = bool(sac_cfg.learn_alpha)

        self.target_entropy = float(sac_cfg.target_entropy_coef) * sac_cfg.chunk_size * sac_cfg.action_dim

    # --- helpers ---

    @torch.no_grad()
    def _compute_z_and_image_feat(self, pixel_values, input_ids, attention_mask, image_grid_thw,
                                  head_image):
        """Return z (B, 2048) and image_feat_pool (B, image_feat_dim).

        z comes from QwenVL last-token hidden; image_feat_pool comes from DINOv2 spatial mean.
        Both are detached (base model is frozen).
        """
        z = self.base_model._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw)
        z = z.detach().float()

        # head_image shape: (B, num_cam, 3, H, W); take first cam, DINOv2 forward, mean-pool
        feat = self.base_model.action_head.backbones[0].backbone(head_image[:, 0])  # (B, D, Hp, Wp)
        image_feat_pool = feat.mean(dim=(2, 3)).detach().float()
        return z, image_feat_pool

    @torch.no_grad()
    def _base_action_chunk(self, pixel_values, input_ids, attention_mask, image_grid_thw,
                          head_image, qpos, task_id):
        """Returns base action chunk (B, base_chunk_size, action_dim), NORMALIZED.

        Uses task-prior sampling (latent z' from prior) so behavior matches eval.
        """
        a_hat = self.base_model.predict_action(
            pixel_values, input_ids, attention_mask, image_grid_thw,
            head_image, qpos, task_id,
        )  # (B, base_chunk_size, action_dim)
        return a_hat.float()

    def _sample_residual(self, z, qpos, image_feat_pool, base_action_flat, deterministic=False):
        """Sample residual delta. Returns dict with a_delta, mu, std, log_std, log_pi."""
        mu, std, log_std = self.residual_policy(z, qpos, image_feat_pool, base_action_flat)
        if deterministic:
            eps = torch.zeros_like(mu)
        else:
            eps = torch.randn_like(mu)
        u = mu + std * eps
        # log_prob under gaussian, summed over dim
        logp = -0.5 * (((u - mu) ** 2) / (std ** 2 + 1e-8) + 2.0 * log_std + math.log(2.0 * math.pi)).sum(dim=-1)
        a_delta = torch.tanh(u) * self.cfg.residual_scale
        return {"a_delta": a_delta, "mu": mu, "std": std, "log_std": log_std, "log_pi": logp, "u": u}

    # --- inference (actor side) ---

    @torch.no_grad()
    def get_batch_action(self, *,
                         pixel_values, input_ids, attention_mask, image_grid_thw,
                         head_image, qpos, task_id, deterministic=False):
        """Used at rollout time. Returns final action chunk (B, chunk_sac, action_dim),
        NORMALIZED (caller must un-normalize). Truncates base chunk to first chunk_sac."""
        z, image_feat_pool = self._compute_z_and_image_feat(
            pixel_values, input_ids, attention_mask, image_grid_thw, head_image,
        )
        qpos = qpos.float()
        base = self._base_action_chunk(pixel_values, input_ids, attention_mask, image_grid_thw,
                                       head_image, qpos, task_id)            # (B, base_H, A)
        base_trunc = base[:, :self.cfg.chunk_size, :]                          # (B, sac_H, A)
        base_flat = base_trunc.reshape(base_trunc.size(0), -1)                 # (B, sac_H*A)
        info = self._sample_residual(z, qpos, image_feat_pool, base_flat, deterministic=deterministic)
        a_delta = info["a_delta"].view_as(base_trunc)
        return base_trunc + a_delta

    # --- training (learner side) ---

    def forward(self, *,
                # batch contents (matches actor's chunk_dict; some renamed for clarity):
                pixel_values,         # (B, num_patches_total, 3, H, W) — re-derived on learner
                input_ids,            # (B, T)
                attention_mask,       # (B, T)
                image_grid_thw,       # (B, ?, 3) or None
                head_image,           # (B, num_cam, 3, H, W) float [0,1]
                next_head_image,      # (B, num_cam, 3, H, W)
                next_pixel_values,
                next_input_ids,
                next_attention_mask,
                next_image_grid_thw,
                qpos,                 # (B, state_dim)
                next_qpos,            # (B, state_dim)
                action_chunk_data,    # (B, chunk_sac, action_dim) — the action actually stored
                rewards,              # (B, chunk_sac)  per-step reward inside chunk
                terminals,            # (B, chunk_sac) 1 once env done; cumulative
                masks,                # (B, chunk_sac) 1 = valid (= not terminal)
                mc_returns,           # (B,)
                task_id,              # (B,)
                bc_weight_override: Optional[float] = None,
                offline_mask: Optional[torch.Tensor] = None,
                ):
        """Compute SAC + BC loss. Returns dict with 'loss' + diagnostics."""
        device = qpos.device

        z, image_feat_pool = self._compute_z_and_image_feat(
            pixel_values, input_ids, attention_mask, image_grid_thw, head_image,
        )                                                                         # both (B, *)
        qpos_f = qpos.float()

        # --- base action chunk (for residual conditioning + BC anchor) ---
        base = self._base_action_chunk(
            pixel_values, input_ids, attention_mask, image_grid_thw,
            head_image, qpos_f, task_id,
        )                                                                          # (B, base_H, A)
        base_trunc = base[:, :self.cfg.chunk_size, :].detach()                    # (B, sac_H, A)
        base_flat = base_trunc.reshape(base_trunc.size(0), -1).detach()

        # --- next-state base + critic targets ---
        with torch.no_grad():
            z_next, img_feat_next = self._compute_z_and_image_feat(
                next_pixel_values, next_input_ids, next_attention_mask, next_image_grid_thw,
                next_head_image,
            )
            qpos_next = next_qpos.float()
            base_next = self._base_action_chunk(
                next_pixel_values, next_input_ids, next_attention_mask, next_image_grid_thw,
                next_head_image, qpos_next, task_id,
            )[:, :self.cfg.chunk_size, :]
            base_next_flat = base_next.reshape(base_next.size(0), -1)
            # next-action sample from current policy
            res_next = self._sample_residual(z_next, qpos_next, img_feat_next, base_next_flat,
                                             deterministic=False)
            a_next = (base_next + res_next["a_delta"].view_as(base_next)).reshape(base_next.size(0), -1)
            q1_t = self.qf1_target(z_next, qpos_next, img_feat_next, a_next)
            q2_t = self.qf2_target(z_next, qpos_next, img_feat_next, a_next)
            q_min_t = torch.minimum(q1_t, q2_t)
            alpha = self.log_alpha_action.exp().detach()
            # entropy-regularized target: V(s') = min_q - alpha * log_pi
            v_next = q_min_t - alpha * res_next["log_pi"]
            # chunk reward = sum of per-step rewards
            r_sum = rewards.float().sum(dim=-1)
            # done if any step in chunk terminal (using last step's terminal flag)
            done_chunk = (terminals.float().sum(dim=-1) > 0).float()
            target_q = r_sum + (self.cfg.discount ** self.cfg.chunk_size) * (1.0 - done_chunk) * v_next

        # --- critic loss ---
        a_data_flat = action_chunk_data.reshape(action_chunk_data.size(0), -1).float()
        q1 = self.qf1(z, qpos_f, image_feat_pool, a_data_flat)
        q2 = self.qf2(z, qpos_f, image_feat_pool, a_data_flat)
        critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()

        # --- actor loss ---
        res_now = self._sample_residual(z, qpos_f, image_feat_pool, base_flat, deterministic=False)
        a_pi = (base_trunc + res_now["a_delta"].view_as(base_trunc)).reshape(base_trunc.size(0), -1)
        q1_pi = self.qf1(z, qpos_f, image_feat_pool, a_pi)
        q2_pi = self.qf2(z, qpos_f, image_feat_pool, a_pi)
        q_pi = torch.minimum(q1_pi, q2_pi)
        actor_obj = -(q_pi - alpha * res_now["log_pi"]).mean()

        # --- BC anchor on the in-distribution action_chunk_data ---
        bc_w = float(bc_weight_override if bc_weight_override is not None else self.cfg.bc_weight_init)
        bc_loss = F.mse_loss(a_pi, a_data_flat)
        actor_loss = actor_obj + bc_w * bc_loss

        # --- alpha loss (only if learn_alpha) ---
        alpha_loss = torch.tensor(0.0, device=device)
        if self.log_alpha_action.requires_grad:
            alpha_loss = -(self.log_alpha_action * (res_now["log_pi"].detach() + self.target_entropy)).mean()

        # --- Cal-QL conservative (optional) ---
        calql_loss = torch.tensor(0.0, device=device)
        if self.cfg.calql_alpha > 0:
            a_rand = (torch.rand_like(a_data_flat) * 2.0 - 1.0)
            q1_r = self.qf1(z, qpos_f, image_feat_pool, a_rand)
            q2_r = self.qf2(z, qpos_f, image_feat_pool, a_rand)
            calql_loss = self.cfg.calql_alpha * (
                F.relu(q1_r - q1).mean() + F.relu(q2_r - q2).mean()
            )

        total_loss = critic_loss + actor_loss + alpha_loss + calql_loss

        # diagnostics (NOTE: do NOT put 'loss' in this dict or it overrides total_loss)
        with torch.no_grad():
            diag = {
                "critic_loss": critic_loss.detach(),
                "actor_loss": actor_loss.detach(),
                "actor_obj": actor_obj.detach(),
                "bc_loss": bc_loss.detach(),
                "alpha_loss": alpha_loss.detach(),
                "calql_loss": calql_loss.detach(),
                "alpha": alpha.detach(),
                "q1_mean": q1.mean().detach(),
                "q2_mean": q2.mean().detach(),
                "q_target_mean": target_q.mean().detach(),
                "log_pi_mean": res_now["log_pi"].mean().detach(),
                "std_mean": res_now["std"].mean().detach(),
                "bc_weight": torch.tensor(bc_w, device=device),
            }
        return {"loss": total_loss, **diag}

    def soft_update_target(self):
        tau = self.cfg.tau
        with torch.no_grad():
            for p, p_t in zip(self.qf1.parameters(), self.qf1_target.parameters()):
                p_t.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
            for p, p_t in zip(self.qf2.parameters(), self.qf2_target.parameters()):
                p_t.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    # --- snapshot helpers (only trainable params; base is reloaded fresh from SFT) ---

    def snapshot_state_dict(self) -> dict:
        sd = {}
        # save residual + critics + target nets + alpha
        sd["residual_policy"] = self.residual_policy.state_dict()
        sd["qf1"] = self.qf1.state_dict()
        sd["qf2"] = self.qf2.state_dict()
        sd["qf1_target"] = self.qf1_target.state_dict()
        sd["qf2_target"] = self.qf2_target.state_dict()
        sd["log_alpha_action"] = self.log_alpha_action.detach().cpu()
        return sd

    def load_snapshot_state_dict(self, sd: dict, strict: bool = True):
        miss = []
        if "residual_policy" in sd:
            r = self.residual_policy.load_state_dict(sd["residual_policy"], strict=strict)
            miss += list(getattr(r, "missing_keys", []))
        if "qf1" in sd:
            self.qf1.load_state_dict(sd["qf1"], strict=strict)
        if "qf2" in sd:
            self.qf2.load_state_dict(sd["qf2"], strict=strict)
        if "qf1_target" in sd:
            self.qf1_target.load_state_dict(sd["qf1_target"], strict=strict)
        if "qf2_target" in sd:
            self.qf2_target.load_state_dict(sd["qf2_target"], strict=strict)
        if "log_alpha_action" in sd:
            with torch.no_grad():
                self.log_alpha_action.copy_(sd["log_alpha_action"].to(self.log_alpha_action.device))
        return miss


# ---------- tiny self-test ----------

def _smoke(chunk_size: int):
    """Forward + backward smoke test for a given chunk_size.

    Uses a fake SFT ckpt path that doesn't actually load weights — to exercise
    layer shapes / dtypes / loss-paths without GPU memory pressure.
    Run from the train script for real-weight verification.
    """
    import argparse as _arg
    cfg = SACConfig(chunk_size=chunk_size, action_dim=14, state_dim=14)
    print(f"[smoke chunk={chunk_size}] cfg={cfg}")
    head = ResidualHead(cfg)
    crit = Critic(cfg)
    B = 4
    z = torch.randn(B, cfg.z_dim)
    qpos = torch.randn(B, cfg.state_dim)
    imf = torch.randn(B, cfg.image_feat_dim)
    base = torch.randn(B, cfg.chunk_size * cfg.action_dim)
    mu, std, log_std = head(z, qpos, imf, base)
    print(f"  residual mu {mu.shape} std {std.shape}")
    q = crit(z, qpos, imf, base)
    print(f"  critic q {q.shape}")
    loss = q.mean() + (mu ** 2).mean() + std.mean()
    loss.backward()
    print(f"  smoke OK   loss={loss.item():.4f}")


if __name__ == "__main__":
    for h in (2, 5, 10):
        _smoke(h)
