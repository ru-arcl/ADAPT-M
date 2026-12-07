"""PPO RFT agent on top of frozen QwenVL+ACT SFT base.

Mirrors the SAC agent's structure but swaps SAC objective for PPO clipped surrogate:

  base policy:       QwenVLActSFTModel (frozen)   — same as SAC
  residual policy:   ResidualHead MLP -> (mu, log_std) for residual delta — same shape
  value head:        V(s) MLP, single scalar.  REPLACES twin-Q.
  rollout output:    (action, log_pi_old, value_old, u_old) where u_old is the
                     pre-tanh sample. We store u_old so log_pi can be evaluated
                     under the new policy without inverting tanh.
  losses:
    policy:  -mean( min(ratio*adv, clip(ratio,1-eps,1+eps)*adv) )
    value:   mse( V_new(s), return_target )   (with optional value-clip)
    entropy: -mean( sum_dim 0.5*log(2*pi*e*std^2) )
    bc:      optional MSE anchor of residual a vs data action, weight scheduled

The agent exposes:
  get_batch_action_and_stats(...) -> (a, log_pi_old, value_old, u_old) at rollout
  get_batch_action(...) -> a only (compat)
  forward(**batch) -> dict with 'loss' + diagnostics
"""

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.qwenvl_act_model import QwenVLActSFTModel


@dataclasses.dataclass
class PPOConfig:
    chunk_size: int = 2
    action_dim: int = 14
    state_dim: int = 14
    z_dim: int = 2048
    image_feat_dim: int = 384
    hidden_dim: int = 512
    residual_hidden_dim: int = 256
    value_hidden_dim: int = 256
    n_residual_layers: int = 3
    n_value_layers: int = 3
    residual_scale: float = 0.1
    log_std_max: float = 0.0
    log_std_min: float = -5.0
    # PPO knobs
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    use_value_clip: bool = True
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    discount: float = 0.99
    # BC anchor (helps stability during warmup, decays to 0)
    bc_weight_init: float = 0.5
    # Latent-z integration: feed CVAE prior μ_p as an extra observation to
    # residual/value heads + force base CVAE to z=μ_p (deterministic decoding).
    # Backwards-compatible: when False, behaviour matches the original PPO agent.
    use_latent_z: bool = False
    latent_z_dim: int = 32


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
    """Outputs (mu, log_std) for chunk * action_dim residual delta."""

    def __init__(self, cfg: PPOConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.z_dim + cfg.state_dim + cfg.image_feat_dim + cfg.chunk_size * cfg.action_dim
        if cfg.use_latent_z:
            in_dim += cfg.latent_z_dim
        out_dim = 2 * cfg.chunk_size * cfg.action_dim
        self.net = MLP(in_dim, cfg.residual_hidden_dim, out_dim,
                       n_layers=cfg.n_residual_layers, layer_norm=True)
        with torch.no_grad():
            last = list(self.net.net)[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            # init log_std near log(0.135) ≈ -2.0 for modest exploration
            last.bias[cfg.chunk_size * cfg.action_dim:].fill_(-2.0)

    def forward(self, z, qpos, image_feat_pool, base_action_flat, z_prior=None):
        feats = [z, qpos, image_feat_pool, base_action_flat]
        if z_prior is not None:
            feats.append(z_prior)
        x = torch.cat(feats, dim=-1)
        out = self.net(x)
        D = self.cfg.chunk_size * self.cfg.action_dim
        mu = out[:, :D]
        log_std = out[:, D:].clamp(self.cfg.log_std_min, self.cfg.log_std_max)
        std = log_std.exp()
        return mu, std, log_std


class ValueHead(nn.Module):
    """V(s) where state = concat(z, qpos, image_feat_pool [, z_prior]). Scalar output."""

    def __init__(self, cfg: PPOConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.z_dim + cfg.state_dim + cfg.image_feat_dim
        if cfg.use_latent_z:
            in_dim += cfg.latent_z_dim
        self.net = MLP(in_dim, cfg.value_hidden_dim, 1,
                       n_layers=cfg.n_value_layers, layer_norm=True)

    def forward(self, z, qpos, image_feat_pool, z_prior=None):
        feats = [z, qpos, image_feat_pool]
        if z_prior is not None:
            feats.append(z_prior)
        x = torch.cat(feats, dim=-1)
        return self.net(x).squeeze(-1)


def _gaussian_log_prob(u, mu, log_std):
    """Per-sample log prob of u ~ N(mu, std) summed across last dim."""
    var = (2.0 * log_std).exp()
    return -0.5 * (((u - mu) ** 2) / (var + 1e-8)
                   + 2.0 * log_std + math.log(2.0 * math.pi)).sum(dim=-1)


def _gaussian_entropy(log_std):
    """Per-sample entropy of N(*, std) summed across last dim. log_std: (B, D)."""
    return (0.5 * math.log(2.0 * math.pi * math.e) + log_std).sum(dim=-1)


# ---------- main agent ----------

class QwenVLActPPOAgent(nn.Module):
    def __init__(self,
                 sft_args_path: str,
                 sft_ckpt_path: str,
                 qwen_path: str,
                 dino_path: str,
                 ppo_cfg: PPOConfig,
                 task_id_for_rl: int = 0,
                 attn_implementation: str = "flash_attention_2"):
        super().__init__()
        self.cfg = ppo_cfg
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
        self.residual_policy = ResidualHead(ppo_cfg)
        self.value_head = ValueHead(ppo_cfg)

        # --- optional: latent-z integration ---
        if bool(getattr(ppo_cfg, "use_latent_z", False)):
            # 1) validate latent dim matches SFT
            actual_latent = int(self.base_model.action_head.latent_dim)
            if actual_latent != int(ppo_cfg.latent_z_dim):
                raise ValueError(
                    f"PPOConfig.latent_z_dim={ppo_cfg.latent_z_dim} does not match base "
                    f"action_head.latent_dim={actual_latent}; update config to match SFT."
                )
            # 2) force base CVAE prior to z = mu_p (no sampling), so base action is
            #    deterministic given (image, qpos, task). This makes the residual's
            #    learning target stable (no per-call latent noise to compensate for).
            try:
                import models.detr.modeling_action_head as _mah
                _mah.reparametrize = lambda mu, logvar: mu
                print("[Agent] use_latent_z=True → base reparametrize() patched: z = mu_p (deterministic)",
                      flush=True)
            except Exception as e:
                print(f"[Agent] WARNING: failed to monkey-patch reparametrize: {e}", flush=True)
            print(f"[Agent] use_latent_z=True → residual+value heads receive z_prior (dim={actual_latent})",
                  flush=True)

    # --- helpers ---

    @torch.no_grad()
    def _compute_z_and_image_feat(self, pixel_values, input_ids, attention_mask,
                                  image_grid_thw, head_image):
        z = self.base_model._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw)
        z = z.detach().float()
        feat = self.base_model.action_head.backbones[0].backbone(head_image[:, 0])
        image_feat_pool = feat.mean(dim=(2, 3)).detach().float()
        return z, image_feat_pool

    @torch.no_grad()
    def _base_action_chunk(self, pixel_values, input_ids, attention_mask, image_grid_thw,
                          head_image, qpos, task_id):
        a_hat = self.base_model.predict_action(
            pixel_values, input_ids, attention_mask, image_grid_thw,
            head_image, qpos, task_id,
        )
        return a_hat.float()

    @torch.no_grad()
    def _compute_z_prior(self, task_id):
        """Per-task CVAE prior mean mu_p. Shape (B, latent_z_dim).

        Uses base_model.compute_prior_for_tasks which runs the same prior
        encoder path as predict_action. Returns float32 on task_id.device.
        """
        mu_p, _ = self.base_model.compute_prior_for_tasks(task_id)
        return mu_p.to(device=task_id.device, dtype=torch.float32)

    # --- inference (actor side) ---

    @torch.no_grad()
    def get_batch_action_and_stats(self, *,
                                    pixel_values, input_ids, attention_mask, image_grid_thw,
                                    head_image, qpos, task_id, deterministic=False):
        """Used at rollout time. Returns dict with:
            action:    (B, sac_H, A) — normalized, includes base + tanh(u)*scale
            log_pi:    (B,)          — Gaussian log prob of u under current policy
            value:     (B,)          — V(s_t) from value head
            u:         (B, sac_H*A)  — pre-tanh sample (stored so PPO can recompute log_pi)
        """
        z, image_feat_pool = self._compute_z_and_image_feat(
            pixel_values, input_ids, attention_mask, image_grid_thw, head_image,
        )
        qpos = qpos.float()
        base = self._base_action_chunk(pixel_values, input_ids, attention_mask, image_grid_thw,
                                       head_image, qpos, task_id)
        base_trunc = base[:, :self.cfg.chunk_size, :]
        base_flat = base_trunc.reshape(base_trunc.size(0), -1)
        z_prior = self._compute_z_prior(task_id) if self.cfg.use_latent_z else None
        mu, std, log_std = self.residual_policy(z, qpos, image_feat_pool, base_flat, z_prior=z_prior)
        if deterministic:
            eps = torch.zeros_like(mu)
        else:
            eps = torch.randn_like(mu)
        u = mu + std * eps
        log_pi = _gaussian_log_prob(u, mu, log_std)
        a_delta = torch.tanh(u) * self.cfg.residual_scale
        action = base_trunc + a_delta.view_as(base_trunc)
        value = self.value_head(z, qpos, image_feat_pool, z_prior=z_prior)
        return {
            "action": action,
            "log_pi": log_pi,
            "value": value,
            "u": u,
        }

    @torch.no_grad()
    def get_batch_action(self, *, deterministic=False, **kwargs):
        """Backward-compat: action only."""
        return self.get_batch_action_and_stats(deterministic=deterministic, **kwargs)["action"]

    # --- training (learner side) ---

    def forward(self, *,
                pixel_values, input_ids, attention_mask, image_grid_thw,
                head_image,
                qpos,                  # (B, state_dim) normalized
                action_chunk_data,     # (B, chunk_size, action_dim) — what env executed
                u_old,                 # (B, chunk_size*action_dim) — pre-tanh sample at rollout
                log_pi_old,            # (B,) — log Gaussian prob of u_old under old policy
                value_old,             # (B,) — V(s_t) under old critic
                advantages,            # (B,) — pre-computed advantage (e.g. mc_return - value_old)
                returns,               # (B,) — value target (e.g. mc_returns)
                task_id,
                bc_weight_override: Optional[float] = None,
                ):
        device = qpos.device

        z, image_feat_pool = self._compute_z_and_image_feat(
            pixel_values, input_ids, attention_mask, image_grid_thw, head_image,
        )
        qpos_f = qpos.float()

        # base action chunk (for residual conditioning + BC anchor)
        base = self._base_action_chunk(
            pixel_values, input_ids, attention_mask, image_grid_thw,
            head_image, qpos_f, task_id,
        )
        base_trunc = base[:, :self.cfg.chunk_size, :].detach()
        base_flat = base_trunc.reshape(base_trunc.size(0), -1).detach()

        z_prior = self._compute_z_prior(task_id) if self.cfg.use_latent_z else None

        # current policy params at s_t
        mu_new, std_new, log_std_new = self.residual_policy(z, qpos_f, image_feat_pool, base_flat,
                                                              z_prior=z_prior)
        log_pi_new = _gaussian_log_prob(u_old, mu_new, log_std_new)

        # advantage normalization (per-batch) — empirically stable
        adv = advantages.float()
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-6)

        ratio = torch.exp(log_pi_new - log_pi_old.float())
        unclipped = ratio * adv_norm
        clipped = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_norm
        policy_loss = -torch.min(unclipped, clipped).mean()

        # value loss
        value_new = self.value_head(z, qpos_f, image_feat_pool, z_prior=z_prior)
        if self.cfg.use_value_clip:
            v_clipped = value_old.float() + torch.clamp(
                value_new - value_old.float(),
                -self.cfg.value_clip_eps, self.cfg.value_clip_eps,
            )
            vl1 = (value_new - returns.float()) ** 2
            vl2 = (v_clipped - returns.float()) ** 2
            value_loss = 0.5 * torch.max(vl1, vl2).mean()
        else:
            value_loss = 0.5 * F.mse_loss(value_new, returns.float())

        # entropy bonus
        entropy = _gaussian_entropy(log_std_new).mean()

        # BC anchor: keep policy near base + small residual
        a_delta_new = torch.tanh(mu_new) * self.cfg.residual_scale  # deterministic part
        a_pi_new = (base_trunc + a_delta_new.view_as(base_trunc)).reshape(base_trunc.size(0), -1)
        a_data_flat = action_chunk_data.reshape(action_chunk_data.size(0), -1).float()
        bc_loss = F.mse_loss(a_pi_new, a_data_flat)
        bc_w = float(bc_weight_override if bc_weight_override is not None else self.cfg.bc_weight_init)

        total_loss = (policy_loss
                      + self.cfg.vf_coef * value_loss
                      - self.cfg.ent_coef * entropy
                      + bc_w * bc_loss)

        with torch.no_grad():
            approx_kl = (log_pi_old.float() - log_pi_new).mean()
            clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean()
            diag = {
                "policy_loss": policy_loss.detach(),
                "value_loss": value_loss.detach(),
                "entropy": entropy.detach(),
                "bc_loss": bc_loss.detach(),
                "approx_kl": approx_kl.detach(),
                "clip_frac": clip_frac.detach(),
                "ratio_mean": ratio.mean().detach(),
                "ratio_max": ratio.max().detach(),
                "ratio_min": ratio.min().detach(),
                "value_mean": value_new.mean().detach(),
                "return_mean": returns.float().mean().detach(),
                "advantage_mean": adv.mean().detach(),
                "advantage_std": adv.std().detach(),
                "log_pi_new_mean": log_pi_new.mean().detach(),
                "log_pi_old_mean": log_pi_old.float().mean().detach(),
                "std_mean": std_new.mean().detach(),
                "bc_weight": torch.tensor(bc_w, device=device),
            }
        return {"loss": total_loss, **diag}

    # --- snapshot helpers ---

    def snapshot_state_dict(self) -> dict:
        return {
            "residual_policy": self.residual_policy.state_dict(),
            "value_head": self.value_head.state_dict(),
        }

    def load_snapshot_state_dict(self, sd: dict, strict: bool = True):
        miss = []
        if "residual_policy" in sd:
            r = self.residual_policy.load_state_dict(sd["residual_policy"], strict=strict)
            miss += list(getattr(r, "missing_keys", []))
        if "value_head" in sd:
            self.value_head.load_state_dict(sd["value_head"], strict=strict)
        return miss


# ---------- tiny smoke ----------

def _smoke(chunk_size: int):
    cfg = PPOConfig(chunk_size=chunk_size, action_dim=14, state_dim=14)
    print(f"[smoke chunk={chunk_size}] cfg={cfg}")
    head = ResidualHead(cfg)
    val = ValueHead(cfg)
    B = 4
    z = torch.randn(B, cfg.z_dim)
    qpos = torch.randn(B, cfg.state_dim)
    imf = torch.randn(B, cfg.image_feat_dim)
    base = torch.randn(B, cfg.chunk_size * cfg.action_dim)
    mu, std, log_std = head(z, qpos, imf, base)
    print(f"  residual mu {mu.shape} std {std.shape}")
    v = val(z, qpos, imf)
    print(f"  value {v.shape}")
    loss = mu.mean() + std.mean() + v.mean()
    loss.backward()
    print(f"  smoke OK loss={loss.item():.4f}")


if __name__ == "__main__":
    for h in (2, 5, 10):
        _smoke(h)
