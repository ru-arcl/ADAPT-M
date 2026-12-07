"""Flow Matching head for VLA policies (π0-style).

Reference:
    Black et al. 2024 "π0: A Vision-Language-Action Flow Model"
    https://arxiv.org/abs/2410.24164
    which applies Lipman et al. 2022 "Flow Matching for Generative Modeling"
    to robot action prediction.

The head learns a velocity field v_θ(x_t, t, z) that transports Gaussian
noise to the action distribution along straight (linear interpolation) paths.

Training
--------
    t ~ U[0, 1]
    ε ~ N(0, I)
    x_t = (1 - t) * ε + t * x₁          (linear interpolation)
    v* = x₁ - ε                           (ground-truth velocity)
    loss = MSE(v_θ(x_t, t, z), v*)

Sampling
--------
    x₀ ~ N(0, I) * temperature
    Euler ODE: x_{i+1} = x_i + (1/num_steps) * v_θ(x_i, i/N, z)

The network is the same SimpleMLPAdaLN used by DiffLoss, but with
out_channels = target_channels (velocity has same dim as action, no VLB
trick) and continuous t ∈ [0, 1000] fed to the sinusoidal embedder.

Public API (identical to DiffLoss / FlowLoss)
----------------------------------------------
    forward(target, z) -> scalar loss
    sample(z, temperature, cfg) -> (B, target_channels)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffloss import SimpleMLPAdaLN


class FlowMatchingLoss(nn.Module):
    def __init__(
        self,
        target_channels: int,
        z_channels: int,
        depth: int = 8,
        width: int = 1280,
        num_sampling_steps: str = "10",
        grad_checkpointing: bool = False,
        vec_channels=None,
    ):
        super().__init__()
        self.in_channels = target_channels
        self.num_steps = int(num_sampling_steps)

        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=target_channels,   # velocity dim == action dim, no VLB doubling
            z_channels=z_channels,
            num_res_blocks=depth,
            grad_checkpointing=grad_checkpointing,
            vec_channels=vec_channels,
        )

    def forward(self, target: torch.Tensor, z: torch.Tensor, mask=None, vec=None) -> torch.Tensor:
        B = target.shape[0]
        # Sample continuous t in [0, 1]; scale to [0, 1000] for the sinusoidal embedder.
        t = torch.rand(B, device=target.device, dtype=target.dtype)
        noise = torch.randn_like(target)
        x_t = (1.0 - t[:, None]) * noise + t[:, None] * target
        v_target = target - noise
        v_pred = self.net(x_t, t * 1000.0, z, vec=vec)
        loss = F.mse_loss(v_pred, v_target, reduction="none").mean(dim=-1)
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        else:
            loss = loss.mean()
        return loss

    @torch.no_grad()
    def sample(
        self,
        z: torch.Tensor,
        temperature: float = 1.0,
        cfg: float = 1.0,
        vec=None,
    ) -> torch.Tensor:
        dt = 1.0 / self.num_steps

        if cfg != 1.0:
            # z is (2*B, C): first B cond, last B uncond — matches DiffLoss convention.
            B = z.shape[0] // 2
            z_cond, z_uncond = z[:B], z[B:]
            x = temperature * torch.randn(B, self.in_channels, device=z.device, dtype=z.dtype)
            for i in range(self.num_steps):
                t_emb = torch.full((B,), i * dt * 1000.0, device=z.device, dtype=z.dtype)
                v_cond = self.net(x, t_emb, z_cond, vec=vec)
                v_uncond = self.net(x, t_emb, z_uncond, vec=vec)
                x = x + dt * (v_uncond + cfg * (v_cond - v_uncond))
            # Return (2*B, C) with duplicate samples to match DiffLoss shape convention.
            return torch.cat([x, x], dim=0)
        else:
            B = z.shape[0]
            x = temperature * torch.randn(B, self.in_channels, device=z.device, dtype=z.dtype)
            for i in range(self.num_steps):
                t_emb = torch.full((B,), i * dt * 1000.0, device=z.device, dtype=z.dtype)
                v = self.net(x, t_emb, z, vec=vec)
                x = x + dt * v
            return x
