"""FlowLoss — conditional normalizing-flow head (drop-in for DiffLoss).

Architecture:
  1. Alternating affine coupling layers (AdaLN-modulated conditioner).
  2. Fixed random orthogonal mixing between consecutive couplings
     (Glow-style). Registered as buffers (non-learnable). |det|=1 so the
     log-det contribution is zero — the Q matrices just rotate the basis
     so each coupling's active-dim mask sees a different linear combination.
  3. Gaussian noise augmentation on the target during training only
     (default sigma=0.02) to smooth the target distribution slightly.
  4. Default hyperparameters: depth=8, width=512.

Public API:
    forward(target, z, mask=None) -> scalar NLL
    sample(z, temperature=1.0, cfg=1.0) -> (N, target_channels)

Matches the DiffLoss interface — same slot in any model that uses
DiffLoss / FlowLoss interchangeably as an action (or image-token) head.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .flow_layers import (
    AffineCouplingAdaLN,
    make_alternating_masks,
    make_permutation_masks,
)
from .spline_coupling import RQSCouplingAdaLN


def _gaussian_log_prob(u: torch.Tensor) -> torch.Tensor:
    """log N(u; 0, I) summed over last dim. Returns shape (N,)."""
    C = u.shape[-1]
    return -0.5 * (u.pow(2).sum(dim=-1) + C * math.log(2.0 * math.pi))


class FlowLoss(nn.Module):
    """FlowLoss: affine coupling + Glow-style orthogonal mixing + noise aug."""

    def __init__(
        self,
        target_channels: int,
        z_channels: int,
        depth: int = 8,
        width: int = 512,
        num_sampling_steps=None,            # accepted for CLI parity; ignored
        grad_checkpointing: bool = False,
        num_res_blocks: int = 2,
        s_bound: float = 2.0,
        mask_type: str = "alternating",
        learned_base_scale: bool = False,
        coupling_type: str = "affine",
        spline_num_bins: int = 8,
        spline_B: float = 3.0,
        noise_sigma: float = 0.02,
    ):
        super().__init__()
        self.in_channels = target_channels
        self.z_channels = z_channels
        self.depth = depth
        self.width = width
        self.s_bound = s_bound
        self.coupling_type = coupling_type
        self.noise_sigma = float(noise_sigma)

        if mask_type == "alternating":
            masks = make_alternating_masks(depth, target_channels)
        elif mask_type == "permutation":
            masks = make_permutation_masks(depth, target_channels)
        else:
            raise ValueError(f"unknown mask_type {mask_type}")

        if coupling_type == "affine":
            self.layers = nn.ModuleList([
                AffineCouplingAdaLN(
                    target_channels=target_channels,
                    z_channels=z_channels,
                    width=width,
                    num_res_blocks=num_res_blocks,
                    mask=masks[i],
                    s_bound=s_bound,
                    grad_checkpointing=grad_checkpointing,
                )
                for i in range(depth)
            ])
        elif coupling_type == "rqs":
            self.layers = nn.ModuleList([
                RQSCouplingAdaLN(
                    target_channels=target_channels,
                    z_channels=z_channels,
                    width=width,
                    num_res_blocks=num_res_blocks,
                    mask=masks[i],
                    num_bins=spline_num_bins,
                    B=spline_B,
                    grad_checkpointing=grad_checkpointing,
                )
                for i in range(depth)
            ])
        else:
            raise ValueError(f"unknown coupling_type {coupling_type!r}")

        if learned_base_scale:
            self.log_base_scale = nn.Parameter(torch.zeros(target_channels))
        else:
            self.register_parameter("log_base_scale", None)

        # --- Fixed random orthogonal mixing between layers ---
        # One (d × d) orthogonal matrix per gap. |det Q|=1 → zero log_det
        # contribution. Inverse is Q^T. Seed before QR so all DDP ranks and
        # ckpt reloads share the same Qs.
        _gen = torch.Generator(device="cpu").manual_seed(0xD07D)
        for i in range(depth - 1):
            A = torch.randn(target_channels, target_channels, generator=_gen)
            Q, _ = torch.linalg.qr(A)
            sign = torch.linalg.det(Q).sign()
            Q = Q * sign                                      # ensure det(Q) = +1
            self.register_buffer(f"orth_mix_{i}", Q.contiguous())

    def _Q(self, i: int) -> torch.Tensor:
        return getattr(self, f"orth_mix_{i}")

    # ---------------- core flow passes ----------------

    def forward_flow(self, x: torch.Tensor, z: torch.Tensor):
        """x -> u. Accumulates sum_log_det (orthogonal mixes contribute 0)."""
        sum_log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        u = x
        for i, layer in enumerate(self.layers):
            u, log_det = layer(u, z)
            sum_log_det = sum_log_det + log_det
            if i < len(self.layers) - 1:
                Q = self._Q(i).to(dtype=u.dtype)
                u = u @ Q                                      # |det Q|=1 → +0
        return u, sum_log_det

    def inverse_flow(self, u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """u -> x. Undoes the orthogonal mixing (Q^T) in reverse order."""
        x = u
        for i in reversed(range(len(self.layers))):
            if i < len(self.layers) - 1:
                Q = self._Q(i).to(dtype=x.dtype)
                x = x @ Q.T
            x = self.layers[i].inverse(x, z)
        return x

    def log_prob(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        u, sum_log_det = self.forward_flow(x, z)
        if self.log_base_scale is not None:
            log_scale = self.log_base_scale
            log_base = -0.5 * (
                (u / torch.exp(log_scale)).pow(2).sum(dim=-1)
                + u.shape[-1] * math.log(2.0 * math.pi)
                + 2.0 * log_scale.sum()
            )
        else:
            log_base = _gaussian_log_prob(u)
        return log_base + sum_log_det

    # ---------------- public API (drop-in for DiffLoss) ----------------

    def forward(self, target: torch.Tensor, z: torch.Tensor, mask=None) -> torch.Tensor:
        # --- Gaussian noise augmentation during training only ---
        if self.training and self.noise_sigma > 0.0:
            target = target + self.noise_sigma * torch.randn_like(target)

        nll = -self.log_prob(target, z)
        if mask is not None:
            loss = (nll * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = nll.mean()
        return loss

    def sample(self, z: torch.Tensor, temperature: float = 1.0, cfg: float = 1.0):
        C = self.in_channels
        if cfg != 1.0:
            half = z.shape[0] // 2
            assert z.shape[0] == 2 * half, "CFG requires z to be [cond, uncond] halves"
            u = temperature * torch.randn(half, C, device=z.device, dtype=z.dtype)
            z_cond, z_uncond = z[:half], z[half:]
            x_cond = self.inverse_flow(u, z_cond)
            x_uncond = self.inverse_flow(u, z_uncond)
            x_cfg = x_uncond + cfg * (x_cond - x_uncond)
            return torch.cat([x_cfg, x_cfg], dim=0)
        else:
            u = temperature * torch.randn(z.shape[0], C, device=z.device, dtype=z.dtype)
            return self.inverse_flow(u, z)
