"""Rational Quadratic Neural Spline coupling layer (Durkan et al., NeurIPS 2019).

A more expressive alternative to ``AffineCouplingAdaLN``. For each active dim, the
conditioner outputs ``3K-1`` parameters (K bin widths, K bin heights, K-1 internal
derivatives) that define a piecewise rational-quadratic monotone spline on
``[-B, B]``. Outside ``[-B, B]`` the transform is the identity (linear extrapolation).

This is exactly the parametrization used by the nflows library, but implemented from
scratch in a way that matches the AdaLN-conditioner style of the rest of MAR-NF.

Tests live in ``tests/test_spline_coupling.py``.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow_layers import CouplingConditioner


_DEFAULT_NUM_BINS = 8
_MIN_BIN_WIDTH = 1e-3
_MIN_BIN_HEIGHT = 1e-3
_MIN_DERIVATIVE = 1e-3


def _spline_params(raw, num_bins, B, num_active):
    """Reshape and normalize raw conditioner output into spline parameters.

    raw: (N, num_active * (3K - 1))   from the conditioner, per-active-dim
    Returns (cum_widths, cum_heights, derivatives) — each (N, num_active, K+1)
    where the +1 is the right edge.
    """
    K = num_bins
    raw = raw.view(-1, num_active, 3 * K - 1)
    w_raw = raw[..., :K]
    h_raw = raw[..., K:2 * K]
    d_raw = raw[..., 2 * K:]  # (N, num_active, K-1) internal derivatives

    # widths: softmax then scale to [_MIN_BIN_WIDTH, ...] summing to 2B
    widths = F.softmax(w_raw, dim=-1)
    widths = _MIN_BIN_WIDTH + (1 - _MIN_BIN_WIDTH * K) * widths
    widths = widths * 2 * B
    cum_widths = torch.cumsum(widths, dim=-1)
    cum_widths = F.pad(cum_widths, (1, 0), value=0.0)
    cum_widths = cum_widths - B  # shift so range is [-B, B]

    heights = F.softmax(h_raw, dim=-1)
    heights = _MIN_BIN_HEIGHT + (1 - _MIN_BIN_HEIGHT * K) * heights
    heights = heights * 2 * B
    cum_heights = torch.cumsum(heights, dim=-1)
    cum_heights = F.pad(cum_heights, (1, 0), value=0.0)
    cum_heights = cum_heights - B

    # Internal derivatives. We want derivative = 1 at raw=0 so that, combined with
    # uniform bin widths/heights from softmax(zeros), the layer is exactly identity at
    # initialization (matching the zero-init invariant of the rest of MAR-NF).
    # softplus(raw + log(e-1)) evaluates to 1 at raw=0 and stays > 0 everywhere.
    SHIFT = math.log(math.e - 1.0)  # ≈ 0.5413
    derivatives_internal = F.softplus(d_raw + SHIFT)
    derivatives = F.pad(derivatives_internal, (1, 1), value=1.0)
    return cum_widths, cum_heights, derivatives


def _searchsorted(sorted_seq, values):
    """Per-row binary search. sorted_seq: (..., K+1), values: (..., 1).
    Returns bin index in [0, K-1] (clamped)."""
    return torch.sum(values >= sorted_seq, dim=-1) - 1


def _rqs_forward_or_inverse(inputs, cum_widths, cum_heights, derivatives,
                            B, inverse=False):
    """Compute the RQS forward or inverse and log-det.

    inputs: (N, num_active)  value in (-inf, inf)
    cum_widths / cum_heights: (N, num_active, K+1)
    derivatives: (N, num_active, K+1)
    Returns (outputs, log_det)
    """
    inside = (inputs >= -B) & (inputs <= B)
    log_det = torch.zeros_like(inputs)
    outputs = inputs.clone()

    if not inside.any():
        return outputs, log_det

    inputs_inside = inputs[inside]
    cum_w = cum_widths[inside]
    cum_h = cum_heights[inside]
    der = derivatives[inside]

    # find bin
    if inverse:
        bin_idx = _searchsorted(cum_h, inputs_inside.unsqueeze(-1))
    else:
        bin_idx = _searchsorted(cum_w, inputs_inside.unsqueeze(-1))
    bin_idx = bin_idx.clamp(0, cum_w.shape[-1] - 2)

    bi = bin_idx.unsqueeze(-1)
    in_x = cum_w.gather(-1, bi).squeeze(-1)
    out_x = cum_w.gather(-1, bi + 1).squeeze(-1)
    in_y = cum_h.gather(-1, bi).squeeze(-1)
    out_y = cum_h.gather(-1, bi + 1).squeeze(-1)
    d_k = der.gather(-1, bi).squeeze(-1)
    d_k1 = der.gather(-1, bi + 1).squeeze(-1)

    bw = out_x - in_x
    bh = out_y - in_y
    s = bh / bw  # slope of connecting line

    if inverse:
        # solve for x given y. From RQS paper (eq. 25-29 in nflows code):
        a = bh * (s - d_k) + (inputs_inside - in_y) * (d_k1 + d_k - 2 * s)
        b = bh * d_k - (inputs_inside - in_y) * (d_k1 + d_k - 2 * s)
        c = -s * (inputs_inside - in_y)
        disc = b.pow(2) - 4 * a * c
        disc = disc.clamp_min(0.0)
        root = 2 * c / (-b - torch.sqrt(disc))
        x_inside = root * bw + in_x
        # log-det of inverse = -log-det of forward at the recovered x
        s_root = root
        num = s.pow(2) * (d_k1 * s_root.pow(2) + 2 * s * s_root * (1 - s_root)
                          + d_k * (1 - s_root).pow(2))
        den = (s + (d_k1 + d_k - 2 * s) * s_root * (1 - s_root)).pow(2)
        log_d = torch.log(num) - torch.log(den)
        outputs[inside] = x_inside
        log_det[inside] = -log_d
    else:
        s_k = (inputs_inside - in_x) / bw  # ∈ [0, 1]
        num = bh * (s * s_k.pow(2) + d_k * s_k * (1 - s_k))
        den = s + (d_k1 + d_k - 2 * s) * s_k * (1 - s_k)
        y_inside = in_y + num / den
        log_d_num = s.pow(2) * (d_k1 * s_k.pow(2) + 2 * s * s_k * (1 - s_k)
                                + d_k * (1 - s_k).pow(2))
        log_d_den = (s + (d_k1 + d_k - 2 * s) * s_k * (1 - s_k)).pow(2)
        log_d = torch.log(log_d_num) - torch.log(log_d_den)
        outputs[inside] = y_inside
        log_det[inside] = log_d

    return outputs, log_det


class RQSCouplingAdaLN(nn.Module):
    """Single RQS coupling layer with an AdaLN conditioner.

    Mirrors the API of ``AffineCouplingAdaLN``: ``forward(x, z) -> (y, log_det)`` and
    ``inverse(y, z) -> x``.
    """

    def __init__(self, target_channels, z_channels, width, num_res_blocks,
                 mask, num_bins=_DEFAULT_NUM_BINS, B=3.0, grad_checkpointing=False):
        super().__init__()
        if mask.dtype not in (torch.float32, torch.float64):
            mask = mask.float()
        if mask.shape != (target_channels,):
            raise ValueError(f"mask shape {mask.shape} != ({target_channels},)")
        self.register_buffer("mask", mask.float())
        self.target_channels = target_channels
        self.num_bins = num_bins
        self.B = B
        # active dims
        self.num_active = int(mask.sum().item())
        # conditioner output dim: per-active-dim (3K - 1) params
        self.params_per_dim = 3 * num_bins - 1
        self.cond_out_dim = self.num_active * self.params_per_dim
        # NOTE: CouplingConditioner produces 2*in_channels by default; we override by
        # constructing it manually then patching its final layer's output dim.
        self.conditioner = CouplingConditioner(
            in_channels=target_channels,
            z_channels=z_channels,
            width=width,
            num_res_blocks=num_res_blocks,
            grad_checkpointing=grad_checkpointing,
        )
        # Override final layer to produce the spline params (and re-zero-init)
        self.conditioner.final_layer.linear = nn.Linear(width, self.cond_out_dim, bias=True)
        nn.init.constant_(self.conditioner.final_layer.linear.weight, 0)
        nn.init.constant_(self.conditioner.final_layer.linear.bias, 0)

        # cache active mask indices
        active_idx = torch.where(mask > 0.5)[0]
        self.register_buffer("active_idx", active_idx)

    def _params(self, x_passive, z):
        """Run conditioner and reshape to (cum_w, cum_h, derivs) over active dims."""
        # The CouplingConditioner returns (shift, log_scale_raw) split-in-half from a
        # 2*in_channels output; we need raw output of shape (N, cond_out_dim). Bypass
        # the chunk split.
        h = self.conditioner.input_proj(x_passive)
        y = self.conditioner.cond_embed(z)
        for block in self.conditioner.res_blocks:
            h = block(h, y)
        raw = self.conditioner.final_layer(h, y)  # (N, cond_out_dim)
        cum_w, cum_h, der = _spline_params(raw, self.num_bins, self.B, self.num_active)
        return cum_w, cum_h, der

    def forward(self, x, z):
        m = self.mask
        x_passive = x * (1.0 - m)
        cum_w, cum_h, der = self._params(x_passive, z)
        x_active = x[:, self.active_idx]  # (N, num_active)
        y_active, log_det_active = _rqs_forward_or_inverse(
            x_active, cum_w, cum_h, der, self.B, inverse=False)
        y = x.clone()
        y[:, self.active_idx] = y_active
        log_det = log_det_active.sum(dim=-1)
        return y, log_det

    def inverse(self, y, z):
        m = self.mask
        # Passive dims preserved by forward, so y_passive == x_passive
        y_passive = y * (1.0 - m)
        cum_w, cum_h, der = self._params(y_passive, z)
        y_active = y[:, self.active_idx]
        x_active, _ = _rqs_forward_or_inverse(
            y_active, cum_w, cum_h, der, self.B, inverse=True)
        x = y.clone()
        x[:, self.active_idx] = x_active
        return x
