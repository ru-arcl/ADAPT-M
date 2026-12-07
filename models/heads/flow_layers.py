"""Layer primitives for the normalizing-flow head used as a drop-in replacement for
``models.heads.diffloss.DiffLoss``. The style mirrors ``diffloss.py`` closely (same
``modulate`` helper, same ``adaLN_modulation`` scheme, same zero-init final layers)
so the diff is easy to read for anyone familiar with MAR.

A flow is a stack of ``AffineCouplingAdaLN`` layers: each layer partitions the
``target_channels`` feature dimension into passive and active subsets via a binary
mask, then applies ``y = (1-m)*x + m*(x*exp(log_scale) + shift)`` with
``(shift, log_scale) = f_theta(x*(1-m), z)``. The conditioner ``f_theta`` is an
AdaLN-conditioned MLP (same structure as DiffLoss's ``SimpleMLPAdaLN`` minus the
time embedding).
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ResBlock(nn.Module):
    """AdaLN residual block — identical structure to ``diffloss.ResBlock``."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True),
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """AdaLN final-projection layer — identical structure to ``diffloss.FinalLayer``."""

    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class CouplingConditioner(nn.Module):
    """AdaLN-conditioned MLP that maps ``(x_passive, z)`` to ``(shift, log_scale_raw)``.

    The structure mirrors ``SimpleMLPAdaLN`` in ``diffloss.py`` minus the time-embedding
    path — there is no diffusion time in an NF.
    """

    def __init__(self, in_channels, z_channels, width, num_res_blocks,
                 grad_checkpointing=False):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing

        self.input_proj = nn.Linear(in_channels, width)
        self.cond_embed = nn.Linear(z_channels, width)

        self.res_blocks = nn.ModuleList([ResBlock(width) for _ in range(num_res_blocks)])
        self.final_layer = FinalLayer(width, 2 * in_channels)

        self._initialize_weights()

    def _initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)

        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x_passive, z):
        h = self.input_proj(x_passive)
        y = self.cond_embed(z)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                h = checkpoint(block, h, y, use_reentrant=False)
        else:
            for block in self.res_blocks:
                h = block(h, y)
        out = self.final_layer(h, y)
        shift, log_scale_raw = out.chunk(2, dim=-1)
        return shift, log_scale_raw


class AffineCouplingAdaLN(nn.Module):
    """Single affine coupling layer with an AdaLN conditioner.

    Let ``m`` be the (active) binary mask over the feature dim. Forward:
        y = (1 - m) * x + m * (x * exp(log_scale) + shift)
    Inverse:
        x = (1 - m) * y + m * ((y - shift) * exp(-log_scale))
    with
        (shift, log_scale_raw) = conditioner(x * (1 - m), z)
        log_scale = s_bound * tanh(log_scale_raw)

    Zero-init of the conditioner's final linear layer gives
    ``(shift, log_scale) == (0, 0)``, so the layer is the identity at step 0.
    """

    def __init__(self, target_channels, z_channels, width, num_res_blocks,
                 mask, s_bound=2.0, grad_checkpointing=False):
        super().__init__()
        if mask.dtype not in (torch.float32, torch.float64):
            mask = mask.float()
        if mask.shape != (target_channels,):
            raise ValueError(f"mask shape {mask.shape} does not match C={target_channels}")
        self.register_buffer("mask", mask.float())
        self.target_channels = target_channels
        self.s_bound = s_bound
        self.conditioner = CouplingConditioner(
            in_channels=target_channels,
            z_channels=z_channels,
            width=width,
            num_res_blocks=num_res_blocks,
            grad_checkpointing=grad_checkpointing,
        )

    def _st(self, x_passive, z):
        shift, log_scale_raw = self.conditioner(x_passive, z)
        log_scale = self.s_bound * torch.tanh(log_scale_raw)
        m = self.mask
        # only the active positions see non-zero shift/log_scale
        shift = shift * m
        log_scale = log_scale * m
        return shift, log_scale

    def forward(self, x, z):
        """Returns (y, log_det) where log_det is (N,)."""
        m = self.mask
        x_passive = x * (1.0 - m)
        shift, log_scale = self._st(x_passive, z)
        y = x_passive + m * (x * torch.exp(log_scale) + shift)
        log_det = log_scale.sum(dim=-1)
        return y, log_det

    def inverse(self, y, z):
        """Returns x. No log-det returned — only needed for sampling."""
        m = self.mask
        # x_passive == y_passive because forward leaves passive dims untouched
        y_passive = y * (1.0 - m)
        shift, log_scale = self._st(y_passive, z)
        x_active = (y - shift) * torch.exp(-log_scale)
        x = y_passive + m * x_active
        return x


def make_alternating_masks(num_layers, num_channels, dtype=torch.float32):
    """Alternating bit masks: even layers have mask [1,0,1,0,...], odd layers flip.

    For a typical 16-D MAR token this means exactly half the dims are transformed per
    layer. Over ``num_layers`` layers each dim is on both sides of every coupling
    multiple times so the flow is expressive.
    """
    base = torch.zeros(num_channels, dtype=dtype)
    base[::2] = 1.0
    masks = []
    for i in range(num_layers):
        masks.append(base.clone() if i % 2 == 0 else (1.0 - base))
    return masks


def make_permutation_masks(num_layers, num_channels, seed=0, dtype=torch.float32):
    """Random-half masks that rotate each layer. Useful when ``num_channels`` is odd
    or when we want more mixing than bit-alternation gives. Unused by default.
    """
    g = torch.Generator().manual_seed(seed)
    masks = []
    for i in range(num_layers):
        perm = torch.randperm(num_channels, generator=g)
        m = torch.zeros(num_channels, dtype=dtype)
        m[perm[: num_channels // 2]] = 1.0
        masks.append(m)
    return masks
