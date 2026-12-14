"""VLM (frozen) + ACTWithDistributionPlan2 (CVAE w/ prior) SFT model.

The VLM backbone is frozen; we extract the last-layer hidden state at the
last prompt token and pass it (detached) to the CVAE action head together
with image / qpos / task_emb.  The backbone is selected through
``models.backbones`` (default ``qwen3vl``, i.e. the historical behavior).
"""

import argparse
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.detr.modeling_action_head import build_act_with_distribution_plan_2
from models.vlm_action_model_base import VLMActionModelBase, resolve_vlm_path


def build_default_act_args(camera_names, chunk_size=10, action_dim=14, state_dim=14,
                           hidden_dim=512, multi_task=True, z_film=False,
                           vlm_hidden_size=2048):
    return argparse.Namespace(
        z_film=z_film,
        # Declared conditioning width coming from the VLM backbone. The action
        # head uses it to pick proj_hidden_state_2048 / proj_hidden_state_4096
        # instead of sniffing the tensor shape.
        vlm_hidden_size=int(vlm_hidden_size),
        chunk_size=chunk_size,
        num_queries=chunk_size,
        kl_weight=10,
        hidden_dim=hidden_dim,
        dim_feedforward=3200,
        lr=1e-4,
        lr_backbone=1e-4,
        dropout=0.1,
        enc_layers=4,
        dec_layers=7,
        nheads=8,
        action_dim=action_dim,
        state_dim=state_dim,
        camera_names=camera_names,
        use_film=False,
        use_task_emb=True,
        masks=False,
        dilation=False,
        pre_norm=False,
        multi_task=multi_task,
        position_embedding='sine',
        backbone='resnet18',
    )


class QwenVLActSFTModel(VLMActionModelBase):
    """Frozen VLM backbone (default Qwen3-VL) + trainable CVAE+prior action head."""

    def __init__(self,
                 qwen_path: str,
                 camera_names,
                 chunk_size: int = 10,
                 action_dim: int = 14,
                 state_dim: int = 14,
                 hidden_dim: int = 512,
                 num_tasks: int = 5,
                 task_emb_dim: int = 384,
                 multi_task: bool = True,
                 image_encoder: str = "dinov2",       # "dinov2" or "resnet18"
                 dino_path: str = "/path/to/Code/ckpt_dir/dinov2-small",
                 use_task_prior: bool = True,
                 prior_mode: str = "transformer",     # "transformer" | "table" | "state_cond" | "mog"
                 kl_weight: float = 10.0,             # ACT head's KL term scale (overrides hardcoded 10)
                 task_cls_weight: float = 0.0,        # auxiliary CE loss weight on posterior μ_q
                 task_infonce_weight: float = 0.0,    # SupCon InfoNCE on posterior μ_q (soft task clustering)
                 infonce_temp: float = 0.1,           # temperature for InfoNCE
                 prior_sep_weight: float = 0.0,       # contrastive separation between table priors
                 task_emb_init_std: float = 0.02,     # task_embed init std
                 prior_mu_init_std: float = 1.0,      # per-task prior table μ init std
                 state_cond_hidden: int = 256,        # hidden width of state-cond prior MLP
                 state_cond_input_dim: int = None,    # input dim for state-cond prior (z + qpos + task_emb)
                 state_cond_no_task: bool = False,    # if True, drop task_emb from state-cond prior input (p(z|o) only)
                 mog_K: int = 4,                       # MoG components per task (B5)
                 mog_entropy_weight: float = 0.05,     # entropy regularizer on π (prevents collapse)
                 no_task_emb: bool = False,            # A0: zero out task_emb fed to action_head (force decoder off explicit task lookup)
                 free_bits: float = 0.0,               # A0: per-dim KL floor in nats; KL_loss = sum(max(0, KL_d - β))
                 cond_dropout_p: float = 0.0,          # CD: per-sample dropout prob on Qwen cls_token at train time (forces decoder to lean on z)
                 use_res_z: bool = False,              # R0: decoder z-blind + z→residual MLP gives z an exclusive output channel
                 res_hidden: int = 256,
                 use_vq: bool = False,                 # VQ: replace continuous z with discrete codebook (immune to Gaussian collapse)
                 vq_K: int = 64,                       # VQ: codebook size
                 vq_commit_weight: float = 0.25,
                 z_film: bool = False,                 # FiLM-modulate decoder hidden by z (structural z-authority boost)
                 attn_implementation: str = "flash_attention_2",  # eval env w/o flash_attn can pass "sdpa"
                 vlm_backbone: str = "qwen3vl",        # backbone registry key ("qwen3vl" | "internvl8b")
                 vlm_path: Optional[str] = None):      # overrides qwen_path (nicer name for non-Qwen backbones)
        super().__init__()
        self.no_task_emb = bool(no_task_emb)
        self.z_film = bool(z_film)
        self.free_bits = float(free_bits)
        self.cond_dropout_p = float(cond_dropout_p)
        self.use_res_z = bool(use_res_z)
        self.res_hidden = int(res_hidden)
        self.use_vq = bool(use_vq)
        self.vq_K = int(vq_K)
        self.vq_commit_weight = float(vq_commit_weight)

        # Frozen VLM backbone. Also sets the legacy aliases self.qwen /
        # self.qwen_hidden_size so existing callers and checkpoints keep working.
        self._setup_vlm(
            model_path=resolve_vlm_path(qwen_path, vlm_path),
            vlm_backbone=vlm_backbone,
            attn_implementation=attn_implementation,
        )

        act_args = build_default_act_args(
            camera_names=camera_names,
            chunk_size=chunk_size,
            action_dim=action_dim,
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            multi_task=multi_task,
            z_film=z_film,
            vlm_hidden_size=self.vlm_hidden_size,
        )
        self.action_head = build_act_with_distribution_plan_2(act_args)
        if not hasattr(self.action_head, "vlm_hidden_size"):
            # Older action-head builds ignore the arg; keep the declared width
            # reachable from the head anyway.
            self.action_head.vlm_hidden_size = int(self.vlm_hidden_size)

        self.image_encoder = image_encoder
        if image_encoder == "dinov2":
            # Replace ResNet18 backbones with frozen DINOv2 joiners
            dino_joiners = self._build_dino_joiners(
                camera_names=camera_names,
                dino_path=dino_path,
                hidden_dim=hidden_dim,
            )
            self.action_head.backbones = dino_joiners
            # Rebuild input_proj to match new channel dim (384 vs 512)
            new_in_ch = dino_joiners[0].num_channels
            self.action_head.input_proj = nn.Conv2d(new_in_ch, hidden_dim, kernel_size=1)
            print(f"[Model] swapped ACT head image backbone -> DINOv2 (in_ch={new_in_ch})")
        elif image_encoder == "resnet18":
            print("[Model] ACT head image backbone: ResNet18 (default)")
        else:
            raise ValueError(f"unknown image_encoder: {image_encoder}")

        # Override the action head's hardcoded kl_weight (was 10.0)
        self.action_head.kl_weight = float(kl_weight)
        print(f"[Model] action_head.kl_weight = {self.action_head.kl_weight}")

        # Task-conditional prior toggle (ablation)
        self.use_task_prior = use_task_prior
        self.prior_mode = prior_mode
        latent_dim = self.action_head.latent_dim
        self.num_tasks = int(num_tasks)
        self._table_prior = None  # holds TablePriorProj if used

        if not use_task_prior:
            class _ZeroPriorProj(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.dim = dim
                def forward(self, x):
                    return torch.zeros(x.shape[0], self.dim, device=x.device, dtype=x.dtype)
            self.action_head.prior_latent_proj = _ZeroPriorProj(latent_dim * 2)
            print("[Model] use_task_prior=False -> prior fixed to N(0, I)")
        elif prior_mode == "table":
            # Direct per-task embedding table — fully bypasses transformer prior.
            # The replaced module reads `current_task_id` set by our forward.
            class _TablePriorProj(nn.Module):
                def __init__(self, num_tasks, latent_dim, mu_init_std):
                    super().__init__()
                    self.num_tasks = int(num_tasks)
                    self.latent_dim = int(latent_dim)
                    self.mu_table = nn.Embedding(num_tasks, latent_dim)
                    self.logvar_table = nn.Embedding(num_tasks, latent_dim)
                    nn.init.normal_(self.mu_table.weight, mean=0.0, std=float(mu_init_std))
                    nn.init.zeros_(self.logvar_table.weight)  # var=1 initially
                    self.current_task_id = None  # set externally each forward
                def forward(self, x):
                    B = x.shape[0]
                    assert self.current_task_id is not None, "TablePriorProj needs current_task_id set"
                    tid = self.current_task_id
                    if tid.dim() == 0:
                        tid = tid.expand(B)
                    if tid.shape[0] != B:
                        # broadcast if needed (handles eval batches with diff size)
                        tid = tid[:B] if tid.shape[0] > B else tid.repeat(B)[:B]
                    mu = self.mu_table(tid)
                    logvar = self.logvar_table(tid)
                    return torch.cat([mu, logvar], dim=-1).to(x.dtype)
            self._table_prior = _TablePriorProj(num_tasks, latent_dim, prior_mu_init_std)
            self.action_head.prior_latent_proj = self._table_prior
            print(f"[Model] use_task_prior=True prior_mode=table (per-task {num_tasks}-entry embedding)")
        elif prior_mode == "mog":
            # B5: Mixture-of-Gaussians prior with K components per task.
            # KL(q||p_mix) is computed via 1-sample MC in QwenVLActSFTModel.forward;
            # this module's .forward() returns ONE sampled component's (μ_k, logvar_k)
            # so that action_head's internal z-sampling produces mixture behavior.
            class _MoGPriorProj(nn.Module):
                def __init__(self, num_tasks, K, latent_dim, mu_init_std):
                    super().__init__()
                    self.num_tasks = int(num_tasks)
                    self.K = int(K)
                    self.latent_dim = int(latent_dim)
                    self.mu_table = nn.Embedding(num_tasks * K, latent_dim)
                    self.logvar_table = nn.Embedding(num_tasks * K, latent_dim)
                    self.pi_logits = nn.Parameter(torch.zeros(num_tasks, K))  # uniform init
                    nn.init.normal_(self.mu_table.weight, mean=0.0, std=float(mu_init_std))
                    nn.init.zeros_(self.logvar_table.weight)
                    self.current_task_id = None

                def get_components(self, task_id):
                    """Returns mu (B,K,D), logvar (B,K,D), pi_log (B,K)."""
                    B = task_id.shape[0]
                    arange_K = torch.arange(self.K, device=task_id.device).unsqueeze(0)
                    idx = (task_id.unsqueeze(-1) * self.K + arange_K)  # (B,K)
                    mu = self.mu_table(idx.reshape(-1)).view(B, self.K, self.latent_dim)
                    logvar = self.logvar_table(idx.reshape(-1)).view(B, self.K, self.latent_dim)
                    pi_log = F.log_softmax(self.pi_logits[task_id], dim=-1)
                    return mu, logvar, pi_log

                def forward(self, x):
                    B = x.shape[0]
                    tid = self.current_task_id
                    assert tid is not None
                    if tid.dim() == 0:
                        tid = tid.expand(B)
                    if tid.shape[0] != B:
                        tid = tid[:B] if tid.shape[0] > B else tid.repeat(B)[:B]
                    mu_all, logvar_all, pi_log = self.get_components(tid)
                    # sample one component per sample
                    k = torch.distributions.Categorical(logits=pi_log).sample()  # (B,)
                    b = torch.arange(B, device=k.device)
                    mu_k = mu_all[b, k]
                    logvar_k = logvar_all[b, k]
                    return torch.cat([mu_k, logvar_k], dim=-1).to(x.dtype)
            self._mog_prior = _MoGPriorProj(num_tasks, int(mog_K), latent_dim, prior_mu_init_std)
            self.action_head.prior_latent_proj = self._mog_prior
            self.mog_entropy_weight = float(mog_entropy_weight)
            print(f"[Model] use_task_prior=True prior_mode=mog (K={int(mog_K)} per-task components, entropy_w={mog_entropy_weight})")
        elif prior_mode == "state_cond":
            # B7: prior p(z | s, task) — MLP over (vlm_hidden + qpos + task_emb)
            # or p(z | s) when state_cond_no_task=True — drops task_emb from input.
            self.state_cond_no_task = bool(state_cond_no_task)
            if state_cond_input_dim:
                in_dim = int(state_cond_input_dim)
            elif self.state_cond_no_task:
                in_dim = self.vlm_hidden_size + state_dim
            else:
                in_dim = self.vlm_hidden_size + state_dim + task_emb_dim
            class _StateCondPriorProj(nn.Module):
                def __init__(self, in_dim, latent_dim, hidden):
                    super().__init__()
                    self.in_dim = int(in_dim)
                    self.latent_dim = int(latent_dim)
                    self.net = nn.Sequential(
                        nn.Linear(in_dim, hidden),
                        nn.GELU(),
                        nn.Linear(hidden, hidden),
                        nn.GELU(),
                        nn.Linear(hidden, latent_dim * 2),
                    )
                    # init final layer near zero → prior starts near N(0, I)
                    nn.init.normal_(self.net[-1].weight, std=1e-3)
                    nn.init.zeros_(self.net[-1].bias)
                    self.current_state = None  # set externally each forward (B, in_dim)
                def forward(self, x):
                    B = x.shape[0]
                    assert self.current_state is not None, "StateCondPriorProj needs current_state set"
                    s = self.current_state
                    if s.shape[0] != B:
                        s = s[:B] if s.shape[0] > B else s.repeat(B, 1)[:B]
                    out = self.net(s.to(next(self.net.parameters()).dtype))
                    return out.to(x.dtype)
            self._state_cond_prior = _StateCondPriorProj(in_dim, latent_dim, state_cond_hidden)
            self.action_head.prior_latent_proj = self._state_cond_prior
            kind = "p(z|o)" if self.state_cond_no_task else "p(z|o,t)"
            print(f"[Model] use_task_prior=True prior_mode=state_cond {kind} (MLP in_dim={in_dim} → 2*{latent_dim})")
        else:
            print("[Model] use_task_prior=True prior_mode=transformer (encoder over [cls, task_emb])")

        if not hasattr(self, "_state_cond_prior"):
            self._state_cond_prior = None
        if not hasattr(self, "_mog_prior"):
            self._mog_prior = None
            self.mog_entropy_weight = 0.0

        # Auxiliary task classifier on posterior μ_q (forces task signal into latent).
        self.task_cls_weight = float(task_cls_weight)
        self.prior_sep_weight = float(prior_sep_weight)
        self.task_infonce_weight = float(task_infonce_weight)
        self.infonce_temp = float(infonce_temp)
        self.task_classifier = nn.Linear(latent_dim, num_tasks) if self.task_cls_weight > 0 else None
        if self.task_classifier is not None:
            print(f"[Model] task_classifier on μ_q enabled, weight={self.task_cls_weight}")
        if self.prior_sep_weight > 0:
            print(f"[Model] prior separation loss enabled, weight={self.prior_sep_weight}")
        if self.task_infonce_weight > 0:
            print(f"[Model] task InfoNCE (SupCon) on μ_q enabled, weight={self.task_infonce_weight} τ={self.infonce_temp}")

        # Cache hooks for posterior μ_q / prior μ_p
        # post_live: non-detached (needed by task_classifier auxiliary loss to flow grad into μ_q)
        # post:      detached snapshot (used by recompute_metrics / get_last_posterior)
        self._latent_capture = {}
        def _hook_post(_m, _inp, out):
            self._latent_capture["post_live"] = out
            self._latent_capture["post"] = out.detach()
        def _hook_prior(_m, _inp, out):
            self._latent_capture["prior"] = out.detach()
        self.action_head.latent_proj.register_forward_hook(_hook_post)
        self.action_head.prior_latent_proj.register_forward_hook(_hook_prior)

        self.task_embed = nn.Embedding(num_tasks, task_emb_dim)
        nn.init.normal_(self.task_embed.weight, mean=0.0, std=float(task_emb_init_std))

        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.num_cameras = len(camera_names)

        # R0: residual-z architecture. Decoder no longer sees z (latent_out_proj
        # is forced to zeros); z's ONLY effect on the final action is via a small
        # MLP head added to a_hat. Forces z to "earn its keep" with an exclusive
        # output channel, while decoder still learns the deterministic part.
        if self.use_res_z:
            class _ZeroLatentOut(nn.Module):
                def __init__(s, d_in, d_out):
                    super().__init__()
                    s.d_out = int(d_out)
                def forward(s, x):
                    return torch.zeros(x.shape[0], s.d_out,
                                       device=x.device, dtype=x.dtype)
            d_out = self.action_head.latent_out_proj.weight.shape[0]  # 512
            self.action_head.latent_out_proj = _ZeroLatentOut(latent_dim, d_out)
            self.z_residual_mlp = nn.Sequential(
                nn.Linear(latent_dim, self.res_hidden),
                nn.GELU(),
                nn.Linear(self.res_hidden, chunk_size * action_dim),
            )
            self.res_scale = nn.Parameter(torch.zeros(1))  # starts at 0; lets decoder warm up first
            print(f"[Model] R0 use_res_z=True: decoder z-blind, residual MLP "
                  f"({latent_dim} → {self.res_hidden} → {chunk_size*action_dim})")

        # VQ: replace continuous latent with discrete codebook. Decoder's
        # latent_out_proj is monkey-patched to quantize the input through a
        # learnable codebook + straight-through estimator. The categorical
        # posterior is immune to the Gaussian KL→0 collapse mechanism.
        if self.use_vq:
            model_self = self  # closure for capture access
            class _VQLatentOut(nn.Module):
                def __init__(s, latent_dim, hidden_dim, K, commit_w):
                    super().__init__()
                    s.latent_dim = int(latent_dim)
                    s.K = int(K)
                    s.commit_w = float(commit_w)
                    s.codebook = nn.Embedding(s.K, latent_dim)
                    nn.init.uniform_(s.codebook.weight, -1.0 / s.K, 1.0 / s.K)
                    s.proj = nn.Linear(latent_dim, hidden_dim)
                    s.last_vq_loss = torch.tensor(0.0)
                    s.last_used_idx = None
                @staticmethod
                def _quantize(query, codebook_w):
                    # query: (B, D); codebook_w: (K, D); returns (z_q, idx)
                    dist = (query.unsqueeze(1) - codebook_w.unsqueeze(0)).pow(2).sum(-1)  # (B, K)
                    idx = dist.argmin(-1)
                    z_q = F.embedding(idx, codebook_w)
                    return z_q, idx
                def forward(s, z):
                    # At training time use mu_q (captured posterior mean) so quantization
                    # is deterministic & consistent. At inference (no post_live capture)
                    # fall back to quantizing whatever z action_head passed in (typically prior sample).
                    cap = model_self._latent_capture
                    post_live = cap.get("post_live", None)
                    if post_live is not None:
                        mu_q = post_live[:, :s.latent_dim].to(z.dtype)
                        z_q, idx = s._quantize(mu_q, s.codebook.weight)
                        commit = (z_q.detach() - mu_q).pow(2).sum(-1).mean()
                        cb_loss = (z_q - mu_q.detach()).pow(2).sum(-1).mean()
                        s.last_vq_loss = (s.commit_w * commit + cb_loss).to(z.dtype)
                        z_st = mu_q + (z_q - mu_q).detach()   # straight-through
                    else:
                        # inference: quantize the z action_head computed (prior sample)
                        z_q, idx = s._quantize(z, s.codebook.weight)
                        z_st = z + (z_q - z).detach()
                        s.last_vq_loss = torch.zeros((), device=z.device, dtype=z.dtype)
                    s.last_used_idx = idx.detach()
                    return s.proj(z_st)
            d_in = latent_dim
            d_out = self.action_head.latent_out_proj.weight.shape[0]
            self._vq_module = _VQLatentOut(d_in, d_out, self.vq_K, self.vq_commit_weight)
            self.action_head.latent_out_proj = self._vq_module
            print(f"[Model] VQ use_vq=True: codebook K={self.vq_K} latent_dim={d_in} commit_w={self.vq_commit_weight}")

    # _vlm_forward() is inherited from VLMActionModelBase: it routes to the
    # selected backbone and returns the detached (B, vlm_hidden_size) vector.

    def forward(self,
                pixel_values,
                input_ids,
                attention_mask,
                image_grid_thw,
                head_image,                 # (B, num_cam, 3, H, W) — already preprocessed [0,1]
                qpos,                       # (B, state_dim)
                action_chunk,               # (B, chunk_size, action_dim)
                action_is_pad,              # (B, chunk_size) bool
                task_id):                   # (B,) long
        z = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw)
        z = z.detach().to(qpos.dtype)

        # CD: per-sample cls_token dropout at train time. Decoder occasionally sees
        # zero z (no task info from VLM at all) and is forced to recover from the
        # latent z plus image/qpos. Encourages decoder to rely on z (which encodes
        # task via posterior path).
        if self.training and self.cond_dropout_p > 0:
            keep = (torch.rand(z.shape[0], device=z.device) > self.cond_dropout_p).float().unsqueeze(-1)
            z = z * keep.to(z.dtype)

        task_emb = self.task_embed(task_id).to(qpos.dtype)
        # A0: kill the easy task-signal shortcut. Decoder/prior see zeros instead
        # of a learned per-task vector; only path for task info is the VLM prompt
        # (which produces a task-aware cls_token via Qwen). Combined with
        # use_task_prior=False this should force the decoder to rely on z (if KL
        # stays above the free-bits floor below).
        if self.no_task_emb:
            task_emb = torch.zeros_like(task_emb)

        # Tell the table-prior module which task to look up (no-op for other modes)
        if self._table_prior is not None:
            self._table_prior.current_task_id = task_id.to(next(self._table_prior.parameters()).device)
        # MoG prior: pass task_id for component lookup + sampling
        if self._mog_prior is not None:
            self._mog_prior.current_task_id = task_id.to(next(self._mog_prior.parameters()).device)
        # State-conditional prior: feed (vlm_z + qpos + task_emb) as state
        if self._state_cond_prior is not None:
            dev = next(self._state_cond_prior.parameters()).device
            if getattr(self, "state_cond_no_task", False):
                self._state_cond_prior.current_state = torch.cat(
                    [z.to(dev), qpos.to(dev)], dim=-1
                )
            else:
                self._state_cond_prior.current_state = torch.cat(
                    [z.to(dev), qpos.to(dev), task_emb.to(dev)], dim=-1
                )

        a_hat, loss_dict = self.action_head(
            hidden_state=z,
            qpos=qpos,
            image=head_image,
            env_state=None,
            actions=action_chunk,
            is_pad=action_is_pad,
            task_emb=task_emb,
        )

        # R0: add z → residual MLP. Uses posterior MEAN (deterministic) at train
        # time so train target matches what inference will see (prior mean).
        if self.use_res_z:
            post_live = self._latent_capture.get("post_live", None)
            if post_live is not None:
                d = post_live.shape[-1] // 2
                mu_q_live = post_live[:, :d].to(qpos.dtype)
                a_res = self.z_residual_mlp(mu_q_live).view(
                    -1, self.chunk_size, self.action_dim)
                a_hat = a_hat + self.res_scale.tanh() * a_res
                # Redo L1 on the residual-corrected action so the residual MLP
                # gets gradient.
                valid = (~action_is_pad).float().unsqueeze(-1)
                new_l1 = (torch.abs(a_hat.float() - action_chunk.float()) * valid
                          ).sum() / (valid.sum() * a_hat.size(-1)).clamp(min=1)
                old_l1 = loss_dict["l1"]
                loss_dict["loss"] = loss_dict["loss"] - old_l1 + new_l1.to(loss_dict["loss"].dtype)
                loss_dict["l1"] = new_l1.detach()
                # log residual scale so we can watch it grow
                loss_dict["res_scale"] = self.res_scale.detach().clone().squeeze()

        # --- auxiliary losses on the captured posterior μ_q ---
        extras = {}
        loss_extra = torch.zeros((), device=qpos.device, dtype=loss_dict["loss"].dtype)
        if self.task_classifier is not None:
            # posterior hook captured latent_proj output (B, 2*latent_dim) — same dtype/device as forward
            post = self._latent_capture.get("post", None)
            if post is not None:
                d = post.shape[-1] // 2
                mu_q = post[:, :d]
                # the hook DETACHES; re-attach by recomputing classifier on a fresh tensor.
                # NOTE: post is detached, so CE only optimizes the classifier, not μ_q itself.
                # For task signal to reach μ_q via CE we need *non-detached* μ_q here.
                # Workaround: replace hook to NOT detach when training (see __init__ below if needed).
                # For now: use the live latent_proj output via a one-off re-hook.
                # — simpler: read from a non-detached cache.
                if "post_live" in self._latent_capture and self._latent_capture["post_live"] is not None:
                    mu_q_live = self._latent_capture["post_live"][:, :d]
                    logits = self.task_classifier(mu_q_live.to(qpos.dtype))
                    cls_loss = F.cross_entropy(logits, task_id.to(logits.device))
                    extras["task_cls_loss"] = cls_loss.detach()
                    loss_extra = loss_extra + self.task_cls_weight * cls_loss

        # InfoNCE (SupCon) on posterior μ_q: soft same-task clustering
        if self.task_infonce_weight > 0:
            post_live = self._latent_capture.get("post_live", None)
            if post_live is not None:
                d = post_live.shape[-1] // 2
                mu_q_live = post_live[:, :d].to(qpos.dtype)
                B = mu_q_live.shape[0]
                # L2 normalize
                z_n = F.normalize(mu_q_live.float(), dim=-1)
                sim_raw = z_n @ z_n.t() / max(self.infonce_temp, 1e-6)  # (B, B)
                # Mask self via large finite negative (avoid -inf * 0 = NaN trap)
                neg_large = -1e4
                self_mask = torch.eye(B, dtype=torch.bool, device=sim_raw.device)
                sim = sim_raw.masked_fill(self_mask, neg_large)
                # positive mask: same task, exclude self
                tid = task_id.to(sim.device)
                pos_mask = (tid.unsqueeze(0) == tid.unsqueeze(1)) & (~self_mask)
                # log-softmax denominator over all non-self entries
                log_denom = torch.logsumexp(sim, dim=-1, keepdim=True)
                log_prob = sim - log_denom  # (B, B)
                # Use torch.where (not multiply) so non-positives contribute 0 cleanly
                log_prob_pos = torch.where(pos_mask, log_prob, torch.zeros_like(log_prob))
                pos_count = pos_mask.sum(dim=-1).clamp(min=1).float()
                has_pos = pos_mask.any(dim=-1).float()
                per_anchor = -log_prob_pos.sum(dim=-1) / pos_count
                anchors_with_pos = has_pos.sum()
                if anchors_with_pos > 0:
                    infonce_loss = (per_anchor * has_pos).sum() / anchors_with_pos
                else:
                    infonce_loss = torch.zeros((), device=sim.device, dtype=mu_q_live.dtype)
                extras["task_infonce_loss"] = infonce_loss.detach()
                loss_extra = loss_extra + self.task_infonce_weight * infonce_loss.to(loss_dict["loss"].dtype)

        # A0: Free bits — replace the scalar KL contribution with a per-dim
        # max(0, KL_d - β).sum(-1).mean(0). Forces KL to stay above a floor so
        # the posterior doesn't fully collapse onto the prior.
        # Skip this branch when MoG is active (B5 overrides KL below).
        if self.free_bits > 0 and self._mog_prior is None:
            post_live = self._latent_capture.get("post_live", None)
            prior_out = self._latent_capture.get("prior", None)
            if post_live is not None and prior_out is not None:
                d = post_live.shape[-1] // 2
                mu_q = post_live[:, :d].float()
                logvar_q = post_live[:, d:].float().clamp(-10.0, 5.0)
                mu_p = prior_out[:, :d].float()
                logvar_p = prior_out[:, d:].float().clamp(-10.0, 5.0)
                var_q = logvar_q.exp()
                var_p = logvar_p.exp()
                kl_per_dim = 0.5 * ((logvar_p - logvar_q) +
                                    (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0)   # (B, D)
                fb_kl = (kl_per_dim - self.free_bits).clamp(min=0.0).sum(-1).mean()
                # Replace single-Gaussian KL contribution
                single_kl_in_loss = loss_dict["kl"] * self.action_head.kl_weight
                loss_dict["loss"] = loss_dict["loss"] - single_kl_in_loss + fb_kl * self.action_head.kl_weight
                extras["fb_kl"] = fb_kl.detach()
                extras["kl_raw"] = kl_per_dim.sum(-1).mean().detach()  # un-floored KL for logging
                extras["kl_active_dims"] = (kl_per_dim.mean(0) > self.free_bits).float().sum().detach()

        # VQ: add commitment + codebook loss to total, replace KL contribution
        # (Gaussian KL is meaningless for discrete codes).
        if self.use_vq:
            vq_loss = self._vq_module.last_vq_loss.to(loss_dict["loss"].dtype)
            # Replace single-Gaussian KL contribution with VQ losses
            single_kl_in_loss = loss_dict["kl"] * self.action_head.kl_weight
            loss_dict["loss"] = loss_dict["loss"] - single_kl_in_loss + vq_loss
            extras["vq_loss"] = vq_loss.detach()
            if self._vq_module.last_used_idx is not None:
                used = self._vq_module.last_used_idx
                # rough perplexity: how many codes used in this batch
                B = used.shape[0]
                onehot = F.one_hot(used.flatten(), self.vq_K).float()
                p = onehot.mean(0) + 1e-10
                perp = (-(p * p.log()).sum()).exp()
                extras["vq_perp"] = perp.detach()

        # B5: MoG prior — override single-Gaussian KL with MC estimate of KL(q||p_mix)
        if self._mog_prior is not None:
            post_live = self._latent_capture.get("post_live", None)
            if post_live is not None:
                d = post_live.shape[-1] // 2
                mu_q = post_live[:, :d].float()
                logvar_q = post_live[:, d:].float()
                std_q = (0.5 * logvar_q).exp()
                # one MC sample from posterior
                z_mc = mu_q + std_q * torch.randn_like(std_q)
                # log q(z)
                log_q = (-0.5 * ((z_mc - mu_q) ** 2 / (std_q ** 2 + 1e-8)
                                  + logvar_q + math.log(2.0 * math.pi))).sum(-1)
                # log p_mix(z) = logsumexp_k (log π_k + log N(z; μ_k, σ_k²))
                tid = task_id.to(z_mc.device)
                mu_all, logvar_all, pi_log = self._mog_prior.get_components(tid)
                mu_all = mu_all.float()
                logvar_all = logvar_all.float()
                std_all = (0.5 * logvar_all).exp()
                diff = z_mc.unsqueeze(1) - mu_all  # (B, K, D)
                log_N_k = (-0.5 * ((diff / (std_all + 1e-8)) ** 2 + logvar_all
                                    + math.log(2.0 * math.pi))).sum(-1)  # (B, K)
                log_p_mix = torch.logsumexp(pi_log + log_N_k, dim=-1)  # (B,)
                mog_kl = (log_q - log_p_mix).mean()
                # Replace single-Gaussian KL with MoG KL in total loss
                single_kl_in_loss = loss_dict["kl"] * self.action_head.kl_weight
                loss_dict["loss"] = loss_dict["loss"] - single_kl_in_loss + mog_kl * self.action_head.kl_weight
                extras["mog_kl"] = mog_kl.detach()
                extras["kl_single_unused"] = loss_dict["kl"].detach()
                # entropy reg on π to prevent component collapse
                if self.mog_entropy_weight > 0:
                    pi_e = -(pi_log.exp() * pi_log).sum(-1).mean()  # (>=0, higher = more uniform)
                    # negative -> we ADD -w*entropy to push entropy UP (we subtract from loss)
                    loss_extra = loss_extra - self.mog_entropy_weight * pi_e
                    extras["mog_pi_entropy"] = pi_e.detach()

        if self._table_prior is not None and self.prior_sep_weight > 0:
            mu_table = self._table_prior.mu_table.weight  # (num_tasks, latent_dim)
            # negative mean pairwise L2² → encourage spread
            T = mu_table.shape[0]
            d2 = ((mu_table.unsqueeze(0) - mu_table.unsqueeze(1)) ** 2).sum(-1)  # (T,T)
            mask = (1 - torch.eye(T, device=mu_table.device))
            sep_loss = -(d2 * mask).sum() / max(T * (T - 1), 1)
            extras["prior_sep_loss"] = sep_loss.detach()
            loss_extra = loss_extra + self.prior_sep_weight * sep_loss

        loss_dict["loss_main"] = loss_dict["loss"].detach()
        loss_dict["loss"] = loss_dict["loss"] + loss_extra.to(loss_dict["loss"].dtype)
        loss_dict.update(extras)
        return a_hat, loss_dict

    @torch.no_grad()
    def predict_action(self,
                       pixel_values, input_ids, attention_mask, image_grid_thw,
                       head_image, qpos, task_id, **vlm_inputs):
        # vlm_inputs: extra backbone batch keys (internvl8b: prompts, num_patches_list).
        z = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw,
                              **vlm_inputs)
        z = z.to(qpos.dtype)
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        if self.no_task_emb:
            task_emb = torch.zeros_like(task_emb)
        if self._table_prior is not None:
            self._table_prior.current_task_id = task_id.to(next(self._table_prior.parameters()).device)
        if self._mog_prior is not None:
            self._mog_prior.current_task_id = task_id.to(next(self._mog_prior.parameters()).device)
        if self._state_cond_prior is not None:
            dev = next(self._state_cond_prior.parameters()).device
            if getattr(self, "state_cond_no_task", False):
                self._state_cond_prior.current_state = torch.cat(
                    [z.to(dev), qpos.to(dev)], dim=-1
                )
            else:
                self._state_cond_prior.current_state = torch.cat(
                    [z.to(dev), qpos.to(dev), task_emb.to(dev)], dim=-1
                )
        a_hat = self.action_head(
            hidden_state=z, qpos=qpos, image=head_image, env_state=None,
            actions=None, is_pad=None, task_emb=task_emb,
        )
        # R0: add residual MLP using prior mean (decoder doesn't see z; only the
        # residual MLP does, so we need a meaningful z at inference).
        if self.use_res_z:
            prior_out = self._latent_capture.get("prior", None)
            if prior_out is not None:
                d = prior_out.shape[-1] // 2
                mu_p = prior_out[:, :d].to(qpos.dtype)
                a_res = self.z_residual_mlp(mu_p).view(
                    -1, self.chunk_size, self.action_dim)
                a_hat = a_hat + self.res_scale.tanh() * a_res
        return a_hat

    # ------------------------------------------------------------------
    # Latent-steering API (DSRL-for-CVAE), used by rl/steering/*.
    #   encode_for_steering(): run the (expensive, frozen) VLM once and return
    #     the conditioning + task-conditioned prior (mu_p, logvar_p).
    #   decode_action_from_z(): cheaply decode a NORMALIZED action chunk from an
    #     externally chosen latent z (deterministic action mean).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_for_steering(self, pixel_values, input_ids, attention_mask, image_grid_thw,
                            head_image, qpos, task_id):
        h_t = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw)
        h_t = h_t.to(qpos.dtype)
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        if self.no_task_emb:
            task_emb = torch.zeros_like(task_emb)
        if self._state_cond_prior is not None:
            # Observation-conditioned prior p(z|o[,t]): MLP over (h_t, qpos[, task_emb]),
            # mirroring predict_action's current_state wiring — per-observation, so it
            # cannot go through compute_prior_for_tasks (per-task constants only).
            dev = next(self._state_cond_prior.parameters()).device
            parts = [h_t.to(dev), qpos.to(dev)]
            if not getattr(self, "state_cond_no_task", False):
                parts.append(task_emb.to(dev))
            self._state_cond_prior.current_state = torch.cat(parts, dim=-1)
            prior_info = self._state_cond_prior(h_t)
            latent_dim = self.action_head.latent_dim
            mu_p = prior_info[:, :latent_dim].float().cpu()
            logvar_p = prior_info[:, latent_dim:].float().cpu()
        else:
            # table + transformer priors (per-task constants)
            mu_p, logvar_p = self.compute_prior_for_tasks(task_id)
        return {
            "hidden_state": h_t,
            "task_emb": task_emb,
            "head_image": head_image,
            "qpos": qpos,
            "mu_p": mu_p.to(qpos.device).to(qpos.dtype),
            "logvar_p": logvar_p.to(qpos.device).to(qpos.dtype),
        }

    @torch.no_grad()
    def decode_action_from_z(self, cond, z):
        """Decode NORMALIZED action chunk (B, chunk, action_dim) from external z."""
        return self.action_head.decode_from_z(
            hidden_state=cond["hidden_state"], qpos=cond["qpos"],
            image=cond["head_image"], task_emb=cond["task_emb"], z=z)

    def get_mu_logstd_action(self,
                             pixel_values, input_ids, attention_mask, image_grid_thw,
                             head_image, qpos, task_id,
                             deterministic_prior: bool = True):
        """Return (mu, log_std) of action distribution for SAC direct-RFT.

        Shape: each is (B, chunk_size, action_dim). Both differentiable wrt
        action_head params (if they are unfrozen by caller).

        deterministic_prior: if True (default), use prior mean for latent z (no
        sampling); this gives a clean Gaussian π(a|s,task) that SAC can reparam.
        """
        # VLM hidden state — frozen (no_grad inside _vlm_forward)
        z_vlm = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw)
        z_vlm = z_vlm.to(qpos.dtype)
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        if self.no_task_emb:
            task_emb = torch.zeros_like(task_emb)
        if self._table_prior is not None:
            self._table_prior.current_task_id = task_id.to(next(self._table_prior.parameters()).device)
        if self._state_cond_prior is not None:
            dev = next(self._state_cond_prior.parameters()).device
            if getattr(self, "state_cond_no_task", False):
                self._state_cond_prior.current_state = torch.cat(
                    [z_vlm.to(dev), qpos.to(dev)], dim=-1
                )
            else:
                self._state_cond_prior.current_state = torch.cat(
                    [z_vlm.to(dev), qpos.to(dev), task_emb.to(dev)], dim=-1
                )
        head = self.action_head
        # If actions head has sample_and_log_prob (Gaussian variant), use its
        # internals to get mu/log_std without sampling.
        from torchvision import transforms as _T
        normalize = _T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        image = normalize(head_image)
        B = qpos.size(0)
        device = qpos.device
        # extract image features
        all_cam_features, all_cam_pos = [], []
        for cam_id, cam_name in enumerate(head.camera_names):
            if cam_name == 'goal_images':
                continue
            features, pos_feat = head.backbones[cam_id](image[:, cam_id])
            features, pos_feat = features[0], pos_feat[0]
            all_cam_features.append(head.input_proj(features))
            all_cam_pos.append(pos_feat)
        src = torch.cat(all_cam_features, dim=3)
        pos = torch.cat(all_cam_pos, dim=3)
        proprio_input_1 = head.input_proj_robot_qpose(qpos)
        if head.use_task_emb:
            te = head.proj_text_emb(task_emb)
            encoder_task_emb = te.unsqueeze(1)
        else:
            encoder_task_emb = torch.zeros(B, 1, head.transformer.d_model, device=device, dtype=qpos.dtype)
        if head.use_hidden_state:
            hidden_state_emb = self._project_vlm_hidden(z_vlm)
        # prior latent (deterministic = use mu_p)
        cls_embed = head.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1).permute(1, 0, 2)
        prior_pos = head.prior_encoder_pos_table.clone().detach().permute(1, 0, 2)
        target_dtype = next(head.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)
        prior_enc_out = head.prior_encoder(prior_in, pos=prior_pos,
                                           src_key_padding_mask=torch.zeros(B, 2, dtype=torch.bool, device=device))
        prior_cls = prior_enc_out[0]
        prior_latent_info = head.prior_latent_proj(prior_cls).to(qpos.dtype)
        mu_p, logvar_p = prior_latent_info[:, :head.latent_dim], prior_latent_info[:, head.latent_dim:]
        if deterministic_prior:
            z = mu_p
        else:
            std_p = torch.exp(0.5 * logvar_p)
            z = mu_p + std_p * torch.randn_like(std_p)
        latent_input = head.latent_out_proj(z)
        # decoder
        if head.multi_task:
            hs = head.transformer(src, None, head.query_embed.weight, pos, latent_input,
                                  proprio_input_1, proprio_input_2=None,
                                  additional_pos_embed=head.additional_pos_embed.weight,
                                  hidden_state_emb=hidden_state_emb)[0]
        else:
            hs = head.transformer(src, None, head.query_embed.weight, pos, latent_input,
                                  proprio_input_1, None, head.additional_pos_embed.weight,
                                  task_emb=None)[0]
        mu = head.action_head(hs)                  # (B, T, A)
        log_std = head.action_logstd_head(hs)
        log_std = torch.clamp(log_std, head.log_std_min, head.log_std_max)
        return mu, log_std

    def _project_vlm_hidden(self, hidden_state):
        """Project the VLM conditioning vector into the action head's width.

        Selection is driven by the backbone's DECLARED hidden size (not by the
        tensor shape). The underlying modules — proj_hidden_state_2048 /
        proj_hidden_state_4096 — are unchanged, so checkpoints still load.
        """
        head = self.action_head
        project = getattr(head, "project_hidden_state", None)
        if callable(project):
            return project(hidden_state)
        d = int(getattr(self, "vlm_hidden_size", hidden_state.shape[-1]))
        if d == 2048:
            return head.proj_hidden_state_2048(hidden_state)
        if d == 4096:
            return head.proj_hidden_state_4096(hidden_state)
        raise RuntimeError(f"unexpected vlm hidden size {d} (expected 2048 or 4096)")

    @torch.no_grad()
    def compute_prior_for_tasks(self, task_ids):
        """task_ids: LongTensor (T,). Returns (mu_p, logvar_p), each (T, latent_dim)."""
        head = self.action_head
        device = next(head.parameters()).device
        task_ids = task_ids.to(device)

        # Fast path: table-based prior — direct lookup, no transformer
        if self._table_prior is not None:
            mu_p = self._table_prior.mu_table(task_ids).float().cpu()
            logvar_p = self._table_prior.logvar_table(task_ids).float().cpu()
            return mu_p, logvar_p

        # Transformer-based prior: replicate the action_head forward
        task_emb_raw = self.task_embed(task_ids)
        proj_dtype = next(head.proj_text_emb.parameters()).dtype
        task_emb = task_emb_raw.to(proj_dtype)
        task_emb_proj = head.proj_text_emb(task_emb)
        encoder_task_emb = task_emb_proj.unsqueeze(1)
        T = task_ids.size(0)
        cls_embed = head.cls_embed.weight.unsqueeze(0).repeat(T, 1, 1)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1).permute(1, 0, 2)
        prior_pos = head.prior_encoder_pos_table.clone().detach().permute(1, 0, 2)
        target_dtype = next(head.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)
        prior_mask = torch.zeros(T, 2, dtype=torch.bool, device=device)
        prior_out = head.prior_encoder(prior_in, pos=prior_pos, src_key_padding_mask=prior_mask)[0]
        # For table-prior path, prior_latent_proj wants a current_task_id; set it.
        if self._table_prior is not None:
            self._table_prior.current_task_id = task_ids
        prior_info = head.prior_latent_proj(prior_out)
        mu_p = prior_info[:, :head.latent_dim].float().cpu()
        logvar_p = prior_info[:, head.latent_dim:].float().cpu()
        return mu_p, logvar_p

    def get_last_posterior(self):
        """Returns (mu_q, logvar_q) captured in the most recent action_head forward, or (None, None)."""
        post = self._latent_capture.get("post", None)
        if post is None:
            return None, None
        d = post.shape[-1] // 2
        return post[:, :d].float().cpu(), post[:, d:].float().cpu()
