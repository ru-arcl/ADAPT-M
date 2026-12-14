# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import torch
import copy
import einops
from torch import nn
from torch.autograd import Variable
from .backbone import build_backbone, build_film_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer
import numpy as np
import IPython
e = IPython.embed
from torch.nn import functional as F
import torchvision.transforms as transforms
import math
import warnings


# ---------------------------------------------------------------------------------------------
# VLM conditioning projection
#
# The action head is conditioned on a single pooled hidden vector produced by the (frozen) VLM
# backbone. Its width depends on the backbone:
#   * Qwen3-VL-2B-Instruct  -> 2048   (default; what every released checkpoint was trained with)
#   * InternVL2-8B (InternLM2-7B LLM) -> 4096
# Both projections are always instantiated so that state-dict keys stay identical across
# backbones; only one of them is used at run time. The mapping below is part of the checkpoint
# format -- these attribute names must never be renamed or re-shaped.
# ---------------------------------------------------------------------------------------------
DEFAULT_VLM_HIDDEN_SIZE = 2048
VLM_HIDDEN_SIZE_TO_PROJ = {
    2048: "proj_hidden_state_2048",
    4096: "proj_hidden_state_4096",
}
SUPPORTED_VLM_HIDDEN_SIZES = tuple(sorted(VLM_HIDDEN_SIZE_TO_PROJ))

# Remembers (class, declared, actual) triples already warned about, so a shape/config mismatch
# is reported once instead of on every forward pass.
_VLM_WIDTH_MISMATCH_WARNED = set()


def resolve_vlm_hidden_size(config, default=DEFAULT_VLM_HIDDEN_SIZE):
    """Read the declared VLM conditioning width from a config / args object.

    `config` may be an argparse.Namespace, a dict, or None. When the attribute is missing we
    return `default`, which keeps the historical behavior (Qwen3-VL, 2048) for every existing
    config and checkpoint.
    """
    value = None
    if isinstance(config, dict):
        value = config.get("vlm_hidden_size", None)
    elif config is not None:
        value = getattr(config, "vlm_hidden_size", None)
    if value is None:
        return int(default)
    return int(value)


def project_vlm_hidden_state(module, hidden_state):
    """Project the VLM conditioning vector into the action head's hidden width.

    Selection is driven by the declared `module.vlm_hidden_size` attribute. If that attribute is
    absent (e.g. a module pickled by an older revision, or a third-party call site), we fall back
    to the tensor's last dimension, which reproduces the previous shape-based dispatch exactly.
    """
    actual = int(hidden_state.shape[-1])
    declared = getattr(module, "vlm_hidden_size", None)
    if declared is None:
        width = actual
    else:
        width = int(declared)
        if width != actual:
            # The tensor is the ground truth; honor it, but say so loudly once. This usually
            # means the backbone and the head were configured with different widths.
            key = (type(module).__name__, width, actual)
            if key not in _VLM_WIDTH_MISMATCH_WARNED:
                _VLM_WIDTH_MISMATCH_WARNED.add(key)
                warnings.warn(
                    f"{type(module).__name__}: declared vlm_hidden_size={width} but received a "
                    f"conditioning vector of width {actual}; using {actual}. Set "
                    f"--vlm_hidden_size (or config.vlm_hidden_size) to match the backbone.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            width = actual

    proj_name = VLM_HIDDEN_SIZE_TO_PROJ.get(width)
    if proj_name is None:
        raise ValueError(
            f"{type(module).__name__}: unsupported VLM hidden size {width}. "
            f"Supported widths are {list(SUPPORTED_VLM_HIDDEN_SIZES)} "
            f"(2048 = Qwen3-VL-2B, 4096 = InternVL2-8B)."
        )
    proj = getattr(module, proj_name, None)
    if proj is None:
        raise ValueError(
            f"{type(module).__name__}: VLM hidden size {width} requires submodule '{proj_name}', "
            f"which this class does not instantiate. Available projections: "
            f"{[n for n in VLM_HIDDEN_SIZE_TO_PROJ.values() if getattr(module, n, None) is not None]}."
        )
    return proj(hidden_state)


class VLMHiddenStateProjectionMixin:
    """Gives an action head a public `project_hidden_state()` entry point.

    Mixed into every head that owns the `proj_hidden_state_*` modules so that external call
    sites (e.g. the VLM wrapper models) can project a conditioning vector through the head
    without re-implementing the width dispatch. It declares no parameters or buffers, so it
    does not affect state-dict keys or the MRO of `__init__`.
    """

    def project_hidden_state(self, hidden_state):
        return project_vlm_hidden_state(self, hidden_state)


class TaskGaussianPrior(nn.Module):
    def __init__(self, num_tasks: int, latent_dim: int):
        super().__init__()
        self.mu_table     = nn.Embedding(num_tasks, latent_dim)
        self.logvar_table = nn.Embedding(num_tasks, latent_dim)
        nn.init.zeros_(self.mu_table.weight)
        nn.init.zeros_(self.logvar_table.weight)  # initialized to ~ N(0, I)

    def forward(self, task_ids: torch.LongTensor):
        mu     = self.mu_table(task_ids)          # (B, Z)
        logvar = self.logvar_table(task_ids)      # (B, Z)
        logvar = torch.clamp(logvar, -10.0, 5.0)  # numerical stability
        return mu, logvar
    


    

class TaskGaussianPriorWithH(nn.Module):
    def __init__(self, num_tasks: int, latent_dim: int, h_dim: int = 2048, hidden: int = 512):
        super().__init__()
        # per-task base table
        self.mu_table     = nn.Embedding(num_tasks, latent_dim)
        self.logvar_table = nn.Embedding(num_tasks, latent_dim)
        nn.init.zeros_(self.mu_table.weight)
        nn.init.zeros_(self.logvar_table.weight)

        # residual adapter on h (small MLP)
        self.delta_net = nn.Sequential(
            nn.Linear(h_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * latent_dim)
        )
        # gate controlling the residual strength (optional; numerically more stable)
        self.alpha_mu     = nn.Parameter(torch.tensor(0.1))  # or map through a sigmoid into (0,1)
        self.alpha_logvar = nn.Parameter(torch.tensor(0.05))

    def forward(self, task_ids: torch.LongTensor, h: torch.Tensor = None):
        mu     = self.mu_table(task_ids)          # (B, Z)
        logvar = self.logvar_table(task_ids)      # (B, Z)

        if h is not None:
            delta = self.delta_net(h)             # (B, 2Z)
            d_mu, d_logvar = torch.chunk(delta, 2, dim=-1)
            mu     = mu     + torch.tanh(self.alpha_mu)     * d_mu
            logvar = logvar + torch.tanh(self.alpha_logvar) * d_logvar

        logvar = torch.clamp(logvar, -10.0, 5.0)
        return mu, logvar

def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


# Huber loss
def huber_loss(intermediate_embedding, goal_embedding, delta_threshold=1.0):
    # transpose so that batch_size is the first dimension
    intermediate_embedding = intermediate_embedding.permute(1, 0, 2)  # (b, 64, 512)
    goal_embedding = goal_embedding.permute(1, 0, 2)  # (b, 64, 512)

    # difference between intermediate_embedding and goal_embedding
    delta = intermediate_embedding - goal_embedding
    # absolute value of the difference
    abs_delta = torch.abs(delta)
    # elementwise min of the squared error and the absolute error
    quadratic = torch.min(abs_delta, torch.tensor(delta_threshold).to(abs_delta.device))
    # error contribution above the threshold
    linear = abs_delta - quadratic
    # Huber loss
    loss = 0.5 * quadratic**2 + delta_threshold * linear

    # mean loss per sample
    batch_loss = loss.mean(dim=[1, 2])  # mean over the embedding dimensions

    return batch_loss.mean()  # mean over the batch

class LinearTo2D(nn.Module):
    def __init__(self, in_features, out_shape):
        super(LinearTo2D, self).__init__()
        self.out_shape = out_shape
        self.linear = nn.Linear(in_features, out_shape[0] * out_shape[1])

    def forward(self, x):
        x = self.linear(x)
        return x.view(x.size(0), x.size(1), self.out_shape[0], self.out_shape[1])

class ACTWithStyleVaribleZ(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, 
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('pos_encoder', get_sinusoid_encoding_table(1+1, hidden_dim))
        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        if self.multi_task:
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = False
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=2048)
        self.proj_hidden_state_2048 = nn.Sequential(
                        nn.Linear(2048, 1024),  # intermediate hidden layer
                        nn.ReLU(),
                        nn.Linear(1024, hidden_dim)    # project to the head's target width
                        )
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )

    def forward(self, hidden_state, qpos, image, env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)
            encoder_hidden_state_emb = hidden_state_emb.unsqueeze(1)                
            encoder_input = torch.cat([cls_embed, encoder_hidden_state_emb], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_encoder.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
        
            encoder_output = self.encoder(encoder_input, pos=pos_embed)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output) # z-variable
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim

        else:
            mu = logvar = None
            latent_sample = torch.zeros(
                                        [bs, self.latent_dim],
                                        dtype=self.latent_out_proj.weight.dtype,
                                        device=self.latent_out_proj.weight.device
                                    )
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                    proprio_input_1, proprio_input_2=None, 
                                    additional_pos_embed=self.additional_pos_embed.weight, 
                                    hidden_state_emb=hidden_state_emb,)
                hs = hs[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]
        # alternative approach
        else:
            qpos = self.input_proj_robot_qpose(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            if self.multi_task:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=task_emb)[0]
            else:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=None)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict

class FoAM(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, image_embedding_dim, is_multi_task,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.huber_weight = 0 # HardCode
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        # image-embedding prediction head
        self.image_embedding_head = LinearTo2D(hidden_dim, (image_embedding_dim[0], image_embedding_dim[1]))
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.multi_task = is_multi_task
        self.use_film = use_film

        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(8, hidden_dim)

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(7, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(8, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) # learned position embedding for proprio and latent and text embeddings
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim


    def forward(self, qpos, image, env_state=None, actions=None, is_pad=None, task_emb=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
        else:
            mu = logvar = None
            target_dtype = next(self.proj_text_emb.parameters()).dtype
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=target_dtype).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            goal_image_embedding = []
            # extract per-camera view features
            for cam_id in range(image.shape[1]):
                if self.use_film:
                    if cam_id == image.shape[1] - 1:
                        # goal-image handling: the goal image must be concatenated onto `image` before it is
                        # passed in - ideally reserving one dimension for the goal image
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb) # HARDCODED
                    # features, pos = self.backbones[0](image[:, cam_id], task_emb=task_emb) # HARDCODED
                else:
                    features, pos = self.backbones[cam_id](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
                # at this point goal_image_embedding already fuses the text information
                if cam_id == image.shape[1] - 1:
                    goal_image_embedding.append(self.input_proj(features))
            # proprioception features
            proprio_input = self.input_proj_robot_state(qpos)
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            goal_image_embedding = torch.cat(goal_image_embedding, axis=3)
            goal_image_embedding = goal_image_embedding.flatten(2).permute(2, 0, 1)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, 
                                      pos, latent_input, proprio_input, 
                                      additional_pos_embed=self.additional_pos_embed.weight, 
                                      task_emb=task_emb)[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, additional_pos_embed=self.additional_pos_embed.weight, task_emb=None)[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
            # goal_image_embedding = encoder_output[300:600, :]
        # action prediction
        a_hat = self.action_head(hs)
        if actions is None:
            return a_hat
        else:
            # image-embedding prediction
            image_embedding_hat = self.image_embedding_head(hs)
            # take the last image-embedding group per prediction: (1, batch_size, time_step_length, 300, 512) -> keep only the last timestep -> (1, batch_size, 300, 512)
            # last_image_embedding = image_embedding_hat[:, -1, :, :]
            last_idx = ((~is_pad).sum(dim=1)).squeeze() - cls_joint_is_pad.size(1)
            # last_image_embedding = image_embedding_hat[:, last_idx -1, :, :]
            # reshape to (num_queries, batch_size, 512)
            # index image_embedding_hat with last_idx
            last_image_embedding_hat = image_embedding_hat[torch.arange(image_embedding_hat.size(0)), last_idx - 1]
            # if torch.equal(image_embedding_hat[1, 84], last_image_embedding[1]):
            #     print('True')
            # reshape to (num_queries, batch_size, 512)
            last_image_embedding_hat = last_image_embedding_hat.permute(1, 0, 2)  # (300, batch_size, 512)
            is_pad_hat = self.is_pad_head(hs)
        
            ####### action loss: MSE + KL divergence #######
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            huber_loss_mean = huber_loss(goal_image_embedding, last_image_embedding_hat)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['huber_loss'] = huber_loss_mean
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight + loss_dict['huber_loss'] * self.huber_weight

            return a_hat, loss_dict
        

class FoAM_Infer(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, is_multi_task,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, state_dim)  # assumes an action dimension of 14
        # image-embedding prediction head
        # self.image_embedding_head = LinearTo2D(hidden_dim, (image_embedding_dim[0], image_embedding_dim[1]))
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.multi_task = is_multi_task
        self.use_film = use_film

        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) # learned position embedding for proprio and latent and text embeddings
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim


    def forward(self, qpos, image, env_state, actions=None, is_pad=None, task_emb=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
        else:
            mu = logvar = None
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id in range(image.shape[1]):
                if self.use_film:
                    if cam_id == image.shape[1] - 1:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb) # HARDCODED
                    # features, pos = self.backbones[0](image[:, cam_id], task_emb=task_emb) # HARDCODED
                else:
                    features, pos = self.backbones[cam_id](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input = self.input_proj_robot_state(qpos)
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight, task_emb=task_emb)[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight, task_emb=None)[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
            # goal_image_embedding = encoder_output[300:600, :]
        # action prediction
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return a_hat, is_pad_hat, [mu, logvar]

class FoAM_wo_MPH(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, is_multi_task,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, state_dim)  # assumes an action dimension of 14
        # image-embedding prediction head
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.multi_task = is_multi_task
        self.use_film = use_film

        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(7, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(8, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) # learned position embedding for proprio and latent and text embeddings
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim


    def forward(self, qpos, image, env_state, actions=None, is_pad=None, task_emb=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)

        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
        else:
            mu = logvar = None
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            goal_image_embedding = []
            # extract per-camera view features
            for cam_id in range(image.shape[1]):
                if self.use_film:
                    if cam_id == image.shape[1] - 1:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb) # HARDCODED
                    # features, pos = self.backbones[0](image[:, cam_id], task_emb=task_emb) # HARDCODED
                else:
                    features, pos = self.backbones[cam_id](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
                # at this point goal_image_embedding already fuses the text information
            proprio_input = self.input_proj_robot_state(qpos)
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight, task_emb=task_emb)[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight, task_emb=None)[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
        # action prediction
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return a_hat, is_pad_hat, [mu, logvar]

class G_img_ACT(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_state = nn.Linear(14, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

    def forward(self, qpos, image, env_state, actions=None, is_pad=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = None
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)

        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            for cam_id in range(image.shape[1]):
                features, pos = self.backbones[cam_id](image[:, cam_id]) # HARDCODED
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
            # proprioception features
            proprio_input = self.input_proj_robot_state(qpos)
            # fold camera dimension into width dimension
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight)[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar]

class ACTWithDistributionPlan1(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, prior_encoder,
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):

        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        self.prior_encoder = prior_encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+128+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('prior_encoder_pos_table', get_sinusoid_encoding_table(1+128+1, hidden_dim))

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = False
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # self.proj_hidden_satte = nn.Sequential(
        #                         nn.Linear(2048, 1024),  # intermediate hidden layer
        #                         nn.ReLU(),
        #                         nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                         )
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=2048)
        self.proj_hidden_state_2048 = nn.Sequential(
                        nn.Linear(2048, 1024),  # intermediate hidden layer
                        nn.ReLU(),
                        nn.Linear(1024, hidden_dim)    # project to the head's target width
                        )
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )

    def forward(self, hidden_state, qpos, image, env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)   
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        cls_embed = self.cls_embed.weight # (1, hidden_dim)  
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)     
        src_seq = src.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C)
        proprio_seq = proprio_input_1.unsqueeze(1) 
        prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq], axis=1) # add the task embedding here
        prior_encoder_input = prior_encoder_input.permute(1, 0, 2)     
        cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
        obs_is_pad = torch.full((bs, 129), False).to(qpos.device)
        prior_is_pad = torch.cat([cls_is_pad, obs_is_pad], axis=1)  # (bs, seq+1)
        prior_encoder_pos_embed = self.prior_encoder_pos_table.clone().detach()
        prior_encoder_pos_embed = prior_encoder_pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)   

        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, obs_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
           
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            encoder_output = encoder_output[0] # take cls output only
            prior_encoder_output = prior_encoder_output[0]
            latent_info = self.latent_proj(encoder_output) # z-variable
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]            
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)

        else:
            prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq], axis=1)
            prior_encoder_input = prior_encoder_input.permute(1, 0, 2)   
            # cast to bfloat16
            target_dtype = next(self.prior_encoder.parameters()).dtype
            prior_encoder_input = prior_encoder_input.to(target_dtype)
            prior_encoder_pos_embed = prior_encoder_pos_embed.to(target_dtype)                  
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            prior_encoder_output = prior_encoder_output[0]  
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)   
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]  
            latent_sample = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
            # latent_sample = reparametrize(mu_p, logvar_p)                  
            latent_input = self.latent_out_proj(latent_sample)
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            # latent_input = self.latent_out_proj(latent_sample)  # only the bias remains
            ## for multi-task embedding
            # if self.use_task_emb: 
            #     task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            # if self.use_hidden_state:
            #     if hidden_state.shape[-1] == 2048:
            #         # hidden_state_emb = self.proj_hidden_satte(hidden_state)
            #         hidden_state_emb = self.proj_hidden_state_2048(hidden_state)
            #     elif hidden_state.shape[-1] == 4096:
            #         hidden_state_emb = self.proj_hidden_state_4096(hidden_state)

        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                proprio_input_1, proprio_input_2=None, 
                                additional_pos_embed=self.additional_pos_embed.weight, 
                                hidden_state_emb=hidden_state_emb,)
            hs = hs[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]

        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            kl = kl_diag_gaussians(mu, logvar, mu_p, logvar_p)  
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            # loss_dict['kl'] = total_kld[0]
            loss_dict['kl'] = kl
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict

class ACTWithDistributionPlan2(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, prior_encoder,
                 state_dim, num_queries, camera_names,
                 is_multi_task, config=None,
                 use_film: bool = False,
                 action_dim: int = 14):

        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        self.prior_encoder = prior_encoder
        hidden_dim = transformer.d_model
        self.action_dim = int(action_dim)
        # action prediction head - action dim is configurable via __init__ (default 14 for RoboTwin bi-arm)
        self.action_head = nn.Linear(hidden_dim, self.action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        print(f"[ACTWithDistributionPlan2] is_multi_task={is_multi_task}, use_film={use_film}")
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(self.action_dim, hidden_dim) # action-dim configurable
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('prior_encoder_pos_table', get_sinusoid_encoding_table(1+1, hidden_dim)) # should this be 1+2? the prior encoder input is cls + task embedding + proprio_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) # HardCode. 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = True
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=2048)
        self.proj_hidden_state_2048 = nn.Sequential(
                        nn.Linear(2048, 1024),  # intermediate hidden layer
                        nn.ReLU(),
                        nn.Linear(1024, hidden_dim)    # project to the head's target width
                        )
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )
        
        # the two heads added for the RL stage
        # self.action_mu_head = nn.Linear(hidden_dim, 7)       # new: mean (can reuse the action_head weights)
        self.action_logstd_head = nn.Linear(hidden_dim, self.action_dim)   # action-dim configurable
        self.log_std_init=-2.0 # HardCode
        with torch.no_grad():
            nn.init.zeros_(self.action_logstd_head.weight)
            self.action_logstd_head.bias.fill_(-2.0)   # initial std ~= 0.135, stable
        print(f"[upgrade] copied action_head -> action_mu_head, set log_std={self.log_std_init}")
        self.log_std_min, self.log_std_max = -5.0, 2.0

        # --- z-authority boost: FiLM-modulate the decoder hidden by z ---------
        # The latent enters the transformer as ONE token, which the action
        # queries can attention-gate away (posterior collapse / weak steering).
        # FiLM applies a MULTIPLICATIVE (gamma) + additive (beta) modulation of
        # every query's features by z right before the action head, so z cannot
        # be routed around. Gated by config.z_film; purely additive (no effect
        # on existing checkpoints, which were trained with the flag off).
        self.use_z_film = bool(self.config.get("z_film", False))
        if self.use_z_film:
            self.z_film = nn.Sequential(
                nn.Linear(self.latent_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2 * hidden_dim),
            )
            # small non-zero last-layer init: near-identity at start (stable) but
            # gradient flows from step 0 so reconstruction pressure can recruit z.
            nn.init.normal_(self.z_film[-1].weight, std=1e-3)
            nn.init.zeros_(self.z_film[-1].bias)
            print(f"[ACTWithDistributionPlan2] z_film ENABLED (FiLM modulation of decoder by z)")

    def _apply_z_film(self, hs, z):
        """FiLM-modulate decoder hidden hs:(B,Q,H) by latent z:(B,latent_dim).
        Identity (no-op) when z_film disabled, so existing ckpts are unaffected."""
        if not getattr(self, "use_z_film", False):
            return hs
        gb = self.z_film(z.to(hs.dtype))                     # (B, 2H)
        gamma, beta = gb.chunk(2, dim=-1)                    # (B, H) each
        return hs * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

    def forward(self, hidden_state, image, qpos,
                # next_pose_observation=None, next_visual_obseration=None, 
                env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs = task_emb.shape[0]
        ### Obtain latent z from action sequence
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
                
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)   
            ## for multi-task embedding
            
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
                encoder_task_emb = task_emb.unsqueeze(1) 
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        cls_embed = self.cls_embed.weight # (1, hidden_dim)  
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)     
        src_seq = src.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C)
        proprio_seq = proprio_input_1.unsqueeze(1) 
        prior_encoder_input = torch.cat([cls_embed, encoder_task_emb], axis=1) # change prior_encoder_input
        # prior_encoder_input = torch.cat([cls_embed, encoder_task_emb], axis=1) # change prior_encoder_input
        prior_encoder_input = prior_encoder_input.permute(1, 0, 2)     
        cls_is_pad = torch.full((bs, 1), False).to(image.device) # False: not a padding
        # obs_is_pad = torch.full((bs, 1), False).to(qpos.device)
        encoder_task_emb_is_pad = torch.full((bs, 1), False).to(image.device)
        prior_is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad], axis=1)  # (bs, seq+1)
        prior_encoder_pos_embed = self.prior_encoder_pos_table.clone().detach()
        prior_encoder_pos_embed = prior_encoder_pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)   

        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, encoder_task_emb, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            encoder_output = encoder_output[0] # take cls output only
            prior_encoder_output = prior_encoder_output[0]
            latent_info = self.latent_proj(encoder_output) # z-variable
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]            
            latent_sample = reparametrize(mu, logvar) 
            # latent_sample = reparametrize(mu, logvar) 
            latent_input = self.latent_out_proj(latent_sample)

        else:
            prior_encoder_input = torch.cat([cls_embed, encoder_task_emb], axis=1)
            prior_encoder_input = prior_encoder_input.permute(1, 0, 2)   
            # cast to bfloat16
            target_dtype = next(self.prior_encoder.parameters()).dtype
            prior_encoder_input = prior_encoder_input.to(target_dtype)
            prior_encoder_pos_embed = prior_encoder_pos_embed.to(target_dtype)                  
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            prior_encoder_output = prior_encoder_output[0]  
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)   
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]  
            latent_sample = reparametrize(mu_p, logvar_p).to(target_dtype).to(image.device)
            latent_input = self.latent_out_proj(latent_sample)

        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1=proprio_input_1, proprio_input_2=None, 
                                additional_pos_embed=self.additional_pos_embed.weight, 
                                hidden_state_emb=hidden_state_emb,)
            hs = hs[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, self.additional_pos_embed.weight, task_emb=None)[0]

        hs = self._apply_z_film(hs, latent_sample)
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            kl = kl_diag_gaussians(mu, logvar, mu_p, logvar_p)  
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            # loss_dict['kl'] = total_kld[0]
            loss_dict['kl'] = kl
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict
        
    def sample_and_log_prob(
        self,
        *,
        hidden_state: torch.Tensor,   # (B, D)  batch-first
        qpos: torch.Tensor,           # (B, P)
        image: torch.Tensor,          # (B, Cams, C, H, W)
        task_emb: torch.Tensor = None,# (B, T) or None
        z: torch.Tensor = None,       # (B, latent_dim); if None, sample from the prior
        is_pad: torch.Tensor = None,  # (B, num_queries); optional, masks the logp
    ):
        """
        Returns:
        actions: (B, num_queries, 7)   squashed into [-1,1] with tanh
        logp:    (B,)                  per-sample log-likelihood summed over (time x action dim)
        """
        raw_is_pad = copy.deepcopy(is_pad)
        # ----- preprocessing, identical to forward() -----
        B = qpos.size(0)
        device = qpos.device

        # 1) normalize the images (same as in forward())
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
        image = normalize(image)

        # 2) extract multi-camera features + positional encodings
        all_cam_features, all_cam_pos = [], []
        for cam_id, cam_name in enumerate(self.camera_names):
            if cam_name == 'goal_images':  # skipped, as in the original code
                continue
            if self.use_film:
                features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)
            else:
                features, pos = self.backbones[cam_id](image[:, cam_id])
            features, pos = features[0], pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        src = torch.cat(all_cam_features, dim=3)          # (B, C, H, W')
        pos = torch.cat(all_cam_pos, dim=3)

        # 3) proprio / task / hidden_state projections
        proprio_input_1 = self.input_proj_robot_qpose(qpos)  # (B, hidden_dim)
        if self.use_task_emb and task_emb is not None:
            task_emb_proj = self.proj_text_emb(task_emb)     # (B, hidden_dim)
            encoder_task_emb = task_emb_proj.unsqueeze(1)    # (B,1,H)
        else:
            task_emb_proj = None
            encoder_task_emb = torch.zeros(B,1, self.transformer.d_model, device=device)

        if self.use_hidden_state:
            hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        # 4) prior encoder -> latent (same path as the inference branch)
        cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)      # (B,1,H)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1)          # (B,2,H)
        prior_in = prior_in.permute(1,0,2)                                  # (2,B,H)
        prior_pos = self.prior_encoder_pos_table.clone().detach().permute(1,0,2)  # (2,1,H)

        # dtype alignment (same as forward(); avoids mixed-precision errors)
        target_dtype = next(self.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)

        prior_enc_out = self.prior_encoder(prior_in, pos=prior_pos,
                                        src_key_padding_mask=torch.zeros(B,2, dtype=torch.bool, device=device))
        prior_cls = prior_enc_out[0]                                        # (B,H)
        prior_latent_info = self.prior_latent_proj(prior_cls).to(dtype=qpos.dtype)  # back to the main dtype
        mu_p, logvar_p = prior_latent_info[:, :self.latent_dim], prior_latent_info[:, self.latent_dim:]

        if z is None:
            with torch.no_grad():                       # or reparametrize and then .detach()
                z = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
        
        latent_input = self.latent_out_proj(z)                               # (B,H)

        # 5) Transformer decode -> temporal hidden states hs
        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, proprio_input_2=None,
                                additional_pos_embed=self.additional_pos_embed.weight,
                                hidden_state_emb=hidden_state_emb)[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, None, self.additional_pos_embed.weight,
                                task_emb=None)[0]                          # (B, num_queries, H)

        # 6) mean/std heads -> sample the pre-activation, then squash with tanh into [-1,1]
        mu = self.action_head(hs)                                         # (B, T, A)
        log_std = self.action_logstd_head(hs) # check this for NaNs
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        eps_a = torch.randn_like(std)
        u = mu + std * eps_a                                                 # (B,T,A) pre-activation
        a = u                                                  # (B,T,A) action sample
        # a = torch.tanh(u)

        # 7) squashed-Gaussian log_prob, summed over (T x A) (optionally masked)
        # logp_gauss = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_corr  = torch.log(1 - a.pow(2) + 1e-6).sum(dim=-1)          
        logp_t = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_t = logp_gauss - logp_corr             # (B,T)

        if is_pad is not None:
            valid = (~is_pad).float()
            T = valid.size(1)
            logp = (logp_t * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0) * T
        else:
            logp = logp_t.sum(dim=-1)                                                                           # (B,)

        return a, logp

    # ------------------------------------------------------------------
    # Latent-steering API (DSRL-for-CVAE).  These are pure additive helpers
    # used by rl/steering/*: get the (task-conditioned) prior, and decode a
    # *deterministic* action chunk from an EXTERNAL latent z, so an RL policy
    # can choose z to steer the frozen decoder.  No effect on training/eval.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_prior(self, *, task_emb):
        """Transformer prior p(z|task): returns (mu_p, logvar_p), each (B, latent_dim) float32."""
        B = task_emb.size(0)
        device = task_emb.device
        if self.use_task_emb and task_emb is not None:
            encoder_task_emb = self.proj_text_emb(task_emb).unsqueeze(1)
        else:
            encoder_task_emb = torch.zeros(B, 1, self.transformer.d_model, device=device)
        cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1).permute(1, 0, 2)
        prior_pos = self.prior_encoder_pos_table.clone().detach().permute(1, 0, 2)
        target_dtype = next(self.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)
        prior_enc_out = self.prior_encoder(
            prior_in, pos=prior_pos,
            src_key_padding_mask=torch.zeros(B, 2, dtype=torch.bool, device=device))
        prior_cls = prior_enc_out[0]
        prior_latent_info = self.prior_latent_proj(prior_cls).float()
        mu_p = prior_latent_info[:, :self.latent_dim]
        logvar_p = prior_latent_info[:, self.latent_dim:]
        return mu_p, logvar_p

    @torch.no_grad()
    def decode_from_z(self, *, hidden_state, qpos, image, task_emb=None, z):
        """Deterministic decode of an action chunk from an EXTERNAL latent z.

        Mirrors the inference branch of forward()/sample_and_log_prob() but
        injects z (instead of sampling the prior) and returns the action MEAN
        (no action-space Gaussian sampling).
        Returns a_hat: (B, num_queries, action_dim) NORMALIZED.
        """
        B = qpos.size(0)
        device = qpos.device
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        all_cam_features, all_cam_pos = [], []
        for cam_id, cam_name in enumerate(self.camera_names):
            if cam_name == 'goal_images':
                continue
            if self.use_film:
                features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)
            else:
                features, pos = self.backbones[cam_id](image[:, cam_id])
            features, pos = features[0], pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        src = torch.cat(all_cam_features, dim=3)
        pos = torch.cat(all_cam_pos, dim=3)
        proprio_input_1 = self.input_proj_robot_qpose(qpos)
        if self.use_task_emb and task_emb is not None:
            encoder_task_emb = self.proj_text_emb(task_emb).unsqueeze(1)
        else:
            encoder_task_emb = torch.zeros(B, 1, self.transformer.d_model, device=device)
        if self.use_hidden_state:
            hidden_state_emb = project_vlm_hidden_state(self, hidden_state)
        target_dtype = next(self.latent_out_proj.parameters()).dtype
        latent_input = self.latent_out_proj(z.to(target_dtype))
        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                  proprio_input_1, proprio_input_2=None,
                                  additional_pos_embed=self.additional_pos_embed.weight,
                                  hidden_state_emb=hidden_state_emb)[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                  proprio_input_1, None, self.additional_pos_embed.weight,
                                  task_emb=None)[0]
        hs = self._apply_z_film(hs, z.to(hs.dtype))
        a_hat = self.action_head(hs)
        return a_hat


class GaussianResidualAdapter(nn.Module):
    """h -> residuals for (mu, logvar) with strong stability tricks."""
    def __init__(self, latent_dim: int, h_dim: int, hidden: int = 512,
                 gate_init_mu: float = 0.05, gate_init_lv: float = 0.03,
                 clamp_range: tuple[float, float] = (-10.0, 5.0),
                 use_tanh_limit: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(h_dim, elementwise_affine=True)

        self.mlp = nn.Sequential(
            nn.Linear(h_dim, hidden),
            nn.SiLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden, 2 * latent_dim),
        )
        # --- key: zero-init the last layer so the initial residual is exactly 0 --- #
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # learnable gate (sigmoid-bounded to (0,1); more stable)
        self.alpha_mu     = nn.Parameter(torch.tensor(gate_init_mu))
        self.alpha_logvar = nn.Parameter(torch.tensor(gate_init_lv))

        self.clamp_min, self.clamp_max = clamp_range
        self.use_tanh_limit = use_tanh_limit

    def forward(self, mu, logvar, h):
        if h is None:
            return mu, torch.clamp(logvar, self.clamp_min, self.clamp_max)

        # 1) fp32 + normalization
        h32 = self.norm(h)

        # 2) produce the residual
        d = self.mlp(h32)                  # (B, 2Z)
        d_mu, d_lv = torch.chunk(d, 2, dim=-1)

        # 3) optional magnitude clipping (prevents large jumps)
        if self.use_tanh_limit:
            d_mu = torch.tanh(d_mu)
            d_lv = torch.tanh(d_lv)

        # 4) gating
        g_mu = torch.sigmoid(self.alpha_mu)      # scalar in (0,1)
        g_lv = torch.sigmoid(self.alpha_logvar)

        mu_new     = mu + g_mu * d_mu
        logvar_new = logvar + g_lv * d_lv

        # 5) numerical stability
        logvar_new = torch.clamp(logvar_new, self.clamp_min, self.clamp_max)
        return mu_new, logvar_new

class HPriorProj(nn.Module):
    def __init__(self, hidden_dim: int, widen: int = 4, p_drop: float = 0.1):
        super().__init__()
        self.t_norm = nn.LayerNorm(hidden_dim)
        self.s_norm = nn.LayerNorm(hidden_dim)

        # project each into H (initialized close to identity)
        self.t_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.s_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.t_proj.weight)  # needs H x H, which is available
            nn.init.eye_(self.s_proj.weight)

        # per-dim gate: input is the concatenation [t2, s2], output width H, sigmoid -> 0..1
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)       # initial g = 0.5 (sigmoid(0))

        # zero-init the refinement MLP (keeps the initial equal-weight fusion intact)
        self.refine = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, widen * hidden_dim),
            nn.SiLU(),
            nn.Dropout(p_drop),
            nn.Linear(widen * hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, task_h, hidden_h):
        # fp32 + normalization is more stable
        t = self.t_norm(task_h)
        s = self.s_norm(hidden_h)

        t2 = self.t_proj(t)   # (B, H)
        s2 = self.s_proj(s)   # (B, H)

        g  = torch.sigmoid(self.gate(torch.cat([t2, s2], dim=-1)))  # (B, H)
        fused = g * t2 + (1.0 - g) * s2

        out = fused + self.refine(fused)   # initially approximately equal to `fused`
        return out

class HPriorProjFiLM(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.t_norm = nn.LayerNorm(hidden_dim)
        self.s_norm = nn.LayerNorm(hidden_dim)
        self.gamma_beta = nn.Linear(hidden_dim, 2 * hidden_dim)
        # initial gamma ~= 1, beta ~= 0 (identity)
        with torch.no_grad():
            self.gamma_beta.weight.zero_()
            self.gamma_beta.bias.zero_()
            # set the first H entries of the bias to 1.0 as the gamma initialization
            self.gamma_beta.bias[:hidden_dim] = 1.0

        self.post = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.post[-1].weight)
        nn.init.zeros_(self.post[-1].bias)

    def forward(self, task_h, hidden_h):
        t = self.t_norm(task_h)
        s = self.s_norm(hidden_h)
        gamma, beta = self.gamma_beta(t).chunk(2, dim=-1)
        fused = gamma * s + beta     # initially equal to s
        return self.post(fused) + fused
        
class ACTWithDistributionPlan3(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, prior_encoder,
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):

        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        self.prior_encoder = prior_encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('prior_encoder_pos_table', get_sinusoid_encoding_table(1+1, hidden_dim))

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = True
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # self.proj_hidden_satte = nn.Sequential(
        #                         nn.Linear(2048, 1024),  # intermediate hidden layer
        #                         nn.ReLU(),
        #                         nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                         )
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=2048)
        self.proj_hidden_state_2048 = nn.Sequential(
                        nn.Linear(2048, 1024),  # intermediate hidden layer
                        nn.ReLU(),
                        nn.Linear(1024, hidden_dim)    # project to the head's target width
                        )
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )
        # === NEW: residual adapters ===
        # for the prior: h is the task embedding (already projected to hidden_dim)
        self.prior_residual = GaussianResidualAdapter(self.latent_dim, h_dim=hidden_dim)
        self.h_prior_proj = HPriorProj(hidden_dim)
        # for the posterior (optional): h is hidden_state_emb (also hidden_dim)
        # self.posterior_residual = GaussianResidualAdapter(self.latent_dim, h_dim=hidden_dim)
        
    def forward(self, hidden_state, qpos, image, env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)   
            ## for multi-task embedding
            
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
                encoder_task_emb = task_emb.unsqueeze(1) 
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        cls_embed = self.cls_embed.weight # (1, hidden_dim)  
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)     
        src_seq = src.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C)
        proprio_seq = proprio_input_1.unsqueeze(1) 
        prior_encoder_input = torch.cat([cls_embed, encoder_task_emb], axis=1) # change prior_encoder_input
        prior_encoder_input = prior_encoder_input.permute(1, 0, 2)     
        cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
        # obs_is_pad = torch.full((bs, 1), False).to(qpos.device)
        encoder_task_emb_is_pad = torch.full((bs, 1), False).to(qpos.device)
        prior_is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad], axis=1)  # (bs, seq+1)
        prior_encoder_pos_embed = self.prior_encoder_pos_table.clone().detach()
        prior_encoder_pos_embed = prior_encoder_pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)   

        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, encoder_task_emb, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
           
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            encoder_output = encoder_output[0] # take cls output only
            prior_encoder_output = prior_encoder_output[0]
            latent_info = self.latent_proj(encoder_output) # z-variable
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:] 
            h_prior = self.h_prior_proj(encoder_task_emb.squeeze(1), hidden_state_emb)         
            mu_p, logvar_p = self.prior_residual(mu_p, logvar_p, h_prior)  # h_prior: (B, hidden_dim)
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)

        else:
            prior_encoder_input = torch.cat([cls_embed, encoder_task_emb], axis=1)
            prior_encoder_input = prior_encoder_input.permute(1, 0, 2)   
            # cast to bfloat16
            target_dtype = next(self.prior_encoder.parameters()).dtype
            prior_encoder_input = prior_encoder_input.to(target_dtype)
            prior_encoder_pos_embed = prior_encoder_pos_embed.to(target_dtype)                  
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            prior_encoder_output = prior_encoder_output[0]  
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)   
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]  
            h_prior = self.h_prior_proj(encoder_task_emb.squeeze(1), hidden_state_emb)   
            mu_p, logvar_p = self.prior_residual(mu_p, logvar_p, h_prior)
            latent_sample = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)

        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                proprio_input_1, proprio_input_2=None, 
                                additional_pos_embed=self.additional_pos_embed.weight, 
                                hidden_state_emb=hidden_state_emb,)
            hs = hs[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]

        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            kl = kl_diag_gaussians(mu, logvar, mu_p, logvar_p)  
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            # loss_dict['kl'] = total_kld[0]
            loss_dict['kl'] = kl
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict
        
class ACTWithDistributionPlan4(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, prior_encoder,
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):

        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        self.prior_encoder = prior_encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+128+1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('prior_encoder_pos_table', get_sinusoid_encoding_table(1+128+1+1, hidden_dim))

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = True
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # self.proj_hidden_satte = nn.Sequential(
        #                         nn.Linear(2048, 1024),  # intermediate hidden layer
        #                         nn.ReLU(),
        #                         nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                         )
        # self.proj_hidden_state_2048 = nn.Sequential(
        #                 nn.Linear(2048, 1024),  # intermediate hidden layer
        #                 nn.ReLU(),
        #                 nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                 )
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=4096)
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )
        
        # the two heads added for the RL stage
        # self.action_mu_head = nn.Linear(hidden_dim, 7)       # new: mean (can reuse the action_head weights)
        self.action_logstd_head = nn.Linear(hidden_dim, 7)   # new: log std
        # self.log_std_init=-2.0 # HardCode
        # with torch.no_grad():
        #     nn.init.zeros_(self.action_logstd_head.weight)
        #     self.action_logstd_head.bias.fill_(-2.0)   # initial std ~= 0.135, stable
        # print(f"[upgrade] copied action_head -> action_mu_head, set log_std={self.log_std_init}")
        # self.log_std_min, self.log_std_max = -5.0, 2.0

    def forward(self, hidden_state, qpos, image, 
                # next_pose_observation=None, next_visual_obseration=None, 
                env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)   
            ## for multi-task embedding
            
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
                encoder_task_emb = task_emb.unsqueeze(1) 
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        cls_embed = self.cls_embed.weight # (1, hidden_dim)  
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)     
        src_seq = src.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C)
        proprio_seq = proprio_input_1.unsqueeze(1) 
        prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb], axis=1) # change prior_encoder_input
        prior_encoder_input = prior_encoder_input.permute(1, 0, 2)     
        cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
        # obs_is_pad = torch.full((bs, 1), False).to(qpos.device)
        encoder_task_emb_is_pad = torch.full((bs, 130), False).to(qpos.device)
        prior_is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad], axis=1)  # (bs, seq+1)
        prior_encoder_pos_embed = self.prior_encoder_pos_table.clone().detach()
        prior_encoder_pos_embed = prior_encoder_pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)   

        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            # encoder_input = torch.cat([cls_embed, encoder_task_emb, src_seq, proprio_seq, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
           
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            encoder_output = encoder_output[0] # take cls output only
            prior_encoder_output = prior_encoder_output[0]
            latent_info = self.latent_proj(encoder_output) # z-variable
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]            
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)

        else:
            prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb], axis=1)
            prior_encoder_input = prior_encoder_input.permute(1, 0, 2)   
            # cast to bfloat16
            target_dtype = next(self.prior_encoder.parameters()).dtype
            prior_encoder_input = prior_encoder_input.to(target_dtype)
            prior_encoder_pos_embed = prior_encoder_pos_embed.to(target_dtype)                  
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            prior_encoder_output = prior_encoder_output[0]  
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)   
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]  
            latent_sample = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
            # latent_sample = reparametrize(mu_p, logvar_p)                  
            latent_input = self.latent_out_proj(latent_sample)
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            # latent_input = self.latent_out_proj(latent_sample)  # only the bias remains
            ## for multi-task embedding
            # if self.use_task_emb: 
            #     task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            # if self.use_hidden_state:
            #     if hidden_state.shape[-1] == 2048:
            #         # hidden_state_emb = self.proj_hidden_satte(hidden_state)
            #         hidden_state_emb = self.proj_hidden_state_2048(hidden_state)
            #     elif hidden_state.shape[-1] == 4096:
            #         hidden_state_emb = self.proj_hidden_state_4096(hidden_state)

        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                proprio_input_1, proprio_input_2=None, 
                                additional_pos_embed=self.additional_pos_embed.weight, 
                                hidden_state_emb=hidden_state_emb,)
            hs = hs[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]

        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            kl = kl_diag_gaussians(mu, logvar, mu_p, logvar_p)  
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            # loss_dict['kl'] = total_kld[0]
            loss_dict['kl'] = kl
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict
        
    def sample_and_log_prob(
        self,
        *,
        hidden_state: torch.Tensor,   # (B, D)  batch-first
        qpos: torch.Tensor,           # (B, P)
        image: torch.Tensor,          # (B, Cams, C, H, W)
        task_emb: torch.Tensor = None,# (B, T) or None
        z: torch.Tensor = None,       # (B, latent_dim); if None, sample from the prior
        is_pad: torch.Tensor = None,  # (B, num_queries); optional, masks the logp
    ):
        """
        Returns:
        actions: (B, num_queries, 7)   squashed into [-1,1] with tanh
        logp:    (B,)                  per-sample log-likelihood summed over (time x action dim)
        """
        raw_is_pad = copy.deepcopy(is_pad)
        # ----- preprocessing, identical to forward() -----
        B = qpos.size(0)
        device = qpos.device

        # 1) normalize the images (same as in forward())
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
        image = normalize(image)

        # 2) extract multi-camera features + positional encodings
        all_cam_features, all_cam_pos = [], []
        for cam_id, cam_name in enumerate(self.camera_names):
            if cam_name == 'goal_images':  # skipped, as in the original code
                continue
            if self.use_film:
                features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)
            else:
                features, pos = self.backbones[cam_id](image[:, cam_id])
            features, pos = features[0], pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        src = torch.cat(all_cam_features, dim=3)          # (B, C, H, W')
        pos = torch.cat(all_cam_pos, dim=3)

        # 3) proprio / task / hidden_state projections
        proprio_input_1 = self.input_proj_robot_qpose(qpos)  # (B, hidden_dim)
        if self.use_task_emb and task_emb is not None:
            task_emb_proj = self.proj_text_emb(task_emb)     # (B, hidden_dim)
            encoder_task_emb = task_emb_proj.unsqueeze(1)    # (B,1,H)
        else:
            task_emb_proj = None
            encoder_task_emb = torch.zeros(B,1, self.transformer.d_model, device=device)

        if self.use_hidden_state:
            hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        # 4) prior encoder -> latent (same path as the inference branch)
        cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)      # (B,1,H)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1)          # (B,2,H)
        prior_in = prior_in.permute(1,0,2)                                  # (2,B,H)
        prior_pos = self.prior_encoder_pos_table.clone().detach().permute(1,0,2)  # (2,1,H)

        # dtype alignment (same as forward(); avoids mixed-precision errors)
        target_dtype = next(self.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)

        prior_enc_out = self.prior_encoder(prior_in, pos=prior_pos,
                                        src_key_padding_mask=torch.zeros(B,2, dtype=torch.bool, device=device))
        prior_cls = prior_enc_out[0]                                        # (B,H)
        prior_latent_info = self.prior_latent_proj(prior_cls).to(dtype=qpos.dtype)  # back to the main dtype
        mu_p, logvar_p = prior_latent_info[:, :self.latent_dim], prior_latent_info[:, self.latent_dim:]

        if z is None:
            with torch.no_grad():                       # or reparametrize and then .detach()
                z = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
        
        latent_input = self.latent_out_proj(z)                               # (B,H)

        # 5) Transformer decode -> temporal hidden states hs
        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, proprio_input_2=None,
                                additional_pos_embed=self.additional_pos_embed.weight,
                                hidden_state_emb=hidden_state_emb)[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, None, self.additional_pos_embed.weight,
                                task_emb=None)[0]                          # (B, num_queries, H)

        # 6) mean/std heads -> sample the pre-activation, then squash with tanh into [-1,1]
        mu = self.action_head(hs)                                         # (B, T, A)
        log_std = self.action_logstd_head(hs) # check this for NaNs
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        eps_a = torch.randn_like(std)
        u = mu + std * eps_a                                                 # (B,T,A) pre-activation
        a = u                                                  # (B,T,A) action sample
        # a = torch.tanh(u)

        # 7) squashed-Gaussian log_prob, summed over (T x A) (optionally masked)
        # logp_gauss = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_corr  = torch.log(1 - a.pow(2) + 1e-6).sum(dim=-1)          
        logp_t = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_t = logp_gauss - logp_corr             # (B,T)

        if is_pad is not None:
            valid = (~is_pad).float()
            T = valid.size(1)
            logp = (logp_t * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0) * T
        else:
            logp = logp_t.sum(dim=-1)                                                                           # (B,)

        return a, logp
    
class ACTWithDistributionPlan5(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, prior_encoder,
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):

        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        self.prior_encoder = prior_encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+128+1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.register_buffer('prior_encoder_pos_table', get_sinusoid_encoding_table(1+128+1+1, hidden_dim))

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = True
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # self.proj_hidden_satte = nn.Sequential(
        #                         nn.Linear(2048, 1024),  # intermediate hidden layer
        #                         nn.ReLU(),
        #                         nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                         )
        # self.proj_hidden_state_2048 = nn.Sequential(
        #                 nn.Linear(2048, 1024),  # intermediate hidden layer
        #                 nn.ReLU(),
        #                 nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                 )
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=4096)
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )
        
        # the two heads added for the RL stage
        # self.action_mu_head = nn.Linear(hidden_dim, 7)       # new: mean (can reuse the action_head weights)
        self.action_logstd_head = nn.Linear(hidden_dim, 7)   # new: log std
        self.log_std_min, self.log_std_max = -5.0, -1.0
        # self.log_std_init=-2.0 # HardCode
        # with torch.no_grad():
        #     nn.init.zeros_(self.action_logstd_head.weight)
        #     self.action_logstd_head.bias.fill_(-2.0)   # initial std ~= 0.135, stable
        # print(f"[upgrade] copied action_head -> action_mu_head, set log_std={self.log_std_init}")
        with torch.no_grad():
            nn.init.zeros_(self.action_logstd_head.weight)
            self.action_logstd_head.bias.fill_(-2.0)  # initial std ~= exp(-2) ~= 0.135
            
    def forward(self, hidden_state, qpos, image, 
                # next_pose_observation=None, next_visual_obseration=None, 
                env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)   
            ## for multi-task embedding
            
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
                encoder_task_emb = task_emb.unsqueeze(1) 
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        cls_embed = self.cls_embed.weight # (1, hidden_dim)  
        cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)     
        src_seq = src.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, C)
        proprio_seq = proprio_input_1.unsqueeze(1) 
        prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb], axis=1) # change prior_encoder_input
        prior_encoder_input = prior_encoder_input.permute(1, 0, 2)     
        cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
        # obs_is_pad = torch.full((bs, 1), False).to(qpos.device)
        encoder_task_emb_is_pad = torch.full((bs, 130), False).to(qpos.device)
        prior_is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad], axis=1)  # (bs, seq+1)
        prior_encoder_pos_embed = self.prior_encoder_pos_table.clone().detach()
        prior_encoder_pos_embed = prior_encoder_pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)   

        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            # encoder_input = torch.cat([cls_embed, encoder_task_emb, src_seq, proprio_seq, action_embed], axis=1) # (bs, seq+1, hidden_dim) # change encoder_input
            
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, encoder_task_emb_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
           
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            encoder_output = encoder_output[0] # take cls output only
            prior_encoder_output = prior_encoder_output[0]
            latent_info = self.latent_proj(encoder_output) # z-variable
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]            
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)

        else:
            prior_encoder_input = torch.cat([cls_embed, src_seq, proprio_seq, encoder_task_emb], axis=1)
            prior_encoder_input = prior_encoder_input.permute(1, 0, 2)   
            # cast to bfloat16
            target_dtype = next(self.prior_encoder.parameters()).dtype
            prior_encoder_input = prior_encoder_input.to(target_dtype)
            prior_encoder_pos_embed = prior_encoder_pos_embed.to(target_dtype)                  
            prior_encoder_output = self.prior_encoder(prior_encoder_input, pos=prior_encoder_pos_embed, src_key_padding_mask=prior_is_pad)
            prior_encoder_output = prior_encoder_output[0]  
            prior_latent_info = self.prior_latent_proj(prior_encoder_output)   
            mu_p = prior_latent_info[:, :self.latent_dim]
            logvar_p = prior_latent_info[:, self.latent_dim:]  
            latent_sample = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
            # latent_sample = reparametrize(mu_p, logvar_p)                  
            latent_input = self.latent_out_proj(latent_sample)
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            # latent_input = self.latent_out_proj(latent_sample)  # only the bias remains
            ## for multi-task embedding
            # if self.use_task_emb: 
            #     task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            # if self.use_hidden_state:
            #     if hidden_state.shape[-1] == 2048:
            #         # hidden_state_emb = self.proj_hidden_satte(hidden_state)
            #         hidden_state_emb = self.proj_hidden_state_2048(hidden_state)
            #     elif hidden_state.shape[-1] == 4096:
            #         hidden_state_emb = self.proj_hidden_state_4096(hidden_state)

        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                proprio_input_1, proprio_input_2=None, 
                                additional_pos_embed=self.additional_pos_embed.weight, 
                                hidden_state_emb=hidden_state_emb,)
            hs = hs[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]

        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            kl = kl_diag_gaussians(mu, logvar, mu_p, logvar_p)  
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            # loss_dict['kl'] = total_kld[0]
            loss_dict['kl'] = kl
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict
        
    def sample_and_log_prob(
        self,
        *,
        hidden_state: torch.Tensor,   # (B, D)  batch-first
        qpos: torch.Tensor,           # (B, P)
        image: torch.Tensor,          # (B, Cams, C, H, W)
        task_emb: torch.Tensor = None,# (B, T) or None
        z: torch.Tensor = None,       # (B, latent_dim); if None, sample from the prior
        is_pad: torch.Tensor = None,  # (B, num_queries); optional, masks the logp
    ):
        """
        Returns:
        actions: (B, num_queries, 7)   squashed into [-1,1] with tanh
        logp:    (B,)                  per-sample log-likelihood summed over (time x action dim)
        """
        raw_is_pad = copy.deepcopy(is_pad)
        # ----- preprocessing, identical to forward() -----
        B = qpos.size(0)
        device = qpos.device

        # 1) normalize the images (same as in forward())
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
        image = normalize(image)

        # 2) extract multi-camera features + positional encodings
        all_cam_features, all_cam_pos = [], []
        for cam_id, cam_name in enumerate(self.camera_names):
            if cam_name == 'goal_images':  # skipped, as in the original code
                continue
            if self.use_film:
                features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)
            else:
                features, pos = self.backbones[cam_id](image[:, cam_id])
            features, pos = features[0], pos[0]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        src = torch.cat(all_cam_features, dim=3)          # (B, C, H, W')
        pos = torch.cat(all_cam_pos, dim=3)

        # 3) proprio / task / hidden_state projections
        proprio_input_1 = self.input_proj_robot_qpose(qpos)  # (B, hidden_dim)
        if self.use_task_emb and task_emb is not None:
            task_emb_proj = self.proj_text_emb(task_emb)     # (B, hidden_dim)
            encoder_task_emb = task_emb_proj.unsqueeze(1)    # (B,1,H)
        else:
            task_emb_proj = None
            encoder_task_emb = torch.zeros(B,1, self.transformer.d_model, device=device)

        if self.use_hidden_state:
            hidden_state_emb = project_vlm_hidden_state(self, hidden_state)

        # 4) prior encoder -> latent (same path as the inference branch)
        cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)      # (B,1,H)
        prior_in = torch.cat([cls_embed, encoder_task_emb], dim=1)          # (B,2,H)
        prior_in = prior_in.permute(1,0,2)                                  # (2,B,H)
        prior_pos = self.prior_encoder_pos_table.clone().detach().permute(1,0,2)  # (2,1,H)

        # dtype alignment (same as forward(); avoids mixed-precision errors)
        target_dtype = next(self.prior_encoder.parameters()).dtype
        prior_in = prior_in.to(target_dtype)
        prior_pos = prior_pos.to(target_dtype)

        prior_enc_out = self.prior_encoder(prior_in, pos=prior_pos,
                                        src_key_padding_mask=torch.zeros(B,2, dtype=torch.bool, device=device))
        prior_cls = prior_enc_out[0]                                        # (B,H)
        prior_latent_info = self.prior_latent_proj(prior_cls).to(dtype=qpos.dtype)  # back to the main dtype
        mu_p, logvar_p = prior_latent_info[:, :self.latent_dim], prior_latent_info[:, self.latent_dim:]

        if z is None:
            with torch.no_grad():                       # or reparametrize and then .detach()
                z = reparametrize(mu_p, logvar_p).to(target_dtype).to(qpos.device)
        
        latent_input = self.latent_out_proj(z)                               # (B,H)

        # 5) Transformer decode -> temporal hidden states hs
        if self.multi_task:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, proprio_input_2=None,
                                additional_pos_embed=self.additional_pos_embed.weight,
                                hidden_state_emb=hidden_state_emb)[0]
        else:
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input,
                                proprio_input_1, None, self.additional_pos_embed.weight,
                                task_emb=None)[0]                          # (B, num_queries, H)

        # 6) mean/std heads -> sample the pre-activation, then squash with tanh into [-1,1]
        mu = self.action_head(hs)                                         # (B, T, A)
        log_std = self.action_logstd_head(hs) # check this for NaNs
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        eps_a = torch.randn_like(std)
        u = mu + std * eps_a                                                 # (B,T,A) pre-activation
        a = u                                                  # (B,T,A) action sample
        # a = torch.tanh(u)

        # 7) squashed-Gaussian log_prob, summed over (T x A) (optionally masked)
        # logp_gauss = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_corr  = torch.log(1 - a.pow(2) + 1e-6).sum(dim=-1)          
        logp_t = -0.5 * ( ((u - mu)**2 / (std**2 + 1e-8)) + 2*log_std + math.log(2*math.pi) ).sum(dim=-1)  # (B,T)
        # logp_t = logp_gauss - logp_corr             # (B,T)

        if is_pad is not None:
            valid = (~is_pad).float()
            T = valid.size(1)
            logp = (logp_t * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0) * T
        else:
            logp = logp_t.sum(dim=-1)                                                                           # (B,)

        return a, logp
                
class ACT(VLMHiddenStateProjectionMixin, nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, 
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        use_hidden_state=True # HardCode
        self.use_hidden_state = use_hidden_state
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.prior_latent_proj = nn.Linear(hidden_dim, self.latent_dim*2)
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = False
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
        # self.proj_hidden_satte = nn.Sequential(
        #                         nn.Linear(2048, 1024),  # intermediate hidden layer
        #                         nn.ReLU(),
        #                         nn.Linear(1024, hidden_dim)    # project to the head's target width
        #                         )
        # Width of the VLM conditioning vector this head is configured for
        # (2048 = Qwen3-VL-2B text hidden size, 4096 = InternVL2-8B / InternLM2-7B).
        # Declared here so the projection below is picked by configuration rather than
        # by inspecting the incoming tensor shape.
        self.vlm_hidden_size = resolve_vlm_hidden_size(config, default=2048)
        self.proj_hidden_state_2048 = nn.Sequential(
                        nn.Linear(2048, 1024),  # intermediate hidden layer
                        nn.ReLU(),
                        nn.Linear(1024, hidden_dim)    # project to the head's target width
                        )
        self.proj_hidden_state_4096 = nn.Sequential(
                                nn.Linear(4096, 2048),   # transition layer: compress 4096 -> 2048 first
                                nn.ReLU(),
                                nn.Linear(2048, 1024),   # keep the original 2048 -> 1024 stage
                                nn.ReLU(),
                                nn.Linear(1024, hidden_dim)
                            )

    def forward(self, hidden_state, qpos, image, env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output) # z-variable
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)
        else:
            mu = logvar = None
            latent_sample = torch.zeros(
                                        [bs, self.latent_dim],
                                        dtype=self.latent_out_proj.weight.dtype,
                                        device=self.latent_out_proj.weight.device
                                    )
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample) # z is zero here, so only the bias remains
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
            if self.use_hidden_state:
                hidden_state_emb = project_vlm_hidden_state(self, hidden_state)
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                    proprio_input_1, proprio_input_2=None, 
                                    additional_pos_embed=self.additional_pos_embed.weight, 
                                    hidden_state_emb=hidden_state_emb,)
                hs = hs[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]
        # alternative approach
        else:
            qpos = self.input_proj_robot_qpose(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            if self.multi_task:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=task_emb)[0]
            else:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=None)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict

class MT_ACT(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, 
                 state_dim, num_queries, camera_names, 
                 is_multi_task, config=None,
                 use_film: bool = False):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.transformer = transformer
        self.kl_weight = 10 # HardCode
        self.encoder = encoder
        hidden_dim = transformer.d_model
        # action prediction head
        self.action_head = nn.Linear(hidden_dim, 7)  # assumes an action dimension of 14
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.multi_task = is_multi_task
        self.use_film = use_film
        self.config = vars(config)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_qpose = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_qjoint = nn.Linear(state_dim, hidden_dim) # Hardcode
            # self.input_proj_robot_target_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_pose = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_target_joint = nn.Linear(state_dim, hidden_dim)
            # self.input_proj_robot_delta_joint = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_qpose = nn.Linear(8, hidden_dim) # Hardcode
            self.input_proj_env_state = nn.Linear(7, hidden_dim) # Hardcode
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        # self.encoder_action_proj = nn.Linear(14, hidden_dim) # project action to embedding
        # self.encoder_joint_proj = nn.Linear(14, hidden_dim)  # project qpos to embedding
        self.encoder_proj = nn.Linear(7, hidden_dim) # Hardcode change to action-dim, libero-7
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        # self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent
        if self.multi_task:
            # self.additional_pos_embed = nn.Embedding(4, hidden_dim) # learned position embedding for proprio and latent and text embeddings
            self.additional_pos_embed = nn.Embedding(3, hidden_dim) 
        else:
            self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

        ## if we condition on task emebdding for multi-task
        self.use_task_emb = True
        if self.use_task_emb: 
            self.proj_text_emb = nn.Linear(384, hidden_dim) # project text embedding to 512 dim
        
    def forward(self, qpos, image, env_state=None, 
                actions=None, is_pad=None, task_emb=None, 
                target_pose=None, delta_pose=None, target_joint=None, delta_joint=None):
        
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        # goal_image_embedding = self.encode_goal_image(goal_image)
        raw_is_pad = copy.deepcopy(is_pad)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        is_training = actions is not None # train or val
        bs, _ = qpos.shape
        ### Obtain latent z from action sequenceimport pdb; pdb.set_trace()
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_proj(actions) # (bs, seq, hidden_dim)
            # qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            # qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            # NOTE: the encoder input here is the action embedding (not image+qpos+cls) because
            # this branch computes the posterior latent variable z from the action sequence.
            encoder_input = torch.cat([cls_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
            # do not mask cls token
            # cls_joint_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            cls_is_pad = torch.full((bs, 1), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_is_pad, is_pad], axis=1)  # (bs, seq+1)
            # obtain position embedding
            pos_embed = self.pos_table.clone().detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output) # z-variable
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) # (B, 384)-->(B, 512), project task emb to 512 dim 
        else:
            mu = logvar = None
            latent_sample = torch.zeros(
                                        [bs, self.latent_dim],
                                        dtype=self.latent_out_proj.weight.dtype,
                                        device=self.latent_out_proj.weight.device
                                    )
            # latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.bfloat16).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            ## for multi-task embedding
            if self.use_task_emb: 
                task_emb = self.proj_text_emb(task_emb) ## project task emb to 512 dim
        if self.backbones is not None:
            # Image observation features and position embeddings
            all_cam_features = []
            all_cam_pos = []
            # extract per-camera view features
            for cam_id, cam_name in enumerate(self.camera_names):
                if cam_name != 'goal_images':
                    if self.use_film:
                        features, pos = self.backbones[cam_id](image[:, cam_id], task_emb=task_emb)  # HARDCODED
                    else:
                        features, pos = self.backbones[cam_id](image[:, cam_id])  # HARDCODED
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
                else:
                    continue
                # at this point goal_image_embedding already fuses the text information
            # proprioception features
            proprio_input_1 = self.input_proj_robot_qpose(qpos)
            # target pose features 
            if target_pose is not None:
                target_pose_input = self.input_proj_robot_target_pose(target_pose)
            # delta pose features 
            if delta_pose is not None:
                delta_pose_input = self.input_proj_robot_delta_pose(delta_pose)
            # target joint features 
            if target_joint is not None:
                target_joint_input = self.input_proj_robot_target_joint(target_joint)
            # delta joint features 
            if delta_joint is not None:     
                delta_joint_input = self.input_proj_robot_delta_joint(delta_joint)
            
            # fold camera dimension into width dimension
            # src currently holds the image features
            src = torch.cat(all_cam_features, axis=3)
            pos = torch.cat(all_cam_pos, axis=3)
            if self.multi_task:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, 
                                    proprio_input_1, proprio_input_2=None, 
                                    additional_pos_embed=self.additional_pos_embed.weight, task_emb=task_emb,)
                hs = hs[0]
            else:
                hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input_1, proprio_input_2, self.additional_pos_embed.weight, task_emb=None)[0]
        # alternative approach
        else:
            qpos = self.input_proj_robot_qpose(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            if self.multi_task:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=task_emb)[0]
            else:
                hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight,task_emb=None)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs) # compare against is_pad
        
        if actions is None:
            return a_hat
        
        else:
            ####### action loss: MSE + KL divergence #######
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~raw_is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return a_hat, loss_dict

def mlp(input_dim, hidden_dim, output_dim, hidden_depth):
    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
        mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
        for i in range(hidden_depth - 1):
            mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        mods.append(nn.Linear(hidden_dim, output_dim))
    trunk = nn.Sequential(*mods)
    return trunk

def build_encoder(args):
    d_model = args.hidden_dim # 256
    dropout = args.dropout # 0.1
    nhead = args.nheads # 8
    dim_feedforward = args.dim_feedforward # 2048
    num_encoder_layers = args.enc_layers # 4 # TODO shared with VAE decoder
    normalize_before = args.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder

def build_foam(args):
    state_dim = args.state_dim # TODO hardcode
    
    backbones = []
    use_film = args.use_film
    use_goal_img=True
    if use_film:
        for cam_id, cam_name in enumerate(args.camera_names):
            backbone = build_film_backbone(args)
            print(f'Building {cam_id} build_film_backbone for {cam_name}')
            backbones.append(backbone)
    else:
        for _ in args.camera_names:
            backbone = build_backbone(args)
            backbones.append(backbone)
    if use_goal_img:
        backbone = build_backbone(args)
        # freeze the use_goal_img backbone
        for param in backbone.parameters():
            param.requires_grad = False
        backbones.append(backbone)
        print(f'Building build_backbone for goal_img')
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    image_embedding_dim = (64, 512)  # predicted image-embedding dim = product of the first two ResNet output dims, and 512
    model = FoAM(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        image_embedding_dim=image_embedding_dim,
        is_multi_task=args.multi_task,
        use_film=use_film
    )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model

def build_act(args):
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    model = ACT(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        is_multi_task=args.multi_task,
        config=args,
        use_film=use_film,
    )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_style_varible_z(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    model = ACTWithStyleVaribleZ(
            backbones,
            transformer,
            encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_distribution_plan_1(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    prior_encoder = build_encoder(args)
    model = ACTWithDistributionPlan1(
            backbones,
            transformer,
            encoder,
            prior_encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_distribution_plan_2(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    action_dim = getattr(args, "action_dim", 14)
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    prior_encoder = build_encoder(args)
    model = ACTWithDistributionPlan2(
            backbones,
            transformer,
            encoder,
            prior_encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
            action_dim=action_dim,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_distribution_plan_3(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    prior_encoder = build_encoder(args)
    model = ACTWithDistributionPlan3(
            backbones,
            transformer,
            encoder,
            prior_encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_distribution_plan_4(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    prior_encoder = build_encoder(args)
    model = ACTWithDistributionPlan4(
            backbones,
            transformer,
            encoder,
            prior_encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_act_with_distribution_plan_5(args): # ACTWithStyleVaribleZ
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    prior_encoder = build_encoder(args)
    model = ACTWithDistributionPlan5(
            backbones,
            transformer,
            encoder,
            prior_encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            is_multi_task=args.multi_task,
            config=args,
            use_film=use_film,
        )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

def build_mt_act(args):
    state_dim = args.state_dim # TODO hardcode
    backbones = []
    use_film = args.use_film
    for _ in enumerate(args.camera_names):
        if use_film:
            backbone = build_film_backbone(args)
            backbones.append(backbone)
        else:
            # extract the image encoding (512-d)
            backbone = build_backbone(args)
            backbones.append(backbone)
    transformer = build_transformer(args)
    encoder = build_encoder(args)
    model = MT_ACT(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        is_multi_task=args.multi_task,
        config=args,
        use_film=use_film,
    )
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("The parameter number of action head is %.2fM" % (n_parameters/1e6,))
    
    return model

# def kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p):
#     var_q, var_p = logvar_q.exp(), logvar_p.exp()
    
#     return 0.5 * ((logvar_p - logvar_q) + (var_q + (mu_q - mu_p)**2) / var_p - 1).sum(-1).mean()

def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld

def kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p, reduce='mean', mask=None):
    # numerical stability: compute in fp32 and clamp logvar
    mu_q, logvar_q = mu_q.float(), logvar_q.float()
    mu_p, logvar_p = mu_p.float(), logvar_p.float()
    logvar_q = logvar_q.clamp(-10.0, 5.0)
    logvar_p = logvar_p.clamp(-10.0, 5.0)

    var_q, var_p = logvar_q.exp(), logvar_p.exp()
    kld_dim = 0.5 * ((logvar_p - logvar_q) + (var_q + (mu_q - mu_p)**2) / var_p - 1)  # (..., Z)
    kld = kld_dim.sum(dim=-1)  # (...,) summed over the latent dimensions

    # optional: timestep mask (broadcastable against kld, e.g. B x T)
    if mask is not None:
        kld = kld * mask
        denom = mask.sum().clamp_min(1.0)
    else:
        denom = kld.new_tensor(kld.numel() if reduce=='mean_all' else kld.shape[0])

    if reduce == 'mean':
        return kld.mean()
    elif reduce == 'mean_all':  # if there is a time dimension, average over the valid elements
        return kld.sum() / denom
    elif reduce == 'sum':
        return kld.sum()
    else:  # 'none'
        return kld, kld_dim
