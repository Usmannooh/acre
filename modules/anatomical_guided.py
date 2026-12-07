
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


CONFIG_ANAT = {
    "grid_size": 7,
    "div_weight": 1.0,
    "sharp_weight": 0.1,
    "balance_weight": 0.5,
    "smooth_weight": 1.0,
    "gate_bias_init": -1.0,
    "res_init_std": 0.02,
}


class AnatomicalGuidedModule(nn.Module):

    def __init__(self, args, num_views=1):
        super().__init__()
        self.cfg = CONFIG_ANAT
        self.num_views = num_views
        self.grid = self.cfg["grid_size"]
        self.tokens_per_view = self.grid * self.grid

        self.vis_dim = args.d_vf
        self.hidden_dim = args.anat_hidden_dim
        self.num_proto = args.num_anat_proto
        num_heads = args.anat_heads
        if self.num_proto < 2:
            raise ValueError("num_anat_proto must be >= 2")
        if self.hidden_dim % num_heads != 0:
            raise ValueError("anat_hidden_dim must be divisible by anat_heads")

        self.anatomy_prototypes = nn.Parameter(
            torch.randn(self.num_proto, self.hidden_dim) * self.hidden_dim ** -0.5
        )

        self.vis_proj = nn.Sequential(
            nn.Linear(self.vis_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, self.tokens_per_view, self.hidden_dim))
        self.view_embed = nn.Parameter(torch.zeros(num_views, 1, self.hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.view_embed, std=0.02)
        self.gather_att = nn.MultiheadAttention(self.hidden_dim, num_heads, batch_first=True)
        # scatter: tokens (query) <- regions (key/value)
        self.scatter_att = nn.MultiheadAttention(self.hidden_dim, num_heads, batch_first=True)
        self.region_norm = nn.LayerNorm(self.hidden_dim)
        self.token_norm = nn.LayerNorm(self.hidden_dim)
        self.gate = nn.Linear(self.hidden_dim, self.vis_dim)
        self.res_proj = nn.Linear(self.hidden_dim, self.vis_dim)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.constant_(self.gate.bias, self.cfg["gate_bias_init"])
        nn.init.normal_(self.res_proj.weight, std=self.cfg["res_init_std"])
        nn.init.zeros_(self.res_proj.bias)

    def _spatial_prior(self):
        return (self.view_embed + self.pos_embed).reshape(1, -1, self.hidden_dim)

    def _smoothness(self, assign):
        B, N, P = assign.shape
        a = assign.reshape(B * self.num_views, self.grid, self.grid, P)
        d_w = (a[:, :, 1:] - a[:, :, :-1]).pow(2).sum(dim=-1).mean()
        d_h = (a[:, 1:] - a[:, :-1]).pow(2).sum(dim=-1).mean()
        return d_w + d_h

    def _aux_losses(self, region_map, assign):
        eps = 1e-8
        P = self.num_proto
        maps = F.normalize(region_map, dim=-1)
        gram = maps @ maps.transpose(1, 2)
        off_diag = 1.0 - torch.eye(P, device=gram.device)
        div_loss = ((gram * off_diag) ** 2).sum(dim=(1, 2)).mean() / (P * (P - 1))
        token_entropy = -(assign * torch.log(assign + eps)).sum(dim=-1)
        sharp_loss = token_entropy.mean() / math.log(P)
        usage = assign.mean(dim=(0, 1))
        usage_entropy = -(usage * torch.log(usage + eps)).sum()
        balance_loss = 1.0 - usage_entropy / math.log(P)
        smooth_loss = self._smoothness(assign)

        total = (self.cfg["div_weight"] * div_loss
                 + self.cfg["sharp_weight"] * sharp_loss
                 + self.cfg["balance_weight"] * balance_loss
                 + self.cfg["smooth_weight"] * smooth_loss)
        return torch.nan_to_num(total, nan=0.0)

    def forward(self, att_feats):
        B, N, _ = att_feats.shape
        if N != self.num_views * self.tokens_per_view:
            raise ValueError(
                f"AnatomicalGuidedModule expects {self.num_views * self.tokens_per_view} "
                f"tokens ({self.num_views} view(s) x {self.grid}x{self.grid}), got {N}"
            )
        x = self.vis_proj(att_feats) + self._spatial_prior()
        protos = self.anatomy_prototypes.unsqueeze(0).expand(B, -1, -1)  # [B, P, H]
        regions, region_map = self.gather_att(protos, x, x, need_weights=True)
        regions = self.region_norm(regions + protos)                  # [B, P, H]

        ctx, assign = self.scatter_att(x, regions, regions, need_weights=True)
        ctx = self.token_norm(ctx)                                    # [B, N, H]

        gate = torch.sigmoid(self.gate(ctx))                          # [B, N, d_vf]
        fused_att_feats = att_feats + gate * self.res_proj(ctx)

        if self.training:
            aux_loss = self._aux_losses(region_map, assign)
        else:
            aux_loss = fused_att_feats.new_zeros(())
        return fused_att_feats, aux_loss
