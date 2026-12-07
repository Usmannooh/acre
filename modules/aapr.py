
import json
import math
import os

import torch
import torch.nn as nn

_EPS = 1e-6


def load_anatomy_priors(path, dataset_name, num_regions=7):

    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"AAPR anatomy prior file not found: {path} (see --anatomy_prior_path)")
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if cfg.get('num_regions') != num_regions:
        raise ValueError(f"{path}: num_regions is {cfg.get('num_regions')}, expected {num_regions}")
    layout = cfg.get('view_layout', {}).get(dataset_name)
    if not layout:
        raise ValueError(f"{path}: no view_layout for dataset '{dataset_name}'")

    views = {}
    for view in set(layout):
        regions = cfg.get('views', {}).get(view, {}).get('regions')
        if regions is None or len(regions) != num_regions:
            raise ValueError(f"{path}: view '{view}' needs exactly {num_regions} regions")
        if sorted(r['id'] for r in regions) != list(range(num_regions)):
            raise ValueError(f"{path}: region ids of view '{view}' must be 0..{num_regions - 1}")
        regions = sorted(regions, key=lambda r: r['id'])
        for r in regions:
            if not r.get('components'):
                raise ValueError(f"{path}: region {r['id']} of view '{view}' has no components")
            for c in r['components']:
                cx, cy = c['center']
                sx, sy = c['sigma']
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    raise ValueError(f"{path}: center outside [0,1] in region {r['id']} ({view})")
                if sx <= 0 or sy <= 0 or c.get('weight', 1.0) <= 0:
                    raise ValueError(f"{path}: sigma / weight must be > 0 in region {r['id']} ({view})")
        views[view] = regions
    return layout, views


def gaussian_masks(regions, grid):
    """[R, grid*grid] soft masks (peak <= 1) of one view, evaluated at the centres of the grid cells."""
    coords = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid
    ys, xs = torch.meshgrid(coords, coords, indexing='ij')          # [G, G]
    masks = []
    for r in regions:
        m = torch.zeros(grid, grid)
        for c in r['components']:
            cx, cy = c['center']
            sx, sy = c['sigma']
            m = m + c.get('weight', 1.0) * torch.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
        masks.append(m.clamp(max=1.0).reshape(-1))
    return torch.stack(masks, 0)


class AnatomyAnchoredPrototypeRouting(nn.Module):

    def __init__(self, args, num_views=1, grid_size=7):
        super().__init__()
        self.num_views = num_views
        self.grid = grid_size
        self.num_regions = args.num_anatomical_regions
        self.vis_dim = args.d_vf
        self.hidden = args.aapr_hidden_dim
        heads = args.anat_heads
        if self.hidden % heads != 0:
            raise ValueError("aapr_hidden_dim must be divisible by anat_heads")

        layout, self._views = load_anatomy_priors(args.anatomy_prior_path, args.dataset_name, self.num_regions)
        if len(layout) != num_views:
            raise ValueError(f"AAPR: view_layout of '{args.dataset_name}' has {len(layout)} views, model uses {num_views}")
        self.view_names = list(layout)
        self.register_buffer('masks', self._build_masks(grid_size), persistent=False)   # [V, R, T]

        # region identity r  <->  prototype r  <->  mask r
        self.region_prototypes = nn.Parameter(torch.randn(self.num_regions, self.hidden) * self.hidden ** -0.5)
        self.view_embed = nn.Parameter(torch.zeros(num_views, 1, self.hidden))
        nn.init.trunc_normal_(self.view_embed, std=0.02)

        self.desc_proj = nn.Linear(self.vis_dim, self.hidden)
        self.desc_norm = nn.LayerNorm(self.hidden)
        self.region_attn = nn.MultiheadAttention(self.hidden, heads, batch_first=True)
        self.attn_norm = nn.LayerNorm(self.hidden)
        self.ctx_norm = nn.LayerNorm(self.hidden)

        self.res_proj = nn.Linear(self.hidden, self.vis_dim)
        self.gate_token = nn.Linear(self.hidden, 1)                      # per-token gate
        self.gate_channel = nn.Parameter(torch.zeros(self.vis_dim))      # per-channel gate offset
        nn.init.normal_(self.res_proj.weight, std=0.02)
        nn.init.zeros_(self.res_proj.bias)
        nn.init.normal_(self.gate_token.weight, std=0.02)
        nn.init.constant_(self.gate_token.bias, -1.0)                    # starts gentle, close to identity

    def _build_masks(self, grid):
        return torch.stack([gaussian_masks(self._views[v], grid) for v in self.view_names], 0)

    def _get_masks(self, grid, like):
        if grid == self.grid:
            return self.masks
        return self._build_masks(grid).to(like.device)

    def forward(self, att_feats, return_tokens=False):
        B, N, D = att_feats.shape
        V = self.num_views
        grid = int(round(math.sqrt(N / V)))
        if V * grid * grid != N:
            raise ValueError(f"AAPR expects views*G*G tokens (views={V}), got N={N}")

        masks = self._get_masks(grid, att_feats).to(att_feats.dtype)              # [V, R, T]
        x = att_feats.reshape(B, V, grid * grid, D)
        w = masks / (masks.sum(dim=-1, keepdim=True) + _EPS)                      # [V, R, T]
        desc = torch.einsum('vrt,bvtd->bvrd', w, x)
        tok = self.desc_norm(self.desc_proj(desc) + self.region_prototypes[None, None]
                             + self.view_embed[None])                              # [B, V, R, H]
        tok = tok.reshape(B, V * self.num_regions, self.hidden)
        q = self.attn_norm(tok)
        attn, _ = self.region_attn(q, q, q, need_weights=False)
        tok = tok + attn                                                           # [B, V*R, H]
        region_tokens = tok
        tok = tok.reshape(B, V, self.num_regions, self.hidden)

        # E. spatially aligned context, gated residual
        cover = masks.sum(dim=1).clamp(max=1.0)                                   # [V, T]  how much a cell is covered
        a = masks / (masks.sum(dim=1, keepdim=True) + _EPS)                       # [V, R, T] sums to 1 over regions
        ctx = torch.einsum('vrt,bvrh->bvth', a, tok) * cover[None, :, :, None]    # [B, V, T, H]
        ctx = self.ctx_norm(ctx).reshape(B, N, self.hidden)

        gate = torch.sigmoid(self.gate_token(ctx) + self.gate_channel)            # [B, N, D]
        fused = att_feats + gate * self.res_proj(ctx)
        if return_tokens:
            return fused, fused.new_zeros(()), region_tokens
        return fused, fused.new_zeros(())
