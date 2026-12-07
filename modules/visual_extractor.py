import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class RVFE(nn.Module):


    def __init__(self, args):
        super().__init__()
        self.use_se = getattr(args, 'use_se', True)
        self.use_ecsa = getattr(args, 'use_ecsa', True)
        self.target_feat_dim = args.d_vf
        self.native_feat_dim = 2048

        build_backbone = getattr(models, args.visual_extractor)
        try:
            backbone = build_backbone(weights='DEFAULT' if args.visual_extractor_pretrained else None)
        except TypeError:  # very old torchvision
            backbone = build_backbone(pretrained=args.visual_extractor_pretrained)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        new_layers = []  # only these are re-initialised, the pretrained backbone is left alone

        if self.target_feat_dim != self.native_feat_dim:
            self.feat_proj = nn.Conv2d(self.native_feat_dim, self.target_feat_dim, kernel_size=1, bias=False)
            new_layers.append(self.feat_proj)
        else:
            self.feat_proj = nn.Identity()

        if self.use_se:
            self.se_block = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(self.target_feat_dim, self.target_feat_dim // 16, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.target_feat_dim // 16, self.target_feat_dim, 1, bias=False),
                nn.Sigmoid(),
            )
            new_layers.append(self.se_block)
        else:
            self.se_block = None

        if self.use_ecsa:
            self.spatial_attn = nn.Sequential(
                nn.Conv2d(self.target_feat_dim, self.target_feat_dim // 16, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.target_feat_dim // 16),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.target_feat_dim // 16, 1, kernel_size=7, padding=3, bias=False),
                nn.Sigmoid(),
            )
            new_layers.append(self.spatial_attn)
        else:
            self.spatial_attn = None

        for layer in new_layers:
            self._init_weights(layer)

    @staticmethod
    def _init_weights(root):
        for m in root.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, images):
        feats = self.backbone(images)                      # [B, 2048, 7, 7]
        feats = self.feat_proj(feats)
        if self.se_block is not None:
            feats = feats * self.se_block(feats)           # channel weights [B, d_vf, 1, 1]
        if self.spatial_attn is not None:
            feats = feats * self.spatial_attn(feats)       # spatial weights [B, 1, 7, 7]

        B, C, H, W = feats.shape
        patch_feats = feats.reshape(B, C, H * W).permute(0, 2, 1)   # [B, 49, d_vf]
        avg_feats = F.normalize(patch_feats.mean(dim=1), dim=1)     # [B, d_vf]
        return patch_feats, avg_feats
