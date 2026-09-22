# backbone is DINOv3
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class CropPhenologyModel(nn.Module):
    def __init__(self,num_crops: int, backbone_name: str = "vit_large_patch16_dinov3.lvd1689m",pretrained: bool = True, embed_dim:int =1024, crop_embed_dim: int= 32,head_hidden_dim: int = 256, freeze_backbone: bool = False, img_size: int = 224):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0,img_size=img_size)
      
        patch_size = getattr(getattr(self.backbone, "patch_embed", None), "patch_size", None)
        if patch_size is not None:
            p = patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size
            assert img_size % p == 0, (f"img_size={img_size} not divisible by this backbone's patch size ({p}). " f"Valid sizes near yours: {(img_size // p) * p}, {(img_size // p + 1) * p}.")

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.crop_embedding = nn.Embedding(num_crops, crop_embed_dim)

        self.head =nn.Sequential(nn.Linear(embed_dim + crop_embed_dim, head_hidden_dim), nn.GELU(), nn.Dropout(0.2), nn.Linear(head_hidden_dim, head_hidden_dim // 2), nn.GELU(), nn.Linear(head_hidden_dim//2,1))

    def forward(self, images: torch.Tensor, crop_ids: torch.Tensor) -> torch.Tensor:
        visual_feat=self.backbone(images)
        crop_feat = self.crop_embedding(crop_ids)
        combined =torch.cat([visual_feat, crop_feat], dim=-1)
        progress = torch.sigmoid(self.head(combined)).squeeze(-1)
        return progress

    def trainable_param_groups(self, base_lr: float, backbone_lr_mult: float) -> list[dict]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        other_params = list(self.crop_embedding.parameters()) + list(self.head.parameters())
        return [{"params":backbone_params, "lr": base_lr* backbone_lr_mult,"base_lr": base_lr * backbone_lr_mult},{"params": other_params,"lr": base_lr, "base_lr": base_lr}]


def build_model(config: dict, num_crops: int) -> CropPhenologyModel:
    return CropPhenologyModel(num_crops=num_crops,backbone_name=m["backbone"], pretrained=m["pretrained"], embed_dim=m["embed_dim"], crop_embed_dim=m["crop_embed_dim"], head_hidden_dim=m["head_hidden_dim"], freeze_backbone=m["freeze_backbone"],img_size=config["data"]["image_size"])
