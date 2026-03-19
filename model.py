#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vision Transformer 模型定义（兼容原有 freeze_layers 参数，但 ViT 中忽略冻结逻辑）
"""

import torch
import torch.nn as nn
from vit_pytorch import ViT


class CatBreedViT(nn.Module):
    def __init__(self, num_classes=37, image_size=224, patch_size=16,
                 dim=768, depth=12, heads=12, mlp_dim=3072, dropout=0.1):
        super().__init__()
        self.vit = ViT(
            image_size=image_size,
            patch_size=patch_size,
            num_classes=num_classes,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=dropout
        )

    def forward(self, x):
        return self.vit(x)


def create_model(num_classes=37, freeze_layers=False, device='cuda'):
    """
    创建 ViT 模型的便捷函数
    参数 freeze_layers 仅为了兼容原有训练脚本，实际 ViT 中不冻结任何层（全微调）
    """
    model = CatBreedViT(num_classes=num_classes).to(device)

    # 如果 freeze_layers=True，这里也不冻结（ViT 全微调效果更好）
    # 但为了兼容，我们只是忽略该参数，并给出提示
    if freeze_layers:
        print("⚠️ ViT 模型忽略 freeze_layers 参数，将进行全参数微调。")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,} ({trainable_params / total_params * 100:.1f}%)")

    return model