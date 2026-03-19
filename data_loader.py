#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载模块：下载Oxford Pets数据集，统计类别分布，创建DataLoader
修复：将TransformDataset移至顶层以支持多进程
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path


# ========== 将TransformDataset定义为顶层类，以便多进程pickle ==========
class TransformDataset(torch.utils.data.Dataset):
    """
    对给定索引应用transform的数据集包装类
    """

    def __init__(self, base_dataset, indices, transform=None):
        """
        Args:
            base_dataset: 原始数据集（不带transform）
            indices: 使用的索引列表
            transform: 要应用的transform
        """
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.base_dataset[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label


# ===================================================================


def get_data_transforms(input_size=224):
    """
    定义训练和验证的数据增强与预处理
    Args:
        input_size: 输入图像大小（ResNet50标准为224）
    Returns:
        train_transform, val_transform
    """
    # ImageNet数据集的均值和标准差（用于标准化）
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    # 训练数据增强：随机裁剪、水平翻转、颜色抖动
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        normalize
    ])

    # 验证数据：只需缩放和标准化
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        normalize
    ])

    return train_transform, val_transform


def load_oxford_pets(data_root='./data'):
    """
    加载Oxford Pets数据集
    Args:
        data_root: 数据存放根目录
    Returns:
        full_dataset: 完整数据集
        class_names: 类别名称列表
        class_to_idx: 类别到索引的映射
    """
    print("正在加载Oxford-IIIT Pet数据集...")

    # 确保目录存在
    os.makedirs(data_root, exist_ok=True)

    # 加载训练集（使用trainval部分）
    train_transform, _ = get_data_transforms()
    train_dataset = datasets.OxfordIIITPet(
        root=data_root,
        split='trainval',
        download=True,
        transform=train_transform
    )

    # 获取类别信息
    class_names = train_dataset.classes
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    print(f"数据集加载完成！共有 {len(class_names)} 个品种")
    print(f"品种列表: {class_names[:5]}...等")

    return train_dataset, class_names, class_to_idx


def analyze_dataset_distribution(dataset, class_names, output_dir='outputs/logs'):
    """
    分析数据集各类别分布并保存统计结果（优化图像清晰度）
    """
    # 获取所有标签
    labels = [label for _, label in dataset]

    # 统计每个类别的样本数
    unique, counts = np.unique(labels, return_counts=True)

    # 创建分布DataFrame
    dist_df = pd.DataFrame({
        'class_id': unique,
        'class_name': [class_names[i] for i in unique],
        'count': counts
    })

    # 保存为JSON供app.py使用
    os.makedirs(output_dir, exist_ok=True)
    dist_df.to_json(f'{output_dir}/class_distribution.json', orient='records')

    # 绘制分布图（调整图像大小，添加标签和标题）
    plt.figure(figsize=(18, 8))  # 调大图像宽度，容纳37个类别

    # 绘制条形图
    bars = plt.bar(range(len(dist_df)), dist_df['count'], color='skyblue')

    # 添加标题和轴标签
    plt.title('Oxford Pets Dataset - Class Distribution', fontsize=16)
    plt.xlabel('Cat Breed (Class)', fontsize=14)
    plt.ylabel('Number of Samples', fontsize=14)

    # 设置x轴刻度：用类别名称替代数字，并旋转90度避免重叠
    plt.xticks(ticks=range(len(dist_df)),
               labels=dist_df['class_name'],
               rotation=90, fontsize=8)

    # 在柱子上方显示具体数量（可选，但37个可能会重叠，可选择性显示）
    # for bar, count in zip(bars, dist_df['count']):
    #     plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
    #              str(count), ha='center', va='bottom', fontsize=6)

    plt.tight_layout()  # 自动调整边距，防止标签被切掉
    plt.savefig(f'{output_dir}/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭图像，避免在notebook中重复显示

    print(f"类别分布已保存至 {output_dir}")
    print(f"总样本数: {len(dataset)}")
    print(f"平均每类样本数: {len(dataset) / len(class_names):.1f}")

    return dist_df


def create_dataloaders(batch_size=32, val_split=0.2, num_workers=4):
    """
    创建训练和验证DataLoader
    Args:
        batch_size: 批次大小
        val_split: 验证集比例
        num_workers: 数据加载进程数
    Returns:
        train_loader, val_loader, class_names
    """
    # 加载完整数据集
    train_transform, val_transform = get_data_transforms()

    # 加载原始数据集（先不应用transform）
    raw_dataset = datasets.OxfordIIITPet(
        root='./data',
        split='trainval',
        download=True,
        transform=None
    )

    # 获取类别名称
    class_names = raw_dataset.classes

    # 划分训练集和验证集
    dataset_size = len(raw_dataset)
    val_size = int(dataset_size * val_split)
    train_size = dataset_size - val_size

    train_indices, val_indices = random_split(
        range(dataset_size),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 使用顶层定义的TransformDataset类
    train_dataset = TransformDataset(
        base_dataset=raw_dataset,
        indices=train_indices,
        transform=train_transform
    )

    val_dataset = TransformDataset(
        base_dataset=raw_dataset,
        indices=val_indices,
        transform=val_transform
    )

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"训练集: {len(train_dataset)} 张图片")
    print(f"验证集: {len(val_dataset)} 张图片")
    print(f"类别数: {len(class_names)}")

    return train_loader, val_loader, class_names


if __name__ == "__main__":
    # 测试数据加载
    dataset, class_names, _ = load_oxford_pets()
    analyze_dataset_distribution(dataset, class_names)
    train_loader, val_loader, _ = create_dataloaders(batch_size=16, num_workers=0)  # 测试时先用num_workers=0避免多进程问题

    # 查看一个batch
    images, labels = next(iter(train_loader))
    print(f"Batch形状: {images.shape}")
    print(f"标签形状: {labels.shape}")