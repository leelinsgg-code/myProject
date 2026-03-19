#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练脚本（ViT 优化版本）
- 使用 AdamW 优化器
- 降低学习率至 1e-4
- 增加训练轮数至 100
- 早停耐心值设为 10
- 移除 freeze_layers 相关参数（ViT 全微调）
"""

import os
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from data_loader import create_dataloaders, analyze_dataset_distribution
from model import create_model


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    progress_bar = tqdm(dataloader, desc='训练中')
    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    micro_f1 = f1_score(all_labels, all_preds, average='micro')

    return avg_loss, accuracy, macro_f1, micro_f1


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for inputs, labels in tqdm(dataloader, desc='验证中'):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    micro_f1 = f1_score(all_labels, all_preds, average='micro')

    return avg_loss, accuracy, macro_f1, micro_f1


def main():
    parser = argparse.ArgumentParser(description='训练 ViT 猫咪品种分类器')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率 (ViT 建议 1e-4 左右)')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='权重衰减 (ViT 常用 0.05)')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('outputs/logs', exist_ok=True)

    # 加载数据
    print("正在加载数据...")
    train_loader, val_loader, class_names = create_dataloaders(
        batch_size=args.batch_size,
        val_split=0.2
    )
    num_classes = len(class_names)

    # 分析并保存类别分布（用于 app.py 展示）
    from data_loader import load_oxford_pets
    full_dataset, _, _ = load_oxford_pets()
    analyze_dataset_distribution(full_dataset, class_names)

    # 创建 ViT 模型（ViT 全微调，忽略 freeze_layers）
    print("正在创建模型...")
    model = create_model(num_classes=num_classes, freeze_layers=False, device=device)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器：AdamW 是 ViT 标配
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 学习率调度：余弦退火（ViT 常用）
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练历史
    history = []
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0

    print("开始训练...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\n========== Epoch {epoch}/{args.epochs} ==========")

        train_loss, train_acc, train_macro_f1, train_micro_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_macro_f1, val_micro_f1 = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f}")
        print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.4f}")
        print(f"训练宏F1: {train_macro_f1:.4f} | 训练微F1: {train_micro_f1:.4f}")
        print(f"验证宏F1: {val_macro_f1:.4f} | 验证微F1: {val_micro_f1:.4f}")
        print(f"当前学习率: {current_lr:.6f}")

        epoch_log = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'train_macro_f1': train_macro_f1,
            'train_micro_f1': train_micro_f1,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_macro_f1': val_macro_f1,
            'val_micro_f1': val_micro_f1,
            'lr': current_lr
        }
        history.append(epoch_log)

        # 保存 CSV
        history_df = pd.DataFrame(history)
        history_df.to_csv('outputs/logs/training_history.csv', index=False)

        # 早停与最佳模型保存
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_f1': best_val_f1,
                'class_names': class_names
            }, 'checkpoints/best_model.pth')
            print(f"✅ 保存最佳模型 (验证宏F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"⏳ 验证宏F1未提升，早停计数器: {patience_counter}/{args.patience}")

            if patience_counter >= args.patience:
                print(f"⚠️ 触发早停，在第 {epoch} 轮停止训练")
                break

    elapsed = time.time() - start_time
    print(f"\n训练完成！总用时: {elapsed / 60:.1f} 分钟")
    print(f"最佳验证宏F1: {best_val_f1:.4f} (第 {best_epoch} 轮)")

    # 保存最终模型
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'history': history
    }, 'checkpoints/final_model.pth')

    # 保存类别名称
    with open('outputs/logs/class_names.json', 'w') as f:
        json.dump(class_names, f)

    print("训练历史已保存至 outputs/logs/training_history.csv")


if __name__ == "__main__":
    main()