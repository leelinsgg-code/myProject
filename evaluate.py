#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本：在测试集上评估最佳模型
"""

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import create_dataloaders
from model import create_model


@torch.no_grad()
def test(model, dataloader, device, class_names):
    """
    在测试集上评估模型
    """
    model.eval()
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    # 生成分类报告
    report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True
    )

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    return all_preds, all_labels, report, cm


def plot_confusion_matrix(cm, class_names, save_path='outputs/logs/confusion_matrix.png'):
    """
    绘制混淆矩阵
    """
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"混淆矩阵已保存至 {save_path}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据（只取验证集作为测试，Oxford Pets没有官方测试集）
    _, val_loader, class_names = create_dataloaders(batch_size=32, val_split=1.0)

    # 加载模型
    print("正在加载最佳模型...")
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)

    model = create_model(
        num_classes=len(class_names),
        freeze_layers=False,  # 测试时不需要冻结
        device=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载第 {checkpoint['epoch']} 轮模型，验证宏F1: {checkpoint['best_val_f1']:.4f}")

    # 测试
    print("\n正在测试集上评估...")
    preds, labels, report, cm = test(model, val_loader, device, class_names)

    # 打印结果
    print("\n分类报告:")
    print(classification_report(labels, preds, target_names=class_names))

    # 保存报告
    import json
    with open('outputs/logs/test_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    # 绘制混淆矩阵
    plot_confusion_matrix(cm, class_names)

    # 计算总体准确率
    accuracy = (np.array(preds) == np.array(labels)).mean()
    print(f"\n测试集准确率: {accuracy:.4f}")


if __name__ == "__main__":
    main()