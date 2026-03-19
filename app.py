#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit展示脚本：显示数据集分布和训练曲线
完全参照第一个情感分析项目的app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np
from pathlib import Path

# 设置页面
st.set_page_config(page_title="🐱 猫咪品种识别 - 训练结果展示", layout="wide")
st.title("🐱 基于ResNet50的猫咪品种识别系统")
st.markdown("---")

# ==================== 侧边栏 ====================
st.sidebar.header("📌 项目信息")
st.sidebar.info(
    """
    **模型**: ResNet50 (迁移学习)
    **数据集**: Oxford-IIIT Pet Dataset
    **类别数**: 37个猫咪品种
    **训练策略**: 冻结骨干网络 + 微调分类头
    """
)

# 检查文件是否存在
log_dir = Path("outputs/logs")
if not log_dir.exists():
    st.error("未找到 outputs/logs 目录，请先运行 train.py 进行训练！")
    st.stop()

# 加载训练历史
history_path = log_dir / "training_history.csv"
if not history_path.exists():
    st.error(f"未找到 {history_path}，请确保训练已完成")
    st.stop()

history_df = pd.read_csv(history_path)

# 加载类别分布
dist_path = log_dir / "class_distribution.json"
if dist_path.exists():
    with open(dist_path, 'r') as f:
        class_dist = json.load(f)
    dist_df = pd.DataFrame(class_dist)
else:
    dist_df = None
    st.sidebar.warning("未找到类别分布文件")

# 加载类别名称
class_names_path = log_dir / "class_names.json"
if class_names_path.exists():
    with open(class_names_path, 'r') as f:
        class_names = json.load(f)
else:
    class_names = [f"类别{i}" for i in range(37)]

# 侧边栏指标
st.sidebar.markdown("---")
st.sidebar.header("📊 训练概览")

best_val_acc = history_df['val_accuracy'].max()
best_epoch_acc = history_df.loc[history_df['val_accuracy'].idxmax(), 'epoch'].astype(int)
best_val_f1 = history_df['val_macro_f1'].max()
best_epoch_f1 = history_df.loc[history_df['val_macro_f1'].idxmax(), 'epoch'].astype(int)

st.sidebar.metric("最佳验证准确率", f"{best_val_acc:.2%}", f"第{best_epoch_acc}轮")
st.sidebar.metric("最佳验证宏F1", f"{best_val_f1:.4f}", f"第{best_epoch_f1}轮")

# ==================== 标签分布图 ====================
st.header("📊 数据集类别分布")

if dist_df is not None:
    fig1, ax1 = plt.subplots(figsize=(14, 6))

    # 只显示前20个类别，避免太拥挤
    top_n = 20
    plot_df = dist_df.sort_values('count', ascending=False).head(top_n)

    bars = ax1.bar(range(len(plot_df)), plot_df['count'], color='skyblue')
    ax1.set_xticks(range(len(plot_df)))
    ax1.set_xticklabels(plot_df['class_name'], rotation=45, ha='right')
    ax1.set_xlabel('猫咪品种')
    ax1.set_ylabel('样本数量')
    ax1.set_title(f'Oxford Pets数据集各类别样本分布（前{top_n}类）')

    # 添加数值标签
    for bar, count in zip(bars, plot_df['count']):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 str(count), ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig1)

    st.caption(
        f"总样本数: {dist_df['count'].sum()} | 类别总数: {len(dist_df)} | 平均每类: {dist_df['count'].sum() / len(dist_df):.1f}")
else:
    st.warning("无法加载类别分布数据")

st.markdown("---")

# ==================== 训练曲线 ====================
st.header("📈 训练曲线")

# 创建2x3的子图布局
fig2, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

epochs = history_df['epoch']

# 1. 训练损失
axes[0].plot(epochs, history_df['train_loss'], 'o-', color='blue', label='train_loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('训练损失')
axes[0].grid(True, alpha=0.3)

# 2. 验证损失
axes[1].plot(epochs, history_df['val_loss'], 's-', color='orange', label='val_loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('验证损失')
axes[1].grid(True, alpha=0.3)

# 3. 验证准确率
axes[2].plot(epochs, history_df['val_accuracy'], '^-', color='green', label='val_accuracy')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Accuracy')
axes[2].set_title('验证准确率')
axes[2].grid(True, alpha=0.3)

# 4. 训练F1
axes[3].plot(epochs, history_df['train_macro_f1'], 'd-', color='red', label='train_macro_f1')
axes[3].plot(epochs, history_df['train_micro_f1'], 'p-', color='lightcoral', label='train_micro_f1')
axes[3].set_xlabel('Epoch')
axes[3].set_ylabel('F1 Score')
axes[3].set_title('训练F1分数')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

# 5. 验证F1
axes[4].plot(epochs, history_df['val_macro_f1'], 'd-', color='red', label='val_macro_f1')
axes[4].plot(epochs, history_df['val_micro_f1'], 'p-', color='lightcoral', label='val_micro_f1')
axes[4].set_xlabel('Epoch')
axes[4].set_ylabel('F1 Score')
axes[4].set_title('验证F1分数')
axes[4].legend()
axes[4].grid(True, alpha=0.3)

# 6. 学习率变化
if 'lr' in history_df.columns:
    axes[5].plot(epochs, history_df['lr'], '.-', color='purple')
    axes[5].set_xlabel('Epoch')
    axes[5].set_ylabel('Learning Rate')
    axes[5].set_title('学习率变化')
    axes[5].grid(True, alpha=0.3)
else:
    axes[5].text(0.5, 0.5, '无学习率数据', ha='center', va='center')
    axes[5].set_title('学习率变化')

plt.tight_layout()
st.pyplot(fig2)

st.markdown("---")

# ==================== 详细训练日志表格 ====================
st.header("📋 详细训练日志")

# 格式化显示
display_df = history_df.copy()
display_df['train_loss'] = display_df['train_loss'].round(4)
display_df['val_loss'] = display_df['val_loss'].round(4)
display_df['train_accuracy'] = display_df['train_accuracy'].round(4)
display_df['val_accuracy'] = display_df['val_accuracy'].round(4)
display_df['train_macro_f1'] = display_df['train_macro_f1'].round(4)
display_df['val_macro_f1'] = display_df['val_macro_f1'].round(4)
display_df['train_micro_f1'] = display_df['train_micro_f1'].round(4)
display_df['val_micro_f1'] = display_df['val_micro_f1'].round(4)

st.dataframe(display_df)

# ==================== 最佳模型信息 ====================
st.markdown("---")
st.header("🏆 最佳模型信息")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("最佳验证准确率", f"{best_val_acc:.2%}")
with col2:
    st.metric("最佳验证宏F1", f"{best_val_f1:.4f}")
with col3:
    st.metric("最佳轮次", f"第{best_epoch_f1}轮")

# 底部说明
st.markdown("---")
st.caption(
    """
    **注**: 
    - Oxford-IIIT Pet Dataset 包含37个猫咪品种，每类约200张图片 [citation:10]
    - 模型采用ResNet50迁移学习，冻结骨干网络，只训练分类头 [citation:2]
    - 宏平均F1平等对待每个类别，更能反映模型在少数类上的表现
    """
)