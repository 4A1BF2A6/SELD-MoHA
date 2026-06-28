import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 数据准备 ---
# 表1: STASSR2023 数据
data_2023 = {
    'Model': ['Baseline(MIC)', 'Baseline(FOA)', 'ResNet-Conformer', 'CSTFormer', 'SELD-SSAST', 'SELD-Full', 'SELD-MoHA (Ours)'],
    'ER': [0.62, 0.57, 0.50, 0.56, 0.49, 0.51, 0.49],
    'F': [27.8, 29.9, 41.9, 42.7, 44.4, 45.3, 53.5],
    'LE': [27.0, 22.0, 16.9, 17.9, 18.6, 17.8, 16.0],
    'LR': [44.3, 56.3, 56.3, 62.0, 62.1, 72.5, 71.2],
    'Score': [0.512, 0.479, 0.403, 0.403, 0.382, 0.359, 0.333]
}
df_2023 = pd.DataFrame(data_2023)

# 表2: STASSR2022 数据
data_2022 = {
    'Model': ['Baseline(MIC)', 'Baseline(FOA)', 'ResNet-Conformer', 'CSTFormer', 'SELD-SSAST', 'SELD-Full', 'SELD-MoHA (Ours)'],
    'ER': [0.73, 0.67, 0.65, 0.59, 0.58, 0.58, 0.57],
    'F': [27.1, 23.7, 33.0, 42.6, 43.0, 42.5, 48.9],
    'LE': [30.8, 23.9, 23.5, 20.5, 19.1, 18.6, 19.0],
    'LR': [40.6, 45.8, 58.0, 61.3, 64.6, 66.5, 70.8],
    'Score': [0.556, 0.527, 0.468, 0.416, 0.403, 0.399, 0.371]
}
df_2022 = pd.DataFrame(data_2022)

# --- 归一化函数 ---
# "越高越好" 的指标
def normalize_high_is_better(series):
    return (series - series.min()) / (series.max() - series.min())

# "越低越好" 的指标 (逆向归一化)
def normalize_low_is_better(series):
    return (series.max() - series) / (series.max() - series.min())

# --- 数据处理 ---
metrics_low = ['ER', 'LE', 'Score']
metrics_high = ['F', 'LR']

df_norm_2023 = df_2023.copy()
df_norm_2022 = df_2022.copy()

for col in metrics_low:
    df_norm_2023[col] = normalize_low_is_better(df_2023[col])
    df_norm_2022[col] = normalize_low_is_better(df_2022[col])
for col in metrics_high:
    df_norm_2023[col] = normalize_high_is_better(df_2023[col])
    df_norm_2022[col] = normalize_high_is_better(df_2022[col])

# --- 绘图 ---
plt.style.use('default')
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

metrics_to_plot = ['ER', 'F', 'LE', 'LR', 'Score']
n_models = len(df_norm_2023['Model'])
n_metrics = len(metrics_to_plot)
bar_width = 0.15
index = np.arange(n_models)

colors = plt.cm.get_cmap('viridis', n_metrics)

def plot_bars(ax, df_norm, df_orig, title):
    for i, metric in enumerate(metrics_to_plot):
        bar_positions = index + i * bar_width
        bars = ax.bar(bar_positions, df_norm[metric], bar_width, label=metric, color=colors(i))

        # 在柱子顶端添加原始数值标注
        for j, (bar, value) in enumerate(zip(bars, df_orig[metric])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.2f}', ha='center', va='bottom', fontsize=4, rotation=0)

    ax.set_title(title, fontsize=16, pad=15)
    ax.set_xticks(index + bar_width * (n_metrics-1) / 2)
    ax.set_xticklabels(df_norm['Model'], rotation=45, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=12)

plot_bars(ax1, df_norm_2023, df_2023, 'Performance on STASSR2023')
plot_bars(ax2, df_norm_2022, df_2022, 'Performance on STASSR2022')

ax1.set_ylabel('Normalized Score (Higher is Better)', fontsize=14)

# 创建图例（添加趋势箭头）
handles, labels = ax1.get_legend_handles_labels()
# 为每个指标添加趋势箭头
legend_labels = []
for label in labels:
    if label in ['ER', 'LE', 'Score']:  # 越低越好
        legend_labels.append(f'{label} ↓')
    elif label in ['F', 'LR']:  # 越高越好
        legend_labels.append(f'{label} ↑')
    else:
        legend_labels.append(label)

fig.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=n_metrics, fontsize=12)

fig.tight_layout(rect=[0, 0, 1, 0.92]) # 调整布局为图例留出空间

# 保存图片
plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('performance_comparison.pdf', bbox_inches='tight', facecolor='white')
print("图片已保存为: performance_comparison.png 和 performance_comparison.pdf")

plt.show()