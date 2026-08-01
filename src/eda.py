"""
Exploratory Data Analysis & Visualization Module.
Utilizes Matplotlib and Seaborn to generate publication-grade data visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional


def set_custom_theme():
    """
    Set dark cyber theme for Matplotlib/Seaborn figures matching the Streamlit app aesthetic.
    """
    plt.style.use('dark_background')
    plt.rcParams.update({
        'figure.facecolor': '#0b0e14',
        'axes.facecolor': '#141926',
        'axes.edgecolor': '#242c3d',
        'axes.labelcolor': '#F0F6FC',
        'xtick.color': '#8B949E',
        'ytick.color': '#8B949E',
        'grid.color': '#1e2638',
        'grid.alpha': 0.3,
        'font.sans-serif': ['Outfit', 'Segoe UI', 'DejaVu Sans', 'Arial'],
        'font.family': 'sans-serif',
        'figure.autolayout': True,
        'figure.dpi': 120
    })


def plot_stat_distributions(df: pd.DataFrame, stat_col: str, hue_col: Optional[str] = 'generation'):
    """
    Generate distribution plot (KDE + Boxplot) for any chosen stat.
    """
    set_custom_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # KDE plot
    sns.kdeplot(
        data=df,
        x=stat_col,
        hue=hue_col,
        fill=True,
        common_norm=False,
        palette='viridis',
        ax=axes[0],
        alpha=0.4
    )
    axes[0].set_title(f'Distribution Density of {stat_col.replace("_", " ").title()}', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xlabel(stat_col.replace('_', ' ').title(), fontsize=10)
    axes[0].set_ylabel('Density', fontsize=10)
    axes[0].grid(True, linestyle='--', alpha=0.3)

    # Boxplot
    sns.boxplot(
        data=df,
        x=hue_col,
        y=stat_col,
        palette='magma',
        ax=axes[1],
        boxprops=dict(alpha=0.8)
    )
    axes[1].set_title(f'{stat_col.replace("_", " ").title()} by {hue_col.replace("_", " ").title()}', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel(hue_col.replace('_', ' ').title(), fontsize=10)
    axes[1].set_ylabel(stat_col.replace('_', ' ').title(), fontsize=10)
    axes[1].grid(True, linestyle='--', alpha=0.3)
    plt.xticks(rotation=30)
    
    return fig


def plot_type_matrix(df: pd.DataFrame):
    """
    Generate Type 1 vs Type 2 co-occurrence heatmap.
    """
    set_custom_theme()
    type_counts = pd.crosstab(df['type_1'], df['type_2'])
    
    # Drop 'None' column if present for clean dual-type visualization
    if 'None' in type_counts.columns:
        dual_matrix = type_counts.drop(columns=['None'])
    else:
        dual_matrix = type_counts

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        dual_matrix,
        annot=True,
        fmt='d',
        cmap='mako',
        cbar=True,
        linewidths=0.5,
        ax=ax
    )
    ax.set_title('Dual-Type Combination Frequency Matrix (Type 1 vs Type 2)', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Secondary Type (Type 2)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Primary Type (Type 1)', fontsize=11, fontweight='bold')
    
    return fig


def plot_generation_trends(df: pd.DataFrame):
    """
    Multi-panel line chart showing stat trends and Legendary proportion across Generations I - IX.
    """
    set_custom_theme()
    
    # Custom Gen ordering I -> IX
    gen_order = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    existing_gens = [g for g in gen_order if g in df['generation'].unique()]
    
    gen_stats = df.groupby('generation').agg(
        avg_bst=('base_stat_total', 'mean'),
        avg_speed=('speed', 'mean'),
        avg_weight=('weight_kg', 'mean'),
        pct_legendary=('is_legendary', lambda x: x.mean() * 100)
    ).reindex(existing_gens)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    
    # 1. Base Stat Total
    axes[0, 0].plot(gen_stats.index, gen_stats['avg_bst'], marker='o', color='#38EF7D', linewidth=2.5, markersize=8)
    axes[0, 0].set_title('Mean Base Stat Total Across Generations', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Base Stat Total', fontsize=10)
    axes[0, 0].grid(True, linestyle='--', alpha=0.3)

    # 2. Speed Trend
    axes[0, 1].plot(gen_stats.index, gen_stats['avg_speed'], marker='s', color='#11998E', linewidth=2.5, markersize=8)
    axes[0, 1].set_title('Mean Speed Across Generations', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Speed', fontsize=10)
    axes[0, 1].grid(True, linestyle='--', alpha=0.3)

    # 3. Weight Trend
    axes[1, 0].plot(gen_stats.index, gen_stats['avg_weight'], marker='^', color='#FF6B6B', linewidth=2.5, markersize=8)
    axes[1, 0].set_title('Mean Weight (kg) Across Generations', fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel('Weight (kg)', fontsize=10)
    axes[1, 0].grid(True, linestyle='--', alpha=0.3)

    # 4. Legendary Proportion
    axes[1, 1].bar(gen_stats.index, gen_stats['pct_legendary'], color='#F7B731', alpha=0.85, edgecolor='#E67E22')
    axes[1, 1].set_title('Legendary / Mythical Percentage (%) by Generation', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('% Legendary', fontsize=10)
    axes[1, 1].grid(True, linestyle='--', alpha=0.3)

    plt.suptitle('Generational Evolution Analysis (Gen I - Gen IX)', fontsize=15, fontweight='bold', y=1.02)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, stat_cols: List[str]):
    """
    Annotated correlation heatmap for numerical attributes.
    """
    set_custom_theme()
    corr = df[stat_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.7,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold', pad=12)
    return fig


def plot_radar_comparison(df: pd.DataFrame, pkmn_names: List[str]):
    """
    Multi-Pokémon interactive stat radar chart comparing up to 3 Pokémon.
    """
    set_custom_theme()
    categories = ['HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']
    stat_keys = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    colors = ['#FF4B4B', '#1C92D2', '#00B09B', '#F7B731', '#A55EEA']

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    plt.xticks(angles[:-1], categories, size=11, fontweight='bold', color='#E6EDF3')
    ax.set_rlabel_position(0)
    plt.yticks([40, 80, 120, 160, 200], ["40", "80", "120", "160", "200"], color="#8B949E", size=8)
    plt.ylim(0, 210)

    for idx, name in enumerate(pkmn_names):
        pkmn_data = df[df['name'].str.lower() == name.lower()]
        if pkmn_data.empty:
            continue
        values = pkmn_data[stat_keys].values[0].tolist()
        values += values[:1]
        
        color = colors[idx % len(colors)]
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=name.capitalize(), color=color)
        ax.fill(angles, values, color=color, alpha=0.25)

    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=10, facecolor='#161B22', edgecolor='#30363D')
    ax.set_title('Base Stat Radar Comparison', fontsize=13, fontweight='bold', pad=15)
    return fig


def plot_top_stat_rankings(df: pd.DataFrame, stat_col: str = 'base_stat_total', top_n: int = 15):
    """
    Horizontal bar chart for top N Pokémon in a given stat.
    """
    set_custom_theme()
    top_df = df.nlargest(top_n, stat_col).sort_values(stat_col, ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_df['name'].str.capitalize(), top_df[stat_col], color='#1F8A70', edgecolor='#00E676', alpha=0.85)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{int(width)}',
                va='center', ha='left', fontsize=9, fontweight='bold', color='#E6EDF3')

    ax.set_title(f'Top {top_n} Pokémon by {stat_col.replace("_", " ").title()}', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel(stat_col.replace('_', ' ').title(), fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3, axis='x')
    return fig
