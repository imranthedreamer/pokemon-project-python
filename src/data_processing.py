"""
Data Processing Module for PokéStats Analytics & ML Studio.
Handles loading, cleaning, feature engineering, and data transformations.
"""

import pandas as pd
import numpy as np
import os


def load_raw_data(file_path: str = "pokemon_complete_2025.csv") -> pd.DataFrame:
    """
    Load raw Pokémon dataset from CSV file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at path: {file_path}")
    df = pd.read_csv(file_path)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess raw dataset, handle missing values, and engineer domain features.
    """
    df = df.copy()

    # Fill missing categorical values cleanly
    df['type_2'] = df['type_2'].fillna('None')
    df['ability_2'] = df['ability_2'].fillna('None')
    df['hidden_ability'] = df['hidden_ability'].fillna('None')
    df['habitat'] = df['habitat'].fillna('Unknown')

    # Ensure correct data types
    boolean_cols = ['is_legendary', 'is_mythical', 'is_baby', 'is_dual_type']
    for col in boolean_cols:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    # Feature Engineering
    df['is_single_type'] = df['num_types'] == 1
    
    # Offense to defense & physical to special ratios
    df['phys_to_spec_atk_ratio'] = np.where(
        df['sp_attack'] > 0,
        df['attack'] / df['sp_attack'],
        df['attack']
    )
    
    # Stat Efficiency (Base Stat Total relative to Weight/Height)
    df['stat_per_kg'] = np.where(
        df['weight_kg'] > 0,
        df['base_stat_total'] / df['weight_kg'],
        df['base_stat_total']
    )
    
    # Combined Power Metric
    df['combat_power_score'] = (
        df['base_stat_total'] * 0.5 +
        df['offensive_total'] * 0.3 +
        df['speed'] * 0.2
    )

    # All primary and secondary types combined list for dropdowns
    primary_types = sorted(df['type_1'].dropna().unique().tolist())
    df.attrs['primary_types'] = primary_types
    df.attrs['generations'] = sorted(df['generation'].unique().tolist())
    df.attrs['stat_tiers'] = sorted(df['stat_tier'].unique().tolist())

    return df


def get_feature_lists():
    """
    Return predefined feature groups for stats, physical specs, and ML features.
    """
    base_stats = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
    derived_stats = ['physical_total', 'special_total', 'offensive_total', 'defensive_total', 'base_stat_total']
    physical_specs = ['height_m', 'weight_kg', 'bmi', 'attack_defense_ratio']
    game_mechanics = ['capture_rate', 'base_happiness', 'hatch_counter', 'base_experience']
    
    ml_features = base_stats + ['height_m', 'weight_kg', 'capture_rate', 'base_experience', 'hatch_counter', 'num_types']
    
    return {
        'base_stats': base_stats,
        'derived_stats': derived_stats,
        'physical_specs': physical_specs,
        'game_mechanics': game_mechanics,
        'ml_features': ml_features
    }
