"""
Scikit-Learn Machine Learning & Clustering Module for PokéStats.
Implements Legendary Classification, Stat Tier Prediction, Capture Rate Regression, PCA, and K-Means Clustering.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from typing import Dict, Any, Tuple, List


def get_default_features():
    """
    Standard feature set for predictive modeling.
    """
    return ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed', 
            'height_m', 'weight_kg', 'capture_rate', 'base_experience', 'hatch_counter']


def train_legendary_classifiers(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train and benchmark 4 classification algorithms to predict Legendary status.
    """
    features = get_default_features()
    X = df[features].copy()
    y = df['is_legendary'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }

    results = {}
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
        X_te = X_test_scaled if name == 'Logistic Regression' else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

        cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='f1')
        
        fpr, tpr, _ = roc_curve(y_test, y_proba) if y_proba is not None else (None, None, None)
        roc_auc = auc(fpr, tpr) if fpr is not None else 0.0

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            'model': model,
            'scaler': scaler if name == 'Logistic Regression' else None,
            'cv_f1_mean': round(np.mean(cv_scores), 4),
            'accuracy': round(report['accuracy'], 4),
            'precision': round(report['1']['precision'], 4),
            'recall': round(report['1']['recall'], 4),
            'f1_score': round(report['1']['f1-score'], 4),
            'roc_auc': round(roc_auc, 4),
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr,
            'feature_importances': getattr(model, 'feature_importances_', None)
        }

        if report['1']['f1-score'] > best_f1:
            best_f1 = report['1']['f1-score']
            best_model_name = name

    return {
        'results': results,
        'best_model_name': best_model_name,
        'features': features,
        'scaler': scaler,
        'X_test': X_test,
        'y_test': y_test
    }


def train_capture_rate_regressors(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train regression models to predict Pokémon Capture Rate based on stats and physical specs.
    """
    features = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed', 
                'base_stat_total', 'height_m', 'weight_kg', 'base_experience', 'is_legendary']
    
    X = df[features].copy()
    y = df['capture_rate']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    regressors = {
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42),
        'Ridge Regression': Ridge(alpha=1.0)
    }

    results = {}
    for name, model in regressors.items():
        X_tr = X_train_scaled if name == 'Ridge Regression' else X_train
        X_te = X_test_scaled if name == 'Ridge Regression' else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {
            'model': model,
            'rmse': round(rmse, 3),
            'mae': round(mae, 3),
            'r2': round(r2, 4),
            'y_test': y_test,
            'y_pred': y_pred
        }

    return {
        'results': results,
        'features': features,
        'scaler': scaler
    }


def perform_pca_clustering(df: pd.DataFrame, n_clusters: int = 5) -> Dict[str, Any]:
    """
    Perform Principal Component Analysis (PCA) and K-Means Clustering on the 6 Base Stats.
    """
    stat_cols = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
    X = df[stat_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA 2D & 3D
    pca = PCA(n_components=3, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    # Add PCA and cluster columns to DataFrame copy
    df_clustered = df.copy()
    df_clustered['PCA_1'] = pca_coords[:, 0]
    df_clustered['PCA_2'] = pca_coords[:, 1]
    df_clustered['PCA_3'] = pca_coords[:, 2]
    df_clustered['Cluster'] = cluster_labels

    # Cluster Archetype Definitions
    cluster_centers = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=stat_cols
    )
    
    # Characterize archetypes based on maximum relative stat
    archetype_names = {}
    for cluster_id, row in cluster_centers.iterrows():
        top_stat = row.idxmax()
        if top_stat == 'hp' or top_stat == 'defense':
            archetype_names[cluster_id] = f"Cluster {cluster_id}: Defensive Tank"
        elif top_stat == 'speed' or top_stat == 'attack':
            archetype_names[cluster_id] = f"Cluster {cluster_id}: Fast Sweeper / Attacker"
        elif top_stat == 'sp_attack':
            archetype_names[cluster_id] = f"Cluster {cluster_id}: Special Nuke"
        elif top_stat == 'sp_defense':
            archetype_names[cluster_id] = f"Cluster {cluster_id}: Special Wall"
        else:
            archetype_names[cluster_id] = f"Cluster {cluster_id}: Balanced All-Rounder"

    df_clustered['Cluster_Name'] = df_clustered['Cluster'].map(archetype_names)

    return {
        'df_clustered': df_clustered,
        'pca': pca,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'total_explained_var': np.sum(pca.explained_variance_ratio_),
        'kmeans': kmeans,
        'scaler': scaler,
        'cluster_centers': cluster_centers,
        'archetype_names': archetype_names
    }


def predict_custom_pokemon(
    models_dict: Dict[str, Any],
    stats_dict: Dict[str, float]
) -> Dict[str, Any]:
    """
    Given user custom Pokémon input stats, predict Legendary probability, capture rate, and cluster archetype.
    """
    stats_dict = stats_dict.copy()
    if 'base_stat_total' not in stats_dict:
        stats_dict['base_stat_total'] = sum(
            stats_dict.get(s, 0) for s in ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
        )

    features = get_default_features()
    input_df = pd.DataFrame([stats_dict])[features]

    # Legendary Prediction
    rf_legendary_model = models_dict['legendary']['results']['Random Forest']['model']
    legendary_proba = rf_legendary_model.predict_proba(input_df)[0, 1]
    is_legendary_pred = legendary_proba >= 0.5

    # Capture Rate Prediction
    reg_features = models_dict['capture']['features']
    reg_input = stats_dict.copy()
    reg_input['is_legendary'] = 1 if is_legendary_pred else 0
    reg_input_df = pd.DataFrame([reg_input])[reg_features]
    
    rf_reg_model = models_dict['capture']['results']['Random Forest Regressor']['model']
    predicted_capture_rate = float(rf_reg_model.predict(reg_input_df)[0])
    predicted_capture_rate = max(3, min(255, round(predicted_capture_rate)))

    # Cluster Archetype Prediction
    stat_cols = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
    pca_info = models_dict['pca']
    scaler = pca_info['scaler']
    kmeans = pca_info['kmeans']
    
    stat_input = pd.DataFrame([stats_dict])[stat_cols]
    stat_scaled = scaler.transform(stat_input)
    cluster_id = kmeans.predict(stat_scaled)[0]
    archetype_name = pca_info['archetype_names'].get(cluster_id, f"Cluster {cluster_id}")

    return {
        'legendary_probability': round(legendary_proba * 100, 2),
        'is_legendary_predicted': is_legendary_pred,
        'predicted_capture_rate': predicted_capture_rate,
        'cluster_id': cluster_id,
        'archetype_name': archetype_name
    }
