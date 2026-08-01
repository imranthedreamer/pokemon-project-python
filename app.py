"""
PokéStats Analytics & Machine Learning Studio (Gen I - IX)
Primary Streamlit Web Application Entrypoint.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import custom modules from src package
from src.data_processing import load_raw_data, preprocess_data, get_feature_lists
from src.eda import (
    plot_stat_distributions, plot_type_matrix, plot_generation_trends,
    plot_correlation_heatmap, plot_radar_comparison, plot_top_stat_rankings
)
from src.stats_analysis import (
    run_anova_gen_bst, run_t_test_legendary, run_t_test_dual_type,
    run_chi_square_type_gen, run_normality_tests, compute_spearman_pvalues
)
from src.ml_models import (
    train_legendary_classifiers, train_capture_rate_regressors,
    perform_pca_clustering, predict_custom_pokemon
)
from src.utils import (
    apply_custom_css, render_metric_card, render_pokemon_card,
    render_type_badge, simulate_battle
)

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="PokéStats Analytics & ML Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Custom Styling
apply_custom_css()


@st.cache_data
def get_processed_dataset():
    """Load and preprocess dataset once with caching."""
    raw_df = load_raw_data("pokemon_complete_2025.csv")
    df = preprocess_data(raw_df)
    return df


@st.cache_resource
def get_trained_ml_models(_df):
    """Train and cache ML models once."""
    legendary_results = train_legendary_classifiers(_df)
    capture_results = train_capture_rate_regressors(_df)
    pca_results = perform_pca_clustering(_df, n_clusters=5)
    
    return {
        'legendary': legendary_results,
        'capture': capture_results,
        'pca': pca_results
    }


def main():
    # Load dataset & ML models
    df = get_processed_dataset()
    models_dict = get_trained_ml_models(df)
    feature_groups = get_feature_lists()

    # Header Banner
    st.markdown("""
    <div class="main-header">
        <div class="main-title">⚡ PokéStats Analytics & ML Studio</div>
        <div class="main-subtitle">
            Comprehensive Data Science exploration of 1,025 Pokémon across Generations I to IX. Powered by NumPy, Pandas, Matplotlib, Seaborn, Scikit-Learn, SciPy, & Streamlit.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Filter Controls
    st.sidebar.markdown("### 🎛️ Dataset Filters")
    
    gen_filter = st.sidebar.multiselect(
        "Generations",
        options=sorted(df['generation'].unique()),
        default=sorted(df['generation'].unique())
    )
    
    type_filter = st.sidebar.multiselect(
        "Primary Type (Type 1)",
        options=sorted(df['type_1'].unique()),
        default=sorted(df['type_1'].unique())
    )
    
    legendary_filter = st.sidebar.selectbox(
        "Legendary Status",
        options=["All", "Legendary Only", "Non-Legendary Only"]
    )
    
    # Filter dataset
    filtered_df = df[
        (df['generation'].isin(gen_filter)) &
        (df['type_1'].isin(type_filter))
    ]
    if legendary_filter == "Legendary Only":
        filtered_df = filtered_df[filtered_df['is_legendary'] == True]
    elif legendary_filter == "Non-Legendary Only":
        filtered_df = filtered_df[filtered_df['is_legendary'] == False]

    st.sidebar.markdown("---")
    st.sidebar.info(f"Showing **{len(filtered_df)}** of **{len(df)}** Pokémon")

    # Main Navigation Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Dashboard Overview",
        "🎨 Visual Analytics (EDA)",
        "🧪 SciPy Hypothesis Lab",
        "🤖 Machine Learning Studio",
        "⚔️ Battle Arena & Creator"
    ])

    # ==========================================
    # TAB 1: DASHBOARD OVERVIEW
    # ==========================================
    with tab1:
        st.markdown("### 📈 Executive Metrics Dashboard")
        
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Total Pokémon", f"{len(filtered_df):,}", f"{len(filtered_df)/len(df)*100:.1f}% of full dataset", icon="📊")
        with c2:
            avg_bst = filtered_df['base_stat_total'].mean() if not filtered_df.empty else 0
            render_metric_card("Mean Base Stat Total", f"{avg_bst:.1f}", "Max: 720 | Min: 175", icon="⚡")
        with c3:
            leg_count = filtered_df['is_legendary'].sum()
            render_metric_card("Legendary Count", f"{leg_count}", f"{(leg_count/max(1, len(filtered_df))*100):.1f}% of selection", icon="🏆")
        with c4:
            top_type = filtered_df['type_1'].mode()[0].capitalize() if not filtered_df.empty else "N/A"
            render_metric_card("Dominant Primary Type", f"{top_type}", "Most frequent type", icon="🔥")

        st.markdown("<br>", unsafe_allow_html=True)
        # Quick Stat Champions Highlights Banner
        if not filtered_df.empty:
            fastest_row = filtered_df.loc[filtered_df['speed'].idxmax()]
            strongest_row = filtered_df.loc[filtered_df['attack'].idxmax()]
            tankiest_row = filtered_df.loc[filtered_df['defense'].idxmax()]
            highest_bst_row = filtered_df.loc[filtered_df['base_stat_total'].idxmax()]

            sh1, sh2, sh3, sh4 = st.columns(4)
            with sh1:
                st.markdown(f"<div style='background: rgba(22, 27, 40, 0.6); padding: 12px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08); text-align: center;'><div style='font-size: 0.75rem; color: #8B949E; text-transform: uppercase;'>⚡ Speed Champion</div><div style='font-weight: 800; color: #38EF7D; font-size: 1.05rem;'>{fastest_row['name'].capitalize()} ({int(fastest_row['speed'])})</div></div>", unsafe_allow_html=True)
            with sh2:
                st.markdown(f"<div style='background: rgba(22, 27, 40, 0.6); padding: 12px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08); text-align: center;'><div style='font-size: 0.75rem; color: #8B949E; text-transform: uppercase;'>⚔️ Attack Champion</div><div style='font-weight: 800; color: #FF4E50; font-size: 1.05rem;'>{strongest_row['name'].capitalize()} ({int(strongest_row['attack'])})</div></div>", unsafe_allow_html=True)
            with sh3:
                st.markdown(f"<div style='background: rgba(22, 27, 40, 0.6); padding: 12px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08); text-align: center;'><div style='font-size: 0.75rem; color: #8B949E; text-transform: uppercase;'>🛡️ Defense Champion</div><div style='font-weight: 800; color: #00F2FE; font-size: 1.05rem;'>{tankiest_row['name'].capitalize()} ({int(tankiest_row['defense'])})</div></div>", unsafe_allow_html=True)
            with sh4:
                st.markdown(f"<div style='background: rgba(22, 27, 40, 0.6); padding: 12px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08); text-align: center;'><div style='font-size: 0.75rem; color: #8B949E; text-transform: uppercase;'>👑 Highest BST</div><div style='font-weight: 800; color: #F9D423; font-size: 1.05rem;'>{highest_bst_row['name'].capitalize()} ({int(highest_bst_row['base_stat_total'])})</div></div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🔍 Pokémon Lookup & Interactive Card Explorer")
        
        col_select, col_card = st.columns([1, 1])
        with col_select:
            pkmn_names_list = sorted(df['name'].str.capitalize().unique())
            
            # Session state for pokemon selection
            if 'inspected_pkmn' not in st.session_state or st.session_state.inspected_pkmn not in pkmn_names_list:
                st.session_state.inspected_pkmn = "Charizard" if "Charizard" in pkmn_names_list else pkmn_names_list[0]

            btn_col1, btn_col2 = st.columns([3, 2])
            with btn_col1:
                search_query = st.selectbox(
                    "Select or Search Pokémon:",
                    options=pkmn_names_list,
                    index=pkmn_names_list.index(st.session_state.inspected_pkmn) if st.session_state.inspected_pkmn in pkmn_names_list else 0
                )
                st.session_state.inspected_pkmn = search_query
            with btn_col2:
                st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
                if st.button("🎲 Random Pokémon", use_container_width=True):
                    st.session_state.inspected_pkmn = df['name'].sample(1).values[0].capitalize()
                    st.rerun()

            selected_pkmn = df[df['name'].str.lower() == st.session_state.inspected_pkmn.lower()].iloc[0]

            # Detailed Attributes & Stat Variance Box
            st.markdown("#### 📊 Attribute & Stat Comparison Breakdown")
            
            ab1 = selected_pkmn.get('ability_1', 'N/A')
            ab2 = selected_pkmn.get('ability_2', 'None')
            h_ab = selected_pkmn.get('hidden_ability', 'None')
            
            abilities_str = f"**Primary:** {ab1}"
            if str(ab2).lower() != 'none':
                abilities_str += f" | **Secondary:** {ab2}"
            if str(h_ab).lower() != 'none':
                abilities_str += f" | **Hidden:** {h_ab}"

            cps = selected_pkmn.get('combat_power_score', 0)

            cap_html = (
                f'<div style="background: rgba(22, 27, 40, 0.65); padding: 18px; border-radius: 18px; border: 1px solid rgba(255, 255, 255, 0.08); margin-bottom: 15px;">'
                f'<div style="font-size: 0.85rem; color: #8B949E; text-transform: uppercase; font-weight: 700; margin-bottom: 8px;">Capabilities & Abilities</div>'
                f'<div style="font-size: 0.92rem; color: #E6EDF3; margin-bottom: 12px;">{abilities_str}</div>'
                f'<div style="display: flex; gap: 15px; font-size: 0.85rem; color: #A3B3C2;">'
                f'<div><strong>Catch Rate:</strong> {selected_pkmn.get("capture_rate", "N/A")}</div>'
                f'<div><strong>Base Exp:</strong> {selected_pkmn.get("base_experience", "N/A")}</div>'
                f'<div><strong>Combat Power Score:</strong> <span style="color: #F9D423; font-weight: 800;">{cps:.1f}</span></div>'
                f'</div></div>'
            )
            st.markdown(cap_html, unsafe_allow_html=True)

            # Stat Delta vs Dataset Average Table
            stats_keys = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
            stats_labels = ['HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']
            
            delta_data = []
            for label, k in zip(stats_labels, stats_keys):
                val = float(selected_pkmn[k])
                avg_val = float(df[k].mean())
                diff = val - avg_val
                sign = "+" if diff >= 0 else ""
                delta_data.append({
                    'Stat Metric': label,
                    'Value': int(val),
                    'Dataset Avg': f"{avg_val:.1f}",
                    'Variance vs Avg': f"{sign}{diff:.1f}"
                })
            
            st.dataframe(pd.DataFrame(delta_data), use_container_width=True, hide_index=True)
            
        with col_card:
            render_pokemon_card(selected_pkmn)

        st.markdown("---")
        st.markdown("### 📋 Interactive Filtered Data Explorer")
        display_cols = st.multiselect(
            "Select columns to display:",
            options=df.columns.tolist(),
            default=['pokedex_id', 'name', 'generation', 'type_1', 'type_2', 'base_stat_total', 'hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed', 'is_legendary', 'stat_tier']
        )
        st.dataframe(filtered_df[display_cols], use_container_width=True, height=350)
        
        csv_bytes = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered CSV Dataset",
            data=csv_bytes,
            file_name="filtered_pokemon_2025.csv",
            mime="text/csv"
        )

    # ==========================================
    # TAB 2: VISUAL ANALYTICS (EDA)
    # ==========================================
    with tab2:
        st.markdown("### 🎨 Exploratory Data Analysis & Visualizations")
        
        st.markdown("#### 1. Stat Distribution Explorer (KDE & Boxplots)")
        col_stat, col_hue = st.columns(2)
        with col_stat:
            selected_stat_col = st.selectbox(
                "Choose Stat Metric:",
                options=['base_stat_total', 'hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed', 'weight_kg', 'height_m', 'base_experience', 'capture_rate']
            )
        with col_hue:
            selected_hue = st.selectbox(
                "Group By Dimension:",
                options=['generation', 'stat_tier', 'num_types', 'is_legendary']
            )

        fig_dist = plot_stat_distributions(filtered_df, selected_stat_col, selected_hue)
        st.pyplot(fig_dist)

        st.markdown("---")
        col_left_eda, col_right_eda = st.columns(2)
        
        with col_left_eda:
            st.markdown("#### 2. Dual-Type Co-Occurrence Matrix")
            fig_matrix = plot_type_matrix(filtered_df)
            st.pyplot(fig_matrix)

        with col_right_eda:
            st.markdown("#### 3. Top Pokémon Rankings")
            rank_stat = st.selectbox("Ranking Metric:", options=['base_stat_total', 'attack', 'sp_attack', 'speed', 'hp', 'defense', 'weight_kg'])
            top_n = st.slider("Top N Pokémon:", min_value=5, max_value=25, value=12)
            fig_rank = plot_top_stat_rankings(filtered_df, rank_stat, top_n)
            st.pyplot(fig_rank)

        st.markdown("---")
        st.markdown("#### 4. Generational Evolution Analysis (Gen I - IX)")
        fig_gen = plot_generation_trends(df)
        st.pyplot(fig_gen)

        st.markdown("---")
        st.markdown("#### 5. Multi-Pokémon Radar Comparison")
        pkmn_compare_list = st.multiselect(
            "Select 2 or 3 Pokémon to compare on radar chart:",
            options=sorted(df['name'].str.capitalize().unique()),
            default=['Charizard', 'Blastoise', 'Venusaur']
        )
        if len(pkmn_compare_list) >= 1:
            fig_radar = plot_radar_comparison(df, pkmn_compare_list)
            st.pyplot(fig_radar)
        else:
            st.warning("Please select at least one Pokémon to render radar chart.")

        st.markdown("---")
        st.markdown("#### 6. Feature Correlation Heatmap")
        corr_features = st.multiselect(
            "Select features for correlation matrix:",
            options=feature_groups['base_stats'] + feature_groups['physical_specs'] + feature_groups['game_mechanics'],
            default=feature_groups['base_stats'] + ['weight_kg', 'height_m', 'base_experience', 'capture_rate']
        )
        if len(corr_features) >= 2:
            fig_corr = plot_correlation_heatmap(filtered_df, corr_features)
            st.pyplot(fig_corr)

    # ==========================================
    # TAB 3: SCIPY STATISTICAL HYPOTHESIS LAB
    # ==========================================
    with tab3:
        st.markdown("### 🧪 SciPy Statistical Inference & Hypothesis Testing Lab")
        st.write("Rigorous statistical testing using `scipy.stats` to test underlying assumptions and data patterns.")

        # Test 1: ANOVA
        st.markdown("#### 1. Generational Base Stat Total ANOVA Test")
        anova_res = run_anova_gen_bst(df)
        
        c_a1, c_a2, c_a3 = st.columns(3)
        with c_a1:
            st.metric("One-Way ANOVA F-Stat", f"{anova_res['f_statistic']:.4f}")
        with c_a2:
            st.metric("ANOVA p-value", f"{anova_res['f_pvalue']:.2e}")
        with c_a3:
            st.metric("Kruskal-Wallis p-value", f"{anova_res['kruskal_pvalue']:.2e}")

        if anova_res['significant_at_05']:
            st.success("✅ **Result: Statistically Significant (p < 0.05)**. Reject Null Hypothesis. Base Stat Totals vary significantly across Generations!")
        else:
            st.info("ℹ️ Fail to reject Null Hypothesis.")

        st.markdown("##### Generational Stat Summary")
        st.dataframe(anova_res['group_summary'], use_container_width=True)

        st.markdown("---")
        # Test 2: T-Test Legendary
        st.markdown("#### 2. Legendary vs Non-Legendary Two-Sample T-Test & Mann-Whitney U")
        t_leg_res = run_t_test_legendary(df, stat_col='base_stat_total')
        
        c_l1, c_l2, c_l3 = st.columns(3)
        with c_l1:
            st.metric("Legendary Mean BST", f"{t_leg_res['legendary_mean']:.1f}")
        with c_l2:
            st.metric("Non-Legendary Mean BST", f"{t_leg_res['non_legendary_mean']:.1f}")
        with c_l3:
            st.metric("Mean Difference", f"+{t_leg_res['mean_difference']:.1f}")

        st.write(f"• **T-Statistic**: `{t_leg_res['t_statistic']:.4f}` | **p-value**: `{t_leg_res['t_pvalue']:.2e}`")
        st.write(f"• **Mann-Whitney U**: `{t_leg_res['mann_whitney_u']:.1f}` | **p-value**: `{t_leg_res['mann_whitney_pvalue']:.2e}`")
        
        if t_leg_res['significant_at_05']:
            st.success("✅ **Result: Highly Statistically Significant (p < 0.001)**. Legendary Pokémon possess significantly higher Base Stat Totals!")

        st.markdown("---")
        # Test 3: Chi-Square Test
        st.markdown("#### 3. Primary Type vs Generation Chi-Square Independence Test")
        chi_res = run_chi_square_type_gen(df)
        
        st.write(f"• **Chi-Square Statistic (χ²)**: `{chi_res['chi2_statistic']:.4f}`")
        st.write(f"• **Degrees of Freedom (dof)**: `{chi_res['degrees_of_freedom']}`")
        st.write(f"• **p-value**: `{chi_res['p_value']:.4e}`")
        if chi_res['significant_at_05']:
            st.success("✅ **Result: Primary Type distribution is dependent on Generation** (p < 0.05).")

        st.markdown("---")
        # Test 4: Normality Tests
        st.markdown("#### 4. Stat Normality Tests (Shapiro-Wilk & D'Agostino K2)")
        normality_df = run_normality_tests(df, feature_groups['base_stats'] + ['base_stat_total', 'weight_kg'])
        st.dataframe(normality_df, use_container_width=True)

    # ==========================================
    # TAB 4: MACHINE LEARNING STUDIO
    # ==========================================
    with tab4:
        st.markdown("### 🤖 Machine Learning Studio & Predictive Modeling")
        
        st.markdown("#### 1. Legendary Status Classification Models")
        leg_ml = models_dict['legendary']
        
        # Benchmarking Table
        model_metrics = []
        for name, res in leg_ml['results'].items():
            model_metrics.append({
                'Algorithm': name,
                'Accuracy': res['accuracy'],
                'Precision': res['precision'],
                'Recall': res['recall'],
                'F1-Score': res['f1_score'],
                'ROC-AUC': res['roc_auc'],
                'CV 5-Fold F1': res['cv_f1_mean']
            })
        st.dataframe(pd.DataFrame(model_metrics), use_container_width=True, hide_index=True)

        # Best Model Feature Importance Plot
        best_name = leg_ml['best_model_name']
        best_res = leg_ml['results'][best_name]
        st.success(f"🏆 Best Performing Classifier: **{best_name}** (F1-Score: {best_res['f1_score']})")

        if best_res['feature_importances'] is not None:
            st.markdown(f"##### Feature Importances ({best_name})")
            fi_df = pd.DataFrame({
                'Feature': leg_ml['features'],
                'Importance': best_res['feature_importances']
            }).sort_values('Importance', ascending=True)

            fig_fi, ax_fi = plt.subplots(figsize=(9, 4.5))
            ax_fi.barh(fi_df['Feature'], fi_df['Importance'], color='#38EF7D', edgecolor='#11998E')
            ax_fi.set_title(f'Feature Importance Breakdown ({best_name})', fontsize=12, fontweight='bold')
            st.pyplot(fig_fi)

        st.markdown("---")
        st.markdown("#### 2. Capture Rate Regressors")
        cap_ml = models_dict['capture']
        reg_metrics = []
        for name, res in cap_ml['results'].items():
            reg_metrics.append({
                'Regressor Model': name,
                'RMSE (Lower is Better)': res['rmse'],
                'MAE': res['mae'],
                'R² Score (Closer to 1.0 is Better)': res['r2']
            })
        st.dataframe(pd.DataFrame(reg_metrics), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 3. PCA & K-Means Unsupervised Clustering")
        pca_ml = models_dict['pca']
        st.write(f"• **PCA Explained Variance Ratio (First 2 Components)**: `{pca_ml['explained_variance_ratio'][0]:.2%}` + `{pca_ml['explained_variance_ratio'][1]:.2%}` = **`{pca_ml['explained_variance_ratio'][0] + pca_ml['explained_variance_ratio'][1]:.2%}`**")
        
        clustered_df = pca_ml['df_clustered']
        
        fig_pca, ax_pca = plt.subplots(figsize=(10, 6))
        sns.scatterplot(
            data=clustered_df,
            x='PCA_1',
            y='PCA_2',
            hue='Cluster_Name',
            palette='Set2',
            style='is_legendary',
            alpha=0.85,
            s=70,
            ax=ax_pca
        )
        ax_pca.set_title('Pokémon Stat Space 2D PCA & K-Means Archetype Clusters', fontsize=13, fontweight='bold')
        st.pyplot(fig_pca)

        st.markdown("---")
        st.markdown("#### 🧪 Interactive Live Prediction Sandbox")
        st.write("Input custom stat values to predict Legendary Probability, Capture Rate, & Cluster Archetype in real-time!")

        c_s1, c_s2, c_s3 = st.columns(3)
        with c_s1:
            input_hp = st.slider("HP:", 1, 255, 75)
            input_attack = st.slider("Attack:", 5, 185, 90)
            input_defense = st.slider("Defense:", 5, 230, 80)
        with c_s2:
            input_sp_atk = st.slider("Special Attack:", 10, 175, 85)
            input_sp_def = st.slider("Special Defense:", 20, 230, 80)
            input_speed = st.slider("Speed:", 5, 200, 95)
        with c_s3:
            input_height = st.number_input("Height (m):", min_value=0.1, max_value=20.0, value=1.5, step=0.1)
            input_weight = st.number_input("Weight (kg):", min_value=0.1, max_value=999.0, value=45.0, step=1.0)
            input_base_exp = st.slider("Base Experience:", 36, 608, 175)
            input_hatch = st.slider("Hatch Counter:", 5, 120, 20)

        custom_stats = {
            'hp': input_hp,
            'attack': input_attack,
            'defense': input_defense,
            'sp_attack': input_sp_atk,
            'sp_defense': input_sp_def,
            'speed': input_speed,
            'height_m': input_height,
            'weight_kg': input_weight,
            'capture_rate': 45, # default
            'base_experience': input_base_exp,
            'hatch_counter': input_hatch,
            'num_types': 2,
            'base_stat_total': input_hp + input_attack + input_defense + input_sp_atk + input_sp_def + input_speed
        }

        preds = predict_custom_pokemon(models_dict, custom_stats)
        
        st.markdown("##### Prediction Outputs:")
        cp1, cp2, cp3 = st.columns(3)
        with cp1:
            st.metric("Legendary Probability", f"{preds['legendary_probability']}%")
            st.progress(preds['legendary_probability'] / 100.0)
        with cp2:
            st.metric("Predicted Capture Rate", f"{preds['predicted_capture_rate']} / 255")
        with cp3:
            st.metric("Cluster Archetype", f"{preds['archetype_name']}")

    # ==========================================
    # TAB 5: BATTLE ARENA & CREATOR
    # ==========================================
    with tab5:
        st.markdown("### ⚔️ Pokémon Battle Simulator Arena")
        st.write("Pick any two Pokémon from the dataset and simulate a statistical turn-based battle!")

        col_b1, col_vs, col_b2 = st.columns([10, 3, 10])
        with col_b1:
            st.markdown("<h4 style='color: #FF4E50; font-weight: 800;'>🔴 Combatant 1</h4>", unsafe_allow_html=True)
            pkmn1_name = st.selectbox(
                "Combatant 1 (Player 1):",
                options=sorted(df['name'].str.capitalize().unique()),
                index=sorted(df['name'].str.capitalize().unique()).index("Charizard") if "Charizard" in df['name'].str.capitalize().values else 0
            )
            p1_row = df[df['name'].str.lower() == pkmn1_name.lower()].iloc[0]
            render_pokemon_card(p1_row)

        with col_vs:
            st.markdown('<div class="vs-container"><div class="vs-badge">VS</div></div>', unsafe_allow_html=True)

        with col_b2:
            st.markdown("<h4 style='color: #00F2FE; font-weight: 800;'>🔵 Combatant 2</h4>", unsafe_allow_html=True)
            pkmn2_name = st.selectbox(
                "Combatant 2 (Player 2):",
                options=sorted(df['name'].str.capitalize().unique()),
                index=sorted(df['name'].str.capitalize().unique()).index("Blastoise") if "Blastoise" in df['name'].str.capitalize().values else 1
            )
            p2_row = df[df['name'].str.lower() == pkmn2_name.lower()].iloc[0]
            render_pokemon_card(p2_row)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔥 START SIMULATED BATTLE! 🔥", use_container_width=True):
            battle_res = simulate_battle(p1_row, p2_row)
            
            victor_html = (
                f'<div style="text-align: center; background: linear-gradient(135deg, rgba(56, 239, 125, 0.15), rgba(17, 153, 142, 0.25)); border: 1px solid #38EF7D; border-radius: 20px; padding: 20px; margin: 20px 0;">'
                f'<span style="font-size: 2.2rem; font-weight: 900; color: #FFFFFF;">🏆 BATTLE VICTOR: <span style="color: #38EF7D; text-transform: uppercase;">{battle_res["winner"]}</span></span>'
                f'<div style="font-size: 1rem; color: #8B949E; margin-top: 6px;">Concluded in <strong>{battle_res["turns"]}</strong> intense turns</div>'
                f'</div>'
            )
            st.markdown(victor_html, unsafe_allow_html=True)
            
            hp_col1, hp_col2 = st.columns(2)
            with hp_col1:
                hp1_pct = battle_res['final_hp1'] / max(1, battle_res['max_hp1'])
                st.markdown(f"**{p1_row['name'].capitalize()} HP**: `{battle_res['final_hp1']} / {battle_res['max_hp1']}`")
                st.progress(min(1.0, max(0.0, hp1_pct)))
            with hp_col2:
                hp2_pct = battle_res['final_hp2'] / max(1, battle_res['max_hp2'])
                st.markdown(f"**{p2_row['name'].capitalize()} HP**: `{battle_res['final_hp2']} / {battle_res['max_hp2']}`")
                st.progress(min(1.0, max(0.0, hp2_pct)))

            st.markdown("#### 📜 Turn-by-Turn Battle Log")
            for log_line in battle_res['battle_log']:
                if "ROUND" in log_line or "START" in log_line or "END" in log_line:
                    st.markdown(f"<div style='font-weight: 800; color: #F9D423; margin-top: 10px;'>{log_line}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div style='background: rgba(22, 27, 40, 0.6); padding: 8px 14px; border-radius: 10px; border-left: 3px solid #38EF7D; margin: 4px 0; font-size: 0.9rem;'>{log_line}</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
