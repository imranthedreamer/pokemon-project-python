# ⚡ PokéStats Analytics & ML Studio (Gen I - IX)

An end-to-end Data Science and Machine Learning web application analyzing the comprehensive **2025 Pokémon Dataset** (`pokemon_complete_2025.csv`, 1,025 entries × 43 attributes).

Built with **NumPy**, **Pandas**, **Matplotlib**, **Seaborn**, **Scikit-Learn**, **SciPy**, and **Streamlit**.

---

## 📌 Project Overview

This project provides a complete analytics dashboard, statistical hypothesis testing suite, predictive machine learning studio, and interactive battle simulator for all 1,025 Pokémon spanning Generations I through IX.

### Key Capabilities:
1. **Interactive Dashboard**: Metric cards, column filtering, dataset search, profile cards, and CSV export.
2. **Exploratory Data Analysis (EDA)**: Seaborn KDE distribution plots, dual-type co-occurrence heatmaps, generational stat drift line plots, and multi-Pokémon radar comparison charts.
3. **SciPy Hypothesis Lab**:
   - **One-Way ANOVA & Kruskal-Wallis**: Testing generational stat variance ($p < 0.001$).
   - **Independent T-Test & Mann-Whitney U**: Legendary vs Non-Legendary battle capability comparison.
   - **Chi-Square Test of Independence**: Primary Type distribution across Generations.
   - **Normality Tests**: Shapiro-Wilk & D'Agostino K-squared normality checks.
4. **Scikit-Learn Machine Learning Studio**:
   - **Legendary Status Classifier**: Comparing Random Forest, Gradient Boosting, Extra Trees, and Logistic Regression with ROC-AUC, F1-scores, and Feature Importances.
   - **Capture Rate Regressors**: Random Forest Regressor, Gradient Boosting, and Ridge Regression.
   - **Unsupervised PCA & K-Means Clustering**: 2D/3D stat space mapping and archetype clustering (*Defensive Tank*, *Fast Sweeper*, *Special Nuke*, *Glass Cannon*, *Balanced All-Rounder*).
   - **Real-Time Prediction Sandbox**: Custom input sliders predicting Legendary probability, capture rate, and archetype.
5. **Interactive Battle Simulator**: Turn-based damage calculations using elemental type multipliers, critical hit checks, speed initiative, and battle log rendering.

---

## 🛠️ Technology Stack

| Domain | Library / Tool |
| :--- | :--- |
| **Data Manipulation** | `pandas`, `numpy` |
| **Data Visualization** | `matplotlib`, `seaborn` |
| **Statistical Analysis** | `scipy.stats` |
| **Machine Learning** | `scikit-learn` |
| **Web Frontend** | `streamlit` |

---

## 🚀 Installation & Running Locally

1. **Ensure Python 3.9+ is installed**.
2. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Streamlit Web Application**:
   ```bash
   streamlit run app.py
   ```
4. Open your browser at `http://localhost:8501` to interact with the application!

---

## 📂 Project File Structure

```
c:\Users\HP\Desktop\data science\
├── pokemon_complete_2025.csv       # Primary Dataset (1,025 rows, 43 columns)
├── app.py                          # Main Streamlit Multi-Tab Web App
├── requirements.txt                # Python Dependencies
├── readme.md                       # Documentation & Project Guide
└── src/
    ├── __init__.py                 # Package Initializer
    ├── data_processing.py          # Cleaning, Feature Engineering & Caching
    ├── eda.py                      # Matplotlib & Seaborn Visualizations
    ├── stats_analysis.py           # SciPy Hypothesis Testing Suite
    ├── ml_models.py                # Scikit-Learn Classifiers, Regressors, PCA & K-Means
    └── utils.py                    # Glass CSS, Type Colors, & Battle Simulator
```
