# -*- coding: utf-8 -*-
"""
Wine Quality Exploration Pipeline (MTAI-PE1-20)
Author: M.Tech CSE (AI) Student
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

def run_pipeline():
    # 1. Loading data
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    print("Downloading dataset...")
    df = pd.read_csv(url, sep=';')
    print(f"Loaded dataset with shape: {df.shape}")

    # 2. Basic Cleaning
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dataset shape after removing duplicates: {df.shape}")

    # 3. Target Statistics
    quality_arr = df['quality'].to_numpy()
    print("--- NumPy Metrics ---")
    print(f"Mean Quality: {np.mean(quality_arr):.2f}")
    print(f"Median Quality: {np.median(quality_arr):.2f}")
    print(f"Std Dev: {np.std(quality_arr):.2f}")

    # 4. Feature Engineering
    df['acid_ratio'] = df['fixed acidity'] / df['volatile acidity']
    df['total_sulfur_ratio'] = df['free sulfur dioxide'] / df['total sulfur dioxide']
    df['sweetness_factor'] = df['residual sugar'] * df['density']

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[['acid_ratio', 'total_sulfur_ratio', 'sweetness_factor', 'alcohol']])
    cols = ['scaled_acid_ratio', 'scaled_sulfur_ratio', 'scaled_sweetness', 'scaled_alcohol']
    df[cols] = scaled
    print("Feature Engineering and Scaling completed successfully.")

    # 5. Saving plots
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    sns.histplot(df['quality'], bins=6, kde=True, ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('Histogram of Wine Quality')
    alc_quality = df.groupby('quality')['alcohol'].mean().reset_index()
    sns.barplot(data=alc_quality, x='quality', y='alcohol', ax=axes[0, 1], palette='muted', hue='quality', legend=False)
    axes[0, 1].set_title('Mean Alcohol Level by Quality Score')
    df['alcohol_rounded'] = df['alcohol'].round()
    ph_alc = df.groupby('alcohol_rounded')['pH'].median().reset_index()
    sns.lineplot(data=ph_alc, x='alcohol_rounded', y='pH', ax=axes[1, 0], color='coral', marker='o')
    axes[1, 0].set_title('Median pH vs Rounded Alcohol Content')
    sns.scatterplot(data=df, x='volatile acidity', y='citric acid', alpha=0.6, ax=axes[1, 1], color='purple')
    axes[1, 1].set_title('Scatter Plot: Volatile Acidity vs Citric Acid')
    sns.boxplot(x=df['fixed acidity'], ax=axes[2, 0], color='lightgreen')
    axes[2, 0].set_title('Box Plot of Fixed Acidity')
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f', ax=axes[2, 1])
    axes[2, 1].set_title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('wine_quality_analysis.png', dpi=150)
    print("Saved wine_quality_analysis.png visualization dashboard.")

if __name__ == '__main__':
    run_pipeline()
"""
