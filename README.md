# Wine Quality Data Analysis & Exploration

This project provides an end-to-end exploratory data analysis (EDA), statistical evaluation, and feature engineering pipeline utilizing the UCI Wine Quality (Red Wine) dataset.

## Project Overview
- **Dataset Source:** UCI Wine Quality Dataset (Red Wine Subset)
- **Number of Samples:** 1599
- **Number of Original Features:** 12

## Summary of Key Metrics (Target Variable: Quality Score)
- **Mean Quality:** 5.64
- **Median Quality:** 6.00
- **Standard Deviation:** 0.81

## Visualizations
Below is the generated analysis dashboard showing quality distribution, acidity relationships, boxplots, and correlation heatmaps:

![Wine Quality Analysis Dashboard](wine_quality_analysis.png)

## Key Insights & Feature Engineering
We created and standardized three new physicochemical ratios:
1. **Acid Ratio**: Ratio of fixed acidity to volatile acidity (taste structure descriptor).
2. **Total Sulfur Ratio**: Ratio of free sulfur dioxide to total sulfur dioxide.
3. **Sweetness Factor**: Interaction metric of residual sugar and density.

All engineered fields alongside alcohol level are normalized using `StandardScaler` to prepare for downstream machine learning modeling.

## Setup and Installation
To run this project locally, clone this repository and install the dependencies:
```bash
pip install -r requirements.txt
```
