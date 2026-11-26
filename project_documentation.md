# M.Tech CSE (AI) - Data Preparation and Analysis Report

**Subject Code:** MTAI-PE1-20  
**Academic Year:** 2026  
**Topic:** Practical Assignment - Comprehensive EDA and Feature Engineering Pipeline  

---

## 1. Project Objectives & Dataset Source
- **Dataset Source:** [UCI Machine Learning Repository - Red Wine Quality Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/)
- **Objectives:** Conduct end-to-end data preprocessing, identify target statistics using NumPy, compute correlation matrices via Pandas, detect anomalies and clean datasets, generate six descriptive visual artifacts, establish interactive charts utilizing Plotly, engineer three domain-specific variables, and save model inputs.

## 2. Methodology & Findings
### Step 2-4: NumPy and Pandas Preprocessing
- **Initial Dimensions:** 1,599 observations, 12 properties.
- **Cleaning Actions:** Checked and handled missing values (0 counts across all parameters). Drop-duplicated records to yield 1,359 unique physicochemical profiles to prevent statistical variance distortion.
- **Target Property Distribution:**
  - **Mean:** 5.64
  - **Median:** 6.00
  - **Standard Deviation:** 0.81

### Step 5-6: Exploratory Data Analysis & Visualizations
1. **Acidity Interconnections:** Negative correlation between `volatile acidity` and `citric acid` ($r = -0.55$) indicates that higher acetic acid concentrations generally correspond to lower levels of fresh citric attributes.
2. **Alcohol and Quality Linkage:** High-quality categories ($7$ and $8$) consistently showcase elevated average alcohol contents ($\ge 11.4\%$).
3. **Outliers Detection:** Boxplots highlight a handful of significant outliers on the upper threshold of `fixed acidity` (values > 12.0 g/dm³).

### Step 7: Interactive Analysis Observations
- Plotly histograms confirm that quality distribution is skewed towards average tiers (scores 5 and 6).
- Volatile acidity average drops significantly as wine quality increases, marking it as a critical target predictive separator.

### Step 8: Feature Engineering Rationale
- **`acid_ratio`**: Preserves structured taste balance indices.
- **`total_sulfur_ratio`**: Captures active antimicrobial compound ratio.
- **`sweetness_factor`**: Accounts for sweetness viscosity.

## 3. Recommendations & Limitations
1. **Data Imbalance:** Quality levels 3, 4, and 8 contain limited records. Recommending synthetic oversampling techniques (SMOTE) prior to modeling.
2. **Narrow Scope:** Lacks categorical profiles (e.g., origin location, storage conditions, aging days). Collecting aging periods is advised.
