# 🏠 House Price Prediction using Machine Learning

## Overview

This project predicts residential house prices using the Ames Housing dataset. It follows a complete end-to-end machine learning workflow, including exploratory data analysis (EDA), data cleaning, feature engineering, model comparison, hyperparameter tuning, and final prediction generation.

The objective is to build an accurate regression model that estimates house sale prices based on various property characteristics.

---

## Dataset

The project uses the Kaggle **House Prices: Advanced Regression Techniques** dataset.

* **Training set:** `train.csv`
* **Test set:** `test.csv`
* **Target variable:** `SalePrice`

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

The dataset was explored to better understand its structure and identify potential issues.

Performed analyses include:

* Dataset overview
* Data types inspection
* Summary statistics
* Missing value analysis
* Duplicate detection
* Target variable distribution
* Numerical feature distributions
* Categorical feature distributions
* Feature relationships with `SalePrice`
* Correlation heatmap

Visualization libraries:

* Seaborn
* Matplotlib

---

### 2. Data Cleaning

Several preprocessing techniques were applied to improve data quality.

#### Missing Values

* Dropped features with more than 50% missing values:

  * Alley
  * PoolQC
  * Fence
  * MiscFeature
  * MasVnrType

* Filled categorical missing values using:

  * `"None"` for features representing missing structures
  * Most frequent value (mode) for low-missing columns

* Filled numerical missing values using:

  * Median
  * Mean
  * Domain-based estimation (e.g., `GarageYrBlt`)
  * Square root of `LotArea` for `LotFrontage`

#### Data Type Fixes

* Converted boolean features into integers after encoding.

#### Data Integration

Training and testing datasets were combined temporarily to ensure consistent preprocessing.

---

### 3. Feature Engineering

Several new features were created to improve predictive performance.

Examples include:

* `Age_House`
* `TotalBath`
* `TotalBsmtBath`
* `TotalSA`

Additional feature engineering steps:

* Corrected invalid year values
* Combined related numerical features
* Encoded ordinal categorical variables using custom mappings
* Applied One-Hot Encoding to remaining categorical variables

---

### 4. Modeling

The following regression algorithms were evaluated.

#### Linear Models

* Linear Regression
* Ridge Regression
* Lasso Regression
* ElasticNet

#### Tree-Based Models

* Random Forest
* XGBoost
* LightGBM

---

### 5. Model Evaluation

Validation results (hold-out split):

| Model | RMSE | R² |
| --- | --- | --- |
| **XGBoost** | **23,983** | **0.890** |
| LightGBM | 24,052 | 0.889 |
| Random Forest | 24,293 | 0.887 |
| ElasticNet | 25,040 | 0.880 |
| Lasso | 26,539 | 0.865 |
| Ridge | 26,675 | 0.863 |
| Linear Regression | 26,717 | 0.863 |

XGBoost had the lowest error, so it was tuned and used for the final predictions.


The dataset was split into training and validation sets.

Evaluation metrics:

* RMSE (Root Mean Squared Error)
* R² Score

Standardization was applied only to linear models using `StandardScaler`.

Tree-based models were trained using the original features.

---

### 6. Hyperparameter Tuning

The best-performing model (XGBoost) was optimized using `GridSearchCV`.

Parameters tuned include:

* Number of estimators
* Learning rate
* Maximum depth
* Subsample ratio
* Column sampling ratio

Five-fold cross-validation was used during tuning.

---

### 7. Final Model

The optimized XGBoost model was retrained using the entire training dataset.

Predictions were generated for the Kaggle test dataset and exported as:

```text
submission.csv
```

---

### 8. Model Export

The trained model was saved using Joblib.

Generated files:

* `xgb_house_price_model.pkl`: the tuned XGBoost model (700 trees, depth 3, learning rate 0.05), fitted on the full training set
* `columns.json`: the feature columns the model expects

These files can later be used for deployment with Flask or FastAPI.

---

## Technologies Used

### Programming Language

* Python

### Libraries

* pandas
* NumPy
* seaborn
* matplotlib
* scikit-learn
* XGBoost
* LightGBM
* joblib

---

## Project Structure

```text
.
├── train.csv                    # Kaggle training data
├── test (1).csv                 # Kaggle test data
├── 1_EDA.ipynb                  # Exploratory data analysis
├── 2_DC_PR_FE.ipynb             # Data cleaning, preprocessing, feature engineering
├── 3_BuildModel.ipynb           # Model comparison, tuning, final model
├── submission.csv               # Kaggle predictions
├── xgb_house_price_model.pkl    # Tuned, fitted XGBoost model (joblib)
├── columns.json                 # Model feature columns
└── readme.md
```

---

## How to Run

1. Clone the repository.

2. Install the required libraries.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm joblib
```

3. Run the notebooks in the following order:

```text
1_EDA.ipynb
↓
2_DC_PR_FE.ipynb
↓
3_BuildModel.ipynb
```

4. The final predictions will be saved as:

```text
submission.csv
```

---

## Future Improvements

Potential improvements include:

* Cross-validation for all models
* Advanced feature engineering
* Target encoding
* PCA and dimensionality reduction
* Feature selection using mutual information
* Model stacking and blending
* Hyperparameter optimization with Optuna
* Deployment using Flask or FastAPI
