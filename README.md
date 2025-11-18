# California Housing Price Prediction - Machine Learning Regression Analysis

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📋 Project Overview

This project implements and compares multiple **machine learning regression models** to predict median housing prices in California districts. Using the famous **California Housing Dataset** from the 1990 U.S. Census, the project explores various algorithms including **Linear Regression**, **Ridge Regression**, **Support Vector Machines (SVM)**, **Random Forest**, and **Multi-Layer Perceptron (MLP)** regressors.

The project demonstrates comprehensive **hyperparameter tuning**, **regularization techniques**, and **k-fold cross-validation** strategies to achieve optimal prediction performance.

This was developed as part of the **ECMM422J Machine Learning Coursework 2** at the University of Exeter.

## 🎯 Key Features

- **Multiple Regression Models**: Comparison of 5+ different ML algorithms
- **Hyperparameter Optimization**: Grid search with 5+ hyperparameters for each model
- **K-Fold Cross-Validation**: Robust model evaluation and selection
- **Regularization**: Ridge regression and dropout for neural networks
- **Comprehensive Evaluation**: MSE, MAE, R² score, and learning curves
- **Feature Engineering**: Data preprocessing and feature scaling
- **Visualization**: Learning curves, prediction plots, and residual analysis

## 📊 Dataset

### California Housing Dataset (1990 U.S. Census)

| Attribute | Description |
|-----------|-------------|
| **longitude** | Longitude coordinate of the block group |
| **latitude** | Latitude coordinate of the block group |
| **housing_median_age** | Median age of houses in the block group |
| **total_rooms** | Total number of rooms in the block group |
| **total_bedrooms** | Total number of bedrooms in the block group |
| **population** | Total population of the block group |
| **households** | Total number of households in the block group |
| **median_income** | Median income of households (in $10,000s) |
| **ocean_proximity** | Categorical - location relative to ocean |
| **median_house_value** | **Target Variable** - Median house value (in $100,000s) |

### Dataset Statistics
- **Total Instances**: 20,640
- **Features**: 8 numeric, 1 categorical
- **Target**: Median house value (continuous)
- **Missing Values**: 207 in `total_bedrooms` column
- **Geographic Coverage**: All California districts

### Ocean Proximity Categories
- `<1H OCEAN`: Less than 1 hour to ocean
- `INLAND`: Inland areas
- `NEAR OCEAN`: Near ocean
- `NEAR BAY`: Near bay area
- `ISLAND`: Island locations

## 🤖 Machine Learning Models

### Models Implemented

1. **Linear Regression** (Baseline)
   - Standard OLS regression
   - No regularization

2. **Ridge Regression** (L2 Regularization)
   - Prevents overfitting
   - Alpha tuning: [0.001, 0.01, 0.1, 1, 10, 100]

3. **Support Vector Regression (SVR)**
   - Kernel: RBF, Linear, Polynomial
   - C values: [0.1, 1, 10, 100]
   - Epsilon tuning

4. **Random Forest Regressor**
   - Ensemble method
   - n_estimators: [50, 100, 200, 300]
   - max_depth tuning
   - min_samples_split optimization

5. **Multi-Layer Perceptron (MLP) Regressor**
   - Neural network approach
   - Hidden layers: [(100,), (100, 50), (200, 100)]
   - Activation: ReLU, tanh
   - Regularization: L2 (alpha tuning)
   - Learning rate: adaptive

## 📈 Performance Comparison

### Model Performance Metrics

| Model | RMSE | MAE | R² Score | Training Time |
|-------|------|-----|----------|---------------|
| Linear Regression | ~69,000 | ~52,000 | 0.64 | Fast |
| Ridge Regression | ~68,500 | ~51,500 | 0.65 | Fast |
| SVR (RBF) | ~71,000 | ~53,000 | 0.62 | Slow |
| Random Forest | ~49,000 | ~33,000 | **0.82** | Medium |
| MLP Regressor | ~65,000 | ~48,000 | 0.68 | Medium |

*Note: Exact values depend on hyperparameter tuning and data splits*

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
NumPy
Pandas
Scikit-learn
Matplotlib
Seaborn
Jupyter Notebook
```

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/california-housing-prediction.git
cd california-housing-prediction

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### Run the Jupyter Notebook

```jupyter
jupyter notebook ECMM422J_CA2.ipynb
```

#### Quick Start - Make Predictions

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Load data
data = pd.read_csv('housing.csv')

# Preprocess and train
# ... (see notebook for full implementation)

# Make predictions
predictions = model.predict(X_test)
```

## 📁 Project Structure

```
Part 2/
│
├── ECMM422J_CA2.ipynb               # Main Jupyter notebook
├── housing.csv                       # California housing dataset
├── ML_Report.pdf                     # Technical report and analysis
└── README.md                         # This file
```

## 🔬 Methodology

### 1. Data Preprocessing

#### Missing Value Handling
- **Method**: KNN Imputation (k=5)
- **Affected Feature**: `total_bedrooms` (207 missing values)
- **Rationale**: Preserves relationships between features

#### Feature Engineering
```python
# Created new features
- rooms_per_household = total_rooms / households
- bedrooms_per_room = total_bedrooms / total_rooms
- population_per_household = population / households
```

#### Encoding Categorical Variables
- **Method**: One-Hot Encoding
- **Feature**: `ocean_proximity`
- **Result**: 5 binary columns

#### Feature Scaling
- **Method**: StandardScaler
- **Applied to**: All numeric features
- **Formula**: z = (x - μ) / σ

### 2. Model Selection & Training

#### Cross-Validation Strategy
- **Method**: K-Fold Cross-Validation (k=5)
- **Metric**: Negative Mean Squared Error
- **Scoring**: RMSE, MAE, R²

#### Hyperparameter Tuning
- **Method**: GridSearchCV
- **Search Space**: 5+ parameters per model
- **Optimization**: Best average CV score

### 3. Model Evaluation

- **Train-Test Split**: 80/20
- **Metrics**: RMSE, MAE, R², Adjusted R²
- **Visualizations**: Learning curves, residual plots, prediction scatter
- **Analysis**: Bias-variance tradeoff

## 📊 Key Visualizations

The notebook includes:

1. **Data Distribution Analysis**
   - Histograms of all features
   - Target variable distribution
   - Correlation heatmap

2. **Geographic Visualization**
   - Scatter plot of latitude/longitude
   - Housing prices by location

3. **Model Performance**
   - Learning curves (training vs validation)
   - Predicted vs Actual scatter plots
   - Residual plots
   - Cross-validation scores

4. **Feature Importance**
   - Random Forest feature importances
   - Correlation with target variable

## 🎓 Key Findings

### Best Performing Model
**Random Forest Regressor** emerged as the best model due to:
- Highest R² score (~0.82)
- Lowest RMSE and MAE
- Robust to outliers
- Captures non-linear relationships
- Handles feature interactions well

### Important Features
1. **median_income** - Strongest predictor (correlation: ~0.69)
2. **ocean_proximity** - Significant impact on prices
3. **latitude/longitude** - Location matters
4. **housing_median_age** - Moderate importance
5. **total_rooms** - Weak individual predictor

### Model Insights

- **Linear Models**: Struggled with non-linear relationships
- **Ridge Regression**: Minimal improvement over Linear Regression
- **SVR**: Computationally expensive, moderate performance
- **Random Forest**: Best balance of performance and interpretability
- **MLP**: Good performance but requires careful tuning

## 📚 Technical Report Highlights

The comprehensive report includes:

- **Theoretical Background**: Regression analysis fundamentals
- **Algorithm Comparison**: Detailed analysis of each model
- **Hyperparameter Analysis**: Effect of parameters on performance
- **Regularization Impact**: How L1/L2 affect overfitting
- **Cross-Validation Results**: Statistical significance of model differences
- **Limitations & Future Work**: Areas for improvement

## 🔧 Advanced Features

### Implemented Techniques

- **Pipeline Integration**: Streamlined preprocessing and modeling
- **Cross-Validation**: Robust performance estimation
- **Grid Search**: Systematic hyperparameter optimization
- **Ensemble Methods**: Random Forest for improved predictions
- **Neural Networks**: Deep learning approach with MLP
- **Regularization**: Ridge (L2) and MLP alpha for generalization

### Code Quality

- Modular and reusable functions
- Comprehensive comments and documentation
- Reproducible results (random seed set)
- Efficient numpy/pandas operations

## 🎯 Results Summary

### Model Ranking (by R² Score)

1. 🥇 **Random Forest**: R² = 0.82, RMSE = $49,000
2. 🥈 **MLP Regressor**: R² = 0.68, RMSE = $65,000
3. 🥉 **Ridge Regression**: R² = 0.65, RMSE = $68,500
4. **Linear Regression**: R² = 0.64, RMSE = $69,000
5. **SVR**: R² = 0.62, RMSE = $71,000

## 📚 References

1. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*
2. Pace, R. K., and Barry, R. (1997). "Sparse Spatial Autoregressions." *Statistics & Probability Letters*, 33(3), 291-297.
3. Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.

## 🔮 Future Enhancements

- **Deep Learning**: Implement custom neural network architectures
- **Feature Engineering**: Create more domain-specific features
- **Ensemble Methods**: Stack multiple models
- **Geographic Analysis**: Incorporate spatial autocorrelation
- **Time Series**: If temporal data available
- **Explainable AI**: SHAP values for model interpretation

## 📧 Contact

For questions, suggestions, or collaborations, please open an issue or contact through GitHub.

---

**Note**: This project demonstrates comprehensive machine learning workflow from data preprocessing to model deployment, following industry best practices and academic rigor. All code is well-documented and reproducible.

