# CSGO Round Winner Prediction – Machine Learning Classification

## 1. Project Overview

This project focuses on predicting the winner of a Counter-Strike: Global Offensive (CSGO) round using machine learning classification algorithms.

The objective is to build and compare multiple classification models to predict the round winner based on in-game player and team performance metrics.

The project uses **Logistic Regression, Random Forest Classifier, and Support Vector Machine (SVM)** with hyperparameter tuning using GridSearchCV.

## 2. Dataset

**Dataset:** CSGO Round Snapshots

The dataset contains round-level snapshots of CSGO gameplay, including different in-game features that describe the state of a match.

**Target Variable:** `round_winner`

The target variable represents the winner of the round.

## 3. Project Workflow

### Step 1: Data Preprocessing
- Loaded the dataset using Pandas.
- Inspected dataset structure and data types.
- Checked and removed missing values.
- Identified and removed duplicate records.
- Applied Label Encoding to categorical and Boolean features, excluding the target variable.

### Step 2: Feature Selection using LDA

Applied **Linear Discriminant Analysis (LDA)** to identify features that contribute to separating the target classes.

- Fitted the LDA model on training data.
- Extracted LDA coefficients.
- Used the absolute values of coefficients, transformed using the exponential function, to create feature-ranking scores.
- Selected the top 20 features for model training.

### Step 3: Feature Scaling

Applied StandardScaler to standardize numerical features.

- Used `fit_transform()` on training data.
- Used `transform()` on testing data to prevent data leakage.

### Step 4: Train-Test Split

Split the dataset into:
- 80% Training Data
- 20% Testing Data

Used `random_state=42` to maintain reproducibility.

### Step 5: Model Building and Hyperparameter Tuning

Implemented three classification algorithms:

| Algorithm | Hyperparameters Tuned |
|---|---|
| Logistic Regression | C, Solver, Class Weight |
| Random Forest | n_estimators, max_depth, min_samples_split, min_samples_leaf, class_weight |
| SVM | C, Kernel, Gamma, Class Weight |

Used **GridSearchCV** with:
- 5-fold Cross Validation
- Accuracy as the evaluation metric
- Parallel processing using `n_jobs=-1`

### Step 6: Model Evaluation

Evaluated each model using:
- Cross-validation Accuracy
- Test Accuracy
- Classification Report (Precision, Recall, F1-score)

Compared the models based on test accuracy and selected the best-performing model for final predictions.

## 4. Technologies and Libraries Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Logistic Regression
- Random Forest Classifier
- Support Vector Machine (SVM)
- Linear Discriminant Analysis (LDA)
- StandardScaler
- LabelEncoder
- GridSearchCV

## 5. Key Machine Learning Concepts

This project demonstrates practical implementation of:

- Data Cleaning and Preprocessing
- Categorical Feature Encoding
- Feature Scaling
- Feature Selection using LDA
- Supervised Machine Learning
- Classification Algorithms
- Hyperparameter Optimization
- Cross-Validation
- Model Evaluation and Comparison

## 6. Conclusion

This project demonstrates an end-to-end machine learning classification workflow for predicting CSGO round winners.

By combining LDA-based feature selection with multiple classification algorithms and GridSearchCV hyperparameter optimization, the project compares different approaches to identify a suitable predictive model.

The best-performing model is selected based on the evaluation results for final predictions.
