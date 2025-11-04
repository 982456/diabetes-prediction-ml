# Project Report (Auto-generated summary)

## Executive Summary
Cleaned and transformed the Pima Indians Diabetes dataset, replaced biologically impossible zeros with missing values, imputed, capped outliers, engineered features, encoded and scaled data (scaler selected via CV), performed feature selection and PCA analysis, and analyzed class imbalance.

## Methodology & Justification
- Impossible zeros treated as missing for Glucose, Diastolic_BP, Skin_Fold, Serum_Insulin, BMI.
- Imputation using KNN/median, robust to non-normal distributions.
- Outliers capped by IQR whiskers.
- Feature engineering: Age groups, BMI categories, Glucose categories.
- Scaling selected by 5-fold CV ROC AUC: standard.
- SelectKBest (mutual information) retained features: Glucose, Serum_Insulin, BMI, Age_Group_young, BMI_Category_normal, BMI_Category_obese, Glucose_Category_diabetes, Glucose_Category_normal.
- PCA variance documented for dimensionality understanding (no PCA applied to final dataset).

## Results
See reports/figures and reports/metrics for artifacts (missingness, correlation, PCA, scaler comparison, class distribution).

## Imbalance Handling
Class distribution recorded; balancing (e.g., SMOTE) should be applied within the model training pipeline on the training split to avoid leakage.

## Challenges
- Handling zeros-as-missing while preserving data integrity.
- Choosing an appropriate scaler; resolved via CV.
- Managing outliers without distorting signal; used capping.
