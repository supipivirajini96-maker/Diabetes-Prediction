# Diabetes Prediction on Imbalanced Data

Predicting diabetes from basic clinical measurements using **Logistic Regression, Decision Tree, Random Forest and XGBoost**, with a focus on **catching more diabetic patients (recall)** rather than maximizing overall accuracy.

## Dataset

[DiaBD](https://doi.org/10.17632/m8cgwxs9s6.2) (Bangladesh, Mendeley Data): 5,288 patients, 14 features and 1 target (`diabetic`). Features include age, gender, blood pressure, glucose (mmol/L), height, weight, BMI, pulse rate and medical/family history.

### Class imbalance

| Class | Patients | Share |
|---|---|---|
| Non-diabetic | 4,946 | 93.5% |
| Diabetic | 342 | 6.5% |

The ratio is about **14:1**, so a model that always predicts "non-diabetic" would be about 93.5% accurate and find no diabetic patients. Accuracy alone is therefore misleading here.

How the imbalance is handled:

- **Stratified** 80/20 train/test split and stratified 5-fold cross-validation
- **SMOTE** inside the pipeline, so only training data is oversampled
- **PR-AUC** as the tuning metric, with recall and F1 reported for the diabetic class
- **Balanced class weights** in the final Random Forest
- **Decision threshold tuning** on the precision-recall curve

## Method

1. **Cleaning:** drop glucose < 2 mmol/L and pulse < 30 bpm; replace height < 1.45 m and weight < 40 kg with the median. 5,259 rows remain.
2. **Feature engineering:** recalculated BMI, blood pressure stage, age × systolic BP, glucose × BMI, comorbidity score, pulse pressure, metabolic score.
3. **Feature selection:** remove weakly correlated and low-importance features, leaving 11.
4. **Training:** `StandardScaler → SMOTE → classifier`, with hyperparameters explored using `RandomizedSearchCV`.

## Models Used

Four classification models were trained and compared:

| Model | Type | Role | Main settings |
|---|---|---|---|
| **Logistic Regression** | Linear | Baseline | `max_iter=1000` |
| **Decision Tree** | Single tree | Comparison | See project report |
| **Random Forest** | Ensemble (bagging) | **Final model** | 400 trees, balanced class weights, threshold 0.49 |
| **XGBoost** | Ensemble (boosting) | Comparison | 400 trees, max depth 5, learning rate 0.05 |

Logistic Regression, Random Forest and XGBoost are in the notebook. The Decision Tree results are in the project report only: recall 0.50 and F1 0.40 for the diabetic class with all engineered features, and recall 0.38 and F1 0.32 with the reduced feature set.

## Results

Notebook results on a test set of 1,052 patients (68 diabetic), using the 11 selected features. Precision, recall and F1 are for the **diabetic class**.

| Model | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.23 | **0.63** | 0.33 | 0.84 | 0.83 | 0.33 |
| XGBoost | 0.35 | 0.46 | 0.39 | 0.91 | 0.83 | 0.33 |
| Random Forest | 0.39 | 0.47 | 0.43 | 0.92 | 0.83 | 0.31 |
| **Random Forest, threshold 0.49** | **0.40** | 0.51 | **0.45** | **0.92** | 0.83 | 0.31 |

Random Forest was chosen for the best F1. Logistic Regression finds more diabetic patients, but with many more false alarms. The strongest predictors in the tree-based models were hypertension, comorbidity score, glucose and glucose × BMI.

## Limitations

- The final model still misses 33 of the 68 diabetic patients in the test set.
- The threshold was selected on the test set, so the tuned scores are likely optimistic.
- This is a course project, not a medical diagnostic tool.

## Run the notebook

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib jupyter
```

Download the dataset, save it as `../data/DiaBD.csv` relative to the notebook, then run all cells. This saves the model, threshold and feature list as `.pkl` files.

The trained model was also deployed as a **Streamlit** web app on **AWS EC2**.



- Vibolrottana Seng
- Victor Michel Benadict Supipi Sudeshika Virajini Karunathilaka
