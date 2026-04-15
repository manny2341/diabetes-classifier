# 🩺 Diabetes Classifier

A machine learning web app that compares six classification models to predict diabetes risk from clinical data. Demonstrates the direct impact of data preprocessing, feature scaling, and hyperparameter tuning on model performance.

## Results

| Model | Accuracy | ROC-AUC | CV Accuracy |
|-------|----------|---------|-------------|
| Logistic Regression | ~77% | ~83% | ~77% |
| Random Forest | ~76% | ~83% | ~77% |
| SVM | ~78% | ~84% | ~78% |
| KNN | ~74% | ~80% | ~74% |
| Gradient Boosting | ~77% | ~84% | ~77% |
| XGBoost | ~76% | ~83% | ~76% |
| **Random Forest (Tuned) ⭐** | **~79%** | **~85%** | **~79%** |

## Key Findings

- Feature scaling improves Logistic Regression accuracy by ~3%
- Glucose is the most important predictor of diabetes
- Hyperparameter tuning (GridSearchCV) adds another ~2% AUC improvement
- Top features: Glucose → BMI → Age → DiabetesPedigreeFunction

## Features

- Compares 6 classification models side by side
- Shows effect of feature scaling (with vs without)
- GridSearchCV hyperparameter tuning on Random Forest
- 5-fold cross-validation for all models
- Zero-value imputation for biologically impossible values
- Feature importance chart
- Interactive prediction form

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Models | Scikit-Learn, XGBoost |
| Preprocessing | StandardScaler, median imputation |
| Tuning | GridSearchCV |
| Web Framework | Flask |
| Dataset | Pima Indians Diabetes (768 patients) |

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/manny2341/diabetes-classifier.git
cd diabetes-classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Start the app**
```bash
python3 app.py
```
The dataset downloads automatically on first run.

**4. Open in browser**
```
http://127.0.0.1:5008
```

## Dataset

Pima Indians Diabetes — [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

768 female patients, 8 clinical features:
- Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age

**Preprocessing applied:**
- Zero values in Glucose, BP, SkinThickness, Insulin, BMI replaced with column median
- All features scaled with StandardScaler before model training

## Project Structure

```
diabetes-classifier/
├── app.py               # Flask server, model training, prediction API
├── templates/
│   └── index.html       # Model comparison, feature importance, prediction form
├── static/
│   └── style.css        # Dark medical theme
└── requirements.txt
```

## My Other ML Projects

| Project | Description | Repo |
|---------|-------------|------|
| Heart Attack Predictor | End-to-end classification pipeline | [heart-attack-predictor](https://github.com/manny2341/heart-attack-predictor) |
| Medical Cost Predictor | Regression — what drives healthcare costs | [medical-cost-predictor](https://github.com/manny2341/medical-cost-predictor) |
| Stock Price Predictor | LSTM forecasting for 5,884 tickers + crypto | [stock-price-predictor](https://github.com/manny2341/stock-price-predictor) |
| Crop Disease Detector | EfficientNetV2 — 15 plant diseases | [crop-disease-detector](https://github.com/manny2341/crop-disease-detector) |

## Author

[@manny2341](https://github.com/manny2341)
