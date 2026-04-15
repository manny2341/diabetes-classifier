import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
RESULTS_PATH = "results.pkl"

FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

def load_data():
    path = "dataset/diabetes.csv"
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
        cols = FEATURE_NAMES + ["Outcome"]
        df = pd.read_csv(url, names=cols)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.copy()
    # Replace biologically impossible zeros with median
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_cols:
        df[col] = df[col].replace(0, df[col].median())
    return df

def train_models():
    df = load_data()
    df = preprocess(df)
    X = df[FEATURE_NAMES]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Compare unscaled vs scaled with Logistic Regression
    lr_unscaled = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    lr_scaled = LogisticRegression(max_iter=1000).fit(X_train_sc, y_train)

    scaling_comparison = {
        "without_scaling": round(accuracy_score(y_test, lr_unscaled.predict(X_test)) * 100, 2),
        "with_scaling": round(accuracy_score(y_test, lr_scaled.predict(X_test_sc)) * 100, 2)
    }

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    }

    results = []
    best_auc = 0
    best_model = None

    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
        acc = round(accuracy_score(y_test, y_pred) * 100, 2)
        auc = round(roc_auc_score(y_test, y_prob) * 100, 2)
        cv = round(cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy").mean() * 100, 2)
        results.append({"model": name, "accuracy": acc, "auc": auc, "cv_accuracy": cv})
        if auc > best_auc:
            best_auc = auc
            best_model = model

    # Hyperparameter tuning on best model (Random Forest)
    rf = RandomForestClassifier(random_state=42)
    param_grid = {"n_estimators": [100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5]}
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train_sc, y_train)
    tuned_rf = grid.best_estimator_
    y_pred_tuned = tuned_rf.predict(X_test_sc)
    y_prob_tuned = tuned_rf.predict_proba(X_test_sc)[:, 1]
    tuned_result = {
        "model": "Random Forest (Tuned)",
        "accuracy": round(accuracy_score(y_test, y_pred_tuned) * 100, 2),
        "auc": round(roc_auc_score(y_test, y_prob_tuned) * 100, 2),
        "cv_accuracy": round(cross_val_score(tuned_rf, X_train_sc, y_train, cv=5).mean() * 100, 2)
    }
    results.append(tuned_result)

    # Feature importance from tuned RF
    importances = tuned_rf.feature_importances_
    feat_imp = sorted(zip(FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True)

    # Save best (tuned RF)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(tuned_rf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    all_results = {
        "model_results": results,
        "scaling_comparison": scaling_comparison,
        "feature_importance": feat_imp,
        "best_params": grid.best_params_,
        "dataset_size": len(df),
        "positive_rate": round(df["Outcome"].mean() * 100, 1)
    }
    with open(RESULTS_PATH, "wb") as f:
        pickle.dump(all_results, f)

    print("Training complete.")
    for r in results:
        print(f"  {r['model']}: Acc={r['accuracy']}% AUC={r['auc']}%")
    return all_results

# Train on startup
if os.path.exists(MODEL_PATH) and os.path.exists(RESULTS_PATH):
    print("Loading cached model...")
    with open(RESULTS_PATH, "rb") as f:
        RESULTS = pickle.load(f)
else:
    print("Training models...")
    RESULTS = train_models()

with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    SCALER = pickle.load(f)


@app.route("/")
def index():
    return render_template("index.html", results=RESULTS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    try:
        features = [float(data[f]) for f in FEATURE_NAMES]
        X = np.array(features).reshape(1, -1)
        X_sc = SCALER.transform(X)
        pred = int(MODEL.predict(X_sc)[0])
        prob = round(float(MODEL.predict_proba(X_sc)[0][1]) * 100, 1)
        return jsonify({
            "prediction": pred,
            "label": "Diabetic" if pred == 1 else "Not Diabetic",
            "probability": prob,
            "risk": "High" if prob >= 60 else "Medium" if prob >= 40 else "Low"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=False, port=5008)
