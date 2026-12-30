
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    make_scorer
)


# ==========================================
# 1. PROJECT SETUP
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

RANDOM_STATE = 42


# ==========================================
# 2. LOAD DATASET
# ==========================================

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(data.target)

print("Dataset loaded:", X.shape)


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)


# ==========================================
# 4. CUSTOM MALIGNANT SCORING
# ==========================================

malignant_recall = make_scorer(
    recall_score,
    pos_label=0
)

malignant_precision = make_scorer(
    precision_score,
    pos_label=0,
    zero_division=0
)

malignant_f1 = make_scorer(
    f1_score,
    pos_label=0,
    zero_division=0
)

scoring = {
    "recall": malignant_recall,
    "precision": malignant_precision,
    "f1": malignant_f1
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ==========================================
# 5. DEFINE MODELS AND PARAMETERS
# ==========================================

logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

random_forest = RandomForestClassifier(
    random_state=RANDOM_STATE,
    class_weight="balanced"
)

parameter_grids = {
    "Logistic Regression": {
        "model": [logistic_pipeline.named_steps["model"]],
        "model__C": [0.01, 0.1, 1, 10, 100]
    }
}

# Use separate pipelines so that parameters are explicit.
models = {
    "Logistic Regression": logistic_pipeline,
    "Random Forest": Pipeline([
        ("model", random_forest)
    ])
}

parameter_grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10, 100]
    },
    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 5, 10, 15],
        "model__min_samples_split": [2, 5]
    }
}


# ==========================================
# 6. HYPERPARAMETER TUNING
# ==========================================

trained_models = {}
results = []

for name, pipeline in models.items():

    print(f"\nTraining: {name}")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grids[name],
        scoring=scoring,
        refit="recall",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    trained_models[name] = best_model

    predictions = best_model.predict(X_test)

    probabilities = best_model.predict_proba(X_test)[:, 0]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Malignant Precision": precision_score(
            y_test, predictions, pos_label=0, zero_division=0
        ),
        "Malignant Recall": recall_score(
            y_test, predictions, pos_label=0
        ),
        "Malignant F1": f1_score(
            y_test, predictions, pos_label=0, zero_division=0
        ),
        "Malignant ROC-AUC": roc_auc_score(
            (y_test == 0).astype(int),
            probabilities
        )
    }

    results.append(metrics)

    print("Best parameters:", search.best_params_)
    print("Test results:", metrics)


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["Malignant Recall", "Malignant Precision"],
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    "models/best_model.joblib"
)

joblib.dump(
    list(X.columns),
    "models/feature_names.joblib"
)


# ==========================================
# 11. SAVE METRICS
# ==========================================

with open("results/metrics.json", "w") as file:

    json.dump({
        "best_model": best_model_name,
        "metrics": results_df.to_dict(orient="records")
    }, file, indent=4)

print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("================================")
print("Best model:", best_model_name)
print("Model saved in models/")
print("Results saved in results/")
