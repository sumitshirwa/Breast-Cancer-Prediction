
import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# =====================================
# 1. LOAD DATA
# =====================================

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(data.target)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

model = joblib.load("models/best_model.joblib")

scaler = model.named_steps["scaler"]
classifier = model.named_steps["model"]

X_train_scaled = pd.DataFrame(
    scaler.transform(X_train),
    columns=X.columns
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X.columns
)


# =====================================
# 3. CREATE SHAP EXPLAINER
# =====================================

explainer = shap.Explainer(
    classifier,
    X_train_scaled
)

shap_values = explainer(X_test_scaled)

os.makedirs("results", exist_ok=True)


# =====================================
# 4. GLOBAL FEATURE IMPORTANCE
# =====================================

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("Global SHAP Feature Importance")

plt.savefig(
    "results/shap_feature_importance.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()


# =====================================
# 5. SHAP SUMMARY PLOT
# =====================================

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot")

plt.savefig(
    "results/shap_summary.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()


# =====================================
# 6. INDIVIDUAL PREDICTION
# =====================================

sample_index = 0

single_explanation = shap_values[sample_index]

plt.figure()

shap.plots.waterfall(
    single_explanation,
    max_display=15,
    show=False
)

plt.title("Individual Prediction Explanation")

plt.savefig(
    "results/shap_waterfall.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()


# =====================================
# 7. PREDICTION DETAILS
# =====================================

sample = X_test.iloc[[sample_index]]

prediction = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

print("Actual diagnosis:",
      "Malignant" if y_test.iloc[sample_index] == 0
      else "Benign")

print("Predicted diagnosis:",
      "Malignant" if prediction == 0
      else "Benign")

print("Malignant probability:", probabilities[0])
print("Benign probability:", probabilities[1])

print("\nSHAP visualizations saved successfully!")
