
import joblib
import pandas as pd

from pathlib import Path
from sklearn.datasets import load_breast_cancer

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "models" / "best_model.joblib"

feature_path = BASE_DIR / "models" / "feature_names.joblib"

# Load saved model
model = joblib.load(model_path)

feature_names = joblib.load(feature_path)

# Load sample
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

sample = X.iloc[[0]]

# Predict
prediction = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

print("Model loaded successfully!")
print("Features:", len(feature_names))

print(
    "Prediction:",
    "Malignant" if prediction == 0 else "Benign"
)

print("Malignant probability:", probabilities[0])
print("Benign probability:", probabilities[1])
