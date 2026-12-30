import requests

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

sample = data.data[0]

features = dict(
    zip(data.feature_names, sample.tolist())
)

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": features}
)

print("Status:", response.status_code)
print("Response:", response.json())