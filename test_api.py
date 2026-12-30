
import requests
from sklearn.datasets import load_breast_cancer

# Load one sample for testing
data = load_breast_cancer()

sample = data.data[0]

# Convert sample into feature dictionary
features = dict(
    zip(data.feature_names, sample.tolist())
)

# Send request to FastAPI
url = "http://127.0.0.1:8000/predict"

response = requests.post(
    url,
    json={"features": features},
    timeout=10
)

print("Status code:", response.status_code)

print("\nAPI response:")

print(response.json())
