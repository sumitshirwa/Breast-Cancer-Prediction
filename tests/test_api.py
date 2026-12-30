
import pytest

from fastapi.testclient import TestClient
from api.main import app, feature_names

client = TestClient(app)


# =====================================
# TEST 1: ROOT ENDPOINT
# =====================================

def test_root():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["status"] == "running"


# =====================================
# TEST 2: HEALTH CHECK
# =====================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True


# =====================================
# TEST 3: FEATURE ENDPOINT
# =====================================

def test_features():

    response = client.get("/features")

    assert response.status_code == 200

    result = response.json()

    assert result["total_features"] == 30

    assert len(result["feature_names"]) == 30


# =====================================
# TEST 4: VALID PREDICTION
# =====================================

def test_valid_prediction():

    # Use an actual dataset sample
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()

    sample = dict(
        zip(feature_names, data.data[0].tolist())
    )

    response = client.post(
        "/predict",
        json={"features": sample}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [
        "Malignant",
        "Benign"
    ]

    assert "malignant" in result["probabilities"]

    assert "benign" in result["probabilities"]

    probabilities = result["probabilities"]

    assert abs(
        probabilities["malignant"] +
        probabilities["benign"] - 1
    ) < 1e-6


# =====================================
# TEST 5: MISSING FEATURES
# =====================================

def test_missing_features():

    response = client.post(
        "/predict",
        json={
            "features": {
                "mean radius": 17.0
            }
        }
    )

    assert response.status_code == 422


# =====================================
# TEST 6: UNEXPECTED FEATURES
# =====================================

def test_extra_features():

    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()

    sample = dict(
        zip(feature_names, data.data[0].tolist())
    )

    sample["unexpected_feature"] = 10.0

    response = client.post(
        "/predict",
        json={"features": sample}
    )

    assert response.status_code == 422


# =====================================
# TEST 7: NON-FINITE VALUES
# =====================================
def test_invalid_numeric_values():

    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()

    sample = dict(
        zip(feature_names, data.data[0].tolist())
    )

    # Send NaN as a string.
    # Pydantic converts it to a float before our API validation.
    sample["mean radius"] = "NaN"

    response = client.post(
        "/predict",
        json={"features": sample}
    )

    assert response.status_code == 422