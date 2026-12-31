import requests
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


# =====================================
# API CONFIGURATION
# =====================================

# =====================================
# API CONFIGURATION
# =====================================

import os

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

try:
    API_URL = st.secrets.get("API_URL", API_URL)
except Exception:
    pass

API_URL = API_URL.rstrip("/")

print("Connected API URL:", API_URL)



def get_prediction_from_api(features):

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"features": features},
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:
        return {
            "error": "Cannot connect to FastAPI backend."
        }

    except requests.exceptions.Timeout:
        return {
            "error": "API request timed out. Please retry."
        }

    except requests.exceptions.RequestException as e:
        return {
            "error": f"API request failed: {e}"
        }


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Breast Cancer ML Analytics",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Breast Cancer Prediction")
st.caption("Machine Learning | Model Analytics | Explainable AI")

st.warning(
    "Educational research demonstration only. "
    "This application is not a medical diagnostic tool."
)


# =========================================
# LOAD MODEL AND DATA
# =========================================

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")


@st.cache_data
def load_data():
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

    return X, y, X_train, X_test, y_train, y_test


@st.cache_data
def load_metrics():
    with open("results/metrics.json") as file:
        return json.load(file)


model = load_model()

X, y, X_train, X_test, y_train, y_test = load_data()

metrics_data = load_metrics()


# =========================================
# PREPARE MODEL EXPLANATIONS
# =========================================

@st.cache_resource
def prepare_explanations():

    classifier = model.named_steps["model"]
    scaler = model.named_steps["scaler"]

    train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns
    )

    test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns
    )

    explainer = shap.Explainer(
        classifier,
        train_scaled
    )

    values = explainer(test_scaled)

    return explainer, values, test_scaled


explainer, shap_values, test_scaled = prepare_explanations()


# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Dataset Analytics",
        "Model Performance",
        "Explainable AI",
        "Prediction Explorer"
    ]
)


# =========================================
# PAGE 1: OVERVIEW
# =========================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "A machine learning application that compares "
        "classification models using the Breast Cancer "
        "Wisconsin Diagnostic dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", len(X))
    col2.metric("Features", X.shape[1])
    col3.metric("ML Models", 2)
    col4.metric("Test Samples", len(X_test))

    st.subheader("Selected Model")

    st.success(metrics_data["best_model"])

    st.subheader("Project Information")

    st.markdown("""
    - Dataset: Breast Cancer Wisconsin (Diagnostic)
    - Task: Binary Classification
    - Algorithms: Logistic Regression and Random Forest
    - Optimization: GridSearchCV
    - Explainability: SHAP
    - Evaluation: Precision, Recall, F1 and ROC-AUC
    """)


# =========================================
# PAGE 2: DATASET ANALYTICS
# =========================================

elif page == "Dataset Analytics":

    st.header("Dataset Analytics")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Diagnosis Distribution")

        counts = y.map({
            0: "Malignant",
            1: "Benign"
        }).value_counts()

        fig, ax = plt.subplots()

        counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_ylabel("Number of Samples")
        ax.set_xlabel("Diagnosis")

        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Feature Distribution")

        feature = st.selectbox(
            "Select feature",
            X.columns
        )

        fig, ax = plt.subplots()

        sns.histplot(
            data=pd.DataFrame({
                "Value": X[feature],
                "Diagnosis": y.map({
                    0: "Malignant",
                    1: "Benign"
                })
            }),
            x="Value",
            hue="Diagnosis",
            kde=True,
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Dataset Preview")

    st.dataframe(X.head(10), use_container_width=True)


# =========================================
# PAGE 3: MODEL PERFORMANCE
# =========================================

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    results = pd.DataFrame(
        metrics_data["metrics"]
    )

    st.dataframe(
        results,
        use_container_width=True
    )

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots()

    sns.barplot(
        data=results,
        x="Model",
        y="Accuracy",
        ax=ax
    )

    ax.set_ylim(0, 1)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Confusion Matrix")

    predictions = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Malignant", "Benign"],
        yticklabels=["Malignant", "Benign"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)


# =========================================
# PAGE 4: EXPLAINABLE AI
# =========================================

elif page == "Explainable AI":

    st.header("Explainable AI")

    st.write(
        "Understand how different features influence "
        "the Logistic Regression model."
    )

    st.subheader("Global Feature Importance")

    fig, ax = plt.subplots()

    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    st.pyplot(plt.gcf())
    plt.close("all")

    st.subheader("SHAP Summary")

    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    st.pyplot(plt.gcf())
    plt.close("all")


elif page == "Prediction Explorer":

    st.header("Prediction Explorer")

    st.write(
        "Generate predictions through our FastAPI backend."
    )

    st.info(
        "Select a sample from the held-out dataset."
    )

    sample_index = st.slider(
        "Select test sample",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0
    )

    sample = X_test.iloc[sample_index]

    if st.button("Generate Prediction", type="primary"):

        features = {
            name: float(sample[name])
            for name in X.columns
        }

        with st.spinner("Connecting to ML backend..."):

            result = get_prediction_from_api(features)

        if "error" in result:

            st.error(result["error"])

        else:

            prediction = result["prediction"]
            probabilities = result["probabilities"]

            st.success("Prediction received successfully!")

            if prediction == "Malignant":
                st.error("Prediction: Malignant")
            else:
                st.success("Prediction: Benign")

            col1, col2 = st.columns(2)

            col1.metric(
                "Malignant Probability",
                f"{probabilities['malignant']:.2%}"
            )

            col2.metric(
                "Benign Probability",
                f"{probabilities['benign']:.2%}"
            )

            st.subheader("Input Measurements")

            st.dataframe(
                sample.to_frame("Value"),
                use_container_width=True
            )

            st.caption(
                "Educational demonstration only. "
                "Not a medical diagnosis."
            )


# =========================================
# FOOTER
# =========================================

st.divider()

st.caption(
    "Breast Cancer Prediction | Machine Learning Portfolio Project"
)
