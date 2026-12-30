# Breast Cancer Prediction Using Machine Learning

## Project Overview

This project develops machine learning models to classify breast tumour samples as malignant or benign using the Breast Cancer Wisconsin (Diagnostic) dataset.

The objective is to compare Logistic Regression and Random Forest classifiers and evaluate their performance with particular attention to malignant-case detection.

## Dataset

- Dataset: Breast Cancer Wisconsin (Diagnostic)
- Source: UCI Machine Learning Repository
- Total samples: 569
- Features: 30 numerical features
- Classes: Malignant and Benign

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Methodology

1. Dataset loading and exploration.
2. Exploratory Data Analysis.
3. Training and testing split.
4. Feature standardization.
5. Logistic Regression training.
6. Random Forest training.
7. Model evaluation and comparison.
8. Confusion matrix and ROC curve analysis.
9. Feature importance analysis.
10. Five-fold cross-validation.

## Evaluation Metrics

- Accuracy
- Precision
- Malignant Recall
- F1 Score
- ROC-AUC

## Results

The two models are compared using a held-out test set. The preferred model should be selected after considering malignant recall, false negatives, overall performance and cross-validation stability.

Actual numerical results will be added after running the notebook.

## Limitations

This project is an educational machine learning exercise using a historical diagnostic dataset. It is not validated for clinical use and must not be used for medical diagnosis.

## Author

Sumit Shirwa

## License

Educational project. Dataset licensing and attribution should follow the original dataset terms.
