# src/ml/model.py

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

if __name__ == "__main__":
    print("Loading processed data...")

    # -----------------------------------------------------
    # Load processed data
    # -----------------------------------------------------
    train_path = "data/processed/train.csv"
    test_path = "data/processed/test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    TARGET_COLUMN = "diagnosed_diabetes"
    LEAKY_FEATURES = ["hba1c", "glucose_postprandial", "glucose_fasting", "diabetes_risk_score", "45", "47"]

    # Drop leaky columns if they exist
    for col in LEAKY_FEATURES:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
            print(f"Dropped leaky column: {col}")
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])

    print("Data loaded successfully.")
    print(f"X_train shape: {train_df.shape}, X_test shape: {test_df.shape}")

    # -----------------------------------------------------
    # Split target and features
    # -----------------------------------------------------
    y_train = train_df[TARGET_COLUMN]
    X_train = train_df.drop(columns=[TARGET_COLUMN])

    y_test = test_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=[TARGET_COLUMN])

    # -----------------------------------------------------
    # Define preprocessing
    # -----------------------------------------------------
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    # -----------------------------------------------------
    # Define baseline models
    # -----------------------------------------------------
    logreg_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000))
    ])

    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    pipelines = {
        "LogisticRegression": logreg_pipeline,
        "RandomForest": rf_pipeline
    }

    # -----------------------------------------------------
    # Train and evaluate models
    # -----------------------------------------------------
    results = {}

    for name, pipeline in pipelines.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_pred_proba)
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "pipeline": pipeline,
            "precision": report["weighted avg"]["precision"],
            "recall": report["weighted avg"]["recall"],
            "f1-score": report["weighted avg"]["f1-score"],
            "roc_auc": auc
        }

        print(f"\n{name} Results:")
        print(f"ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred))

    # -----------------------------------------------------
    # Save best model
    # -----------------------------------------------------
    best_model_name = max(results, key=lambda x: results[x]["roc_auc"])
    best_pipeline = results[best_model_name]["pipeline"]

    model_dir = "src/ml/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"{best_model_name}_baseline.pkl")

    joblib.dump(best_pipeline, model_path)

    print(f"\nBest Baseline Model: {best_model_name}")
    print(f"Saved best model to: {model_path}")