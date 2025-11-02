import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Target column
TARGET_COLUMN = "diagnosed_diabetes"

# Features that leak information (too correlated with target)
LEAKY_FEATURES = [
    "hba1c",
    "glucose_postprandial",
    "glucose_fasting",
    "diabetes_risk_score",
]

def load_and_preprocess_data(input_path="data/raw/diabetes_dataset.csv"):
    df = pd.read_csv(input_path)

    # Separate target and drop leaky features
    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN] + LEAKY_FEATURES)

    # Identify categorical and numeric columns
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    # Define preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit preprocessor
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Save processed data
    pd.DataFrame(X_train_processed).to_csv("data/processed/train_features.csv", index=False)
    pd.DataFrame(X_test_processed).to_csv("data/processed/test_features.csv", index=False)
    y_train.to_csv("data/processed/train_target.csv", index=False)
    y_test.to_csv("data/processed/test_target.csv", index=False)

    # Save preprocessor
    joblib.dump(preprocessor, "src/ml/models/preprocessor.pkl")

    print("✅ Data preprocessing complete and saved.")


if __name__ == "__main__":
    load_and_preprocess_data()