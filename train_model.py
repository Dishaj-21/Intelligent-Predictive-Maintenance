import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

print("Dataset loaded:", df.shape)

# Features
numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_features = ["Type"]

features = numeric_features + categorical_features

X = df[features]
y = df["Machine failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Preprocessing
preprocessor = ColumnTransformer([
    ("numeric", "passthrough", numeric_features),
    ("category", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

# Random Forest model
failure_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
print("Training Random Forest...")
failure_model.fit(X_train, y_train)

# Predictions
predictions = failure_model.predict(X_test)
probabilities = failure_model.predict_proba(X_test)[:, 1]

# Evaluation metrics
evaluation = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1 Score": f1_score(y_test, predictions, zero_division=0),
    "Average Precision": average_precision_score(
        y_test, probabilities
    ),
    "Confusion Matrix": confusion_matrix(
        y_test, predictions
    ),
    "Classification Report": classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )
}

print("\nMODEL EVALUATION")

for key, value in evaluation.items():
    if key not in ["Confusion Matrix", "Classification Report"]:
        print(key, ":", value)

print("\nConfusion Matrix:")
print(evaluation["Confusion Matrix"])

# Anomaly detection
print("\nTraining Isolation Forest...")

normal_data = X_train.loc[
    y_train == 0, numeric_features
]

anomaly_model = Pipeline([
    ("scaler", StandardScaler()),
    ("detector", IsolationForest(
        contamination=0.02,
        random_state=42
    ))
])

anomaly_model.fit(normal_data)

# Save models and evaluation results
os.makedirs("models", exist_ok=True)

joblib.dump(failure_model, "models/failure_model.pkl")
joblib.dump(anomaly_model, "models/anomaly_model.pkl")
joblib.dump(evaluation, "models/evaluation.pkl")

print("\nModels and evaluation results saved!")
print("Training completed successfully!")