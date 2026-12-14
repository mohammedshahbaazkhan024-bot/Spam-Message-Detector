
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


print("Loading SMS dataset...")


df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)


print("Dataset loaded successfully!")

print("Dataset shape:", df.shape)

print("\nFirst five messages:")

print(df.head())


print("\nChecking missing values:")

print(df.isnull().sum())


df = df.dropna(subset=["label", "message"])

df = df.drop_duplicates(
    subset=["label", "message"]
)


print("\nDataset after removing duplicates:")

print(df.shape)


print("\nClass distribution:")

print(df["label"].value_counts())


X = df["message"]

y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining messages:", len(X_train))

print("Testing messages:", len(X_test))


model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])


print("\nTraining the model...")


model.fit(X_train, y_train)


print("Model training completed!")


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam"
)


print("\nMODEL EVALUATION")

print("Accuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["ham", "spam"]
    )
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


joblib.dump(
    model,
    MODEL_DIR / "spam_detector.joblib"
)


print("\nModel saved successfully!")
