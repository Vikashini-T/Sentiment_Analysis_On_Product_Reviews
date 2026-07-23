import pickle
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


DATASET_CANDIDATES = [
    "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv",
    "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv",
]
MODEL_PATH = "sentiment_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
MAX_ROWS = 100000


def resolve_dataset_path() -> Path:
    for candidate in DATASET_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(
        "Amazon Consumer Reviews dataset not found. "
        f"Expected one of: {', '.join(DATASET_CANDIDATES)}"
    )


def convert_sentiment(rating):
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


dataset_path = resolve_dataset_path()
data = pd.read_csv(
    dataset_path,
    usecols=["reviews.text", "reviews.rating"],
    nrows=MAX_ROWS,
)
data = data.rename(
    columns={
        "reviews.text": "review_text",
        "reviews.rating": "rating",
    }
)
data = data.dropna(subset=["review_text", "rating"]).copy()
data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
data = data.dropna(subset=["rating"]).copy()
data["rating"] = data["rating"].round().astype(int)
data = data[data["rating"].between(1, 5)].copy()
data["review_text"] = data["review_text"].apply(clean_text)
data = data[data["review_text"] != ""].copy()
data["sentiment"] = data["rating"].apply(convert_sentiment)

vectorizer = TfidfVectorizer(
    max_features=6000,
    stop_words="english",
    ngram_range=(1, 2),
)

X = vectorizer.fit_transform(data["review_text"])
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = LinearSVC(class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

with open(VECTORIZER_PATH, "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print(f"Dataset used: {dataset_path}")
print(f"Rows trained: {len(data)}")
print(f"Accuracy: {accuracy:.4f}")
print("SVM model and TF-IDF vectorizer saved successfully.")

