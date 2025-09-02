# Install Pandas, Scipy, and scikit-learn if needed
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

from constants import DATASET, MODELS_DIR

# Task 1 — Load dataset
df = pd.read_csv(DATASET, encoding="latin-1")
df = df.rename(columns={"tweet": "text"})

# Task 2 — Keep only positive & negative
df = df[df["target"] != 2]
df["target"] = df["target"].map({0: 0, 4: 1})
df = df.reset_index(drop=True)

print("Class distribution:\n", df["target"].value_counts())

# Task 3 — Preprocess text
def _lowercase(text: str) -> str:
    return str(text).lower()

df["text"] = df["text"].apply(_lowercase)

# Task 4 — Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# Task 5 — TF-IDF vectorization
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vec.fit_transform(X_train)
X_test_vec = vec.transform(X_test)

# Task 6 — Train models
# Bernoulli Naive Bayes
bnb = BernoulliNB()
bnb.fit(X_train_vec, y_train)
y_bnb_pred = bnb.predict(X_test_vec)
joblib.dump(bnb, MODELS_DIR / "bnb.pkl")

# Linear SVC
lsvc = LinearSVC(max_iter=1000, random_state=42)
lsvc.fit(X_train_vec, y_train)
y_lsvc_pred = lsvc.predict(X_test_vec)
joblib.dump(lsvc, MODELS_DIR / "lsvc.pkl")

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_vec, y_train)
y_lr_pred = lr.predict(X_test_vec)
joblib.dump(lr, MODELS_DIR / "lr.pkl")

# Print accuracies
print(f"BNB Accuracy: {accuracy_score(y_test, y_bnb_pred) * 100:.2f}%")
print(f"SVC Accuracy: {accuracy_score(y_test, y_lsvc_pred) * 100:.2f}%")
print(f"LR Accuracy: {accuracy_score(y_test, y_lr_pred) * 100:.2f}%")

# Task 7 — Inference
sample_texts = [
    "I like Seed and the Obol Squad, they are so cool!",
    "The relic domains in star rail are the worst.",
    "Apple phones suck compared to android.",
    "The Book of Lost Things is the best book ever, it is PEAK!!",
    "I love iPhones, they are so aesthetically pleasing to look at.",
    "I hate the way asymmetrical things look, they drive me CRAZY!!",
    "I hate clankers",
]

sample_vec = vec.transform(sample_texts)
models = {
    "bnb": joblib.load(MODELS_DIR / "bnb.pkl"),
    "lsvc": joblib.load(MODELS_DIR / "lsvc.pkl"),
    "lr": joblib.load(MODELS_DIR / "lr.pkl"),
}

def _get_preds(model, X):
    return model.predict(X).astype(int)

def _get_confidences(model, X):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return probs[:, 1] if probs.shape[1] == 2 else probs.max(axis=1)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores)) if np.ndim(scores) == 1 else scores.max(axis=1)
    return np.full(X.shape[0], np.nan)

for i, text in enumerate(sample_texts):
    print(f"\nText: {text}")
    for name, model in models.items():
        pred = _get_preds(model, sample_vec)[i]
        sentiment = "Positive" if pred == 1 else "Negative"
        conf = _get_confidences(model, sample_vec)[i]
        conf_pct = f"{conf * 100:.2f}%" if conf is not None and not np.isnan(conf) else "N/A"
        print(f"{name}: {sentiment} ({conf_pct})")
