"""
============================================================
  Learnflu AI Chatbot - Model Training Module
  File: src/trainer.py
  Description:
      - Loads intents from data/intents.json
      - Preprocesses patterns using NLP pipeline
      - Vectorises text with TF-IDF
      - Trains a Multinomial Naive Bayes classifier
      - Evaluates accuracy with cross-validation
      - Saves model + vectoriser to disk (models/)
============================================================
"""

import os
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')           # headless backend – no display required
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes            import MultinomialNB
from sklearn.pipeline               import Pipeline
from sklearn.model_selection        import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Local NLP helper
from preprocessor import preprocess


# ── Paths ──────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, 'data',   'intents.json')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
MODEL_PATH  = os.path.join(MODELS_DIR, 'chatbot_model.pkl')
REPORT_DIR  = os.path.join(BASE_DIR, 'outputs')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ── Data loading ───────────────────────────────────────────

def load_intents(path: str = DATA_PATH) -> dict:
    """Load the intents JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_dataset(intents: dict):
    """
    Flatten intents into (text, label) pairs and preprocess each pattern.

    Returns
    -------
    texts  : list[str]  – preprocessed pattern strings
    labels : list[str]  – corresponding intent tags
    responses : dict    – tag → response string mapping
    """
    texts, labels, responses = [], [], {}

    for intent in intents['intents']:
        tag      = intent['tag']
        response = intent['response']
        responses[tag] = response

        for pattern in intent['patterns']:
            cleaned = preprocess(pattern)
            texts.append(cleaned)
            labels.append(tag)

    return texts, labels, responses


# ── Training ───────────────────────────────────────────────

def train_model(texts: list, labels: list):
    """
    Build a TF-IDF + Multinomial Naive Bayes pipeline and train it.

    TF-IDF (Term Frequency – Inverse Document Frequency) converts
    raw text into a numerical matrix that reflects word importance.

    Multinomial Naive Bayes is a probabilistic classifier well-suited
    for text classification tasks.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline  – fitted model
    X_test, y_test : held-out evaluation data
    """
    # ── Split data (80 % train / 20 % test) ──────────────
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # ── Pipeline: TF-IDF → Naive Bayes ───────────────────
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),  # unigrams + bigrams for richer features
            min_df=1,
            max_features=5000,
        )),
        ('clf', MultinomialNB(alpha=0.5)),   # Laplace smoothing
    ])

    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test


# ── Evaluation ─────────────────────────────────────────────

def evaluate_model(pipeline, X_test, y_test, texts, labels):
    """
    Print accuracy metrics and save confusion-matrix plot.
    Uses Stratified 5-Fold cross-validation for robust estimates.
    """
    print("\n" + "=" * 60)
    print("   MODEL EVALUATION – Learnflu AI Chatbot")
    print("=" * 60)

    # Held-out test accuracy
    y_pred        = pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Test Set Accuracy  : {test_accuracy * 100:.2f}%")

    # Cross-validation (uses entire dataset for more reliable estimate)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring='accuracy')
    print(f"  CV Mean Accuracy   : {cv_scores.mean() * 100:.2f}%")
    print(f"  CV Std Deviation   : {cv_scores.std()  * 100:.2f}%")
    print(f"  CV Scores          : {[f'{s*100:.1f}%' for s in cv_scores]}")

    # Per-class report
    print("\n  Classification Report:")
    print("-" * 60)
    print(classification_report(y_test, y_pred, zero_division=0))

    # ── Confusion matrix plot ──────────────────────────────
    labels_unique = sorted(set(labels))
    cm            = confusion_matrix(y_test, y_pred, labels=labels_unique)
    fig, ax       = plt.subplots(figsize=(10, 8))
    disp          = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[l.replace('_', '\n') for l in labels_unique]
    )
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title('Learnflu AI Chatbot – Confusion Matrix', fontsize=14, pad=15)
    plt.tight_layout()
    cm_path = os.path.join(REPORT_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n  Confusion matrix saved → {cm_path}")
    print("=" * 60)

    return test_accuracy, cv_scores.mean()


# ── Persistence ────────────────────────────────────────────

def save_model(pipeline, responses: dict):
    """Serialise the pipeline and response map with pickle."""
    payload = {'pipeline': pipeline, 'responses': responses}
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(payload, f)
    print(f"\n  Model saved → {MODEL_PATH}")


def load_model():
    """Deserialise model from disk. Returns (pipeline, responses)."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run trainer.py first to train the model."
        )
    with open(MODEL_PATH, 'rb') as f:
        payload = pickle.load(f)
    return payload['pipeline'], payload['responses']


# ── Entry point ────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("   TRAINING – Learnflu AI Chatbot")
    print("=" * 60)

    # 1. Load intents
    print("\n  [1/4] Loading intents dataset …")
    intents = load_intents()
    print(f"       Found {len(intents['intents'])} intent classes.")

    # 2. Build dataset
    print("  [2/4] Preprocessing patterns …")
    texts, labels, responses = build_dataset(intents)
    print(f"       Total training samples : {len(texts)}")
    print(f"       Unique intent classes  : {len(set(labels))}")

    # 3. Train
    print("  [3/4] Training TF-IDF + Naive Bayes pipeline …")
    pipeline, X_test, y_test = train_model(texts, labels)
    print("       Training complete.")

    # 4. Evaluate
    print("  [4/4] Evaluating model …")
    test_acc, cv_acc = evaluate_model(pipeline, X_test, y_test, texts, labels)

    # 5. Save
    save_model(pipeline, responses)

    print(f"\n  ✓  Training finished successfully.")
    print(f"     Test Accuracy : {test_acc * 100:.2f}%")
    print(f"     CV Accuracy   : {cv_acc  * 100:.2f}%\n")


if __name__ == '__main__':
    main()
