"""
train_model.py
----------------
This is the offline "data mining" pipeline. Run this ONCE (not on every
request) to:

  1. Extract the fingerprint features for every article in the dataset.
  2. Train an interpretable Logistic Regression model that predicts
     credibility probability from those features (this is the
     "association between patterns and outcome" part of data mining).
  3. Cluster articles into natural content "types" using KMeans, then
     auto-label each cluster based on its dominant traits.
  4. Build a TF-IDF index over real (credible) articles so we can find
     the "closest real article on this topic" for comparison (a light
     version of retrieval used later for the RAG explanation step).

Everything gets saved into models/ so the API server loads instantly
instead of retraining on every request.
"""

import json
import os
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score

from features import extract_features

DATA_PATH = "data/fake_or_real_news.csv"
MODELS_DIR = "models"

FEATURE_NAMES = [
    "exclamation_count", "question_count", "caps_ratio",
    "emotional_word_hits", "superlative_hits", "source_marker_hits",
    "hedge_word_hits", "quote_count", "avg_sentence_length",
    "title_length", "title_has_emotional_word", "word_count",
]


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["title", "text", "label"]).reset_index(drop=True)

    print(f"Mining features for {len(df)} articles (this takes a minute)...")
    feature_rows = []
    for _, row in df.iterrows():
        feats = extract_features(str(row["title"]), str(row["text"]))
        feature_rows.append(feats)
    feat_df = pd.DataFrame(feature_rows)[FEATURE_NAMES]

    y = (df["label"] == "FAKE").astype(int)  # 1 = fake, 0 = real

    # ------------------------------------------------------------------
    # 1. Interpretable credibility model (Logistic Regression)
    # ------------------------------------------------------------------
    print("Training credibility model...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df.values)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    print(f"  Accuracy: {acc:.3f} | ROC-AUC: {auc:.3f}")

    coefs = dict(zip(FEATURE_NAMES, clf.coef_[0].tolist()))
    print("  Feature weights (positive = pushes toward FAKE):")
    for k, v in sorted(coefs.items(), key=lambda x: -abs(x[1])):
        print(f"    {k}: {v:+.3f}")

    # ------------------------------------------------------------------
    # 2. Clustering into natural content "types"
    # ------------------------------------------------------------------
    print("Clustering into content types...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    feat_df["cluster"] = cluster_labels
    feat_df["label"] = df["label"].values

    means = feat_df.groupby("cluster")[FEATURE_NAMES].mean()
    overall_mean = feat_df[FEATURE_NAMES].mean()
    cluster_profiles = {}
    for c in range(4):
        row = means.loc[c]
        emotional_z = (row["emotional_word_hits"] - overall_mean["emotional_word_hits"])
        source_z = (row["source_marker_hits"] - overall_mean["source_marker_hits"])
        caps_z = (row["caps_ratio"] - overall_mean["caps_ratio"])

        if emotional_z > 0 and source_z < 0:
            name = "Emotional / Unsourced"
        elif source_z > 0 and emotional_z <= 0:
            name = "Sourced / Measured"
        elif caps_z > 0 and emotional_z > 0:
            name = "Sensational / Loud"
        else:
            name = "Neutral / Mixed Signal"

        fake_share = feat_df[feat_df["cluster"] == c]["label"].eq("FAKE").mean()
        cluster_profiles[int(c)] = {
            "name": name,
            "fake_share_in_training_data": round(float(fake_share), 3),
            "avg_features": {k: round(float(row[k]), 3) for k in FEATURE_NAMES},
        }
        print(f"  Cluster {c}: {name} | {fake_share*100:.1f}% of training examples in this cluster were labeled FAKE")

    # ------------------------------------------------------------------
    # 3. TF-IDF index over REAL articles for "closest credible article"
    #    retrieval (this feeds the GenAI explanation step later).
    # ------------------------------------------------------------------
    print("Building retrieval index over real articles...")
    real_df = df[df["label"] == "REAL"].reset_index(drop=True)
    vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
    real_matrix = vectorizer.fit_transform(real_df["title"] + " " + real_df["text"])

    # ------------------------------------------------------------------
    # Save everything
    # ------------------------------------------------------------------
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(clf, f"{MODELS_DIR}/credibility_model.joblib")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.joblib")
    joblib.dump(kmeans, f"{MODELS_DIR}/kmeans.joblib")
    joblib.dump(vectorizer, f"{MODELS_DIR}/tfidf_vectorizer.joblib")
    joblib.dump(real_matrix, f"{MODELS_DIR}/real_matrix.joblib")
    real_df[["title", "text"]].to_json(f"{MODELS_DIR}/real_articles.json", orient="records")

    with open(f"{MODELS_DIR}/cluster_profiles.json", "w") as f:
        json.dump(cluster_profiles, f, indent=2)

    with open(f"{MODELS_DIR}/model_metrics.json", "w") as f:
        json.dump({"accuracy": acc, "roc_auc": auc, "feature_weights": coefs}, f, indent=2)

    print("Done. All models saved to models/")


if __name__ == "__main__":
    main()