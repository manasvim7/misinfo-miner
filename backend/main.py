"""
main.py
--------
The API server. This is intentionally a thin layer: all the real
"thinking" already happened offline in train_model.py. On every
request, this file:

  1. Extracts the fingerprint features for the submitted article (mining).
  2. Scores it with the trained credibility model (ML).
  3. Assigns it to a content-type cluster (clustering).
  4. Finds the closest real article on the same topic (retrieval).
  5. Asks Claude to turn all of that into a plain-English explanation
     (GenAI layer) - Claude never decides the score, it only explains
     numbers that were already computed deterministically.
"""
from dotenv import load_dotenv
load_dotenv()

import os
import json
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

from features import extract_features, explain_feature

MODELS_DIR = "models"
FEATURE_NAMES = [
    "exclamation_count", "question_count", "caps_ratio",
    "emotional_word_hits", "superlative_hits", "source_marker_hits",
    "hedge_word_hits", "quote_count", "avg_sentence_length",
    "title_length", "title_has_emotional_word", "word_count",
]

app = FastAPI(title="Misinformation Pattern Miner API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your deployed frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load everything trained offline, once, at startup ---
clf = joblib.load(f"{MODELS_DIR}/credibility_model.joblib")
scaler = joblib.load(f"{MODELS_DIR}/scaler.joblib")
kmeans = joblib.load(f"{MODELS_DIR}/kmeans.joblib")
vectorizer = joblib.load(f"{MODELS_DIR}/tfidf_vectorizer.joblib")
real_matrix = joblib.load(f"{MODELS_DIR}/real_matrix.joblib")
with open(f"{MODELS_DIR}/real_articles.json") as f:
    real_articles = json.load(f)
with open(f"{MODELS_DIR}/cluster_profiles.json") as f:
    cluster_profiles = json.load(f)

claude_client = Groq()  # reads GROQ_API_KEY from env


class AnalyzeRequest(BaseModel):
    title: str
    text: str


class AnalyzeResponse(BaseModel):
    fake_probability: float
    confidence_label: str
    patterns: list
    cluster: dict
    closest_real_article: dict | None
    ai_explanation: str
    disclaimer: str


def get_confidence_label(p: float) -> str:
    if p >= 0.75:
        return "High confidence this shares strong patterns with misleading content"
    if p >= 0.55:
        return "Moderate confidence - some patterns worth double-checking"
    if p >= 0.45:
        return "Mixed signals - no strong pattern either way"
    if p >= 0.25:
        return "Leans credible - patterns typical of sourced reporting"
    return "Strong credibility patterns - well-sourced, measured tone"


@app.get("/")
def root():
    return {"status": "ok", "message": "Misinformation Pattern Miner API is running"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not req.text or len(req.text.strip()) < 30:
        raise HTTPException(status_code=400, detail="Please provide at least a few sentences of article text.")

    feats = extract_features(req.title, req.text)
    x = np.array([[feats[name] for name in FEATURE_NAMES]])
    x_scaled = scaler.transform(x)

    fake_prob = float(clf.predict_proba(x_scaled)[0][1])

    cluster_id = int(kmeans.predict(x_scaled)[0])
    cluster_info = cluster_profiles[str(cluster_id)]

    query_vec = vectorizer.transform([f"{req.title} {req.text}"])
    sims = cosine_similarity(query_vec, real_matrix)[0]
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    closest_real = None
    if best_sim > 0.08:
        closest_real = {
            "title": real_articles[best_idx]["title"],
            "similarity": round(best_sim, 3),
        }

    notable_features = ["exclamation_count", "caps_ratio", "emotional_word_hits",
                         "superlative_hits", "source_marker_hits", "quote_count"]
    patterns = [
        {"feature": name, "value": feats[name], "explanation": explain_feature(name, feats[name])}
        for name in notable_features
    ]

    prompt = f"""You are a calm, careful media literacy assistant. You are given
an article's mined linguistic pattern data and a credibility score that was
computed by a separate statistical model (NOT by you). Your only job is to
explain, in plain, non-alarmist language, why the patterns look the way they
do - like a thoughtful friend, not a verdict. Do not claim to know if the
article is factually true or false; only describe the *style patterns*
detected. Keep it to 3-4 sentences.

Article title: {req.title}
Credibility model output: {fake_prob*100:.0f}% probability of sharing patterns with misleading content ({get_confidence_label(fake_prob)})
Content-type cluster: {cluster_info['name']}
Mined patterns: {json.dumps(patterns)}
Closest topically-related real/credible article found: {closest_real['title'] if closest_real else 'None found with strong topical overlap'}

Write the explanation now."""

    try:
        message = claude_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        ai_explanation = message.choices[0].message.content
    except Exception as e:
        ai_explanation = (
            "AI explanation unavailable right now (API error), but the "
            "statistical pattern analysis above is still valid. "
            f"Details: {str(e)}"
        )

    return AnalyzeResponse(
        fake_probability=round(fake_prob, 3),
        confidence_label=get_confidence_label(fake_prob),
        patterns=patterns,
        cluster={"id": cluster_id, **cluster_info},
        closest_real_article=closest_real,
        ai_explanation=ai_explanation,
        disclaimer=(
            "This tool detects STYLE PATTERNS statistically associated with "
            "misleading content in a training dataset. It is not a fact-checker "
            "and does not verify whether claims are true or false. Always "
            "cross-check important claims with a trusted, named source."
        ),
    )