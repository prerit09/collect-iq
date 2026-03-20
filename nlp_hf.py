"""
Free NLP Sentiment Engine using HuggingFace Transformers + VADER fallback.
────────────────────────────────────────────────────────────────────────────
Primary  : distilbert-base-uncased-finetuned-sst-2-english  (BERT-based, free)
Secondary: VADER keyword analysis for tone + stress signals
No API key required. Model downloads once (~260 MB) and is cached locally.

Drop-in replacement for NLPSentimentEngine in ai_engine.py.
"""

import json
import numpy as np

# ── Lazy imports so app doesn't crash if transformers not installed ──────────
try:
    from transformers import pipeline
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("[NLP] transformers not installed — run: pip install transformers torch")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


class HuggingFaceNLPEngine:
    """
    Combines a BERT sentiment classifier with keyword heuristics to produce
    the same output schema as ClaudeNLPEngine.
    """

    STRESS_KEYWORDS = {
        "job_loss":     ["lost my job", "unemployed", "laid off", "no work", "fired"],
        "no_money":     ["no money", "broke", "can't afford", "no funds", "bankrupt"],
        "resistance":   ["stop calling", "leave me alone", "harassment", "lawyer", "sue"],
        "health":       ["hospital", "sick", "medical", "surgery", "ill"],
        "family":       ["kids", "children", "family", "divorce", "separated"],
    }

    NEGATIVE_KW = ["stop","leave","no","can't","won't","never","impossible",
                   "ridiculous","angry","upset","frustrated","unfair"]
    POSITIVE_KW = ["okay","yes","sure","agree","thank","fine","plan",
                   "arrange","schedule","understand","help","work"]

    def __init__(self):
        self.classifier = None
        if HF_AVAILABLE:
            try:
                print("[NLP] Loading DistilBERT sentiment model (first run downloads ~260 MB)…")
                self.classifier = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english",
                    truncation=True,
                    max_length=512,
                )
                print("[NLP] ✅ DistilBERT loaded.")
            except Exception as e:
                print(f"[NLP] Could not load transformer model: {e} — using VADER fallback.")

        self.vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _customer_texts(self, chat: list) -> list[str]:
        return [m["text"] for m in chat if m["role"] == "customer"]

    def _bert_score(self, texts: list[str]) -> float:
        """Returns score in [-1, +1]. POSITIVE → +, NEGATIVE → -."""
        if not self.classifier or not texts:
            return 0.0
        scores = []
        for t in texts:
            res   = self.classifier(t[:512])[0]
            score = res["score"] if res["label"] == "POSITIVE" else -res["score"]
            scores.append(score)
        return float(np.mean(scores))

    def _vader_score(self, texts: list[str]) -> float:
        if not self.vader or not texts:
            return 0.0
        return float(np.mean([self.vader.polarity_scores(t)["compound"] for t in texts]))

    def _keyword_score(self, texts: list[str]) -> float:
        combined = " ".join(texts).lower()
        neg = sum(1 for k in self.NEGATIVE_KW if k in combined)
        pos = sum(1 for k in self.POSITIVE_KW if k in combined)
        return (pos - neg) / max(pos + neg, 1)

    def _detect_stress(self, texts: list[str]) -> list[str]:
        combined = " ".join(texts).lower()
        found = []
        for label, phrases in self.STRESS_KEYWORDS.items():
            if any(p in combined for p in phrases):
                found.append(label.replace("_", " "))
        return found[:3]  # max 3

    # Keywords that indicate negotiation willingness (override aggressive classification)
    NEGOTIATING_KW = [
        "can only pay", "pay half", "next month", "instalment", "small amount",
        "need confirmation", "in writing", "i will pay", "arrange", "manage",
        "work something out", "split", "part payment"
    ]

    def _score_to_tone(self, score: float, texts: list[str]) -> str:
        combined = " ".join(texts).lower()
        # If negotiating keywords present, never classify as aggressive
        if any(k in combined for k in self.NEGOTIATING_KW):
            return "neutral" if score < 0.2 else "empathetic"
        if score < -0.25:
            return "aggressive"
        elif score > 0.2:
            return "empathetic"
        return "neutral"

    def _score_to_engagement(self, texts: list[str]) -> str:
        if not texts:
            return "low"
        avg_len = np.mean([len(t.split()) for t in texts])
        return "high" if avg_len > 12 else "medium" if avg_len > 5 else "low"

    def _willingness(self, score: float, stress: list[str], texts: list[str]) -> str:
        combined = " ".join(texts).lower()
        # Negotiating language = possible even if sentiment is negative
        if any(k in combined for k in self.NEGOTIATING_KW):
            return "possible"
        if score > 0.3 and not stress:
            return "likely"
        elif score < -0.3 or len(stress) >= 2:
            return "unlikely"
        return "possible"

    def _recommended_approach(self, tone: str, stress: list[str], wtp: str) -> str:
        if tone == "aggressive":
            return "De-escalate first — acknowledge frustration before discussing payment."
        if "job loss" in stress or "no money" in stress:
            return "Express empathy around financial hardship; propose smallest viable installment."
        if wtp == "likely":
            return "Customer is cooperative — confirm payment date and send written confirmation."
        return "Use neutral, factual tone; present payment plan as the easiest path forward."

    # ── Public API ───────────────────────────────────────────────────────────

    def analyze(self, chat_json: str) -> dict:
        try:
            chat = json.loads(chat_json) if isinstance(chat_json, str) else chat_json
        except (json.JSONDecodeError, TypeError):
            chat = []

        customer_texts = self._customer_texts(chat)

        if not customer_texts:
            return {
                "sentiment": 0.0, "tone": "neutral", "engagement": "low",
                "willingness_to_pay": "possible", "stress_signals": [],
                "recommended_approach": "No customer messages found.",
                "insight": "No chat data available.",
            }

        # Sentiment: prefer BERT, fall back to VADER, then keywords
        if self.classifier:
            score = self._bert_score(customer_texts)
            method = "DistilBERT"
        elif self.vader:
            score = self._vader_score(customer_texts)
            method = "VADER"
        else:
            score = self._keyword_score(customer_texts)
            method = "keyword"

        tone       = self._score_to_tone(score, customer_texts)
        engagement = self._score_to_engagement(customer_texts)
        stress     = self._detect_stress(customer_texts)
        wtp        = self._willingness(score, stress, customer_texts)
        approach   = self._recommended_approach(tone, stress, wtp)

        insight = (
            f"{method} analysis — customer tone is {tone}, "
            f"willingness to pay is {wtp}"
            + (f", stress signals: {', '.join(stress)}" if stress else "")
            + "."
        )

        return {
            "sentiment":            round(float(score), 3),
            "tone":                 tone,
            "engagement":           engagement,
            "willingness_to_pay":   wtp,
            "stress_signals":       stress,
            "recommended_approach": approach,
            "insight":              insight,
        }


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = json.dumps([
        {"role": "agent",    "text": "Hi Maria, you have an outstanding balance of $1,200."},
        {"role": "customer", "text": "I don't have money right now. Stop calling me every day."},
        {"role": "agent",    "text": "We can offer a payment plan to help."},
        {"role": "customer", "text": "I can't afford anything. I just lost my job last week."},
        {"role": "agent",    "text": "I'm sorry. Let's find a solution that works for you."},
        {"role": "customer", "text": "Fine, but the installments need to be very small."},
    ])

    engine = HuggingFaceNLPEngine()
    result = engine.analyze(sample)
    print("\n── NLP Analysis ──")
    for k, v in result.items():
        print(f"  {k:<25}: {v}")