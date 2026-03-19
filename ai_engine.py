"""
AI Collections Engine
─────────────────────
Component 1: Payment Probability Model   (XGBoost)
Component 2: Channel Optimization Model  (Random Forest classifier)
Component 3: NLP Sentiment Engine        (VADER + keyword heuristics)
Component 4: NBA Decision Engine         (weighted scoring)
"""

import json
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb

# ─────────────────────────────────────────────
# 1. PAYMENT PROBABILITY MODEL
# ─────────────────────────────────────────────
class PaymentProbabilityModel:
    """
    XGBoost binary classifier that predicts likelihood of repayment.
    Features: structured financial and demographic data.
    """
    FEATURES = [
        "age", "salary", "bank_balance", "outstanding_amount",
        "days_past_due", "num_kids", "num_messages_sent",
        "num_attempts_before_success",
        "emp_employed", "emp_self_employed", "emp_part_time",
        "marital_married", "prev_strategy_plan",
    ]

    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42
        )
        self.trained = False

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["emp_employed"]      = (d["employment_status"] == "Employed").astype(int)
        d["emp_self_employed"] = (d["employment_status"] == "Self-Employed").astype(int)
        d["emp_part_time"]     = (d["employment_status"] == "Part-time").astype(int)
        d["marital_married"]   = (d["marital_status"] == "Married").astype(int)
        d["prev_strategy_plan"]= (d["previous_strategy"] == "Payment Plan").astype(int)
        return d[self.FEATURES]

    def train(self, df: pd.DataFrame):
        X = self._engineer(df)
        y = df["payment_success"]
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        preds = self.model.predict_proba(X_val)[:, 1]
        print(f"[PaymentModel] AUC: {roc_auc_score(y_val, preds):.3f}")
        self.trained = True

    def predict(self, customer: dict) -> float:
        row = pd.DataFrame([customer])
        X   = self._engineer(row)
        return float(self.model.predict_proba(X)[0, 1])


# ─────────────────────────────────────────────
# 2. CHANNEL OPTIMIZATION MODEL
# ─────────────────────────────────────────────
class ChannelOptimizationModel:
    """
    Random Forest that predicts the best communication channel.
    Target: final_successful_channel
    """
    CHANNELS  = ["SMS", "Email", "Call", "Chat"]
    FEATURES  = [
        "age", "salary", "days_past_due", "outstanding_amount",
        "num_messages_sent", "emp_employed", "emp_part_time", "marital_married",
    ]

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
        self.le    = LabelEncoder()
        self.trained = False

    def _engineer(self, df):
        d = df.copy()
        d["emp_employed"]  = (d["employment_status"] == "Employed").astype(int)
        d["emp_part_time"] = (d["employment_status"] == "Part-time").astype(int)
        d["marital_married"] = (d["marital_status"] == "Married").astype(int)
        return d[self.FEATURES]

    def train(self, df: pd.DataFrame):
        X = self._engineer(df)
        y = self.le.fit_transform(df["final_successful_channel"])
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_tr, y_tr)
        acc = self.model.score(X_val, y_val)
        print(f"[ChannelModel] Accuracy: {acc:.3f}")
        self.trained = True

    def predict(self, customer: dict) -> dict:
        """Returns {channel: probability} for all channels."""
        row  = pd.DataFrame([customer])
        X    = self._engineer(row)
        prob = self.model.predict_proba(X)[0]
        return {ch: round(float(p), 3) for ch, p in zip(self.le.classes_, prob)}


# ─────────────────────────────────────────────
# 3. NLP SENTIMENT ENGINE
# ─────────────────────────────────────────────
class NLPSentimentEngine:
    """
    Analyzes chat history to extract:
    - sentiment score (-1 to +1)
    - dominant tone (aggressive / neutral / empathetic)
    - engagement level (low / medium / high)

    Uses VADER for sentiment. Falls back gracefully if not installed.
    """
    NEGATIVE_KEYWORDS = ["stop", "leave", "no", "can't", "won't", "never",
                         "harassment", "lawyer", "sue", "ridiculous", "impossible"]
    POSITIVE_KEYWORDS = ["okay", "fine", "yes", "sure", "understand", "agree",
                         "thank", "work", "plan", "help"]

    def __init__(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.analyzer = SentimentIntensityAnalyzer()
            self.use_vader = True
        except ImportError:
            self.analyzer = None
            self.use_vader = False
            print("[NLP] VADER not found — using keyword fallback.")

    def _customer_messages(self, chat: list) -> list[str]:
        return [m["text"] for m in chat if m["role"] == "customer"]

    def _vader_score(self, texts: list[str]) -> float:
        scores = [self.analyzer.polarity_scores(t)["compound"] for t in texts]
        return float(np.mean(scores)) if scores else 0.0

    def _keyword_score(self, texts: list[str]) -> float:
        combined = " ".join(texts).lower()
        neg = sum(1 for k in self.NEGATIVE_KEYWORDS if k in combined)
        pos = sum(1 for k in self.POSITIVE_KEYWORDS if k in combined)
        total = neg + pos
        return (pos - neg) / max(total, 1)

    def analyze(self, chat_json: str) -> dict:
        try:
            chat = json.loads(chat_json)
        except (json.JSONDecodeError, TypeError):
            return {"sentiment": 0.0, "tone": "neutral", "engagement": "low", "insight": "No chat data"}

        customer_msgs = self._customer_messages(chat)
        if not customer_msgs:
            return {"sentiment": 0.0, "tone": "neutral", "engagement": "low", "insight": "No customer messages"}

        score = self._vader_score(customer_msgs) if self.use_vader else self._keyword_score(customer_msgs)

        # Tone classification
        if score < -0.3:
            tone = "aggressive"
        elif score > 0.2:
            tone = "empathetic"
        else:
            tone = "neutral"

        # Engagement: based on avg message length and total message count
        avg_len    = np.mean([len(m.split()) for m in customer_msgs])
        engagement = "high" if avg_len > 10 else "medium" if avg_len > 5 else "low"

        # Human-readable insight
        if tone == "aggressive":
            insight = "Customer shows frustration — use empathetic, patient tone"
        elif tone == "empathetic":
            insight = "Customer is cooperative — reinforce positive engagement"
        else:
            insight = "Neutral tone — standard communication approach suitable"

        return {
            "sentiment": round(score, 3),
            "tone": tone,
            "engagement": engagement,
            "insight": insight,
            "num_customer_messages": len(customer_msgs),
        }


# ─────────────────────────────────────────────
# 4. NBA DECISION ENGINE
# ─────────────────────────────────────────────
class NBAEngine:
    """
    Combines outputs from all three models into a single recommendation.

    Scoring logic:
    - Channel: highest probability from ChannelModel, adjusted by NLP tone
    - Timing: if salary date is within 5 days → recommend post-salary
    - Strategy: if DPD > 30 or sentiment is negative → Payment Plan
    - Message tone: driven by NLP sentiment
    """
    def __init__(self, pay_model, ch_model, nlp_engine):
        self.pay   = pay_model
        self.ch    = ch_model
        self.nlp   = nlp_engine

    def _best_channel(self, ch_probs: dict, nlp_result: dict) -> str:
        # Boost call if customer is resistant (may need human touch)
        if nlp_result["tone"] == "aggressive":
            ch_probs = ch_probs.copy()
            ch_probs["Call"] = min(ch_probs.get("Call", 0) + 0.15, 1.0)
        return max(ch_probs, key=ch_probs.get)

    def _recommend_timing(self, customer: dict) -> str:
        from datetime import datetime
        try:
            sal_dt  = datetime.strptime(customer["salary_payment_date"], "%Y-%m-%d")
            today   = datetime.today()
            days_to = (sal_dt - today).days
            if 0 <= days_to <= 5:
                return f"Day of / 1–2 days after salary ({customer['salary_payment_date']}) at 09:30"
            elif days_to < 0:
                return "Immediate — salary already credited (09:30–11:00)"
            else:
                return f"Wait until salary date ({customer['salary_payment_date']})"
        except Exception:
            return "Standard business hours (10:00–12:00)"

    def _recommend_strategy(self, customer: dict, pay_prob: float, nlp: dict) -> str:
        if customer["days_past_due"] > 30 or pay_prob < 0.5 or nlp["tone"] == "aggressive":
            return "Payment Plan"
        return "Direct Payment"

    def _recommend_tone(self, nlp: dict) -> str:
        mapping = {"aggressive": "empathetic", "neutral": "reminder", "empathetic": "positive reinforcement"}
        return mapping.get(nlp["tone"], "neutral")

    def recommend(self, customer: dict) -> dict:
        pay_prob   = self.pay.predict(customer)
        ch_probs   = self.ch.predict(customer)
        nlp_result = self.nlp.analyze(customer.get("chat_history", "[]"))

        channel   = self._best_channel(ch_probs, nlp_result)
        timing    = self._recommend_timing(customer)
        strategy  = self._recommend_strategy(customer, pay_prob, nlp_result)
        msg_tone  = self._recommend_tone(nlp_result)

        return {
            "customer_id": customer["customer_id"],
            "payment_probability": round(pay_prob * 100, 1),
            "recommended_channel": channel,
            "channel_probabilities": ch_probs,
            "recommended_timing": timing,
            "recommended_strategy": strategy,
            "message_tone": msg_tone,
            "nlp_analysis": nlp_result,
            "summary": (
                f"Contact via {channel} | {msg_tone} tone | {strategy} | "
                f"Payment prob: {pay_prob:.0%}"
            ),
        }

    def format_output(self, rec: dict) -> str:
        lines = [
            f"{'─'*50}",
            f"Customer ID : {rec['customer_id']}",
            f"Pay probability : {rec['payment_probability']}%",
            f"",
            f"📞 Next Best Action",
            f"  Channel   : {rec['recommended_channel']}",
            f"  Timing    : {rec['recommended_timing']}",
            f"  Strategy  : {rec['recommended_strategy']}",
            f"  Tone      : {rec['message_tone']}",
            f"",
            f"💬 NLP Insights",
            f"  Sentiment : {rec['nlp_analysis']['sentiment']:+.2f}",
            f"  Tone      : {rec['nlp_analysis']['tone']}",
            f"  Engagement: {rec['nlp_analysis']['engagement']}",
            f"  Insight   : {rec['nlp_analysis']['insight']}",
            f"{'─'*50}",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────
# MAIN: train + demo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data…")
    df = pd.read_csv("collections_data.csv")

    # Train models
    pay_model  = PaymentProbabilityModel()
    ch_model   = ChannelOptimizationModel()
    nlp_engine = NLPSentimentEngine()

    print("\nTraining models…")
    pay_model.train(df)
    ch_model.train(df)

    # Build NBA engine
    nba = NBAEngine(pay_model, ch_model, nlp_engine)

    # Run on 5 sample customers
    print("\n=== Sample Recommendations ===\n")
    for _, row in df.sample(5, random_state=7).iterrows():
        rec = nba.recommend(row.to_dict())
        print(nba.format_output(rec))