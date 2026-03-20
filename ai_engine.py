"""
AI Collections Engine
─────────────────────
Component 1: Payment Probability Model   (XGBoost)
Component 2: Channel Optimization Model  (Random Forest)
Component 3: NLP Sentiment Engine        (VADER fallback)
Component 4: NBA Decision Engine         (weighted scoring)
"""

import json
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import xgboost as xgb


# ─────────────────────────────────────────────
# 1. PAYMENT PROBABILITY MODEL
# ─────────────────────────────────────────────
class PaymentProbabilityModel:
    FEATURES = [
        "age", "salary", "bank_balance", "outstanding_amount",
        "days_past_due", "num_kids", "num_messages_sent",
        "num_attempts_before_success",
        "emp_employed", "emp_self_employed", "emp_part_time",
        "marital_married", "prev_strategy_plan",
    ]

    def __init__(self):
        self.model   = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42
        )
        self.trained = False

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["emp_employed"]       = (d["employment_status"] == "Employed").astype(int)
        d["emp_self_employed"]  = (d["employment_status"] == "Self-Employed").astype(int)
        d["emp_part_time"]      = (d["employment_status"] == "Part-time").astype(int)
        d["marital_married"]    = (d["marital_status"] == "Married").astype(int)
        d["prev_strategy_plan"] = (d["previous_strategy"] == "Payment Plan").astype(int)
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
    CHANNELS = ["SMS", "Email", "Call", "Chat"]
    FEATURES = [
        "age", "salary", "days_past_due", "outstanding_amount",
        "num_messages_sent", "num_attempts_before_success",
        "emp_employed", "emp_part_time", "emp_unemployed",
        "marital_married", "marital_single",
        "num_kids", "bank_balance",
        "sms_success", "email_success", "call_success", "chat_success",
    ]

    def __init__(self):
        self.model   = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
        self.le      = LabelEncoder()
        self.trained = False

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["emp_employed"]    = (d["employment_status"] == "Employed").astype(int)
        d["emp_part_time"]   = (d["employment_status"] == "Part-time").astype(int)
        d["emp_unemployed"]  = (d["employment_status"] == "Unemployed").astype(int)
        d["marital_married"] = (d["marital_status"] == "Married").astype(int)
        d["marital_single"]  = (d["marital_status"] == "Single").astype(int)

        def parse_ch(row):
            try:
                rates = json.loads(row) if isinstance(row, str) else row
                return (
                    rates.get("SMS", 0.25), rates.get("Email", 0.25),
                    rates.get("Call", 0.25), rates.get("Chat", 0.25),
                )
            except Exception:
                return (0.25, 0.25, 0.25, 0.25)

        parsed = d["channel_success_rates"].apply(parse_ch)
        d["sms_success"]   = parsed.apply(lambda x: x[0])
        d["email_success"] = parsed.apply(lambda x: x[1])
        d["call_success"]  = parsed.apply(lambda x: x[2])
        d["chat_success"]  = parsed.apply(lambda x: x[3])
        return d[self.FEATURES]

    def train(self, df: pd.DataFrame):
        X = self._engineer(df)
        y = self.le.fit_transform(df["final_successful_channel"])
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_tr, y_tr)
        print(f"[ChannelModel] Accuracy: {self.model.score(X_val, y_val):.3f}")
        self.trained = True

    def predict(self, customer: dict) -> dict:
        row  = pd.DataFrame([customer])
        X    = self._engineer(row)
        prob = self.model.predict_proba(X)[0]
        return {ch: round(float(p), 3) for ch, p in zip(self.le.classes_, prob)}


# ─────────────────────────────────────────────
# 3. NLP SENTIMENT ENGINE (VADER fallback)
# ─────────────────────────────────────────────
class NLPSentimentEngine:
    NEGATIVE_KEYWORDS = ["stop", "leave", "no", "can't", "won't", "never",
                         "harassment", "lawyer", "sue", "ridiculous", "impossible"]
    POSITIVE_KEYWORDS = ["okay", "fine", "yes", "sure", "understand", "agree",
                         "thank", "work", "plan", "help"]

    def __init__(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.analyzer  = SentimentIntensityAnalyzer()
            self.use_vader = True
        except ImportError:
            self.analyzer  = None
            self.use_vader = False

    def _customer_messages(self, chat: list) -> list:
        return [m["text"] for m in chat if m["role"] == "customer"]

    def analyze(self, chat_json: str) -> dict:
        try:
            chat = json.loads(chat_json)
        except Exception:
            return {"sentiment": 0.0, "tone": "neutral", "engagement": "low",
                    "willingness_to_pay": "possible", "stress_signals": [],
                    "recommended_approach": "No chat data.", "insight": "No chat data."}

        msgs = self._customer_messages(chat)
        if not msgs:
            return {"sentiment": 0.0, "tone": "neutral", "engagement": "low",
                    "willingness_to_pay": "possible", "stress_signals": [],
                    "recommended_approach": "No customer messages.", "insight": "No customer messages."}

        if self.use_vader:
            score = float(np.mean([self.analyzer.polarity_scores(t)["compound"] for t in msgs]))
        else:
            combined = " ".join(msgs).lower()
            neg = sum(1 for k in self.NEGATIVE_KEYWORDS if k in combined)
            pos = sum(1 for k in self.POSITIVE_KEYWORDS if k in combined)
            score = (pos - neg) / max(pos + neg, 1)

        tone       = "aggressive" if score < -0.3 else "empathetic" if score > 0.2 else "neutral"
        engagement = "high" if np.mean([len(m.split()) for m in msgs]) > 10 else "medium"

        return {
            "sentiment": round(score, 3), "tone": tone, "engagement": engagement,
            "willingness_to_pay": "possible", "stress_signals": [],
            "recommended_approach": "Use standard empathetic communication.",
            "insight": f"VADER analysis — tone is {tone}.",
        }


# ─────────────────────────────────────────────
# 4. NBA DECISION ENGINE
# ─────────────────────────────────────────────
class NBAEngine:
    def __init__(self, pay_model, ch_model, nlp_engine):
        self.pay = pay_model
        self.ch  = ch_model
        self.nlp = nlp_engine

    def _best_channel(self, ch_probs: dict, nlp_result: dict) -> str:
        tone = nlp_result.get("tone", "neutral")
        ch   = ch_probs.copy()
        if tone == "aggressive":
            ch["Call"]  = min(ch.get("Call", 0) + 0.40, 1.0)
            ch["Email"] = max(ch.get("Email", 0) - 0.20, 0.0)
        return max(ch, key=ch.get)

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
        if customer.get("days_past_due", 0) > 30 or pay_prob < 0.5 or nlp.get("tone") == "aggressive":
            return "Payment Plan"
        return "Direct Payment"

    def _recommend_tone(self, nlp: dict, dpd: int) -> str:
        tone    = nlp.get("tone", "neutral")
        stress  = nlp.get("stress_signals", [])
        insight = nlp.get("insight", "").lower()

        # Explicit refusal detected in stress signals or insight
        explicit_refusal = "resistance" in stress or "leave" in insight or "stop" in insight

        if tone == "aggressive" and (dpd > 14 or explicit_refusal):
            return "firm"
        if tone == "aggressive":
            return "empathetic"
        mapping = {"neutral": "reminder", "empathetic": "positive reinforcement"}
        return mapping.get(tone, "reminder")

    def recommend(self, customer: dict) -> dict:
        pay_prob   = self.pay.predict(customer)
        ch_probs   = self.ch.predict(customer)
        nlp_result = self.nlp.analyze(customer.get("chat_history", "[]"))
        dpd        = customer.get("days_past_due", 0)

        channel  = self._best_channel(ch_probs, nlp_result)
        timing   = self._recommend_timing(customer)
        strategy = self._recommend_strategy(customer, pay_prob, nlp_result)
        msg_tone = self._recommend_tone(nlp_result, dpd)

        return {
            "customer_id":            customer.get("customer_id", "—"),
            "payment_probability":    round(pay_prob * 100, 1),
            "recommended_channel":    channel,
            "channel_probabilities":  ch_probs,
            "recommended_timing":     timing,
            "recommended_strategy":   strategy,
            "message_tone":           msg_tone,
            "nlp_analysis":           nlp_result,
            "summary": (
                f"Contact via {channel} | {msg_tone} tone | {strategy} | "
                f"Payment prob: {pay_prob:.0%}"
            ),
        }

    def format_output(self, rec: dict) -> str:
        lines = [
            f"{'─'*50}",
            f"Customer ID      : {rec['customer_id']}",
            f"Pay probability  : {rec['payment_probability']}%",
            f"",
            f"Next Best Action",
            f"  Channel   : {rec['recommended_channel']}",
            f"  Timing    : {rec['recommended_timing']}",
            f"  Strategy  : {rec['recommended_strategy']}",
            f"  Tone      : {rec['message_tone']}",
            f"",
            f"NLP Insights",
            f"  Sentiment : {rec['nlp_analysis']['sentiment']:+.2f}",
            f"  Tone      : {rec['nlp_analysis']['tone']}",
            f"  Engagement: {rec['nlp_analysis']['engagement']}",
            f"  Insight   : {rec['nlp_analysis']['insight']}",
            f"{'─'*50}",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd
    df  = pd.read_csv("collections_data.csv")
    pay = PaymentProbabilityModel(); pay.train(df)
    ch  = ChannelOptimizationModel(); ch.train(df)
    nlp = NLPSentimentEngine()
    nba = NBAEngine(pay, ch, nlp)

    print("\n=== Sample Recommendations ===\n")
    for _, row in df.sample(5, random_state=7).iterrows():
        rec = nba.recommend(row.to_dict())
        print(nba.format_output(rec))