"""
AI Collections Engine
─────────────────────
1. PaymentProbabilityModel   — XGBoost, predicts repayment likelihood
2. ChannelOptimizationModel  — Random Forest, best communication channel
3. NLPSentimentEngine        — VADER fallback sentiment analysis
4. NBAEngine                 — Next Best Action decision layer
5. EarlyDistressModel        — Rule-based 0-100 risk scorer
"""

import json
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
                return (rates.get("SMS",0.25), rates.get("Email",0.25),
                        rates.get("Call",0.25), rates.get("Chat",0.25))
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
    NEGATIVE_KEYWORDS = ["stop","leave","no","can't","won't","never",
                         "harassment","lawyer","sue","ridiculous","impossible"]
    POSITIVE_KEYWORDS = ["okay","fine","yes","sure","understand","agree",
                         "thank","work","plan","help"]

    def __init__(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.analyzer  = SentimentIntensityAnalyzer()
            self.use_vader = True
        except ImportError:
            self.analyzer  = None
            self.use_vader = False

    def analyze(self, chat_json: str) -> dict:
        try:
            chat = json.loads(chat_json)
        except Exception:
            return {"sentiment":0.0,"tone":"neutral","engagement":"low",
                    "willingness_to_pay":"possible","stress_signals":[],
                    "recommended_approach":"No chat data.","insight":"No chat data."}

        msgs = [m["text"] for m in chat if m["role"] == "customer"]
        if not msgs:
            return {"sentiment":0.0,"tone":"neutral","engagement":"low",
                    "willingness_to_pay":"possible","stress_signals":[],
                    "recommended_approach":"No customer messages.","insight":"No customer messages."}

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
        emp = customer.get("employment_status", "")

        if emp == "Unemployed":
            return "Contact during morning hours (10:00–12:00) — no salary date applicable"

        try:
            sal_dt  = datetime.strptime(customer["salary_payment_date"], "%Y-%m-%d")
            days_to = (sal_dt - datetime.today()).days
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
        explicit_refusal = "resistance" in stress or "leave" in insight or "stop" in insight
        if tone == "aggressive" and (dpd > 14 or explicit_refusal):
            return "firm"
        if tone == "aggressive":
            return "empathetic"
        return {"neutral": "reminder", "empathetic": "positive reinforcement"}.get(tone, "reminder")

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
            "customer_id":           customer.get("customer_id", "—"),
            "payment_probability":   round(pay_prob * 100, 1),
            "recommended_channel":   channel,
            "channel_probabilities": ch_probs,
            "recommended_timing":    timing,
            "recommended_strategy":  strategy,
            "message_tone":          msg_tone,
            "nlp_analysis":          nlp_result,
            "summary": f"Contact via {channel} | {msg_tone} tone | {strategy} | {pay_prob:.0%}",
        }

    def format_output(self, rec: dict) -> str:
        return "\n".join([
            f"{'─'*50}",
            f"Customer       : {rec['customer_id']}",
            f"Pay probability: {rec['payment_probability']}%",
            f"Channel        : {rec['recommended_channel']}",
            f"Strategy       : {rec['recommended_strategy']}",
            f"Tone           : {rec['message_tone']}",
            f"Timing         : {rec['recommended_timing']}",
            f"{'─'*50}",
        ])


# ─────────────────────────────────────────────
# 5. EARLY DISTRESS MODEL
# ─────────────────────────────────────────────
class EarlyDistressModel:
    """
    Transparent rule-based risk scorer (0-100).
    Each factor contributes weighted points — fully explainable.

    Risk tiers:
        0–30  → Low    (monitor monthly)
        31–60 → Medium (send reminder)
        61–100→ High   (urgent — escalate to NBA)
    """

    SPENDING_THRESHOLDS = {
        "gambling":  {"high": 0.15, "medium": 0.05,  "label": "Gambling",              "weight": 3.0},
        "shopping":  {"high": 0.35, "medium": 0.20,  "label": "Discretionary shopping","weight": 1.5},
        "travel":    {"high": 0.20, "medium": 0.10,  "label": "Travel",                "weight": 1.2},
        "dining":    {"high": 0.20, "medium": 0.12,  "label": "Dining out",            "weight": 1.0},
        "utilities": {"high": 0.35, "medium": 0.25,  "label": "Utilities/bills",       "weight": 0.5},
        "other":     {"high": 0.30, "medium": 0.15,  "label": "Other",                 "weight": 0.8},
    }

    def train(self, df: pd.DataFrame):
        print(f"[DistressModel] Rule-based scorer loaded — no training required ({len(df)} records available).")

    def _analyse_spending(self, customer: dict) -> dict:
        try:
            profile = json.loads(customer.get("spending_profile_json", "{}"))
        except Exception:
            profile = {}

        if not profile:
            return {"categories": [], "dominant_risk": None, "spending_score": 0}

        categories       = []
        total_risk_score = 0

        for key, thresholds in self.SPENDING_THRESHOLDS.items():
            ratio = profile.get(key, 0)
            if ratio >= thresholds["high"]:
                tier   = "high"
                points = thresholds["weight"] * 10
            elif ratio >= thresholds["medium"]:
                tier   = "medium"
                points = thresholds["weight"] * 4
            else:
                tier   = "low"
                points = 0

            categories.append({
                "key":    key,
                "label":  thresholds["label"],
                "ratio":  ratio,
                "tier":   tier,
                "points": points,
            })
            total_risk_score += points

        categories.sort(key=lambda x: x["points"], reverse=True)
        dominant = next((c for c in categories if c["tier"] != "low"), None)

        return {
            "categories":    categories,
            "dominant_risk": dominant,
            "spending_score": round(min(total_risk_score, 30), 1),
        }

    def _top_risk_drivers(self, customer: dict) -> list:
        drivers = []
        trend   = customer.get("payment_delay_trend", 0)
        miss    = customer.get("missed_payment_count", 0)
        iti     = customer.get("installment_to_income", 0)
        btd     = customer.get("balance_to_debt_ratio", 1)
        risky   = customer.get("risky_spending_score", 0)
        freq    = customer.get("late_payment_frequency", 0)
        emp     = customer.get("employment_status", "")
        salary  = customer.get("salary", 1)
        balance = customer.get("bank_balance", 0)
        owed    = customer.get("outstanding_amount", 0)

        if trend > 3:
            drivers.append(f"Payment delays worsening rapidly (+{trend:.1f} days/month)")
        elif trend > 1:
            drivers.append(f"Payment delays gradually increasing (+{trend:.1f} days/month)")
        if miss > 1:
            drivers.append(f"{miss} missed payments (>30 days late) in last 6 months")
        if iti > 0.40:
            drivers.append(f"Instalment is {iti:.0%} of monthly salary — leaves little headroom")
        if btd < 0.10:
            drivers.append(f"Bank balance covers only {btd:.0%} of outstanding debt")
        if balance < salary * 0.15:
            drivers.append(f"Very low bank balance (€{balance:,}) relative to salary")
        if risky > 0.60:
            drivers.append(f"High-risk spending patterns detected ({risky:.0%} score)")
        if freq > 0.80 and trend > 1:
            drivers.append(f"Late in {freq:.0%} of months with a worsening trend")
        if emp == "Unemployed":
            drivers.append("Currently unemployed — no regular income")

        if not drivers:
            drivers.append("No significant individual risk factors detected")
        return drivers[:4]

    def predict(self, customer: dict) -> dict:
        emp     = customer.get("employment_status", "")
        salary  = max(customer.get("salary", 1), 1)
        balance = customer.get("bank_balance", 0)
        owed    = max(customer.get("outstanding_amount", 1), 1)
        iti     = customer.get("installment_to_income", 0)
        btd     = customer.get("balance_to_debt_ratio", 1)
        risky   = customer.get("risky_spending_score", 0)
        trend   = customer.get("payment_delay_trend", 0)
        miss    = customer.get("missed_payment_count", 0)
        freq    = customer.get("late_payment_frequency", 0)
        cons    = customer.get("payment_consistency", 1)

        score = 0

        # Employment (max 25pts)
        score += {"Unemployed":25,"Part-time":12,"Self-Employed":6,"Employed":0}.get(emp, 0)

        # Instalment burden (max 20pts)
        if iti > 0.60:    score += 20
        elif iti > 0.40:  score += 14
        elif iti > 0.25:  score += 8
        elif iti > 0.15:  score += 3

        # Balance buffer (max 15pts)
        bal_ratio = balance / salary
        if bal_ratio < 0.10:   score += 15
        elif bal_ratio < 0.30: score += 10
        elif bal_ratio < 0.60: score += 5
        elif bal_ratio > 2.0:  score -= 5

        # Payment delay trend (max 20pts)
        if trend > 5:     score += 20
        elif trend > 3:   score += 14
        elif trend > 1.5: score += 8
        elif trend > 0.5: score += 4
        elif trend < -1:  score -= 3

        # Missed payments (max 15pts)
        score += min(miss * 7, 15)

        # Late frequency — only meaningful with bad trend (max 8pts)
        if freq > 0.80 and trend > 1:   score += 8
        elif freq > 0.60 and trend > 0.5: score += 4

        # Risky spending (max 10pts)
        if risky > 0.70:   score += 10
        elif risky > 0.50: score += 6
        elif risky > 0.35: score += 3

        # Payment consistency (max 5pts)
        if cons < 0.25:   score += 5
        elif cons < 0.40: score += 2

        # Green flag deductions
        if btd > 3.0:                          score -= 10
        elif btd > 1.5:                        score -= 5
        if balance > salary * 2.0:             score -= 8
        if iti < 0.10 and miss == 0:           score -= 5
        if emp == "Employed" and owed < salary * 0.3: score -= 5

        # Spending pattern contribution (max +15pts)
        spending_analysis = self._analyse_spending(customer)
        score += int(spending_analysis["spending_score"] * 0.5)

        score = int(np.clip(score, 0, 100))
        tier  = "Low" if score <= 30 else "Medium" if score <= 60 else "High"

        red_flags = sum([
            emp == "Unemployed",
            balance < salary * 0.10,
            iti > 0.50,
            btd < 0.10,
            risky > 0.55,
            miss >= 2,
            trend > 4,
        ])
        green_flags = sum([
            btd > 2.0,
            balance > salary * 1.5,
            iti < 0.15,
            emp == "Employed" and owed < salary * 0.5,
            miss == 0 and trend < 1.0,
        ])

        return {
            "risk_score":        score,
            "risk_tier":         tier,
            "default_prob":      round(score / 100, 3),
            "action":            {
                "Low":    "No action required — monitor monthly.",
                "Medium": "Send a friendly payment reminder via preferred channel.",
                "High":   "Urgent intervention — escalate to NBA engine immediately.",
            }[tier],
            "top_drivers":       self._top_risk_drivers(customer),
            "red_flags":         red_flags,
            "green_flags":       green_flags,
            "spending_analysis": spending_analysis,
        }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df     = pd.read_csv("collections_data.csv")
    df_ed  = pd.read_csv("early_distress_data.csv")

    pay = PaymentProbabilityModel(); pay.train(df)
    ch  = ChannelOptimizationModel(); ch.train(df)

    try:
        from nlp_hf import HuggingFaceNLPEngine
        nlp = HuggingFaceNLPEngine()
    except Exception:
        nlp = NLPSentimentEngine()

    nba      = NBAEngine(pay, ch, nlp)
    distress = EarlyDistressModel(); distress.train(df_ed)

    print("\n=== Sample NBA Recommendations ===")
    for _, row in df.sample(3, random_state=7).iterrows():
        rec = nba.recommend(row.to_dict())
        print(nba.format_output(rec))

    print("\n=== Sample Early Distress Scores ===")
    for _, row in df_ed.sample(3, random_state=7).iterrows():
        d = distress.predict(row.to_dict())
        print(f"{row['customer_id']} | Score: {d['risk_score']} | Tier: {d['risk_tier']} | {d['top_drivers'][0]}")