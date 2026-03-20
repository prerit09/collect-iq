"""
Explainability module for AI Collections system.
─────────────────────────────────────────────────
1. SHAPExplainer   — explains WHY the payment probability is what it is
2. NBATracer       — explains WHY each NBA decision was made (rule trace)
"""

import shap
import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
# 1. SHAP EXPLAINER (Payment Probability Model)
# ─────────────────────────────────────────────
class SHAPExplainer:
    """
    Wraps the trained PaymentProbabilityModel and computes SHAP values
    for a single customer, returning human-readable driver sentences.
    """

    FEATURE_LABELS = {
        "age":                        "Customer age",
        "salary":                     "Monthly salary",
        "bank_balance":               "Current bank balance",
        "outstanding_amount":         "Outstanding debt amount",
        "days_past_due":              "Days past due",
        "num_kids":                   "Number of dependants",
        "num_messages_sent":          "Messages sent so far",
        "num_attempts_before_success":"Previous contact attempts",
        "emp_employed":               "Employed full-time",
        "emp_self_employed":          "Self-employed",
        "emp_part_time":              "Part-time employment",
        "marital_married":            "Married status",
        "prev_strategy_plan":         "Previously on payment plan",
    }

    def __init__(self, pay_model):
        self.pay_model = pay_model
        self.explainer = shap.TreeExplainer(pay_model.model)

    def _engineer(self, customer: dict) -> pd.DataFrame:
        return self.pay_model._engineer(pd.DataFrame([customer]))

    def shap_values(self, customer: dict) -> dict:
        """Returns {feature_label: shap_value} sorted by absolute impact."""
        X          = self._engineer(customer)
        sv         = self.explainer.shap_values(X)
        # For binary XGBoost, shap_values returns a 2D array
        if isinstance(sv, list):
            sv = sv[1]
        values     = sv[0]
        feat_names = self.pay_model.FEATURES
        pairs      = sorted(
            zip(feat_names, values),
            key=lambda x: abs(x[1]), reverse=True
        )
        return {
            self.FEATURE_LABELS.get(f, f): round(float(v), 4)
            for f, v in pairs
        }

    def top_drivers(self, customer: dict, n: int = 4) -> list[dict]:
        """
        Returns top N factors driving the prediction as a list of dicts:
        [{ "factor", "direction", "impact", "sentence" }, ...]
        """
        sv      = self.shap_values(customer)
        results = []
        for label, value in list(sv.items())[:n]:
            direction = "increases" if value > 0 else "decreases"
            impact    = "strongly" if abs(value) > 0.15 else "moderately" if abs(value) > 0.05 else "slightly"
            sentence  = f"{label} {impact} {direction} repayment likelihood."
            results.append({
                "factor":    label,
                "direction": direction,
                "impact":    impact,
                "shap":      value,
                "sentence":  sentence,
            })
        return results


# ─────────────────────────────────────────────
# 2. NBA RULE TRACER
# ─────────────────────────────────────────────
class NBATracer:
    """
    Produces a human-readable explanation of every NBA decision:
    channel, timing, strategy, and message tone.
    """

    def trace(self, customer: dict, rec: dict) -> dict:
        nlp      = rec.get("nlp_analysis", {})
        ch_probs = rec.get("channel_probabilities", {})
        prob     = rec.get("payment_probability", 0)
        dpd      = customer.get("days_past_due", 0)
        tone     = nlp.get("tone", "neutral")
        wtp      = nlp.get("willingness_to_pay", "possible")
        channel  = rec.get("recommended_channel", "—")
        strategy = rec.get("recommended_strategy", "—")
        msg_tone = rec.get("message_tone", "—")

        traces = {}

        # ── Channel reasoning ────────────────────────────────────────────────
        sorted_ch  = sorted(ch_probs.items(), key=lambda x: x[1], reverse=True)
        top_model  = sorted_ch[0][0] if sorted_ch else channel
        runner_up  = sorted_ch[1] if len(sorted_ch) > 1 else None
        runner_str = f" over {runner_up[0]} ({runner_up[1]:.0%})" if runner_up else ""
        best_prob  = ch_probs.get(channel, 0)

        # Only show override message if model top channel differs from recommendation
        if tone == "aggressive" and top_model != channel and channel == "Call":
            traces["channel"] = (
                f"📡 **{channel}** recommended despite **{top_model}** having the highest "
                f"model probability — customer tone is aggressive, so a human call is "
                f"more effective for de-escalation."
            )
        else:
            traces["channel"] = (
                f"📡 **{channel}** recommended as the highest-probability channel "
                f"({best_prob:.0%} success likelihood){runner_str}."
            )

        # ── Timing reasoning ─────────────────────────────────────────────────
        timing = rec.get("recommended_timing", "—")
        sal_dt = customer.get("salary_payment_date", "—")
        if "immediate" in timing.lower():
            traces["timing"] = (
                f"🕐 **Immediate contact** recommended — salary has already been credited, "
                f"making this the optimal payment window."
            )
        elif "salary" in timing.lower() or "after salary" in timing.lower():
            traces["timing"] = (
                f"🕐 **Timing** set to post-salary ({sal_dt}) because customers are "
                f"statistically more likely to pay when funds have just been credited."
            )
        else:
            traces["timing"] = (
                f"🕐 **Timing** deferred to salary date ({sal_dt}) — "
                f"contacting before salary credit has lower success probability."
            )

        # ── Strategy reasoning ───────────────────────────────────────────────
        reasons = []
        if dpd > 30:
            reasons.append(f"{dpd} days past due")
        if prob < 50:
            reasons.append(f"low payment probability ({prob}%)")
        if tone == "aggressive":
            reasons.append("resistant customer tone")
        if wtp == "unlikely":
            reasons.append("low willingness to pay detected")

        if strategy == "Payment Plan":
            reason_str = " and ".join(reasons) if reasons else "customer financial profile"
            traces["strategy"] = (
                f"💳 **Payment Plan** recommended due to {reason_str} — "
                f"smaller instalments increase the chance of at least partial recovery."
            )
        else:
            traces["strategy"] = (
                f"💳 **Direct Payment** recommended — payment probability is strong ({prob}%) "
                f"and the customer shows willingness to pay in full."
            )

        # ── Message tone reasoning ───────────────────────────────────────────
        tone_map = {
            "empathetic":             "customer shows early frustration — a softer approach helps de-escalate before taking further action",
            "reminder":               "customer tone is neutral — a factual reminder is most effective",
            "positive reinforcement": "customer is cooperative — reinforcing positive behaviour increases follow-through",
            "firm":                   "customer has explicitly refused contact and/or is significantly overdue — a firm legal-notice tone is appropriate",
        }
        reason = tone_map.get(msg_tone, "based on communication history")
        traces["message_tone"] = (
            f"💬 **{msg_tone.capitalize()} tone** chosen because {reason}."
        )

        return traces


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd
    from ai_engine import PaymentProbabilityModel, ChannelOptimizationModel, NBAEngine
    from nlp_hf import HuggingFaceNLPEngine

    df  = pd.read_csv("collections_data.csv")
    pay = PaymentProbabilityModel(); pay.train(df)
    ch  = ChannelOptimizationModel(); ch.train(df)
    nlp = HuggingFaceNLPEngine()
    nba = NBAEngine(pay, ch, nlp)

    shap_exp = SHAPExplainer(pay)
    tracer   = NBATracer()

    customer = df.sample(1, random_state=5).iloc[0].to_dict()
    rec      = nba.recommend(customer)

    print(f"\nCustomer: {customer['customer_id']}")
    print(f"Payment probability: {rec['payment_probability']}%\n")

    print("── SHAP Drivers ──")
    for d in shap_exp.top_drivers(customer):
        print(f"  {d['sentence']}")

    print("\n── NBA Decision Trace ──")
    for key, explanation in tracer.trace(customer, rec).items():
        clean = explanation.replace("**", "")
        print(f"  {clean}")