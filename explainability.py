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

    # Customer-contextual explanation templates per feature
    CONTEXT_TEMPLATES = {
        "bank_balance": {
            "decreases": lambda c: (
                f"Bank balance is €{c.get('bank_balance',0):,} — only "
                f"{c.get('bank_balance',0)/max(c.get('outstanding_amount',1),1):.0%} of the outstanding debt. "
                f"Insufficient funds to cover the full balance."
                if c.get('bank_balance',0) < c.get('outstanding_amount',0)
                else f"Bank balance of €{c.get('bank_balance',0):,} is low relative to outstanding debt of €{c.get('outstanding_amount',0):,}."
            ),
            "increases": lambda c: f"Bank balance of €{c.get('bank_balance',0):,} suggests sufficient funds to cover the outstanding amount.",
        },
        "outstanding_amount": {
            "decreases": lambda c: (
                f"Outstanding debt of €{c.get('outstanding_amount',0):,} is "
                f"{c.get('outstanding_amount',0)/max(c.get('salary',1),1):.1f}x the monthly salary — "
                f"a significant burden relative to income."
            ),
            "increases": lambda c: f"Outstanding amount of €{c.get('outstanding_amount',0):,} is manageable relative to monthly salary of €{c.get('salary',0):,}.",
        },
        "days_past_due": {
            "decreases": lambda c: f"Account is {c.get('days_past_due',0)} days past due — the longer overdue, the harder recovery becomes.",
            "increases": lambda c: (
                f"Only {c.get('days_past_due',0)} day(s) past due — very early stage, "
                f"high likelihood of payment before further escalation."
                if c.get('days_past_due',0) <= 5
                else f"{c.get('days_past_due',0)} days past due — still within recoverable range."
            ),
        },
        "salary": {
            "decreases": lambda c: f"Monthly salary of €{c.get('salary',0):,} may be insufficient to service the debt alongside other expenses.",
            "increases": lambda c: f"Monthly salary of €{c.get('salary',0):,} provides sufficient income to service the outstanding balance.",
        },
        "num_messages_sent": {
            "decreases": lambda c: f"{c.get('num_messages_sent',0)} messages sent without resolution — repeated contact without success reduces likelihood.",
            "increases": lambda c: f"Few contact attempts so far — customer has not yet been over-contacted.",
        },
        "num_attempts_before_success": {
            "decreases": lambda c: f"Required {c.get('num_attempts_before_success',0)} attempts previously — this customer typically needs multiple contacts.",
            "increases": lambda c: f"Previously resolved quickly — customer is likely to respond to first contact.",
        },
        "emp_employed": {
            "increases": lambda c: "Customer is in full-time employment — stable income source increases repayment likelihood.",
            "decreases": lambda c: "Customer is not in full-time employment — income stability is a concern.",
        },
        "emp_self_employed": {
            "decreases": lambda c: "Self-employed income is irregular — less predictable cash flow increases default risk.",
            "increases": lambda c: "Self-employment indicates active income generation.",
        },
        "emp_part_time": {
            "decreases": lambda c: "Part-time employment means reduced income — limited capacity to service debt.",
            "increases": lambda c: "Customer has part-time income contributing to repayment capacity.",
        },
        "marital_married": {
            "increases": lambda c: "Married customers statistically show higher repayment rates — dual income or shared financial responsibility.",
            "decreases": lambda c: "Marital status does not contribute positively to repayment likelihood in this case.",
        },
        "prev_strategy_plan": {
            "increases": lambda c: "Previously on a payment plan that succeeded — same strategy likely to work again.",
            "decreases": lambda c: "Previous payment plan did not result in full recovery.",
        },
        "age": {
            "increases": lambda c: f"Age {c.get('age',0)} is associated with higher financial stability and repayment reliability.",
            "decreases": lambda c: f"Age {c.get('age',0)} is associated with lower financial stability in this customer segment.",
        },
        "num_kids": {
            "decreases": lambda c: f"{c.get('num_kids',0)} dependent(s) increase financial pressure, reducing disposable income for debt repayment.",
            "increases": lambda c: f"Number of dependants does not negatively impact repayment likelihood here.",
        },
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
        sv      = self.shap_values(customer)
        results = []
        for label, value in list(sv.items())[:n]:
            direction = "increases" if value > 0 else "decreases"
            impact    = "strongly" if abs(value) > 0.15 else "moderately" if abs(value) > 0.05 else "slightly"

            # Find the feature key from label
            feat_key  = next((k for k, v in self.FEATURE_LABELS.items() if v == label), None)
            template  = self.CONTEXT_TEMPLATES.get(feat_key, {}).get(direction)

            if template:
                sentence = template(customer)
            else:
                sentence = f"{label} {impact} {direction} repayment likelihood."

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
        emp    = customer.get("employment_status", "")

        if emp == "Unemployed":
            traces["timing"] = (
                f"🕐 **Morning contact** recommended — customer is unemployed so there is "
                f"no salary date to optimise around. Morning hours have the highest answer rate."
            )
        elif "immediate" in timing.lower():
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