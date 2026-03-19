"""
Synthetic data generator for AI-powered collections system.
Generates realistic customer profiles, financial data, interaction history,
and chat transcripts for model training and demo purposes.
"""

import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
N = 1000  # number of customers
CHANNELS = ["SMS", "Email", "Call", "Chat"]
STRATEGIES = ["Direct Payment", "Payment Plan"]
TONES = ["empathetic", "neutral", "firm"]

CHAT_TEMPLATES = {
    "cooperative": [
        ("agent", "Hi {name}, you have an outstanding balance of {amount}. Can we arrange payment?"),
        ("customer", "Yes, I know. I get paid on {date}. Can I pay then?"),
        ("agent", "Of course! We can schedule it for {date}. Does that work?"),
        ("customer", "That works. Thank you for understanding."),
    ],
    "resistant": [
        ("agent", "Hi {name}, your account is {dpd} days past due. Please arrange payment."),
        ("customer", "I don't have money right now. Stop calling me."),
        ("agent", "We understand, we can offer a payment plan to help."),
        ("customer", "I said I don't have money. Leave me alone."),
    ],
    "negotiating": [
        ("agent", "Hi {name}, can we discuss your outstanding balance of {amount}?"),
        ("customer", "I can only pay half right now. The rest next month."),
        ("agent", "We can work with that. A payment plan would split it into installments."),
        ("customer", "Okay, but make the installments small. I'm tight on cash."),
        ("agent", "Understood, let's set up a plan that works for you."),
        ("customer", "Fine. But I need it in writing."),
    ],
    "unresponsive": [
        ("agent", "Hi {name}, this is a reminder about your overdue balance."),
        ("customer", "Who is this?"),
        ("agent", "This is {company}. You have an outstanding amount of {amount}."),
        ("customer", "I'll call you back."),
    ],
}

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def random_date(start_days_ago=60, end_days_ago=1):
    base = datetime.today()
    delta = random.randint(end_days_ago, start_days_ago)
    return (base - timedelta(days=delta)).strftime("%Y-%m-%d")

def salary_date():
    day = random.choice([1, 5, 10, 15, 25, 28])
    today = datetime.today()
    dt = today.replace(day=min(day, 28))
    if dt < today:
        # next month
        if today.month == 12:
            dt = dt.replace(year=today.year + 1, month=1)
        else:
            dt = dt.replace(month=today.month + 1)
    return dt.strftime("%Y-%m-%d")

def build_chat(profile):
    style = random.choices(
        ["cooperative", "resistant", "negotiating", "unresponsive"],
        weights=[0.35, 0.25, 0.25, 0.15]
    )[0]
    template = CHAT_TEMPLATES[style]
    messages = []
    for role, text in template:
        filled = text.format(
            name=profile["first_name"],
            amount=f"${profile['outstanding_amount']:,.0f}",
            dpd=profile["days_past_due"],
            date=profile["salary_payment_date"],
            company="Collections Co.",
        )
        messages.append({"role": role, "text": filled})
    return json.dumps(messages), style

def channel_success_history(final_channel, dpd):
    """Generate plausible channel success rates based on final successful channel."""
    base = {"SMS": 0.3, "Email": 0.2, "Call": 0.25, "Chat": 0.25}
    # boost the winning channel
    base[final_channel] += 0.3
    # normalize
    total = sum(base.values())
    return {k: round(v / total, 2) for k, v in base.items()}

# ─────────────────────────────────────────────
# Main generation
# ─────────────────────────────────────────────
first_names = ["Alice","Bob","Carlos","Diana","Evan","Fatima","George","Hana",
               "Ivan","Julia","Kevin","Laura","Mike","Nina","Omar","Paula",
               "Quincy","Rosa","Sam","Tina","Umar","Vera","Will","Xena","Yusuf","Zoe"]
last_names  = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller",
               "Davis","Wilson","Moore","Taylor","Anderson","Thomas","Jackson"]
employment_statuses = ["Employed", "Self-Employed", "Unemployed", "Part-time"]
marital_statuses    = ["Single", "Married", "Divorced", "Widowed"]

records = []

for i in range(N):
    cid    = f"CUST{10000 + i}"
    fname  = random.choice(first_names)
    lname  = random.choice(last_names)
    age    = int(np.clip(np.random.normal(38, 12), 22, 70))
    emp    = random.choices(employment_statuses, weights=[0.55, 0.2, 0.15, 0.1])[0]
    salary = 0
    if emp in ("Employed", "Self-Employed"):
        salary = int(np.clip(np.random.normal(4500, 1800), 1200, 15000))
    elif emp == "Part-time":
        salary = int(np.clip(np.random.normal(2000, 700), 800, 4000))
    marital   = random.choice(marital_statuses)
    kids      = int(np.clip(np.random.poisson(1.2), 0, 5))
    balance   = int(np.clip(np.random.normal(1800, 1200), 0, 8000))
    sal_date  = salary_date()
    owed      = int(np.clip(np.random.exponential(1500), 200, 12000))
    dpd       = int(np.clip(np.random.exponential(25), 1, 120))

    channels_used   = random.sample(CHANNELS, k=random.randint(1, 4))
    final_channel   = random.choice(channels_used)
    ch_success      = channel_success_history(final_channel, dpd)
    n_messages      = random.randint(2, 20)
    n_attempts      = random.randint(1, n_messages)
    prev_strategy   = random.choice(STRATEGIES)

    # Payment success: higher prob if employed, low DPD, high balance, cooperative
    pay_prob = (
        0.3
        + (0.2 if emp == "Employed" else 0.05 if emp == "Self-Employed" else 0)
        + (0.15 if dpd < 15 else -0.1 if dpd > 60 else 0)
        + (0.1  if balance > salary * 0.3 else 0)
        - (0.05 * kids)
    )
    pay_prob = float(np.clip(pay_prob, 0.05, 0.95))
    paid = int(random.random() < pay_prob)

    profile = {
        "customer_id": cid, "first_name": fname, "last_name": lname,
        "age": age, "salary": salary, "employment_status": emp,
        "marital_status": marital, "num_kids": kids,
        "bank_balance": balance, "salary_payment_date": sal_date,
        "outstanding_amount": owed, "days_past_due": dpd,
        "channels_used": json.dumps(channels_used),
        "channel_success_rates": json.dumps(ch_success),
        "final_successful_channel": final_channel,
        "num_messages_sent": n_messages,
        "num_attempts_before_success": n_attempts,
        "previous_strategy": prev_strategy,
        "payment_success": paid,
    }

    chat_json, chat_style = build_chat(profile)
    profile["chat_history"] = chat_json
    profile["chat_style_label"] = chat_style  # ground truth for NLP training

    records.append(profile)

df = pd.DataFrame(records)
df.to_csv("collections_data.csv", index=False)
print(f"✅ Generated {len(df)} records → collections_data.csv")
print(df[["customer_id","employment_status","days_past_due","outstanding_amount","payment_success"]].head(8).to_string(index=False))
print(f"\nPayment success rate: {df['payment_success'].mean():.1%}")
print(f"Avg outstanding amount: ${df['outstanding_amount'].mean():,.0f}")
print(f"Avg days past due: {df['days_past_due'].mean():.1f}")