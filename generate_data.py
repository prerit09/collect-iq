"""
Two-stage AI Collections Pipeline — Data Generator
────────────────────────────────────────────────────

STAGE 1: Early Distress Detection
  - Customers who ARE paying but showing warning signs
  - Features: payment delay trend, spending behaviour, financial ratios
  - Target: will_default (0/1) — did they eventually stop paying?

STAGE 2: Collections NBA
  - Customers who have ALREADY stopped paying (DPD > 0)
  - Features: interaction history, chat sentiment, channel success
  - Target: payment_success (0/1) — did collections recover the payment?

In production: Stage 1 feeds Stage 2 when a customer crosses the threshold.
"""

import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

N_EARLY      = 700   # customers in early detection pool
N_COLLECTIONS = 700  # customers already in collections

CHANNELS   = ["SMS", "Email", "Call", "Chat"]
STRATEGIES = ["Direct Payment", "Payment Plan"]

# ─────────────────────────────────────────────
# European demographics
# ─────────────────────────────────────────────
COUNTRIES = {
    "Germany":     {"weight":0.20,"salary_mean":3800,"salary_std":1200,"salary_min":1600,"salary_max":9000,
                    "first_names":["Lukas","Jonas","Leon","Emma","Mia","Hannah","Klaus","Petra","Hans","Ingrid"],
                    "last_names":["Müller","Schmidt","Schneider","Fischer","Weber","Meyer"]},
    "France":      {"weight":0.18,"salary_mean":2900,"salary_std":1000,"salary_min":1400,"salary_max":7500,
                    "first_names":["Lucas","Hugo","Nathan","Emma","Léa","Manon","Pierre","Marie","Jean","Sophie"],
                    "last_names":["Martin","Bernard","Dubois","Thomas","Robert","Petit"]},
    "Spain":       {"weight":0.15,"salary_mean":2200,"salary_std":800,"salary_min":1080,"salary_max":6000,
                    "first_names":["Alejandro","Pablo","Daniel","Lucía","María","Carmen","Antonio","José","Elena","Sofía"],
                    "last_names":["García","Martínez","López","Sánchez","González","Pérez"]},
    "Italy":       {"weight":0.15,"salary_mean":2100,"salary_std":750,"salary_min":1000,"salary_max":6000,
                    "first_names":["Marco","Luca","Matteo","Sofia","Giulia","Martina","Giuseppe","Giovanni","Maria","Anna"],
                    "last_names":["Rossi","Ferrari","Russo","Bianchi","Romano","Colombo"]},
    "Netherlands": {"weight":0.12,"salary_mean":3500,"salary_std":1100,"salary_min":1700,"salary_max":8500,
                    "first_names":["Daan","Sem","Finn","Emma","Julia","Anna","Jan","Pieter","Marieke","Jeroen"],
                    "last_names":["de Jong","Jansen","de Vries","van den Berg","Bakker","Visser"]},
    "Poland":      {"weight":0.12,"salary_mean":1800,"salary_std":600,"salary_min":800,"salary_max":5000,
                    "first_names":["Jakub","Mateusz","Bartosz","Zofia","Julia","Natalia","Piotr","Tomasz","Anna","Maria"],
                    "last_names":["Kowalski","Wiśniewski","Wójcik","Kamiński","Lewandowski","Szymański"]},
    "Portugal":    {"weight":0.08,"salary_mean":1600,"salary_std":550,"salary_min":760,"salary_max":4500,
                    "first_names":["João","Pedro","Miguel","Ana","Beatriz","Sofia","António","Manuel","Maria","Catarina"],
                    "last_names":["Silva","Santos","Ferreira","Pereira","Oliveira","Costa"]},
}

EMPLOYMENT_STATUSES = ["Employed","Self-Employed","Unemployed","Part-time"]
MARITAL_STATUSES    = ["Single","Married","Divorced","Widowed"]

CHAT_TEMPLATES = {
    "cooperative": [
        ("agent",    "Hello {name}, you have an outstanding balance of €{amount}. Can we arrange payment?"),
        ("customer", "Yes, I'm aware. I get paid on {date}. Can I pay then?"),
        ("agent",    "Of course! We can schedule it for {date}. Does that work?"),
        ("customer", "That works perfectly. Thank you for understanding."),
    ],
    "resistant": [
        ("agent",    "Hello {name}, your account is {dpd} days past due. Please arrange payment."),
        ("customer", "I don't have the money right now. Please stop contacting me."),
        ("agent",    "We understand. We can offer a payment plan to help ease the burden."),
        ("customer", "I told you I don't have money. Leave me alone."),
    ],
    "negotiating": [
        ("agent",    "Hello {name}, can we discuss your outstanding balance of €{amount}?"),
        ("customer", "I can only pay half now. The rest I can manage next month."),
        ("agent",    "We can work with that. A payment plan would split it into manageable instalments."),
        ("customer", "Okay, but the instalments need to be small. I'm very tight on cash."),
        ("agent",    "Understood, let's set up a plan that works for your situation."),
        ("customer", "Fine. But I need confirmation in writing."),
    ],
    "unresponsive": [
        ("agent",    "Hello {name}, this is a reminder about your overdue balance of €{amount}."),
        ("customer", "Who is this?"),
        ("agent",    "This is Collections Europe. You have an outstanding amount of €{amount}."),
        ("customer", "I'll call you back later."),
    ],
    "hardship": [
        ("agent",    "Hello {name}, we're reaching out about your balance of €{amount}."),
        ("customer", "I've been having a really difficult time. I lost my job two months ago."),
        ("agent",    "I'm sorry to hear that. We have options to support customers in financial hardship."),
        ("customer", "I genuinely want to pay but I just can't right now. Maybe a very small amount monthly?"),
        ("agent",    "Absolutely, let's look at the minimum viable plan for your situation."),
        ("customer", "Thank you. I appreciate you being understanding."),
    ],
}

# ─────────────────────────────────────────────
# Helpers — shared
# ─────────────────────────────────────────────
country_names   = list(COUNTRIES.keys())
country_weights = [COUNTRIES[c]["weight"] for c in country_names]

def pick_country():
    return random.choices(country_names, weights=country_weights)[0]

def make_salary(country, emp):
    cfg = COUNTRIES[country]
    if emp in ("Employed","Self-Employed"):
        s = int(np.clip(np.random.normal(cfg["salary_mean"], cfg["salary_std"]),
                        cfg["salary_min"], cfg["salary_max"]))
        return int(s * random.uniform(0.7, 1.3)) if emp == "Self-Employed" else s
    elif emp == "Part-time":
        return int(np.clip(np.random.normal(cfg["salary_mean"]*0.45, cfg["salary_std"]*0.4),
                           cfg["salary_min"]*0.4, cfg["salary_mean"]))
    else:
        return int(np.clip(np.random.normal(cfg["salary_mean"]*0.25, 200), 400, cfg["salary_mean"]*0.35))

def salary_date():
    day   = random.choice([1,5,10,15,25,28])
    today = datetime.today()
    dt    = today.replace(day=min(day,28))
    if dt < today:
        dt = dt.replace(month=today.month%12+1) if today.month < 12 \
             else dt.replace(year=today.year+1, month=1)
    return dt.strftime("%Y-%m-%d")

def make_base_profile(cid, stage_prefix=""):
    country = pick_country()
    cfg     = COUNTRIES[country]
    emp     = random.choices(EMPLOYMENT_STATUSES, weights=[0.52,0.18,0.18,0.12])[0]
    salary  = make_salary(country, emp)
    return {
        "customer_id":     f"{stage_prefix}{cid}",
        "first_name":      random.choice(cfg["first_names"]),
        "last_name":       random.choice(cfg["last_names"]),
        "country":         country,
        "age":             int(np.clip(np.random.normal(40,13), 22, 72)),
        "salary":          salary,
        "employment_status": emp,
        "marital_status":  random.choice(MARITAL_STATUSES),
        "num_kids":        int(np.clip(np.random.poisson(1.1), 0, 5)),
        "salary_payment_date": salary_date(),
    }

# ─────────────────────────────────────────────
# STAGE 1 helpers — Early Distress
# ─────────────────────────────────────────────
def generate_payment_history(will_default: bool, emp: str) -> list:
    """
    6-month payment delay history.
    Non-defaulters: mostly low, stable delays.
    Defaulters: increasing trend — the key signal.
    """
    if will_default:
        # Worsening trend
        base = random.randint(0, 5)
        history = [max(0, base + i * random.randint(1,4) + random.randint(-1,3))
                   for i in range(6)]
    else:
        # Stable or improving
        base = random.randint(0, 8)
        history = [max(0, base + random.randint(-3, 3)) for _ in range(6)]
        history = [min(h, 15) for h in history]  # cap at 15 for non-defaulters
    return history

def compute_distress_features(history: list, salary: int, owed: float,
                               balance: int, emp: str, installment: int = 0) -> dict:
    arr  = np.array(history, dtype=float)
    x    = np.arange(len(arr))
    slope = float(np.polyfit(x, arr, 1)[0]) if len(arr) > 1 else 0.0

    late_freq   = float(np.mean(arr > 3))          # >3 days late counts as late
    missed      = int(np.sum(arr > 30))
    dti         = round(owed / max(salary * 12, 1), 3)   # debt vs annual income
    iti         = round(installment / max(salary, 1), 3)  # installment vs monthly salary
    btd         = round(balance / max(owed, 1), 3)
    std_        = float(np.std(arr))
    mean_       = float(np.mean(arr))
    consistency = round(float(np.clip(1 - std_ / max(mean_, 1), 0, 1)), 3)

    risky_base  = random.uniform(0, 0.3)
    risky_score = round(min(1.0, risky_base
        + (0.3 if arr[-1] > 30 else 0)
        + (0.2 if iti > 0.4 else 0)       # installment > 40% of salary is risky
        + (0.2 if emp == "Unemployed" else 0)
        + random.uniform(0, 0.15)), 3)

    # Spending pattern profile (named categories)
    gambling  = round(random.uniform(0, 0.10) + (0.35 if risky_score > 0.65 else 0.10 if risky_score > 0.40 else 0), 3)
    shopping  = round(random.uniform(0.05, 0.25) + (0.15 if risky_score > 0.50 else 0), 3)
    travel    = round(random.uniform(0, 0.08) + (0.10 if risky_score > 0.55 else 0), 3)
    dining    = round(random.uniform(0.03, 0.15), 3)
    utilities = round(random.uniform(0.10, 0.30), 3)
    other     = round(max(0, 1.0 - gambling - shopping - travel - dining - utilities), 3)

    spending_profile = json.dumps({
        "gambling":  round(gambling, 3),
        "shopping":  round(min(shopping, 0.40), 3),
        "travel":    round(travel, 3),
        "dining":    round(dining, 3),
        "utilities": round(utilities, 3),
        "other":     round(other, 3),
    })
    trend_score = round(float(np.clip((slope + 5) / 10, 0, 1)), 3)

    return {
        "payment_delay_trend":      round(slope, 3),
        "late_payment_frequency":   round(late_freq, 3),
        "missed_payment_count":     missed,
        "debt_to_income_ratio":     dti,
        "installment_to_income":    iti,
        "balance_to_debt_ratio":    btd,
        "payment_consistency":      consistency,
        "risky_spending_score":     risky_score,
        "spending_profile_json":    spending_profile,
        "trend_score":              trend_score,
        "payment_history_json":     json.dumps([int(h) for h in history]),
    }

# ─────────────────────────────────────────────
# STAGE 2 helpers — Collections
# ─────────────────────────────────────────────
def channel_success_history(final_channel):
    base = {ch: random.uniform(0.15, 0.35) for ch in CHANNELS}
    base[final_channel] += random.uniform(0.10, 0.20)
    total = sum(base.values())
    return {k: round(v / total, 2) for k, v in base.items()}

def build_chat(profile):
    weights = [0.30, 0.20, 0.25, 0.10, 0.15]
    if profile["employment_status"] == "Unemployed":
        weights = [0.15, 0.25, 0.20, 0.10, 0.30]
    elif profile.get("days_past_due", 0) > 45:
        weights = [0.20, 0.30, 0.20, 0.15, 0.15]
    style    = random.choices(list(CHAT_TEMPLATES.keys()), weights=weights)[0]
    messages = []
    for role, text in CHAT_TEMPLATES[style]:
        filled = text.format(
            name=profile["first_name"],
            amount=f"{profile.get('outstanding_amount',0):,.0f}",
            dpd=profile.get("days_past_due", 0),
            date=profile["salary_payment_date"],
            company="Collections Europe",
        )
        messages.append({"role": role, "text": filled})
    return json.dumps(messages), style

# ─────────────────────────────────────────────
# STAGE 1 — Generate early distress dataset
# ─────────────────────────────────────────────
early_records = []

for i in range(N_EARLY):
    p      = make_base_profile(10000 + i, "ED-")
    salary = p["salary"]
    emp    = p["employment_status"]
    cfg    = COUNTRIES[p["country"]]

    balance = int(np.clip(np.random.normal(salary*0.5, salary*0.3), 0, salary*3))
    owed    = int(np.clip(np.random.exponential(cfg["salary_mean"]*0.4), 150, cfg["salary_mean"]*4))

    # Will this customer default? Driven by financial stress signals
    iti_val = int(owed / random.randint(6, 24)) / max(salary, 1)
    default_prob = (
        0.10
        + (0.35 if emp == "Unemployed"      else
           0.15 if emp == "Part-time"        else
           0.08 if emp == "Self-Employed"    else 0)
        + (0.20 if iti_val > 0.40           else
           0.10 if iti_val > 0.25           else 0)
        + (0.15 if balance < salary * 0.15  else
           0.08 if balance < salary * 0.30  else 0)
        + (0.10 if owed / max(salary*12,1) > 0.40 else 0)
        - (0.10 if balance > salary * 1.0   else 0)
        + (0.04 * p["num_kids"])
        + (0.10 if p["age"] < 28              else 0)
    )
    default_prob  = float(np.clip(default_prob, 0.05, 0.95))
    will_default  = int(random.random() < default_prob)

    history = generate_payment_history(bool(will_default), emp)
    installment = int(owed / random.randint(6, 24))
    distress_feats = compute_distress_features(history, salary, owed, balance, emp, installment)

    record = {
        **p,
        "bank_balance":       balance,
        "outstanding_amount": owed,
        "installment_amount": int(owed / random.randint(6, 24)),
        "will_default":       will_default,
        **distress_feats,
    }
    early_records.append(record)

df_early = pd.DataFrame(early_records)
df_early.to_csv("early_distress_data.csv", index=False)
print(f"✅ Stage 1: {len(df_early)} early distress records → early_distress_data.csv")
print(f"   Default rate: {df_early['will_default'].mean():.1%}")
print(f"   Avg DPD trend: {df_early['payment_delay_trend'].mean():+.2f} days/month")

# ─────────────────────────────────────────────
# STAGE 2 — Generate collections dataset
# ─────────────────────────────────────────────
collections_records = []

for i in range(N_COLLECTIONS):
    p      = make_base_profile(20000 + i, "COL-")
    salary = p["salary"]
    emp    = p["employment_status"]
    cfg    = COUNTRIES[p["country"]]
    age    = p["age"]

    balance  = int(np.clip(np.random.normal(salary*0.5, salary*0.3), 0, salary*3))
    owed     = int(np.clip(np.random.exponential(cfg["salary_mean"]*0.4), 150, cfg["salary_mean"]*4))
    dpd      = int(np.clip(np.random.exponential(22), 1, 120))

    # Channel selection biased by demographics
    if age > 55:
        ch_weights = [0.20, 0.15, 0.50, 0.15]
    elif emp == "Unemployed":
        ch_weights = [0.35, 0.20, 0.30, 0.15]
    elif age < 35:
        ch_weights = [0.35, 0.25, 0.15, 0.25]
    else:
        ch_weights = [0.28, 0.28, 0.22, 0.22]

    final_channel   = random.choices(CHANNELS, weights=ch_weights)[0]
    channels_used   = list(set(random.sample(CHANNELS, k=random.randint(2,4)) + [final_channel]))
    ch_success      = channel_success_history(final_channel)
    n_messages      = random.randint(2, 20)
    n_attempts      = random.randint(1, n_messages)
    prev_strategy   = random.choice(STRATEGIES)

    # Payment success probability
    pay_prob = (
        0.30
        + (0.20 if emp == "Employed"       else
           0.10 if emp == "Self-Employed"  else
           0.05 if emp == "Part-time"      else -0.05)
        + (0.15 if dpd < 15  else -0.12 if dpd > 60 else 0)
        + (0.10 if balance > salary * 0.3  else 0)
        + (0.05 if p["marital_status"] == "Married" else 0)
        - (0.04 * p["num_kids"])
        + (0.08 if owed < salary * 0.3     else -0.05 if owed > salary * 1.5 else 0)
    )
    pay_prob = float(np.clip(pay_prob, 0.05, 0.95))
    paid     = int(random.random() < pay_prob)

    # Also compute distress features for this customer (they already defaulted)
    history = generate_payment_history(True, emp)
    distress_feats = compute_distress_features(history, salary, owed, balance, emp,
                                               int(owed / random.randint(6, 24)))

    record = {
        **p,
        "bank_balance":               balance,
        "outstanding_amount":          owed,
        "days_past_due":               dpd,
        "channels_used":               json.dumps(channels_used),
        "channel_success_rates":       json.dumps(ch_success),
        "final_successful_channel":    final_channel,
        "num_messages_sent":           n_messages,
        "num_attempts_before_success": n_attempts,
        "previous_strategy":           prev_strategy,
        "payment_success":             paid,
        **distress_feats,
    }

    chat_json, chat_style = build_chat(record)
    record["chat_history"]     = chat_json
    record["chat_style_label"] = chat_style
    collections_records.append(record)

df_col = pd.DataFrame(collections_records)
df_col.to_csv("collections_data.csv", index=False)
print(f"\n✅ Stage 2: {len(df_col)} collections records → collections_data.csv")
print(f"   Payment success rate: {df_col['payment_success'].mean():.1%}")
print(f"   Avg DPD: {df_col['days_past_due'].mean():.1f} days")
print(f"   Avg outstanding: €{df_col['outstanding_amount'].mean():,.0f}")