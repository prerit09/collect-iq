"""
Synthetic data generator — European demographics & Euro currency.
Generates realistic customer profiles across Germany, France, Spain,
Italy, Netherlands, Poland, and Portugal.
"""

import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

N        = 1000
CHANNELS  = ["SMS", "Email", "Call", "Chat"]
STRATEGIES = ["Direct Payment", "Payment Plan"]

# ─────────────────────────────────────────────
# European demographic data by country
# ─────────────────────────────────────────────
COUNTRIES = {
    "Germany": {
        "weight": 0.20,
        "salary_mean": 3800, "salary_std": 1200, "salary_min": 1600, "salary_max": 9000,
        "first_names": ["Lukas","Jonas","Leon","Finn","Noah","Emma","Mia","Hannah","Lena","Laura",
                        "Klaus","Petra","Hans","Ingrid","Wolfgang","Heike","Jürgen","Sabine"],
        "last_names":  ["Müller","Schmidt","Schneider","Fischer","Weber","Meyer","Wagner","Becker"],
        "currency_note": "EUR",
    },
    "France": {
        "weight": 0.18,
        "salary_mean": 2900, "salary_std": 1000, "salary_min": 1400, "salary_max": 7500,
        "first_names": ["Lucas","Hugo","Nathan","Théo","Louis","Emma","Léa","Manon","Chloé","Inès",
                        "Pierre","Marie","Jean","Sophie","François","Isabelle","Michel","Nathalie"],
        "last_names":  ["Martin","Bernard","Dubois","Thomas","Robert","Richard","Petit","Durand"],
        "currency_note": "EUR",
    },
    "Spain": {
        "weight": 0.15,
        "salary_mean": 2200, "salary_std": 800,  "salary_min": 1080, "salary_max": 6000,
        "first_names": ["Alejandro","Pablo","Daniel","Carlos","Miguel","Lucía","María","Carmen",
                        "Ana","Isabel","Antonio","José","Manuel","Francisco","Elena","Sofía"],
        "last_names":  ["García","Martínez","López","Sánchez","González","Pérez","Rodríguez","Fernández"],
        "currency_note": "EUR",
    },
    "Italy": {
        "weight": 0.15,
        "salary_mean": 2100, "salary_std": 750,  "salary_min": 1000, "salary_max": 6000,
        "first_names": ["Marco","Luca","Matteo","Lorenzo","Andrea","Sofia","Giulia","Martina",
                        "Sara","Valentina","Giuseppe","Giovanni","Antonio","Francesco","Maria","Anna"],
        "last_names":  ["Rossi","Ferrari","Russo","Bianchi","Romano","Colombo","Ricci","Marino"],
        "currency_note": "EUR",
    },
    "Netherlands": {
        "weight": 0.12,
        "salary_mean": 3500, "salary_std": 1100, "salary_min": 1700, "salary_max": 8500,
        "first_names": ["Daan","Sem","Finn","Liam","Noah","Emma","Julia","Anna","Lisa","Sophie",
                        "Jan","Pieter","Willem","Hendrik","Marieke","Annemiek","Jeroen","Bas"],
        "last_names":  ["de Jong","Jansen","de Vries","van den Berg","van Dijk","Bakker","Janssen","Visser"],
        "currency_note": "EUR",
    },
    "Poland": {
        "weight": 0.12,
        "salary_mean": 1800, "salary_std": 600,  "salary_min": 800,  "salary_max": 5000,
        "first_names": ["Jakub","Mateusz","Bartosz","Michał","Kamil","Zofia","Julia","Natalia",
                        "Aleksandra","Magdalena","Piotr","Tomasz","Andrzej","Krzysztof","Anna","Maria"],
        "last_names":  ["Kowalski","Wiśniewski","Wójcik","Kowalczyk","Kamiński","Lewandowski","Zieliński","Szymański"],
        "currency_note": "EUR",
    },
    "Portugal": {
        "weight": 0.08,
        "salary_mean": 1600, "salary_std": 550,  "salary_min": 760,  "salary_max": 4500,
        "first_names": ["João","Pedro","Miguel","Diogo","Tiago","Ana","Beatriz","Sofia","Inês","Mariana",
                        "António","Manuel","José","Carlos","Maria","Catarina","Filipa","Ricardo"],
        "last_names":  ["Silva","Santos","Ferreira","Pereira","Oliveira","Costa","Rodrigues","Martins"],
        "currency_note": "EUR",
    },
}

EMPLOYMENT_STATUSES = ["Employed", "Self-Employed", "Unemployed", "Part-time"]
MARITAL_STATUSES    = ["Single", "Married", "Divorced", "Widowed"]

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
        ("agent",    "This is {company}. You have an outstanding amount of €{amount}."),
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
# Helpers
# ─────────────────────────────────────────────
def salary_date():
    day   = random.choice([1, 5, 10, 15, 25, 28])
    today = datetime.today()
    dt    = today.replace(day=min(day, 28))
    if dt < today:
        dt = dt.replace(month=today.month % 12 + 1) if today.month < 12 \
             else dt.replace(year=today.year + 1, month=1)
    return dt.strftime("%Y-%m-%d")

def channel_success_history(final_channel):
    # Add noise so the winning channel is not an obvious giveaway
    base = {ch: random.uniform(0.15, 0.35) for ch in CHANNELS}
    base[final_channel] += random.uniform(0.10, 0.20)  # modest boost, not dominant
    total = sum(base.values())
    return {k: round(v / total, 2) for k, v in base.items()}

def build_chat(profile):
    # Hardship more likely for unemployed / high DPD
    weights = [0.30, 0.20, 0.25, 0.10, 0.15]
    if profile["employment_status"] == "Unemployed":
        weights = [0.15, 0.25, 0.20, 0.10, 0.30]
    elif profile["days_past_due"] > 45:
        weights = [0.20, 0.30, 0.20, 0.15, 0.15]

    style    = random.choices(list(CHAT_TEMPLATES.keys()), weights=weights)[0]
    template = CHAT_TEMPLATES[style]
    messages = []
    for role, text in template:
        filled = text.format(
            name    = profile["first_name"],
            amount  = f"{profile['outstanding_amount']:,.0f}",
            dpd     = profile["days_past_due"],
            date    = profile["salary_payment_date"],
            company = "Collections Europe",
        )
        messages.append({"role": role, "text": filled})
    return json.dumps(messages), style

# ─────────────────────────────────────────────
# Main generation
# ─────────────────────────────────────────────
country_names  = list(COUNTRIES.keys())
country_weights = [COUNTRIES[c]["weight"] for c in country_names]

records = []

for i in range(N):
    cid     = f"CUST{10000 + i}"
    country = random.choices(country_names, weights=country_weights)[0]
    cfg     = COUNTRIES[country]

    fname   = random.choice(cfg["first_names"])
    lname   = random.choice(cfg["last_names"])
    age     = int(np.clip(np.random.normal(40, 13), 22, 72))
    emp     = random.choices(
        EMPLOYMENT_STATUSES,
        weights=[0.52, 0.18, 0.18, 0.12]
    )[0]

    # Salary based on country + employment type
    if emp in ("Employed", "Self-Employed"):
        salary = int(np.clip(
            np.random.normal(cfg["salary_mean"], cfg["salary_std"]),
            cfg["salary_min"], cfg["salary_max"]
        ))
        if emp == "Self-Employed":
            salary = int(salary * random.uniform(0.7, 1.3))  # more variance
    elif emp == "Part-time":
        salary = int(np.clip(
            np.random.normal(cfg["salary_mean"] * 0.45, cfg["salary_std"] * 0.4),
            cfg["salary_min"] * 0.4, cfg["salary_mean"]
        ))
    else:  # Unemployed
        salary = int(np.clip(
            np.random.normal(cfg["salary_mean"] * 0.25, 200),  # benefits
            400, cfg["salary_mean"] * 0.35
        ))

    marital  = random.choices(MARITAL_STATUSES, weights=[0.32, 0.45, 0.16, 0.07])[0]
    kids     = int(np.clip(np.random.poisson(1.1), 0, 5))
    balance  = int(np.clip(np.random.normal(salary * 0.5, salary * 0.3), 0, salary * 3))
    sal_date = salary_date()

    # Outstanding debt: scaled to country salary levels
    owed = int(np.clip(np.random.exponential(cfg["salary_mean"] * 0.4), 150, cfg["salary_mean"] * 4))
    dpd  = int(np.clip(np.random.exponential(22), 1, 120))

    channels_used = random.sample(CHANNELS, k=random.randint(2, 4))

    # Final channel biased by age and employment (more realistic)
    if age > 55:
        ch_weights = [0.20, 0.15, 0.50, 0.15]   # older → prefer Call
    elif emp == "Unemployed":
        ch_weights = [0.35, 0.20, 0.30, 0.15]   # unemployed → SMS or Call
    elif age < 35:
        ch_weights = [0.35, 0.25, 0.15, 0.25]   # younger → SMS or Chat
    else:
        ch_weights = [0.28, 0.28, 0.22, 0.22]   # balanced
    final_channel = random.choices(CHANNELS, weights=ch_weights)[0]
    ch_success    = channel_success_history(final_channel)
    n_messages    = random.randint(2, 20)
    n_attempts    = random.randint(1, n_messages)
    prev_strategy = random.choice(STRATEGIES)

    # Payment success probability
    pay_prob = (
        0.30
        + (0.20 if emp == "Employed"      else
           0.10 if emp == "Self-Employed" else
           0.05 if emp == "Part-time"     else -0.05)
        + (0.15 if dpd < 15  else -0.12 if dpd > 60 else 0)
        + (0.10 if balance > salary * 0.3 else 0)
        + (0.05 if marital == "Married"   else 0)
        - (0.04 * kids)
        + (0.08 if owed < salary * 0.3    else -0.05 if owed > salary * 1.5 else 0)
    )
    pay_prob = float(np.clip(pay_prob, 0.05, 0.95))
    paid     = int(random.random() < pay_prob)

    profile = {
        "customer_id": cid, "first_name": fname, "last_name": lname,
        "country": country, "age": age, "salary": salary,
        "employment_status": emp, "marital_status": marital, "num_kids": kids,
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
    profile["chat_history"]     = chat_json
    profile["chat_style_label"] = chat_style
    records.append(profile)

df = pd.DataFrame(records)
df.to_csv("collections_data.csv", index=False)

print(f"✅ Generated {len(df)} records → collections_data.csv\n")
print(df[["customer_id","country","employment_status","salary","outstanding_amount","days_past_due","payment_success"]].head(10).to_string(index=False))
print(f"\nPayment success rate : {df['payment_success'].mean():.1%}")
print(f"Avg salary (€)       : €{df['salary'].mean():,.0f}")
print(f"Avg outstanding (€)  : €{df['outstanding_amount'].mean():,.0f}")
print(f"Avg days past due    : {df['days_past_due'].mean():.1f}")
print(f"\nCountry distribution:\n{df['country'].value_counts().to_string()}")
print(f"\nEmployment distribution:\n{df['employment_status'].value_counts().to_string()}")