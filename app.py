"""
Streamlit demo dashboard for the AI Collections system.
Run: streamlit run app.py

Shows per-customer NBA recommendations with a live UI.
"""

import streamlit as st
import pandas as pd
import json
import sys

# ── Must import after generate_data + ai_engine are in the same directory ──
from ai_engine import (
    PaymentProbabilityModel,
    ChannelOptimizationModel,
    NLPSentimentEngine,
    NBAEngine,
)

st.set_page_config(page_title="AI Collections — NBA Engine", layout="wide")

@st.cache_resource
def load_models():
    df = pd.read_csv("collections_data.csv")
    pay = PaymentProbabilityModel(); pay.train(df)
    ch  = ChannelOptimizationModel(); ch.train(df)
    nlp = NLPSentimentEngine()
    nba = NBAEngine(pay, ch, nlp)
    return nba, df

st.title("🤖 AI-Powered Collections — Next Best Action")
st.caption("Predicts repayment probability and personalizes every customer interaction.")

with st.spinner("Training models on synthetic data…"):
    nba, df = load_models()

# ── Sidebar: pick or filter customer ──
st.sidebar.header("Customer selector")
mode = st.sidebar.radio("Mode", ["Pick by ID", "Random sample"])
if mode == "Pick by ID":
    cid = st.sidebar.selectbox("Customer ID", df["customer_id"].tolist())
    row = df[df["customer_id"] == cid].iloc[0].to_dict()
else:
    if st.sidebar.button("🔀 Randomize"):
        st.session_state["sample_idx"] = int(df.sample(1).index[0])
    idx = st.session_state.get("sample_idx", int(df.sample(1, random_state=0).index[0]))
    row = df.iloc[idx].to_dict()
    cid = row["customer_id"]

# ── Run NBA ──
rec = nba.recommend(row)

# ── Layout ──
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(f"Customer: {row['first_name']} {row['last_name']} ({cid})")
    st.markdown("**Profile**")
    st.json({
        "Age": row["age"],
        "Employment": row["employment_status"],
        "Salary": f"${row['salary']:,}",
        "Marital status": row["marital_status"],
        "Kids": row["num_kids"],
    })
    st.markdown("**Financial**")
    st.json({
        "Bank balance": f"${row['bank_balance']:,}",
        "Outstanding": f"${row['outstanding_amount']:,}",
        "Days past due": row["days_past_due"],
        "Salary date": row["salary_payment_date"],
    })

with col2:
    st.subheader("📊 AI Recommendation")

    prob = rec["payment_probability"]
    color = "green" if prob >= 65 else "orange" if prob >= 40 else "red"
    st.markdown(f"**Payment probability:** :{color}[{prob}%]")
    st.progress(int(prob) / 100)

    st.markdown("**Next Best Action**")
    c1, c2 = st.columns(2)
    c1.metric("Channel",  rec["recommended_channel"])
    c2.metric("Strategy", rec["recommended_strategy"])
    c1.metric("Tone",     rec["message_tone"])
    c2.metric("Timing",   rec["recommended_timing"][:30] + "…")

    st.markdown("**Channel probabilities**")
    ch_df = pd.DataFrame.from_dict(rec["channel_probabilities"], orient="index", columns=["probability"])
    ch_df = ch_df.sort_values("probability", ascending=False)
    st.bar_chart(ch_df)

# ── NLP section ──
st.divider()
st.subheader("💬 Chat History & NLP Analysis")

nlp = rec["nlp_analysis"]
n1, n2, n3 = st.columns(3)
n1.metric("Sentiment score", f"{nlp['sentiment']:+.2f}")
n2.metric("Customer tone", nlp["tone"].capitalize())
n3.metric("Engagement", nlp["engagement"].capitalize())
st.info(f"💡 {nlp['insight']}")

with st.expander("Show raw chat history"):
    try:
        msgs = json.loads(row["chat_history"])
        for m in msgs:
            role_icon = "🧑 Customer" if m["role"] == "customer" else "🤖 Agent"
            st.markdown(f"**{role_icon}:** {m['text']}")
    except Exception:
        st.write(row.get("chat_history", "—"))

# ── Batch overview ──
st.divider()
st.subheader("📈 Dataset overview")
total = len(df)
paid  = df["payment_success"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", total)
c2.metric("Payment success rate", f"{paid/total:.1%}")
c3.metric("Avg outstanding", f"${df['outstanding_amount'].mean():,.0f}")
c4.metric("Avg days past due", f"{df['days_past_due'].mean():.1f}")
st.bar_chart(df["final_successful_channel"].value_counts())