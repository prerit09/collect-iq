"""
AI Collections Dashboard — clean rewrite
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="AI Collections — NBA Engine", layout="wide")
st.title("🤖 AI-Powered Collections — Next Best Action")
st.caption("Predicts repayment probability and personalises every customer interaction.")

# ── Step 1: Load data ────────────────────────────────────────────────────────
try:
    df = pd.read_csv("collections_data.csv")
    st.success(f"✅ Data loaded — {len(df)} customers")
except Exception as e:
    st.error(f"❌ Could not load collections_data.csv: {e}")
    st.stop()

# ── Step 2: Load models ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training models on synthetic data…")
def load_models():
    from ai_engine import PaymentProbabilityModel, ChannelOptimizationModel, NBAEngine

    # NLP engine — try HuggingFace first, fall back to built-in
    try:
        from nlp_hf import HuggingFaceNLPEngine
        nlp = HuggingFaceNLPEngine()
        nlp_name = "HuggingFace DistilBERT"
    except Exception as e:
        from ai_engine import NLPSentimentEngine
        nlp = NLPSentimentEngine()
        nlp_name = f"VADER (HF failed: {e})"

    pay = PaymentProbabilityModel()
    ch  = ChannelOptimizationModel()
    pay.train(df)
    ch.train(df)

    nba = NBAEngine(pay, ch, nlp)
    return nba, nlp_name

try:
    nba, nlp_name = load_models()
    st.info(f"🧠 NLP engine: {nlp_name}")
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()

# ── Step 3: Customer selector ────────────────────────────────────────────────
st.sidebar.header("Customer selector")
mode = st.sidebar.radio("Mode", ["Pick by ID", "Random sample"])

if mode == "Pick by ID":
    cid = st.sidebar.selectbox("Customer ID", df["customer_id"].tolist())
    row = df[df["customer_id"] == cid].iloc[0].to_dict()
else:
    if st.sidebar.button("🔀 New random customer"):
        st.session_state["ridx"] = int(df.sample(1).index[0])
    ridx = st.session_state.get("ridx", 0)
    row  = df.iloc[ridx].to_dict()
    cid  = row["customer_id"]

# ── Step 4: Run NBA engine ───────────────────────────────────────────────────
try:
    rec = nba.recommend(row)
except Exception as e:
    st.error(f"❌ NBA engine failed: {e}")
    st.stop()

# ── Step 5: Render dashboard ─────────────────────────────────────────────────
st.divider()

# — Customer profile —
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(f"👤 {row.get('first_name','')} {row.get('last_name','')}  ({cid})")

    st.markdown("**Profile**")
    st.table(pd.DataFrame({
        "Field": ["Age", "Employment", "Salary", "Marital status", "Kids"],
        "Value": [
            str(row.get("age", "—")),
            str(row.get("employment_status", "—")),
            f"${row.get('salary', 0):,}",
            str(row.get("marital_status", "—")),
            str(row.get("num_kids", "—")),
        ]
    }))

    st.markdown("**Financial**")
    st.table(pd.DataFrame({
        "Field": ["Bank balance", "Outstanding", "Days past due", "Salary date"],
        "Value": [
            f"${row.get('bank_balance', 0):,}",
            f"${row.get('outstanding_amount', 0):,}",
            str(row.get("days_past_due", "—")),
            str(row.get("salary_payment_date", "—")),
        ]
    }))

# — AI Recommendation —
with col2:
    st.subheader("📊 AI Recommendation")

    prob  = rec.get("payment_probability", 0)
    color = "green" if prob >= 65 else "orange" if prob >= 40 else "red"
    st.markdown(f"### Payment probability: :{color}[{prob}%]")
    st.progress(int(prob) / 100)

    st.markdown("---")
    m1, m2 = st.columns(2)
    m1.markdown(f"**📡 Channel**\n\n{rec.get('recommended_channel', '—')}")
    m2.markdown(f"**💡 Strategy**\n\n{rec.get('recommended_strategy', '—')}")
    m1.markdown(f"**🎯 Tone**\n\n{rec.get('message_tone', '—')}")
    m2.markdown(f"**🕐 Timing**\n\n{rec.get('recommended_timing', '—')}")

    st.markdown("**Channel probabilities**")
    ch_probs = rec.get("channel_probabilities", {})
    if ch_probs:
        ch_df = pd.DataFrame(
            list(ch_probs.items()), columns=["Channel", "Probability"]
        ).set_index("Channel").sort_values("Probability", ascending=False)
        st.bar_chart(ch_df)

# ── Step 6: NLP section ──────────────────────────────────────────────────────
st.divider()
st.subheader("💬 NLP Analysis")

nlp = rec.get("nlp_analysis", {})

if not nlp:
    st.warning("No NLP results returned.")
else:
    n1, n2, n3 = st.columns(3)
    n1.metric("Sentiment score",  f"{nlp.get('sentiment', 0):+.2f}")
    n2.metric("Customer tone",    str(nlp.get("tone", "—")).capitalize())
    n3.metric("Engagement",       str(nlp.get("engagement", "—")).capitalize())

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        wtp   = nlp.get("willingness_to_pay", "—") or "—"
        color = {"likely": "green", "possible": "orange", "unlikely": "red"}.get(wtp, "gray")
        st.markdown(f"**Willingness to pay:** :{color}[{wtp.capitalize()}]")
    with c2:
        approach = nlp.get("recommended_approach") or "—"
        st.markdown(f"**Recommended approach:** {approach}")

    insight = nlp.get("insight") or "—"
    st.info(f"💡 {insight}")

    signals = nlp.get("stress_signals") or []
    if signals:
        st.warning("⚠️ Stress signals: " + " · ".join(signals))

# — Chat history —
with st.expander("💬 Show raw chat history"):
    try:
        msgs = json.loads(row.get("chat_history", "[]"))
        for m in msgs:
            icon = "🧑 Customer" if m["role"] == "customer" else "🤖 Agent"
            st.markdown(f"**{icon}:** {m['text']}")
    except Exception:
        st.write(row.get("chat_history", "No chat data"))

# ── Step 7: Dataset overview ─────────────────────────────────────────────────
st.divider()
st.subheader("📈 Dataset overview")

total = len(df)
paid  = df["payment_success"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers",     total)
c2.metric("Payment success rate", f"{paid/total:.1%}")
c3.metric("Avg outstanding",     f"${df['outstanding_amount'].mean():,.0f}")
c4.metric("Avg days past due",   f"{df['days_past_due'].mean():.1f}")

st.markdown("**Successful channel distribution**")
st.bar_chart(df["final_successful_channel"].value_counts())