"""
AI Collections Dashboard — clean rewrite
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="AI Collections — NBA Engine", layout="wide", page_icon="🤖")

# ── Tooltip style ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.tooltip-wrap { position: relative; display: inline-block; cursor: help; }
.tooltip-wrap .tooltip-text {
    visibility: hidden; opacity: 0;
    width: 260px;
    background: #1a1a2e;
    color: #e2e8f0;
    font-size: 0.78rem;
    line-height: 1.5;
    border-radius: 8px;
    padding: 10px 13px;
    position: absolute;
    z-index: 999;
    bottom: 130%;
    left: 50%;
    transform: translateX(-50%);
    box-shadow: 0 4px 16px rgba(0,0,0,0.35);
    transition: opacity 0.2s;
    pointer-events: none;
    border: 1px solid rgba(255,255,255,0.1);
}
.tooltip-wrap:hover .tooltip-text { visibility: visible; opacity: 1; }
.tooltip-chip {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    background: rgba(255,255,255,0.1);
    color: #a0aec0;
    border: 1px solid rgba(255,255,255,0.15);
    margin: 2px 4px 2px 0;
    cursor: help;
}
.tooltip-chip:hover { background: rgba(255,255,255,0.18); color: #fff; }
</style>
""", unsafe_allow_html=True)

# ── Hero section ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem 2rem;
    margin-bottom: 1.5rem;
">
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:0.75rem">
        <span style="font-size:2.5rem">🤖</span>
        <div>
            <h1 style="color:#ffffff; margin:0; font-size:1.8rem; font-weight:600; letter-spacing:-0.5px">
                CollectIQ
            </h1>
            <p style="color:#a0aec0; margin:0; font-size:0.95rem">
                AI-Powered Collections — Next Best Action Engine
            </p>
        </div>
    </div>
    <p style="color:#cbd5e0; margin:0 0 1.5rem 0; font-size:1rem; max-width:680px; line-height:1.6">
        Predicts repayment probability, analyses customer sentiment, and recommends
        the optimal channel, timing, strategy and tone — for every customer, every time.
    </p>
    <div style="display:flex; gap:12px; flex-wrap:wrap; margin-bottom:1.2rem">
        <div style="background:rgba(255,255,255,0.08); border-radius:10px; padding:0.6rem 1.2rem; text-align:center">
            <div style="color:#ffffff; font-size:1.3rem; font-weight:600">1,000</div>
            <div style="color:#a0aec0; font-size:0.75rem">Customers</div>
        </div>
        <div style="background:rgba(255,255,255,0.08); border-radius:10px; padding:0.6rem 1.2rem; text-align:center">
            <div style="color:#ffffff; font-size:1.3rem; font-weight:600">7</div>
            <div style="color:#a0aec0; font-size:0.75rem">EU Countries</div>
        </div>
        <div style="background:rgba(255,255,255,0.08); border-radius:10px; padding:0.6rem 1.2rem; text-align:center">
            <div style="color:#ffffff; font-size:1.3rem; font-weight:600">4</div>
            <div style="color:#a0aec0; font-size:0.75rem">AI Models</div>
        </div>
        <div style="background:rgba(255,255,255,0.08); border-radius:10px; padding:0.6rem 1.2rem; text-align:center">
            <div style="color:#ffffff; font-size:1.3rem; font-weight:600">NLP</div>
            <div style="color:#a0aec0; font-size:0.75rem">DistilBERT</div>
        </div>
        <div style="background:rgba(255,255,255,0.08); border-radius:10px; padding:0.6rem 1.2rem; text-align:center">
            <div style="color:#ffffff; font-size:1.3rem; font-weight:600">SHAP</div>
            <div style="color:#a0aec0; font-size:0.75rem">Explainability</div>
        </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap">
        <div class="tooltip-wrap">
            <span class="tooltip-chip">🧠 XGBoost</span>
            <div class="tooltip-text"><strong>XGBoost — Payment Probability Model</strong><br>
            Gradient boosted decision trees trained on customer financial and demographic data.
            Outputs a 0–100% repayment probability score. Chosen for its high accuracy on
            tabular data and fast inference.</div>
        </div>
        <div class="tooltip-wrap">
            <span class="tooltip-chip">🌲 Random Forest</span>
            <div class="tooltip-text"><strong>Random Forest — Channel Optimisation</strong><br>
            An ensemble of decision trees that predicts the most effective communication channel
            (SMS, Email, Call, Chat) based on customer profile and historical response rates.
            Resistant to overfitting on small datasets.</div>
        </div>
        <div class="tooltip-wrap">
            <span class="tooltip-chip">💬 DistilBERT</span>
            <div class="tooltip-text"><strong>DistilBERT — NLP Sentiment Engine</strong><br>
            A distilled version of Google's BERT transformer, fine-tuned on 67k reviews.
            Analyses customer chat messages to detect sentiment, tone (aggressive/neutral/
            empathetic), and willingness to pay. Runs locally — no API required.</div>
        </div>
        <div class="tooltip-wrap">
            <span class="tooltip-chip">📊 SHAP</span>
            <div class="tooltip-text"><strong>SHAP — Explainability</strong><br>
            SHapley Additive exPlanations assigns each feature a contribution score to the
            model's prediction. Shows exactly why the payment probability is high or low —
            e.g. "low bank balance decreases repayment likelihood by 0.5". Builds trust
            and satisfies regulatory explainability requirements.</div>
        </div>
        <div class="tooltip-wrap">
            <span class="tooltip-chip">🎯 NBA Engine</span>
            <div class="tooltip-text"><strong>NBA — Next Best Action Engine</strong><br>
            Combines all model outputs into a single recommendation. Uses NLP tone to override
            channel selection (aggressive customers → Call), salary date proximity for timing,
            payment probability + DPD for strategy, and sentiment for message tone.
            Rule-based overrides sit on top of ML predictions.</div>
        </div>
        <div class="tooltip-wrap">
            <span class="tooltip-chip">🤗 HuggingFace</span>
            <div class="tooltip-text"><strong>HuggingFace Transformers</strong><br>
            Open-source library providing pre-trained NLP models. Used here to load
            DistilBERT locally — model weights are cached after first download (~260MB).
            No internet connection or API key required during inference.</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Risk badge helper ─────────────────────────────────────────────────────────
def risk_badge(label: str, value: str, tier: str) -> str:
    """Returns an HTML badge. tier: 'high'|'medium'|'low'|'info'|'neutral'"""
    colors = {
        "high":    ("bg:#d4edda", "color:#155724", "border:1px solid #c3e6cb"),
        "medium":  ("bg:#fff3cd", "color:#856404", "border:1px solid #ffeeba"),
        "low":     ("bg:#f8d7da", "color:#721c24", "border:1px solid #f5c6cb"),
        "info":    ("bg:#d1ecf1", "color:#0c5460", "border:1px solid #bee5eb"),
        "neutral": ("bg:#e2e3e5", "color:#383d41", "border:1px solid #d6d8db"),
    }
    bg, color, border = colors.get(tier, colors["neutral"])
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:20px;'
        f'font-size:0.78rem;font-weight:500;{bg};{color};{border};margin:2px 4px 2px 0">'
        f'{label}: <strong>{value}</strong></span>'
    )

def dpd_tier(dpd: int) -> str:
    return "low" if dpd <= 10 else "medium" if dpd <= 30 else "high"

def prob_tier(prob: float) -> str:
    return "high" if prob >= 65 else "medium" if prob >= 40 else "low"

def tone_tier(tone: str) -> str:
    return {"empathetic": "medium", "reminder": "info",
            "positive reinforcement": "high", "firm": "low"}.get(tone, "neutral")

def wtp_tier(wtp: str) -> str:
    return {"likely": "high", "possible": "medium", "unlikely": "low"}.get(wtp, "neutral")

def nlp_tone_tier(tone: str) -> str:
    return {"aggressive": "low", "neutral": "medium", "empathetic": "high"}.get(tone, "neutral")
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
    from explainability import SHAPExplainer, NBATracer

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

    nba      = NBAEngine(pay, ch, nlp)
    shap_exp = SHAPExplainer(pay)
    tracer   = NBATracer()
    return nba, nlp_name, shap_exp, tracer

try:
    nba, nlp_name, shap_exp, tracer = load_models()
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
        "Field": ["Country", "Age", "Employment", "Salary", "Marital status", "Kids"],
        "Value": [
            str(row.get("country", "—")),
            str(row.get("age", "—")),
            str(row.get("employment_status", "—")),
            f"€{row.get('salary', 0):,}",
            str(row.get("marital_status", "—")),
            str(row.get("num_kids", "—")),
        ]
    }))

    st.markdown("**Financial**")
    st.table(pd.DataFrame({
        "Field": ["Bank balance", "Outstanding", "Days past due", "Salary date"],
        "Value": [
            f"€{row.get('bank_balance', 0):,}",
            f"€{row.get('outstanding_amount', 0):,}",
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

    # Risk badges row
    badges = (
        risk_badge("Risk", "High" if prob < 40 else "Medium" if prob < 65 else "Low",
                   "low" if prob < 40 else "medium" if prob < 65 else "high") +
        risk_badge("DPD", f"{row.get('days_past_due',0)} days", dpd_tier(row.get('days_past_due', 0))) +
        risk_badge("Tone", rec.get("message_tone","—").capitalize(), tone_tier(rec.get("message_tone","—"))) +
        risk_badge("Strategy", rec.get("recommended_strategy","—"),
                   "medium" if rec.get("recommended_strategy") == "Payment Plan" else "high")
    )
    st.markdown(badges, unsafe_allow_html=True)

    st.markdown("---")
    m1, m2 = st.columns(2)
    m1.markdown(f"**📡 Channel**\n\n{rec.get('recommended_channel', '—')}")
    m2.markdown(f"**💡 Strategy**\n\n{rec.get('recommended_strategy', '—')}")
    m1.markdown(f"**🎯 Tone**\n\n{rec.get('message_tone', '—')}")
    m2.markdown(f"**🕐 Timing**\n\n{rec.get('recommended_timing', '—')}")

    st.markdown("**Channel probabilities** *(raw model output)*")
    st.caption(
        "Predicted by a Random Forest classifier trained on historical interaction data. "
        "Each bar shows the estimated probability that this customer will respond and pay "
        "via that channel, based on features like age, salary, days past due, and their "
        "past response rates across SMS, Email, Call, and Chat."
    )
    ch_probs = rec.get("channel_probabilities", {})
    if ch_probs:
        ch_df = pd.DataFrame(
            list(ch_probs.items()), columns=["Channel", "Probability"]
        ).set_index("Channel").sort_values("Probability", ascending=False)
        st.bar_chart(ch_df)

        # Explain override if recommended channel differs from highest probability
        top_model_channel = ch_df.index[0]
        recommended       = rec.get("recommended_channel", "—")
        nlp_tone          = rec.get("nlp_analysis", {}).get("tone", "neutral")
        if top_model_channel != recommended:
            st.caption(
                f"⚠️ Model favoured **{top_model_channel}** but NBA engine overrode to "
                f"**{recommended}** because customer tone is **{nlp_tone}** — "
                f"a human call is more effective for de-escalation."
            )

# ── Step 6: Explainability ───────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Why did the AI decide this?")

col_shap, col_trace = st.columns([1, 1])

with col_shap:
    st.markdown("**Top factors driving payment probability**")
    try:
        drivers = shap_exp.top_drivers(row)
        for d in drivers:
            icon  = "🟢" if d["direction"] == "increases" else "🔴"
            bar   = "█" * int(abs(d["shap"]) * 100) + "░" * (20 - int(min(abs(d["shap"]) * 100, 20)))
            st.markdown(f"{icon} **{d['factor']}**")
            st.caption(f"{bar}  SHAP: {d['shap']:+.3f}")
            st.caption(d["sentence"])
    except Exception as e:
        st.warning(f"SHAP unavailable: {e}")

with col_trace:
    st.markdown("**Decision trace — why each action was chosen**")
    try:
        traces = tracer.trace(row, rec)
        for explanation in traces.values():
            st.markdown(explanation)
            st.markdown("")
    except Exception as e:
        st.warning(f"Trace unavailable: {e}")

# ── Step 7: NLP section ──────────────────────────────────────────────────────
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

    # NLP badges
    nlp_badges = (
        risk_badge("Sentiment", f"{nlp.get('sentiment',0):+.2f}",
                   "high" if nlp.get('sentiment',0) > 0.2 else "low" if nlp.get('sentiment',0) < -0.2 else "medium") +
        risk_badge("Tone", str(nlp.get("tone","—")).capitalize(), nlp_tone_tier(nlp.get("tone","neutral"))) +
        risk_badge("Willingness", str(nlp.get("willingness_to_pay","—")).capitalize(),
                   wtp_tier(nlp.get("willingness_to_pay","possible"))) +
        risk_badge("Engagement", str(nlp.get("engagement","—")).capitalize(),
                   "high" if nlp.get("engagement") == "high" else "medium" if nlp.get("engagement") == "medium" else "low")
    )
    st.markdown(nlp_badges, unsafe_allow_html=True)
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
c1.metric("Total customers",      total)
c2.metric("Payment success rate", f"{paid/total:.1%}")
c3.metric("Avg outstanding",      f"€{df['outstanding_amount'].mean():,.0f}")
c4.metric("Avg days past due",    f"{df['days_past_due'].mean():.1f}")

st.markdown("**Successful channel distribution**")
st.bar_chart(df["final_successful_channel"].value_counts())

# ── Step 9: Dataset overview ──────────────────────────────────────────────────
st.divider()
st.subheader("📋 Batch view — all customers ranked by priority")
st.caption("Runs the NBA engine across a sample of customers and ranks by payment probability.")

MAX_BATCH = 100  # limit for speed — increase if needed

with st.expander("⚙️ Batch settings", expanded=False):
    batch_size = st.slider("Number of customers to score", 10, MAX_BATCH, 50, step=10)
    filter_channel  = st.multiselect("Filter by recommended channel",  ["SMS","Email","Call","Chat"], default=[])
    filter_strategy = st.multiselect("Filter by recommended strategy", ["Direct Payment","Payment Plan"], default=[])

if st.button("🚀 Run batch scoring", type="primary"):
    sample = df.sample(min(batch_size, len(df)), random_state=42).reset_index(drop=True)
    results = []

    prog = st.progress(0, text="Scoring customers…")
    for i, (_, row_b) in enumerate(sample.iterrows()):
        try:
            r = nba.recommend(row_b.to_dict())
            results.append({
                "Customer ID":      r["customer_id"],
                "Name":             f"{row_b.get('first_name','')} {row_b.get('last_name','')}",
                "Pay prob %":       r["payment_probability"],
                "Channel":          r["recommended_channel"],
                "Strategy":         r["recommended_strategy"],
                "Tone":             r["message_tone"],
                "Sentiment":        r["nlp_analysis"].get("sentiment", 0),
                "Willingness":      r["nlp_analysis"].get("willingness_to_pay", "—"),
                "Days past due":    row_b.get("days_past_due", 0),
                "Outstanding (€)":  row_b.get("outstanding_amount", 0),
            })
        except Exception:
            pass
        prog.progress((i + 1) / len(sample), text=f"Scoring customer {i+1}/{len(sample)}…")

    prog.empty()

    batch_df = pd.DataFrame(results).sort_values("Pay prob %", ascending=False)

    # Apply filters
    if filter_channel:
        batch_df = batch_df[batch_df["Channel"].isin(filter_channel)]
    if filter_strategy:
        batch_df = batch_df[batch_df["Strategy"].isin(filter_strategy)]

    # Priority tier
    def priority(p):
        if p >= 65: return "🟢 High"
        if p >= 40: return "🟡 Medium"
        return "🔴 Low"

    batch_df.insert(0, "Priority", batch_df["Pay prob %"].apply(priority))

    st.success(f"✅ Scored {len(batch_df)} customers")

    # Summary pills
    s1, s2, s3 = st.columns(3)
    s1.metric("🟢 High priority",   (batch_df["Priority"] == "🟢 High").sum())
    s2.metric("🟡 Medium priority", (batch_df["Priority"] == "🟡 Medium").sum())
    s3.metric("🔴 Low priority",    (batch_df["Priority"] == "🔴 Low").sum())

    # Colour-coded table
    def highlight_priority(val):
        if "High"   in str(val): return "background-color: #d4edda; color: #155724"
        if "Medium" in str(val): return "background-color: #fff3cd; color: #856404"
        if "Low"    in str(val): return "background-color: #f8d7da; color: #721c24"
        return ""

    styled = (
        batch_df.style
        .map(highlight_priority, subset=["Priority"])
        .format({"Pay prob %": "{:.1f}%", "Sentiment": "{:+.2f}", "Outstanding (€)": "€{:,.0f}"})
    )
    st.dataframe(styled, width="stretch", height=420)

    # CSV download
    csv = batch_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download results as CSV", csv, "batch_nba_results.csv", "text/csv")