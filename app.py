"""
CollectIQ — AI-Powered Collections Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="CollectIQ", layout="wide", page_icon="🤖")

st.markdown("""
<style>
.tooltip-wrap { position: relative; display: inline-block; cursor: help; }
.tooltip-wrap .tooltip-text {
    visibility: hidden; opacity: 0; width: 260px;
    background: #1a1a2e; color: #e2e8f0; font-size: 0.78rem; line-height: 1.5;
    border-radius: 8px; padding: 10px 13px; position: absolute; z-index: 999;
    bottom: 130%; left: 50%; transform: translateX(-50%);
    box-shadow: 0 4px 16px rgba(0,0,0,0.35); transition: opacity 0.2s;
    pointer-events: none; border: 1px solid rgba(255,255,255,0.1);
}
.tooltip-wrap:hover .tooltip-text { visibility: visible; opacity: 1; }
.tooltip-chip {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 500; background: rgba(255,255,255,0.1);
    color: #a0aec0; border: 1px solid rgba(255,255,255,0.15); margin: 2px 4px 2px 0; cursor: help;
}
.tooltip-chip:hover { background: rgba(255,255,255,0.18); color: #fff; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
    border-radius:16px;padding:2.5rem 2rem 2rem;margin-bottom:1.5rem">
  <div style="display:flex;align-items:center;gap:16px;margin-bottom:0.75rem">
    <span style="font-size:2.5rem">🤖</span>
    <div>
      <h1 style="color:#fff;margin:0;font-size:1.8rem;font-weight:600;letter-spacing:-0.5px">CollectIQ</h1>
      <p style="color:#a0aec0;margin:0;font-size:0.95rem">AI-Powered Collections — Next Best Action Engine</p>
    </div>
  </div>
  <p style="color:#cbd5e0;margin:0 0 1.5rem;font-size:1rem;max-width:680px;line-height:1.6">
    Two-stage AI pipeline: detects financial distress before default, then optimises
    every collection interaction with personalised channel, timing, strategy and tone.
  </p>
  <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:1.2rem">
    <div style="background:rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.2rem;text-align:center">
      <div style="color:#fff;font-size:1.3rem;font-weight:600">Collections</div>
      <div style="color:#a0aec0;font-size:0.75rem">Next Best Action</div>
    </div>
    <div style="background:rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.2rem;text-align:center">
      <div style="color:#fff;font-size:1.3rem;font-weight:600">Early Detection</div>
      <div style="color:#a0aec0;font-size:0.75rem">Smart Reminder</div>
    </div>
    <div style="background:rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.2rem;text-align:center">
      <div style="color:#fff;font-size:1.3rem;font-weight:600">7</div>
      <div style="color:#a0aec0;font-size:0.75rem">EU Countries</div>
    </div>
    <div style="background:rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.2rem;text-align:center">
      <div style="color:#fff;font-size:1.3rem;font-weight:600">NLP</div>
      <div style="color:#a0aec0;font-size:0.75rem">DistilBERT</div>
    </div>
    <div style="background:rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.2rem;text-align:center">
      <div style="color:#fff;font-size:1.3rem;font-weight:600">SHAP</div>
      <div style="color:#a0aec0;font-size:0.75rem">Explainability</div>
    </div>
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
    <div class="tooltip-wrap"><span class="tooltip-chip">🧠 XGBoost</span>
      <div class="tooltip-text"><strong>XGBoost — Payment Probability Model</strong><br>
      Gradient boosted decision trees trained on customer financial and demographic data.
      Outputs a 0–100% repayment probability score. High accuracy on tabular data.</div></div>
    <div class="tooltip-wrap"><span class="tooltip-chip">🌲 Random Forest</span>
      <div class="tooltip-text"><strong>Random Forest — Channel Optimisation</strong><br>
      Ensemble of decision trees predicting the most effective communication channel
      (SMS, Email, Call, Chat) based on profile and historical response rates.</div></div>
    <div class="tooltip-wrap"><span class="tooltip-chip">💬 DistilBERT</span>
      <div class="tooltip-text"><strong>DistilBERT — NLP Sentiment Engine</strong><br>
      Distilled BERT transformer fine-tuned on 67k reviews. Detects sentiment, tone,
      and willingness to pay from chat messages. Runs locally — no API required.</div></div>
    <div class="tooltip-wrap"><span class="tooltip-chip">📊 SHAP</span>
      <div class="tooltip-text"><strong>SHAP — Explainability</strong><br>
      SHapley Additive exPlanations assigns each feature a contribution score.
      Shows exactly why the payment probability is high or low — builds trust and
      satisfies regulatory explainability requirements.</div></div>
    <div class="tooltip-wrap"><span class="tooltip-chip">🎯 NBA Engine</span>
      <div class="tooltip-text"><strong>NBA — Next Best Action Engine</strong><br>
      Combines all model outputs into one recommendation. NLP tone overrides channel
      selection, salary date drives timing, DPD + probability drives strategy.</div></div>
    <div class="tooltip-wrap"><span class="tooltip-chip">🤗 HuggingFace</span>
      <div class="tooltip-text"><strong>HuggingFace Transformers</strong><br>
      Open-source library providing pre-trained NLP models. DistilBERT weights
      cached locally after first download (~260MB). No API key required.</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Badge helpers ─────────────────────────────────────────────────────────────
def risk_badge(label: str, value: str, tier: str) -> str:
    colors = {
        "high":    ("background:#d4edda","color:#155724","border:1px solid #c3e6cb"),
        "medium":  ("background:#fff3cd","color:#856404","border:1px solid #ffeeba"),
        "low":     ("background:#f8d7da","color:#721c24","border:1px solid #f5c6cb"),
        "info":    ("background:#d1ecf1","color:#0c5460","border:1px solid #bee5eb"),
        "neutral": ("background:#e2e3e5","color:#383d41","border:1px solid #d6d8db"),
    }
    bg, color, border = colors.get(tier, colors["neutral"])
    return (f'<span style="display:inline-block;padding:3px 10px;border-radius:20px;'
            f'font-size:0.78rem;font-weight:500;{bg};{color};{border};margin:2px 4px 2px 0">'
            f'{label}: <strong>{value}</strong></span>')

def dpd_tier(dpd: int) -> str:
    return "high" if dpd <= 10 else "medium" if dpd <= 30 else "low"

def tone_tier(tone: str) -> str:
    return {"empathetic":"medium","reminder":"info","positive reinforcement":"high","firm":"low"}.get(tone,"neutral")

def wtp_tier(wtp: str) -> str:
    return {"likely":"high","possible":"medium","unlikely":"low"}.get(wtp,"neutral")

def nlp_tone_tier(tone: str) -> str:
    return {"aggressive":"low","neutral":"medium","empathetic":"high"}.get(tone,"neutral")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_collections() -> pd.DataFrame:
    return pd.read_csv("collections_data.csv")

@st.cache_data
def load_early() -> pd.DataFrame:
    return pd.read_csv("early_distress_data.csv")

df: pd.DataFrame    = load_collections()
df_ed: pd.DataFrame = load_early()
st.success(f"✅ {len(df)} collections customers | {len(df_ed)} early detection customers loaded")

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training models…")
def load_models(_df: pd.DataFrame, _df_ed: pd.DataFrame):
    from ai_engine import (PaymentProbabilityModel, ChannelOptimizationModel,
                           NBAEngine, EarlyDistressModel)
    from explainability import SHAPExplainer, NBATracer
    try:
        from nlp_hf import HuggingFaceNLPEngine
        nlp      = HuggingFaceNLPEngine()
        nlp_name = "HuggingFace DistilBERT"
    except Exception as ex:
        from ai_engine import NLPSentimentEngine
        nlp      = NLPSentimentEngine()
        nlp_name = f"VADER (HF failed: {ex})"
    pay = PaymentProbabilityModel(); pay.train(_df)
    ch  = ChannelOptimizationModel(); ch.train(_df)
    dis = EarlyDistressModel();       dis.train(_df_ed)
    nba      = NBAEngine(pay, ch, nlp)
    shap_exp = SHAPExplainer(pay)
    tracer   = NBATracer()
    return nba, nlp_name, shap_exp, tracer, dis

nba, nlp_name, shap_exp, tracer, distress = load_models(df, df_ed)
st.info(f"🧠 NLP engine: {nlp_name}")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header(" Collections")
mode = st.sidebar.radio("Mode", ["Pick by ID", "Random sample"])
if mode == "Pick by ID":
    cid = st.sidebar.selectbox("Customer ID", df["customer_id"].tolist())
    row = df[df["customer_id"] == cid].iloc[0].to_dict()
else:
    if st.sidebar.button("🔀 New random customer"):
        st.session_state["ridx"] = int(df.sample(1).index[0])
    row = df.iloc[st.session_state.get("ridx", 0)].to_dict()
    cid = row["customer_id"]

st.sidebar.markdown("---")
st.sidebar.header("Early Detection")
ed_mode = st.sidebar.radio("Mode (ED)", ["Pick by ID", "Random"], key="ed_mode")
if ed_mode == "Pick by ID":
    ed_cid = st.sidebar.selectbox("Early Detection ID", df_ed["customer_id"].tolist())
    ed_row = df_ed[df_ed["customer_id"] == ed_cid].iloc[0].to_dict()
else:
    if st.sidebar.button("🔀 New random (ED)", key="ed_rand"):
        st.session_state["ed_idx"] = int(df_ed.sample(1).index[0])
    ed_row = df_ed.iloc[st.session_state.get("ed_idx", 0)].to_dict()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🎯 Collections", "🚨 Early Distress Detection"])

# ══════════════════════════════════════════════════════════════════════════════
with tab1:
# ══════════════════════════════════════════════════════════════════════════════
    try:
        rec = nba.recommend(row)
    except Exception as e:
        st.error(f"❌ NBA engine failed: {e}"); st.stop()

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"👤 {row.get('first_name','')} {row.get('last_name','')} ({cid})")
        st.markdown("**Profile**")
        st.table(pd.DataFrame({
            "Field": ["Country","Age","Employment","Salary","Marital status","Kids"],
            "Value": [str(row.get("country","—")),str(row.get("age","—")),
                      str(row.get("employment_status","—")),f"€{row.get('salary',0):,}",
                      str(row.get("marital_status","—")),str(row.get("num_kids","—"))],
        }))
        st.markdown("**Financial**")
        st.table(pd.DataFrame({
            "Field": ["Bank balance","Outstanding","Days past due","Salary date"],
            "Value": [f"€{row.get('bank_balance',0):,}",f"€{row.get('outstanding_amount',0):,}",
                      str(row.get("days_past_due","—")),str(row.get("salary_payment_date","—"))],
        }))

    with col2:
        st.subheader("📊 AI Recommendation")
        prob  = rec.get("payment_probability", 0)
        color = "green" if prob >= 65 else "orange" if prob >= 40 else "red"
        st.markdown(f"### Payment probability: :{color}[{prob}%]")
        st.progress(int(prob) / 100)
        st.markdown(
            risk_badge("Risk","High" if prob<40 else "Medium" if prob<65 else "Low",
                       "low" if prob<40 else "medium" if prob<65 else "high") +
            risk_badge("DPD",f"{row.get('days_past_due',0)} days",dpd_tier(row.get('days_past_due',0))) +
            risk_badge("Tone",rec.get("message_tone","—").capitalize(),tone_tier(rec.get("message_tone","—"))) +
            risk_badge("Strategy",rec.get("recommended_strategy","—"),
                       "medium" if rec.get("recommended_strategy")=="Payment Plan" else "high"),
            unsafe_allow_html=True)
        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.markdown(f"**📡 Channel**\n\n{rec.get('recommended_channel','—')}")
        m2.markdown(f"**💡 Strategy**\n\n{rec.get('recommended_strategy','—')}")
        m1.markdown(f"**🎯 Tone**\n\n{rec.get('message_tone','—')}")
        m2.markdown(f"**🕐 Timing**\n\n{rec.get('recommended_timing','—')}")
        st.markdown("**Channel probabilities** *(raw model output)*")
        st.caption("Each bar = estimated probability this customer responds and pays via that channel.")
        ch_probs = rec.get("channel_probabilities", {})
        if ch_probs:
            ch_df = (pd.DataFrame(list(ch_probs.items()),columns=["Channel","Probability"])
                     .set_index("Channel").sort_values("Probability",ascending=False))
            st.bar_chart(ch_df)
            top_ch = ch_df.index[0]
            if top_ch != rec.get("recommended_channel"):
                st.caption(f"⚠️ Model favoured **{top_ch}** but NBA overrode to "
                           f"**{rec.get('recommended_channel')}** — tone is "
                           f"**{rec.get('nlp_analysis',{}).get('tone','—')}**.")

    st.divider()
    st.subheader("🔍 Why did the AI decide this?")
    cx1, cx2 = st.columns(2)
    with cx1:
        st.markdown("**Top factors driving payment probability**")
        try:
            for d in shap_exp.top_drivers(row):
                icon = "🟢" if d["direction"]=="increases" else "🔴"
                bar  = "█"*int(abs(d["shap"])*100) + "░"*(20-int(min(abs(d["shap"])*100,20)))
                st.markdown(f"{icon} **{d['factor']}**")
                st.caption(f"{bar}  SHAP: {d['shap']:+.3f}")
                st.caption(d["sentence"])
        except Exception as e:
            st.warning(f"SHAP unavailable: {e}")
    with cx2:
        st.markdown("**Decision trace — why each action was chosen**")
        try:
            for explanation in tracer.trace(row, rec).values():
                st.markdown(explanation); st.markdown("")
        except Exception as e:
            st.warning(f"Trace unavailable: {e}")

    st.divider()
    st.subheader("💬 NLP Analysis")
    nlp_res = rec.get("nlp_analysis", {})
    if nlp_res:
        n1,n2,n3 = st.columns(3)
        n1.metric("Sentiment score",f"{nlp_res.get('sentiment',0):+.2f}")
        n2.metric("Customer tone",  str(nlp_res.get("tone","—")).capitalize())
        n3.metric("Engagement",     str(nlp_res.get("engagement","—")).capitalize())
        st.markdown(
            risk_badge("Sentiment",f"{nlp_res.get('sentiment',0):+.2f}",
                       "high" if nlp_res.get('sentiment',0)>0.2 else "low" if nlp_res.get('sentiment',0)<-0.2 else "medium") +
            risk_badge("Tone",str(nlp_res.get("tone","—")).capitalize(),nlp_tone_tier(nlp_res.get("tone","neutral"))) +
            risk_badge("Willingness",str(nlp_res.get("willingness_to_pay","—")).capitalize(),
                       wtp_tier(nlp_res.get("willingness_to_pay","possible"))) +
            risk_badge("Engagement",str(nlp_res.get("engagement","—")).capitalize(),
                       "high" if nlp_res.get("engagement")=="high" else "medium" if nlp_res.get("engagement")=="medium" else "low"),
            unsafe_allow_html=True)
        st.markdown("---")
        c1, c2 = st.columns(2)
        wtp = nlp_res.get("willingness_to_pay","—") or "—"
        c1.markdown(f"**Willingness to pay:** :{({'likely':'green','possible':'orange','unlikely':'red'}.get(wtp,'gray'))}[{wtp.capitalize()}]")
        c2.markdown(f"**Recommended approach:** {nlp_res.get('recommended_approach','—')}")
        st.info(f"💡 {nlp_res.get('insight','—')}")
        signals = nlp_res.get("stress_signals") or []
        if signals:
            st.warning("⚠️ Stress signals: " + " · ".join(signals))

    with st.expander("💬 Show raw chat history"):
        try:
            for m in json.loads(row.get("chat_history","[]")):
                icon = "🧑 Customer" if m["role"]=="customer" else "🤖 Agent"
                st.markdown(f"**{icon}:** {m['text']}")
        except Exception:
            st.write(row.get("chat_history","No chat data"))

    st.divider()
    st.subheader("📈 Dataset overview")
    total = len(df); paid = df["payment_success"].sum()
    o1,o2,o3,o4 = st.columns(4)
    o1.metric("Total customers",     total)
    o2.metric("Payment success rate",f"{paid/total:.1%}")
    o3.metric("Avg outstanding",     f"€{df['outstanding_amount'].mean():,.0f}")
    o4.metric("Avg days past due",   f"{df['days_past_due'].mean():.1f}")
    st.bar_chart(df["final_successful_channel"].value_counts())

    st.divider()
    st.subheader("📋 Batch view — customers ranked by priority")
    with st.expander("⚙️ Batch settings", expanded=False):
        batch_size     = st.slider("Customers to score",10,100,50,step=10)
        filter_channel = st.multiselect("Filter channel", ["SMS","Email","Call","Chat"],default=[])
        filter_strategy= st.multiselect("Filter strategy",["Direct Payment","Payment Plan"],default=[])

    if st.button("🚀 Run batch scoring", type="primary"):
        sample  = df.sample(min(batch_size,len(df)),random_state=42).reset_index(drop=True)
        results = []
        prog    = st.progress(0,text="Scoring customers…")
        for i,(_,row_b) in enumerate(sample.iterrows()):
            try:
                r = nba.recommend(row_b.to_dict())
                results.append({
                    "Customer ID":     r["customer_id"],
                    "Name":            f"{row_b.get('first_name','')} {row_b.get('last_name','')}",
                    "Pay prob %":      r["payment_probability"],
                    "Channel":         r["recommended_channel"],
                    "Strategy":        r["recommended_strategy"],
                    "Tone":            r["message_tone"],
                    "Sentiment":       r["nlp_analysis"].get("sentiment",0),
                    "Willingness":     r["nlp_analysis"].get("willingness_to_pay","—"),
                    "Days past due":   row_b.get("days_past_due",0),
                    "Outstanding (€)": row_b.get("outstanding_amount",0),
                })
            except Exception:
                pass
            prog.progress((i+1)/len(sample),text=f"Scoring {i+1}/{len(sample)}…")
        prog.empty()
        batch_df = pd.DataFrame(results).sort_values("Pay prob %",ascending=False)
        if filter_channel:  batch_df = batch_df[batch_df["Channel"].isin(filter_channel)]
        if filter_strategy: batch_df = batch_df[batch_df["Strategy"].isin(filter_strategy)]
        def priority(p): return "🟢 High" if p>=65 else "🟡 Medium" if p>=40 else "🔴 Low"
        batch_df.insert(0,"Priority",batch_df["Pay prob %"].apply(priority))
        s1,s2,s3 = st.columns(3)
        s1.metric("🟢 High",  (batch_df["Priority"]=="🟢 High").sum())
        s2.metric("🟡 Medium",(batch_df["Priority"]=="🟡 Medium").sum())
        s3.metric("🔴 Low",   (batch_df["Priority"]=="🔴 Low").sum())
        def highlight_priority(val):
            if "High"   in str(val): return "background-color:#d4edda;color:#155724"
            if "Medium" in str(val): return "background-color:#fff3cd;color:#856404"
            if "Low"    in str(val): return "background-color:#f8d7da;color:#721c24"
            return ""
        styled = (batch_df.style.map(highlight_priority,subset=["Priority"])
                  .format({"Pay prob %":"{:.1f}%","Sentiment":"{:+.2f}","Outstanding (€)":"€{:,.0f}"}))
        st.dataframe(styled,width="stretch",height=420)
        st.download_button("⬇️ Download CSV",batch_df.to_csv(index=False).encode(),"batch_nba_results.csv","text/csv")

# ══════════════════════════════════════════════════════════════════════════════
with tab2:
# ══════════════════════════════════════════════════════════════════════════════
    st.subheader("🚨 Early Financial Distress Detection")
    st.caption("Identifies customers showing warning signs BEFORE they miss payments.")

    ec1, ec2 = st.columns(2)
    with ec1:
        st.markdown(f"**👤 {ed_row.get('first_name','')} {ed_row.get('last_name','')}** ({ed_row.get('customer_id','')})")
        st.table(pd.DataFrame({
            "Field": ["Country","Age","Employment","Salary","Outstanding","Installment"],
            "Value": [str(ed_row.get("country","—")),str(ed_row.get("age","—")),
                      str(ed_row.get("employment_status","—")),f"€{ed_row.get('salary',0):,}",
                      f"€{ed_row.get('outstanding_amount',0):,}",f"€{ed_row.get('installment_amount',0):,}"],
        }))

    with ec2:
        try:
            distress_rec = distress.predict(ed_row)
        except Exception as e:
            st.error(f"❌ Distress model failed: {e}")
            distress_rec = None

    if distress_rec:
        score        = distress_rec["risk_score"]
        tier         = distress_rec["risk_tier"]
        tier_color   = {"Low":"green","Medium":"orange","High":"red"}[tier]
        tier_badge_t = {"Low":"high","Medium":"medium","High":"low"}[tier]
        rf = distress_rec.get("red_flags",0)
        gf = distress_rec.get("green_flags",0)

        # ── Score + badges row ────────────────────────────────────────────────
        d1,d2,d3,d4 = st.columns(4)
        d1.markdown(f"### Risk score: :{tier_color}[{score}/100]")
        d1.progress(score/100)
        d2.markdown("**Risk tier**")
        d2.markdown(risk_badge("Tier",tier,tier_badge_t), unsafe_allow_html=True)
        d3.markdown("**Flags**")
        d3.markdown(
            risk_badge("🔴 Red",f"{rf}/7","low" if rf>=3 else "medium" if rf>=2 else "high") +
            risk_badge("🟢 Green",f"{gf}/5","high" if gf>=3 else "medium" if gf>=2 else "neutral"),
            unsafe_allow_html=True)
        d4.markdown("**Action**")
        d4.info(distress_rec["action"])

        # ── Tier legend ───────────────────────────────────────────────────────
        g1,g2,g3 = st.columns(3)
        g1.markdown(risk_badge("🟢 Low","0–30","high"),     unsafe_allow_html=True)
        g2.markdown(risk_badge("🟡 Medium","31–60","medium"),unsafe_allow_html=True)
        g3.markdown(risk_badge("🔴 High","61–100","low"),   unsafe_allow_html=True)

        # ── Risk drivers + Positive signals side by side ──────────────────────
        st.divider()
        rd_col, gf_col = st.columns(2)

        with rd_col:
            st.markdown("**🔍 Risk drivers**")
            drivers = distress_rec["top_drivers"]
            if drivers and "no single dominant" not in drivers[0].lower() and "no significant" not in drivers[0].lower():
                for driver in drivers:
                    icon = "🔴" if any(w in driver.lower() for w in
                                       ["rapidly","missed","unemployed","low balance",
                                        "significant","unstable","elevated","worsening"]) else "🟡"
                    st.markdown(f"{icon} {driver}")
            else:
                st.caption("Score driven by combined moderate signals — no single dominant factor.")

        with gf_col:
            st.markdown("**✅ Positive signals**")
            GREEN_FLAG_CHECKS = [
                ("Balance > 2x debt",                  lambda r: r.get("balance_to_debt_ratio",0) > 2.0),
                ("Balance > 1.5x monthly salary",      lambda r: r.get("bank_balance",0) > r.get("salary",1)*1.5),
                ("Instalment < 15% of salary",         lambda r: r.get("installment_to_income",0) < 0.15),
                ("Employed + debt < 50% of salary",    lambda r: r.get("employment_status","")=="Employed"
                                                                  and r.get("outstanding_amount",0) < r.get("salary",1)*0.5),
                ("No missed payments + stable trend",  lambda r: r.get("missed_payment_count",0)==0
                                                                  and r.get("payment_delay_trend",0) < 1.0),
                ("Full-time employment",               lambda r: r.get("employment_status","")=="Employed"),
                ("Improving payment trend",            lambda r: r.get("payment_delay_trend",0) < 0),
                ("Consistent payment behaviour",       lambda r: r.get("payment_consistency",0) > 0.65),
            ]
            active_green = [label for label, check in GREEN_FLAG_CHECKS if check(ed_row)]
            if active_green:
                for g in active_green:
                    st.markdown(f"🟢 {g}")
            else:
                st.caption("No positive signals detected.")

        # ── Behavioural features ──────────────────────────────────────────────
        st.divider()
        st.markdown("**📈 Behavioural feature profile**")
        b1, b2 = st.columns(2)
        with b1:
            st.table(pd.DataFrame({
                "Feature": ["Payment delay trend","Late payment frequency",
                            "Missed payments (6mo)","Payment consistency"],
                "Value":   [f"{ed_row.get('payment_delay_trend',0):+.2f} days/month",
                            f"{ed_row.get('late_payment_frequency',0):.0%}",
                            str(int(ed_row.get('missed_payment_count',0))),
                            f"{ed_row.get('payment_consistency',0):.0%}"],
            }))
        with b2:
            st.table(pd.DataFrame({
                "Feature": ["Debt-to-income ratio","Instalment-to-income",
                            "Balance-to-debt ratio","Risky spending score"],
                "Value":   [f"{ed_row.get('debt_to_income_ratio',0):.2f}",
                            f"{ed_row.get('installment_to_income',0):.0%} of salary",
                            f"{ed_row.get('balance_to_debt_ratio',0):.2f}",
                            f"{ed_row.get('risky_spending_score',0):.0%}"],
            }))

        # ── Spending risk profile ─────────────────────────────────────────────
        st.divider()
        st.markdown("**🛍️ Spending risk profile**")
        spending = distress_rec.get("spending_analysis", {})
        cats     = spending.get("categories", [])
        dominant = spending.get("dominant_risk")
        if dominant:
            dom_color = {"high":"red","medium":"orange"}.get(dominant["tier"],"gray")
            st.markdown(f"⚠️ Dominant risk category: :{dom_color}[**{dominant['label']}** ({dominant['ratio']:.0%} of spending)]")
        if cats:
            tier_icon  = {"high":"🔴","medium":"🟡","low":"🟢"}
            tier_label = {"high":"High risk","medium":"Medium risk","low":"Normal"}
            st.table(pd.DataFrame([{
                "Category":   c["label"],
                "Share":      f"{c['ratio']:.0%}",
                "Visual":     "█"*int(c["ratio"]*20) or "·",
                "Risk level": f"{tier_icon.get(c['tier'],'·')} {tier_label.get(c['tier'],'')}",
            } for c in cats]))

        # ── Payment history ───────────────────────────────────────────────────
        st.divider()
        st.markdown("**📉 Payment delay history (last 6 months)**")
        try:
            history = json.loads(ed_row.get("payment_history_json","[]"))
            if history:
                st.bar_chart(pd.DataFrame(
                    {"Days past due": history},
                    index=[f"M-{5-i}" if i<5 else "Now" for i in range(len(history))]
                ))
        except Exception:
            st.caption("No payment history available.")

        # ── NBA escalation ────────────────────────────────────────────────────
        if tier == "High":
            st.divider()
            st.error("⚠️ High risk — if this customer misses next payment, NBA engine recommends:")
            try:
                rec_esc = nba.recommend({
                    **ed_row, "days_past_due":1, "chat_history":"[]",
                    "channel_success_rates": json.dumps({"SMS":0.25,"Email":0.25,"Call":0.25,"Chat":0.25}),
                    "num_messages_sent":0,"num_attempts_before_success":0,"previous_strategy":"Direct Payment",
                })
                e1,e2,e3,e4 = st.columns(4)
                e1.markdown(f"**Channel**\n\n{rec_esc.get('recommended_channel','—')}")
                e2.markdown(f"**Strategy**\n\n{rec_esc.get('recommended_strategy','—')}")
                e3.markdown(f"**Tone**\n\n{rec_esc.get('message_tone','—')}")
                e4.markdown(f"**Timing**\n\n{rec_esc.get('recommended_timing','—')[:35]}")
            except Exception as e:
                st.warning(f"NBA escalation failed: {e}")

        # ── Debug expander (always last) ──────────────────────────────────────
        with st.expander("🔎 View all customer data (debug)", expanded=False):
            for section, fields in {
                "👤 Profile": {
                    "Customer ID":        ed_row.get("customer_id","—"),
                    "Country":            ed_row.get("country","—"),
                    "Age":                ed_row.get("age","—"),
                    "Employment":         ed_row.get("employment_status","—"),
                    "Marital status":     ed_row.get("marital_status","—"),
                    "Kids":               ed_row.get("num_kids","—"),
                },
                "💶 Financial": {
                    "Salary":             f"€{ed_row.get('salary',0):,}",
                    "Bank balance":       f"€{ed_row.get('bank_balance',0):,}",
                    "Outstanding":        f"€{ed_row.get('outstanding_amount',0):,}",
                    "Instalment":         f"€{ed_row.get('installment_amount',0):,}",
                    "Salary date":        ed_row.get("salary_payment_date","—"),
                },
                "📊 Ratios": {
                    "Debt-to-income":     f"{ed_row.get('debt_to_income_ratio',0):.3f}",
                    "Instalment/income":  f"{ed_row.get('installment_to_income',0):.0%}",
                    "Balance/debt":       f"{ed_row.get('balance_to_debt_ratio',0):.3f}",
                    "Balance/salary":     f"{ed_row.get('bank_balance',0)/max(ed_row.get('salary',1),1):.2f}x",
                },
                "📈 Behaviour": {
                    "Delay trend":        f"{ed_row.get('payment_delay_trend',0):+.3f} days/month",
                    "Late freq >3d":      f"{ed_row.get('late_payment_frequency',0):.0%}",
                    "Missed payments":    str(ed_row.get("missed_payment_count",0)),
                    "Consistency":        f"{ed_row.get('payment_consistency',0):.0%}",
                },
                "⚠️ Signals": {
                    "Risky spending":     f"{ed_row.get('risky_spending_score',0):.0%}",
                    "Will default":       str(ed_row.get("will_default","—")),
                },
            }.items():
                st.markdown(f"**{section}**")
                st.table(pd.DataFrame({"Field":list(fields.keys()),"Value":[str(v) for v in fields.values()]}))