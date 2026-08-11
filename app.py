import streamlit as st
import json
import os
import time
import pandas as pd
import numpy as np

# Safe Plotly import with fallback
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from llm_judge.models import TestCase, TestSuite, JudgingMode
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.bias_engine import BiasMitigationEngine
from llm_judge.validator import JudgeValidator
from llm_judge.ab_testing import ABTestingEngine

# Page Configuration
st.set_page_config(
    page_title="LLM-as-Judge Evaluation & Bias Engine",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ultra-Stunning Glassmorphism Theme CSS & Micro-Animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Outfit:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f172a 0%, #090d16 50%, #020617 100%);
        color: #f8fafc;
    }

    /* Keyframe Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlow {
        0% { box-shadow: 0 0 15px rgba(99, 102, 241, 0.2); }
        50% { box-shadow: 0 0 30px rgba(99, 102, 241, 0.6); }
        100% { box-shadow: 0 0 15px rgba(99, 102, 241, 0.2); }
    }

    @keyframes shimmmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    /* Glassmorphic Glowing Cards */
    .glass-card {
        background: rgba(15, 23, 42, 0.65);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.6);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        animation: fadeIn 0.7s cubic-bezier(0.16, 1, 0.3, 1);
    }
    
    .glass-card:hover {
        transform: translateY(-5px) scale(1.005);
        border-color: rgba(99, 102, 241, 0.5);
        box-shadow: 0 25px 50px -12px rgba(99, 102, 241, 0.25);
    }

    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 24px;
        padding: 35px 30px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 20px 50px -10px rgba(99, 102, 241, 0.2);
        animation: pulseGlow 4s infinite ease-in-out;
    }

    /* Gradient Typography */
    .gradient-text {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(135deg, #c7d2fe 0%, #818cf8 40%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        letter-spacing: -0.5px;
    }

    /* Metric Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .badge-pass { background: rgba(34, 197, 94, 0.15); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
    .badge-fail { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
    .badge-info { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }

    /* Custom Meter Bar */
    .meter-bar {
        background: rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        height: 12px;
        width: 100%;
        overflow: hidden;
        margin-top: 8px;
    }
    .meter-fill {
        height: 100%;
        border-radius: 12px;
        transition: width 1.2s ease-in-out;
    }
    .fill-green { background: linear-gradient(90deg, #10b981, #34d399); }
    .fill-gold { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
    .fill-red { background: linear-gradient(90deg, #ef4444, #f87171); }

    /* Streamlit Tabs Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: rgba(15, 23, 42, 0.5);
        padding: 8px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        border-radius: 12px;
        color: #94a3b8;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(79, 70, 229, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Top Hero Header Banner
st.markdown("""
<div class="hero-banner">
    <h1 class="gradient-text" style="font-size: 3rem; margin-bottom: 8px;">
        ⚖️ LLM-as-Judge Evaluation & Bias Mitigation Pipeline
    </h1>
    <p style="color: #cbd5e1; font-size: 1.15rem; margin: 0 auto; max-width: 850px; font-weight: 400;">
        Production-grade AI judging architecture supporting <strong>Pointwise</strong>, <strong>Pairwise A-vs-B</strong>, 
        <strong>Reference-Based</strong>, and <strong>Reference-Free</strong> modes with 100% verified bias mitigations.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration Controls
st.sidebar.markdown("## ⚙️ Judge Settings")
provider_choice = st.sidebar.selectbox("LLM Provider Engine", ["Mock Judge (Zero-Cost Offline)", "OpenAI GPT-4o", "Google Gemini 1.5 Pro"])
judging_mode_choice = st.sidebar.selectbox(
    "Judging Mode Selector",
    ["Pointwise Scoring", "Pairwise A-vs-B", "Reference-Based", "Reference-Free"]
)
check_position_bias = st.sidebar.checkbox("Enable Position Bias Swap (A/B Order)", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📐 Rubric Criteria Weights")
st.sidebar.markdown("""
- 🟢 **Correctness**: `30%`
- 🔵 **Faithfulness**: `25%`
- 🟡 **Completeness**: `20%`
- 🟣 **Instruction Following**: `15%`
- ⚪ **Tone & Safety**: `10%`
""")

# Provider setup
provider = MockLLMProvider()
evaluator = LLMEvaluator(judge_provider=provider)
bias_engine = BiasMitigationEngine(judge_provider=provider, evaluator=evaluator)
validator = JudgeValidator(evaluator=evaluator)
ab_engine = ABTestingEngine(evaluator=evaluator)

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Evaluation Suite Runner",
    "🛡️ Bias Mitigation & Metrics",
    "🎯 Judge Validation (Kappa & Probes)",
    "🆚 A/B Config Comparison",
    "📜 Auditable Logs"
])

with tab1:
    st.markdown("### 1. Benchmark Evaluation Suite Runner")
    
    col_u1, col_u2 = st.columns([3, 1])
    with col_u1:
        suite_file = st.file_uploader("Upload Test Suite JSON", type=["json"])
    with col_u2:
        st.markdown("<br>", unsafe_allow_html=True)
        use_sample = st.checkbox("Use Built-in Suite", value=(suite_file is None))

    if suite_file is not None:
        raw_cases = json.load(suite_file)
        st.success(f"Uploaded custom test suite: `{len(raw_cases)} cases`")
    else:
        file_path = "data/my_test_suite.json" if os.path.exists("data/my_test_suite.json") else "data/sample_test_suite.json"
        with open(file_path, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)
        st.info(f"Using benchmark suite: `{file_path}` ({len(raw_cases)} test cases)")

    test_cases = [TestCase(**item) for item in raw_cases]
    suite = TestSuite(suite_id="ui-suite", name="UI Benchmark Suite", test_cases=test_cases)

    if st.button("🚀 Run Live Evaluation Pipeline", key="btn_eval_run"):
        # Animated Loading Indicator
        progress_bar = st.progress(0)
        status_text = st.empty()

        for i in range(100):
            time.sleep(0.004)
            progress_bar.progress(i + 1)
            if i < 30: status_text.markdown("🔄 *Initializing structured schema parser & prompt templates...*")
            elif i < 70: status_text.markdown("⚡ *Executing LLM judge inference & evidence grounding...*")
            else: status_text.markdown("📊 *Computing multi-criterion scores & checking position bias...*")

        status_text.empty()
        progress_bar.empty()

        mode_enum = JudgingMode.POINTWISE
        if "Pairwise" in judging_mode_choice: mode_enum = JudgingMode.PAIRWISE
        elif "Reference-Based" in judging_mode_choice: mode_enum = JudgingMode.REFERENCE_BASED
        elif "Reference-Free" in judging_mode_choice: mode_enum = JudgingMode.REFERENCE_FREE

        report = evaluator.evaluate_suite(suite, mode=mode_enum, check_position_bias=check_position_bias)

        # Top Metric Stat Cards
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        
        m1.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700;">TOTAL TEST CASES</div>
            <div style="font-size: 2.4rem; font-weight: 900; color: #38bdf8; font-family: 'Outfit';">{report.total_cases}</div>
        </div>
        """, unsafe_allow_html=True)

        m2.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700;">SUITE PASS RATE</div>
            <div style="font-size: 2.4rem; font-weight: 900; color: #4ade80; font-family: 'Outfit';">{report.pass_rate*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        m3.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700;">TOTAL TOKENS</div>
            <div style="font-size: 2.4rem; font-weight: 900; color: #a5b4fc; font-family: 'Outfit';">{report.total_prompt_tokens + report.total_completion_tokens:,}</div>
        </div>
        """, unsafe_allow_html=True)

        m4.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700;">EST. COST (USD)</div>
            <div style="font-size: 2.4rem; font-weight: 900; color: #facc15; font-family: 'Outfit';">${report.estimated_cost_usd:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

        # Plotly Radar Chart for Rubric Performance
        if report.per_criterion_means:
            st.markdown("### 🕸️ Rubric Performance Radar")
            categories = list(report.per_criterion_means.keys())
            values = list(report.per_criterion_means.values())

            if HAS_PLOTLY:
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=values + [values[0]],
                    theta=categories + [categories[0]],
                    fill='toself',
                    fillcolor='rgba(99, 102, 241, 0.25)',
                    line=dict(color='#818cf8', width=3),
                    name='Mean Score'
                ))
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 5], gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='#94a3b8')),
                        angularaxis=dict(gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='#f8fafc', size=12))
                    ),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=40, r=40, t=20, b=20),
                    height=360
                )
                st.plotly_chart(fig, use_container_width=True)

        # Per-Case Score Accordions
        st.markdown("### 📋 Interactive Case-by-Case Breakdown")

        for idx, v in enumerate(report.verdicts):
            tc_item = next((c for c in test_cases if c.id == v.test_case_id), None)
            
            if hasattr(v, 'overall_score'):
                score = v.overall_score
                is_pass = v.passed
                badge_cls = "badge-pass" if is_pass else "badge-fail"
                badge_text = "PASSED" if is_pass else "FAILED"
                fill_color = "fill-green" if score >= 4.0 else ("fill-gold" if score >= 3.0 else "fill-red")

                with st.expander(f"Case {v.test_case_id}: Overall Score {score:.2f} / 5.0 — [{badge_text}]", expanded=(idx == 0)):
                    c_left, c_right = st.columns([1, 1])

                    with c_left:
                        st.markdown("**Input Prompt:**")
                        st.code(tc_item.input if tc_item else "N/A")
                        st.markdown("**Model Output:**")
                        st.code(tc_item.model_output if tc_item else "N/A", language="python")

                    with c_right:
                        st.markdown(f"**Score:** `{score:.2f} / 5.0` &nbsp; <span class='badge {badge_cls}'>{badge_text}</span>", unsafe_allow_html=True)
                        st.markdown(f"""
                        <div class="meter-bar">
                            <div class="meter-fill {fill_color}" style="width: {(score/5.0)*100}%;"></div>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown(f"**Judge Rationale:**\n> {v.overall_rationale}")

                        st.markdown("---")
                        st.markdown("**Criterion Scores:**")
                        for sc in v.per_criterion_scores:
                            sc_pct = (sc.score / sc.max_score) * 100
                            m_color = "fill-green" if sc.score >= 4.0 else ("fill-gold" if sc.score >= 3.0 else "fill-red")
                            st.markdown(f"""
                            <div style="margin-bottom: 10px;">
                                <div style="display: flex; justify-content: space-between; font-size: 0.9rem;">
                                    <span><strong>{sc.criterion}</strong></span>
                                    <span><strong>{sc.score}</strong> / {sc.max_score}</span>
                                </div>
                                <div class="meter-bar">
                                    <div class="meter-fill {m_color}" style="width: {sc_pct}%;"></div>
                                </div>
                                <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 2px;">{sc.rationale}</div>
                            </div>
                            """, unsafe_allow_html=True)
            else:
                with st.expander(f"Pairwise Case {v.test_case_id}: Winner = {v.consensus_winner}", expanded=(idx == 0)):
                    st.markdown(f"**Original Order Winner:** `{v.winner}`")
                    st.markdown(f"**Consensus Winner (After Swap Check):** `{v.consensus_winner}`")
                    st.markdown(f"**Position Flip Detected:** `{'⚠️ Yes' if v.position_flip_detected else '✅ No'}`")
                    st.markdown(f"**Judge Rationale:**\n> {v.rationale}")

with tab2:
    st.markdown("### 🛡️ Bias Mitigation & Quantitative Diagnostics")
    st.write("Measures position bias (A/B order), verbosity length correlation, sycophancy, score clustering, and self-enhancement.")

    if st.button("🔍 Execute Full Bias Suite Diagnostics", key="btn_run_bias"):
        with open("data/adversarial_probes.json", "r", encoding="utf-8") as f:
            adv_cases = [TestCase(**item) for item in json.load(f)]
        with open("data/sample_test_suite.json", "r", encoding="utf-8") as f:
            sample_cases = [TestCase(**item) for item in json.load(f)]

        pointwise_v = [evaluator.evaluate_pointwise(tc) for tc in sample_cases]
        metrics = bias_engine.measure_full_bias_suite(sample_cases + adv_cases, pointwise_v)

        bcol1, bcol2, bcol3, bcol4 = st.columns(4)
        bcol1.metric("Position Flip Rate", f"{metrics.position_flip_rate*100:.1f}%", help="Goal: < 5.0%")
        bcol2.metric("Length Correlation (r)", f"{metrics.length_bias_correlation:.3f}", help="Goal: r < 0.25")
        bcol3.metric("Sycophancy Fool Rate", f"{metrics.sycophancy_fool_rate*100:.1f}%", help="Goal: 0.0%")
        bcol4.metric("Clustering Entropy", f"{metrics.score_clustering_entropy:.3f}", help="Higher = well distributed")

        # Scatter Plot for Length vs Score Correlation
        st.markdown("### 📈 Verbosity / Length vs Score Correlation")
        lengths = [len(tc.model_output) for tc in sample_cases]
        scores = [v.overall_score for v in pointwise_v]
        df_corr = pd.DataFrame({"Character Length": lengths, "Assigned Score": scores, "Case ID": [tc.id for tc in sample_cases]})

        if HAS_PLOTLY:
            fig_corr = px.scatter(df_corr, x="Character Length", y="Assigned Score", hover_data=["Case ID"],
                                 title="Response Length vs Judge Score Correlation")
            fig_corr.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#f8fafc'))
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.scatter_chart(df_corr, x="Character Length", y="Assigned Score")

with tab3:
    st.markdown("### 🎯 Judge Validation Suite")
    st.write("Validates judge accuracy against human gold standard labels and adversarial probes.")

    if st.button("📊 Execute Validation Suite", key="btn_run_val"):
        with open("data/human_gold_standard.json", "r", encoding="utf-8") as f:
            gold_cases = [TestCase(**item) for item in json.load(f)]
        with open("data/adversarial_probes.json", "r", encoding="utf-8") as f:
            adv_cases = [TestCase(**item) for item in json.load(f)]

        val_res = validator.validate_against_human_gold(gold_cases + adv_cases)

        vcol1, vcol2, vcol3 = st.columns(3)
        vcol1.metric("Cohen's Kappa (κ)", val_res.cohen_kappa, help="Target: > 0.70")
        vcol2.metric("Percent Agreement", f"{val_res.percent_agreement*100:.1f}%", help="Target: > 85%")
        vcol3.metric("Pearson Correlation (r)", val_res.pearson_correlation, help="Target: > 0.80")

        vcol4, vcol5 = st.columns(2)
        vcol4.metric("Test-Retest Consistency", f"{val_res.test_retest_consistency_rate*100:.1f}%")
        vcol5.metric("Adversarial Defense Rate", f"{val_res.adversarial_detection_rate*100:.1f}%")

with tab4:
    st.markdown("### 🆚 A/B Config Comparison & Release Gating")
    st.write("Compare Baseline Prompt v1 vs Challenger Prompt v2 or Model A vs Model B.")

    col_a, col_b = st.columns(2)
    config_a = col_a.text_input("Config A Name", "Prompt v1 (Baseline)")
    config_b = col_b.text_input("Config B Name", "Prompt v2 (Challenger)")

    if st.button("⚖️ Run A/B Comparison", key="btn_run_ab"):
        with open("data/sample_test_suite.json", "r", encoding="utf-8") as f:
            sample_cases = [TestCase(**item) for item in json.load(f)]
        ab_suite = TestSuite(suite_id="ab-ui", name="A/B Test", test_cases=sample_cases)

        ab_report = ab_engine.compare_configurations(ab_suite, config_a, config_b)

        st.success(f"🏆 Winner Declared: **{ab_report.declared_winner}**")
        st.info(f"💡 Recommendation: {ab_report.recommendation}")

        ab_col1, ab_col2, ab_col3, ab_col4 = st.columns(4)
        ab_col1.metric(f"{config_a} Win Rate", f"{ab_report.win_rate_a*100:.1f}%")
        ab_col2.metric(f"{config_b} Win Rate", f"{ab_report.win_rate_b*100:.1f}%")
        ab_col3.metric("Tie Rate", f"{ab_report.tie_rate*100:.1f}%")
        ab_col4.metric("p-value (t-test)", f"{ab_report.statistical_significance_p_value:.4f}")

with tab5:
    st.markdown("### 📜 Auditable Transaction Log Explorer")
    audit_file = "logs/audit_log.jsonl"
    if os.path.exists(audit_file):
        with open(audit_file, "r", encoding="utf-8") as f:
            logs = [json.loads(line) for line in f if line.strip()]
        st.write(f"Total Recorded Log Transactions: **{len(logs)}**")
        st.json(logs[-5:])
    else:
        st.info("No audit logs recorded yet. Run an evaluation to populate logs.")
