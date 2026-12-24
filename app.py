"""Streamlit interactive dashboard for YouTube NLP Video Evaluator (English UI + Multi-Model Switcher)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from src.fetcher import list_cached_videos, load_cached_analysis
from src.mock_data import MOCK_ANALYSIS_RESULT
from src.nlp_engine import STOPWORDS_EN_TR, SentimentEngine, get_available_models
from src.scorer import analyze_youtube_video

EVAL_DIR = Path(__file__).resolve().parent / "eval"

st.set_page_config(
    page_title="YouTube NLP Video Evaluator",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.verdict-badge {
    display: inline-block;
    padding: 0.4rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.02em;
}
.comment-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.65rem;
    background-color: rgba(128, 128, 128, 0.06);
}
.comment-meta {
    font-size: 0.8rem;
    opacity: 0.78;
    margin-top: 0.35rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained NLP model into memory...")
def get_sentiment_engine(model_key: str) -> SentimentEngine:
    return SentimentEngine(model_key=model_key)


def verdict_colors(verdict: str) -> tuple[str, str]:
    low = verdict.lower()
    if "highly" in low:
        return ("#14532d", "#dcfce7")
    if "positive" in low:
        return ("#1e3a8a", "#dbeafe")
    if "polarized" in low or "controversial" in low:
        return ("#78350f", "#fef3c7")
    if "low" in low:
        return ("#7f1d1d", "#fee2e2")
    return ("#334155", "#e2e8f0")


def render_gauge(score: float) -> go.Figure:
    bar_color = (
        "#16a34a" if score >= 80 else ("#2563eb" if score >= 65 else ("#f59e0b" if score >= 45 else "#dc2626"))
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30}},
            title={"text": "Overall Video Evaluation Score", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 45], "color": "rgba(220, 38, 38, 0.16)"},
                    {"range": [45, 65], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [65, 80], "color": "rgba(37, 99, 235, 0.16)"},
                    {"range": [80, 100], "color": "rgba(22, 163, 74, 0.18)"},
                ],
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def render_sentiment_donut(dist: dict[str, float]) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    values = [dist["positive"], dist["neutral"], dist["negative"]]
    colors = ["#22c55e", "#94a3b8", "#ef4444"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="Sentiment Distribution",
        height=310,
        margin=dict(l=15, r=15, t=45, b=15),
        showlegend=False,
    )
    return fig


def render_aspect_chart(aspects: list[dict]) -> go.Figure:
    df = pd.DataFrame(aspects)
    fig = px.bar(
        df,
        x="score",
        y="aspect",
        orientation="h",
        color="score",
        color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
        range_color=[0, 100],
        text=df.apply(lambda r: f"{r['score']:.0f}/100 ({r['mentions']})", axis=1),
        labels={"score": "Satisfaction Score (0-100)", "aspect": "Video Quality Aspect"},
        title="Aspect-Based Video Satisfaction",
    )
    fig.update_layout(
        height=310,
        xaxis_range=[0, 108],
        coloraxis_showscale=False,
        margin=dict(l=15, r=15, t=45, b=15),
    )
    fig.update_traces(textposition="outside")
    return fig


def render_topics_chart(topics: list[dict]) -> go.Figure:
    df = pd.DataFrame(topics)
    fig = px.bar(
        df,
        x="count",
        y="term",
        orientation="h",
        color="avg_sentiment",
        color_continuous_scale=["#ef4444", "#cbd5e1", "#22c55e"],
        range_color=[-1, 1],
        hover_data={"avg_sentiment": ":.2f", "count": True},
        labels={
            "count": "Comment Mentions",
            "term": "Topic / Keyphrase",
            "avg_sentiment": "Avg Sentiment",
        },
        title="Top Extracted Keyphrases & Sentiment Polarity",
    )
    fig.update_layout(
        height=380,
        yaxis={"categoryorder": "total ascending"},
        margin=dict(l=15, r=15, t=45, b=15),
    )
    return fig


def render_wordcloud(comments: list[dict]) -> plt.Figure | None:
    joined = " ".join(c.get("text", "") for c in comments).strip()
    if len(joined) < 10:
        return None
    wc = WordCloud(
        width=900,
        height=420,
        background_color="white",
        stopwords=STOPWORDS_EN_TR,
        colormap="viridis",
        max_words=80,
        collocations=False,
    ).generate(joined)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def render_comment_card(item: dict) -> None:
    label_cap = str(item.get("label", "")).capitalize()
    date_part = f" · 📅 {item['date']}" if item.get("date") else ""
    st.markdown(
        f"""
        <div class="comment-card">
            <div>{item.get('text', '')}</div>
            <div class="comment-meta">
                👍 {item.get('likes', 0)} likes · 🏷️ {label_cap} (score: {item.get('score', 0):+.2f}){date_part}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every=3)
def render_live_training_monitor() -> None:
    st.markdown("### 📡 Live Training Monitor (Auto-Updates Every 3s)")
    status_path = EVAL_DIR / "live_training_status.json"
    if not status_path.exists():
        st.info("No active or recent live training telemetry found (`eval/live_training_status.json`).")
        return

    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        st.caption("Reading live status update...")
        return

    status = data.get("status", "unknown")
    badge_color = "#16a34a" if status == "completed" else ("#2563eb" if status == "running" else "#f59e0b")
    st.markdown(
        f"**Model:** `{data.get('model', 'N/A')}` · **Device:** `{data.get('device', 'N/A')}` · "
        f"**Status:** <span style='color:{badge_color};font-weight:700'>{status.upper()}</span>",
        unsafe_allow_html=True,
    )
    st.caption(data.get("message", ""))

    pct = float(data.get("progress_pct", 0.0))
    st.progress(min(1.0, max(0.0, pct / 100.0)), text=f"{pct:.1f}% Complete — Step {data.get('global_step', 0)} / {data.get('total_steps', 0)}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("⏳ Remaining (ETA)", data.get("eta_str", "--"))
    m2.metric("⏱️ Elapsed", data.get("elapsed_str", "--"))
    m3.metric("🔁 Epoch", f"{data.get('epoch', 0)} / {data.get('total_epochs', 0)}")
    cur_loss = data.get("current_loss")
    m4.metric("📉 Live Loss", f"{cur_loss:.4f}" if isinstance(cur_loss, (int, float)) else "--")
    m5.metric("🖥️ GPU VRAM", f"{data.get('gpu_mem_mb', 0):.0f} MB")

    step_hist = data.get("step_history", [])
    if step_hist:
        df_steps = pd.DataFrame(step_hist)
        fig_loss = px.line(
            df_steps,
            x="step",
            y="loss",
            title="Real-Time Training Loss Curve",
            labels={"step": "Optimizer Step", "loss": "Weighted Cross-Entropy Loss"},
        )
        fig_loss.update_layout(height=280, margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_loss, use_container_width=True)

    ep_hist = data.get("epoch_history", [])
    if ep_hist:
        st.markdown("#### Epoch Validation Progress (English vs. Turkish)")
        st.dataframe(pd.DataFrame(ep_hist), use_container_width=True, hide_index=True)

    final_m = data.get("final_metrics")
    if final_m:
        st.markdown("#### Final Multilingual Test Evaluation")
        rows = [
            {"Benchmark": "EN TweetEval Test (N=12,284)", **final_m["en_tweeteval_test"]},
            {"Benchmark": "TR Winvoker Test (N=5,000)", **final_m["tr_winvoker_test"]},
            {"Benchmark": "EN YouTube Domain Test (N=90)", **final_m["en_youtube_test"]},
            {"Benchmark": "TR YouTube Domain Test (N=60)", **final_m["tr_youtube_test"]},
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_benchmarks_tab() -> None:
    st.markdown("### 🧪 Trained Models, Optimization & Ablation Benchmarks")
    summary_path = EVAL_DIR / "final_benchmark_summary.json"
    if not summary_path.exists():
        st.info("Run `python training/run_all.py` to generate training benchmarks and plots.")
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    st.markdown("#### 1. Cross-Architecture Performance (Trained on TweetEval 45.6K -> Tested In-Domain & on YouTube)")
    st.dataframe(pd.DataFrame(summary["models"]), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2, gap="medium")
    comp_img = EVAL_DIR / "model_comparison_chart.png"
    ablation_img = EVAL_DIR / "ablation_study.png"
    if comp_img.exists():
        c1.image(str(comp_img), caption="Model Comparison: In-Domain vs. YouTube Domain-Transfer Macro-F1", use_container_width=True)
    if ablation_img.exists():
        c2.image(str(ablation_img), caption="Preprocessing & Feature Engineering Ablation Study", use_container_width=True)

    st.markdown("#### 2. Training Curves (Custom BiLSTM+Attention vs. Fine-Tuned DistilRoBERTa)")
    lc1, lc2 = st.columns(2, gap="medium")
    bilstm_img = EVAL_DIR / "bilstm_learning_curves.png"
    tr_img = EVAL_DIR / "transformer_learning_curves.png"
    if bilstm_img.exists():
        lc1.image(str(bilstm_img), caption="Custom BiLSTM + Attention Learning Curves", use_container_width=True)
    if tr_img.exists():
        lc2.image(str(tr_img), caption="Fine-Tuned DistilRoBERTa Learning Curves", use_container_width=True)

    cm_img = EVAL_DIR / "confusion_matrices.png"
    if cm_img.exists():
        st.markdown("#### 3. Confusion Matrices on Real YouTube Comments")
        st.image(str(cm_img), use_container_width=True)

    quant = summary.get("quantization")
    if quant:
        st.markdown("#### 4. Deployment Optimization: Dynamic INT8 Quantization (CPU)")
        q_df = pd.DataFrame(
            [
                {"Precision": "FP32 (Original)", **quant["fp32"]},
                {"Precision": "INT8 Dynamic Quantized", **{k: v for k, v in quant["int8_dynamic"].items() if k not in {"speedup_x", "size_reduction_pct"}}},
            ]
        )
        st.dataframe(q_df, use_container_width=True, hide_index=True)
        st.success(
            f"INT8 Quantization reduced model size by **{quant['int8_dynamic']['size_reduction_pct']}%** "
            f"and achieved **{quant['int8_dynamic']['speedup_x']}x** CPU inference speedup."
        )


    multi_path = EVAL_DIR / "multilingual_results.json"
    multi_img = EVAL_DIR / "multilingual_learning_curves.png"
    if multi_path.exists():
        st.markdown("#### 5. Bilingual Fine-Tuned XLM-RoBERTa (English + Turkish)")
        mdata = json.loads(multi_path.read_text(encoding="utf-8"))
        mrows = [
            {"Benchmark": "EN TweetEval Test (N=12,284)", **mdata["en_tweeteval_test"]},
            {"Benchmark": "TR Winvoker Test (N=5,000)", **mdata["tr_winvoker_test"]},
            {"Benchmark": "EN YouTube Test (N=90)", **mdata["en_youtube_test"]},
            {"Benchmark": "TR YouTube Test (N=60)", **mdata["tr_youtube_test"]},
        ]
        st.dataframe(pd.DataFrame(mrows), use_container_width=True, hide_index=True)
        if multi_img.exists():
            st.image(str(multi_img), caption="Bilingual XLM-RoBERTa Learning Curves (EN vs. TR)", use_container_width=True)

    ge_path = EVAL_DIR / "goemotions_adaptation_results.json"
    ge_img = EVAL_DIR / "goemotions_adaptation_comparison.png"
    if ge_path.exists():
        st.markdown("#### 6. Data Quality Experiment: Auto-Labeled (Stage 2A) vs. Human-Labeled GoEmotions (Stage 2B)")
        ge = json.loads(ge_path.read_text(encoding="utf-8"))
        ge_rows = [
            {
                "Stage": "Stage 1 (TweetEval + Winvoker)",
                "GoEmotions Human F1 (N=4,575)": ge["stage1_clean"]["goemotions_test"]["macro_f1"],
                "TR Winvoker F1 (N=5,000)": ge["stage1_clean"]["tr_winvoker_test"]["macro_f1"],
                "3Blue1Brown False Negatives (/497)": f"{ge['stage1_clean']['audit_3blue1brown']['negative_count']} ({ge['stage1_clean']['audit_3blue1brown']['negative_pct']}%)",
            },
            {
                "Stage": "Stage 2A (+Auto-Labeled 1M YouTube — Noisy)",
                "GoEmotions Human F1 (N=4,575)": "— (Contaminated)",
                "TR Winvoker F1 (N=5,000)": 0.9043,
                "3Blue1Brown False Negatives (/497)": "27 (5.4% — Worse)",
            },
            {
                "Stage": "Stage 2B (+Human-Labeled GoEmotions ACL 2020)",
                "GoEmotions Human F1 (N=4,575)": ge["stage2b_human_goemotions"]["goemotions_test"]["macro_f1"],
                "TR Winvoker F1 (N=5,000)": ge["stage2b_human_goemotions"]["tr_winvoker_test"]["macro_f1"],
                "3Blue1Brown False Negatives (/497)": f"{ge['stage2b_human_goemotions']['audit_3blue1brown']['negative_count']} ({ge['stage2b_human_goemotions']['audit_3blue1brown']['negative_pct']}% — Best)",
            },
        ]
        st.dataframe(pd.DataFrame(ge_rows), use_container_width=True, hide_index=True)
        if ge_img.exists():
            st.image(str(ge_img), caption="Stage 1 vs. Stage 2A (Noisy Auto-Labeled) vs. Stage 2B (Human GoEmotions)", use_container_width=True)


def render_dashboard(data: dict) -> None:
    video = data["video"]
    stats = data["stats"]
    ev = data["evaluation"]

    col_thumb, col_info = st.columns([1.2, 3.2], gap="medium")
    with col_thumb:
        if video.get("thumbnail"):
            st.image(video["thumbnail"], use_container_width=True)
    with col_info:
        st.subheader(video.get("title", "Video Title"))
        st.caption(
            f"📺 Channel: **{video.get('channel', 'Unknown')}** · "
            f"🤖 Model: **{data.get('model_name', 'N/A')}** · "
            f"🔗 [Watch on YouTube]({video.get('url', '')})"
        )
        fg, bg = verdict_colors(ev["verdict"])
        st.markdown(
            f'<span class="verdict-badge" style="color:{fg}; background:{bg};">{ev["verdict"]}</span>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fetched Comments", stats["total_fetched"])
        m2.metric("Valid Comments", stats["valid_comments"])
        m3.metric("Spam Filtered", stats["spam_filtered"])
        m4.metric("Toxic Flagged", stats["toxic_count"])

    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📊 Video Scorecard",
            "🔍 Topics & Timestamps",
            "💬 Top Comments & Data",
            "⚖️ Compare Videos",
            "🧪 Model Benchmarks",
            "📡 Live Training Monitor",
        ]
    )

    with tab1:
        g_col, kpi_col = st.columns([1.3, 1.7], gap="large")
        with g_col:
            st.plotly_chart(render_gauge(ev["overall_score"]), use_container_width=True)
        with kpi_col:
            k1, k2 = st.columns(2)
            k1.metric("Like-Weighted Sentiment", f"{ev['sentiment_score']:.1f} / 100")
            k2.metric("Community Health", f"{ev['community_health_score']:.1f} / 100")
            k3, k4 = st.columns(2)
            k3.metric("Polarization Index", f"{ev.get('polarization_index', 0.0):.2f}")
            k4.metric("Sample Confidence", ev.get("confidence_level", "Medium"))

            st.markdown("#### Evaluation Summary")
            for bullet in ev.get("summary_bullets", []):
                st.markdown(f"- {bullet}")

        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.plotly_chart(render_sentiment_donut(ev["distribution"]), use_container_width=True)
        with c_right:
            aspects = data.get("aspects", [])
            if aspects:
                st.plotly_chart(render_aspect_chart(aspects), use_container_width=True)
            else:
                st.info("Insufficient explicit mentions of predefined video quality aspects in this sample.")

    with tab2:
        t_left, t_right = st.columns([1.2, 1.0], gap="medium")
        with t_left:
            topics = data.get("topics", [])
            if topics:
                st.plotly_chart(render_topics_chart(topics), use_container_width=True)
            else:
                st.info("Insufficient term frequency to extract key topics.")
        with t_right:
            st.markdown("#### Word Cloud")
            wc_fig = render_wordcloud(data.get("comments", []))
            if wc_fig is not None:
                st.pyplot(wc_fig, use_container_width=True)
                plt.close(wc_fig)
            else:
                st.info("Could not generate word cloud.")

        st.divider()
        ts_col, trend_col = st.columns(2, gap="medium")
        with ts_col:
            st.markdown("#### ⏱️ Most Discussed Video Moments")
            timestamps = data.get("timestamps", [])
            if timestamps:
                for ts in timestamps:
                    icon = "🟢" if ts["avg_sentiment"] > 0.15 else ("🔴" if ts["avg_sentiment"] < -0.15 else "⚪")
                    link = f"{video['url']}&t={ts['seconds']}s"
                    st.markdown(
                        f"- {icon} **[{ts['time']}]({link})** — {ts['mentions']} mentions "
                        f"(avg sentiment: `{ts['avg_sentiment']:+.2f}`)"
                    )
            else:
                st.info("No frequent timestamp (`mm:ss`) references detected in this comment sample.")

        with trend_col:
            st.markdown("#### 📈 Sentiment Trend Over Time")
            df_c = pd.DataFrame(data.get("comments", []))
            if not df_c.empty and "date" in df_c.columns and df_c["date"].notna().sum() >= 5:
                df_dated = df_c.dropna(subset=["date"]).copy()
                df_dated["month"] = df_dated["date"].astype(str).str.slice(0, 7)
                monthly = (
                    df_dated.groupby("month")["score"]
                    .agg(["mean", "count"])
                    .reset_index()
                    .sort_values("month")
                )
                fig_trend = px.line(
                    monthly,
                    x="month",
                    y="mean",
                    markers=True,
                    hover_data={"count": True, "mean": ":.2f"},
                    labels={"month": "Month", "mean": "Mean Sentiment (-1 to +1)"},
                )
                fig_trend.update_layout(height=280, yaxis_range=[-1.05, 1.05], margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Not enough dated comments to plot sentiment over time.")

    with tab3:
        highlights = data.get("highlights", {})
        h1, h2, h3 = st.columns(3, gap="medium")
        with h1:
            st.markdown("#### 💚 Most Positive Comments")
            for item in highlights.get("top_positive", []):
                render_comment_card(item)
        with h2:
            st.markdown("#### ❤️‍🩹 Most Negative Comments")
            for item in highlights.get("top_negative", []):
                render_comment_card(item)
        with h3:
            st.markdown("#### 🔥 Most Liked Comments")
            for item in highlights.get("top_liked", []):
                render_comment_card(item)

        st.divider()
        st.markdown("#### 📋 All Analyzed Comments")
        df_all = pd.DataFrame(data.get("comments", []))
        if not df_all.empty:
            filter_label = st.multiselect(
                "Filter by predicted sentiment",
                options=["positive", "neutral", "negative"],
                default=["positive", "neutral", "negative"],
            )
            filtered = df_all[df_all["label"].isin(filter_label)]
            st.dataframe(filtered, use_container_width=True, height=320)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "📥 Download Comments (CSV)",
                    data=filtered.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{video['id']}_comment_analysis.csv",
                    mime="text/csv",
                )
            with d2:
                st.download_button(
                    "📥 Download Full Report (JSON)",
                    data=json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"{video['id']}_video_report.json",
                    mime="application/json",
                )

    with tab4:
        st.markdown("#### Side-by-Side Video Comparison")
        cached_list = list_cached_videos()
        if len(cached_list) < 2:
            st.info("Analyze and cache at least 2 videos to compare them side by side.")
        else:
            options = {f"{c['title'][:45]} [{c['model'][:18]}] ({c['score']}/100)": c["cache_key"] for c in cached_list}
            labels_list = list(options.keys())
            c_sel1, c_sel2 = st.columns(2)
            v1_label = c_sel1.selectbox("Video 1", labels_list, index=0)
            v2_label = c_sel2.selectbox("Video 2", labels_list, index=min(1, len(labels_list) - 1))

            d1 = load_cached_analysis(options[v1_label])
            d2 = load_cached_analysis(options[v2_label])
            if d1 and d2:
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Video": f"{d1['video']['title'][:35]} ({d1.get('model_name', '')[:16]})",
                            "Overall Score": d1["evaluation"]["overall_score"],
                            "Sentiment Score": d1["evaluation"]["sentiment_score"],
                            "Community Health": d1["evaluation"]["community_health_score"],
                            "Positive (%)": d1["evaluation"]["distribution"]["positive"],
                            "Negative (%)": d1["evaluation"]["distribution"]["negative"],
                            "Verdict": d1["evaluation"]["verdict"],
                        },
                        {
                            "Video": f"{d2['video']['title'][:35]} ({d2.get('model_name', '')[:16]})",
                            "Overall Score": d2["evaluation"]["overall_score"],
                            "Sentiment Score": d2["evaluation"]["sentiment_score"],
                            "Community Health": d2["evaluation"]["community_health_score"],
                            "Positive (%)": d2["evaluation"]["distribution"]["positive"],
                            "Negative (%)": d2["evaluation"]["distribution"]["negative"],
                            "Verdict": d2["evaluation"]["verdict"],
                        },
                    ]
                )
                st.dataframe(cmp_df, use_container_width=True, hide_index=True)
                fig_cmp = px.bar(
                    cmp_df.melt(
                        id_vars="Video",
                        value_vars=["Overall Score", "Sentiment Score", "Community Health"],
                        var_name="Metric",
                        value_name="Score",
                    ),
                    x="Metric",
                    y="Score",
                    color="Video",
                    barmode="group",
                    range_y=[0, 105],
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

    with tab5:
        render_benchmarks_tab()

    with tab6:
        render_live_training_monitor()


def main() -> None:
    st.title("🎬 NLP-Based YouTube Comment Analysis & Video Evaluation System")

    available_models = get_available_models()
    model_labels = {display: key for key, display in available_models}

    with st.sidebar:
        st.header("Analysis Settings")
        url_input = st.text_input(
            "YouTube Video URL or ID",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        selected_model_label = st.selectbox(
            "NLP Sentiment Model",
            options=list(model_labels.keys()),
            index=0,
            help="Switch between our locally trained models to compare predictions live.",
        )
        selected_model_key = model_labels[selected_model_label]

        max_comments = st.slider(
            "Max Top-Level Comments",
            min_value=50,
            max_value=500,
            value=150,
            step=50,
        )
        sort_choice = st.radio(
            "Comment Sort Order",
            options=["Most Popular", "Most Recent"],
            horizontal=True,
        )
        use_cache = st.checkbox("Use local cache (if available)", value=True)
        run_btn = st.button("🚀 Analyze Video", type="primary", use_container_width=True)

        st.divider()
        st.subheader("⚡ Cached Demo Analyses")
        cached = list_cached_videos()
        if cached:
            cache_display = [f"{c['title'][:34]} ({c['score']})" for c in cached]
            selected_cached = st.selectbox("Quick-load cached video", options=["-- Select --"] + cache_display)
            if selected_cached != "-- Select --":
                idx = cache_display.index(selected_cached)
                if st.button("📂 Load Selected Analysis", use_container_width=True):
                    loaded = load_cached_analysis(cached[idx]["cache_key"])
                    if loaded:
                        st.session_state["analysis_result"] = loaded
        else:
            st.caption("No cached analyses yet.")

        if st.button("🧪 Preview with Mock Data", use_container_width=True):
            st.session_state["analysis_result"] = MOCK_ANALYSIS_RESULT

    if run_btn:
        if not url_input.strip():
            st.warning("Please enter a valid YouTube video URL or ID.")
        else:
            progress_bar = st.progress(0.0, text="Initializing...")
            try:
                engine = get_sentiment_engine(selected_model_key)
                sort_key = "popular" if sort_choice == "Most Popular" else "recent"

                def _update(frac: float, msg: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, frac)), text=msg)

                result = analyze_youtube_video(
                    url_or_id=url_input,
                    max_comments=max_comments,
                    sort_by=sort_key,
                    use_cache=use_cache,
                    model_key=selected_model_key,
                    engine=engine,
                    progress_callback=_update,
                )
                st.session_state["analysis_result"] = result
                progress_bar.empty()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Analysis failed: {exc}")

    if "analysis_result" in st.session_state:
        render_dashboard(st.session_state["analysis_result"])
    else:
        home_tab1, home_tab2 = st.tabs(["📡 Live Training Monitor", "🧪 Model Benchmarks"])
        with home_tab1:
            render_live_training_monitor()
        with home_tab2:
            render_benchmarks_tab()


if __name__ == "__main__":
    main()
