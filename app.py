"""Streamlit interactive dashboard for YouTube NLP Video Evaluator."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from src.fetcher import list_cached_videos, load_cached_analysis
from src.mock_data import MOCK_ANALYSIS_RESULT
from src.nlp_engine import DEFAULT_MODEL_NAME, STOPWORDS_TR_EN, SentimentEngine
from src.scorer import analyze_youtube_video

st.set_page_config(
    page_title="YouTube NLP Video Değerlendirme Sistemi",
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


@st.cache_resource(show_spinner="Transformer NLP modeli belleğe yükleniyor (ilk açılışta ~15-30 sn)...")
def get_sentiment_engine(model_name: str = DEFAULT_MODEL_NAME) -> SentimentEngine:
    return SentimentEngine(model_name=model_name)


def verdict_colors(verdict: str) -> tuple[str, str]:
    low = verdict.lower()
    if "yüksek" in low:
        return ("#14532d", "#dcfce7")
    if "olumlu" in low:
        return ("#1e3a8a", "#dbeafe")
    if "kutuplaş" in low or "tartışma" in low:
        return ("#78350f", "#fef3c7")
    if "düşük" in low:
        return ("#7f1d1d", "#fee2e2")
    return ("#334155", "#e2e8f0")


def render_gauge(score: float) -> go.Figure:
    bar_color = (
        "#16a34a" if score >= 75 else ("#2563eb" if score >= 60 else ("#f59e0b" if score >= 45 else "#dc2626"))
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30}},
            title={"text": "Genel Video Değerlendirme Skoru", "font": {"size": 16}},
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
    labels = ["Pozitif", "Nötr", "Negatif"]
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
        title="Duygu Dağılımı",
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
        labels={"score": "Memnuniyet Puanı (0-100)", "aspect": "Değerlendirme Boyutu"},
        title="Boyut Bazlı Video Memnuniyeti",
    )
    fig.update_layout(
        height=310,
        xaxis_range=[0, 105],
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
            "count": "Geçtiği Yorum Sayısı",
            "term": "Konu / Kavram",
            "avg_sentiment": "Ort. Duygu",
        },
        title="Yorumlarda Öne Çıkan Kavramlar ve Duygu Yönü",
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
        stopwords=STOPWORDS_TR_EN,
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
    label_tr = {"positive": "Pozitif", "neutral": "Nötr", "negative": "Negatif"}.get(
        item.get("label", ""), item.get("label", "")
    )
    date_part = f" · 📅 {item['date']}" if item.get("date") else ""
    st.markdown(
        f"""
        <div class="comment-card">
            <div>{item.get('text', '')}</div>
            <div class="comment-meta">
                👍 {item.get('likes', 0)} beğeni · 🏷️ {label_tr} (skor: {item.get('score', 0):+.2f}){date_part}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(data: dict) -> None:
    video = data["video"]
    stats = data["stats"]
    ev = data["evaluation"]

    # Header video card
    col_thumb, col_info = st.columns([1.2, 3.2], gap="medium")
    with col_thumb:
        if video.get("thumbnail"):
            st.image(video["thumbnail"], use_container_width=True)
    with col_info:
        st.subheader(video.get("title", "Video Başlığı"))
        st.caption(f"📺 Kanal: **{video.get('channel', 'Bilinmiyor')}** · 🔗 [YouTube'da Aç]({video.get('url', '')})")
        fg, bg = verdict_colors(ev["verdict"])
        st.markdown(
            f'<span class="verdict-badge" style="color:{fg}; background:{bg};">{ev["verdict"]}</span>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Çekilen Yorum", stats["total_fetched"])
        m2.metric("Geçerli Yorum", stats["valid_comments"])
        m3.metric("Filtrelenen Spam", stats["spam_filtered"])
        m4.metric("Toksik Yorum", stats["toxic_count"])

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Video Değerlendirme Karnesi",
            "🔍 Konu & Zaman Analizi",
            "💬 Öne Çıkan Yorumlar & Veri",
            "⚖️ Video Karşılaştır",
        ]
    )

    with tab1:
        g_col, kpi_col = st.columns([1.3, 1.7], gap="large")
        with g_col:
            st.plotly_chart(render_gauge(ev["overall_score"]), use_container_width=True)
        with kpi_col:
            k1, k2 = st.columns(2)
            k1.metric("Duygu Puanı (Beğeni Ağırlıklı)", f"{ev['sentiment_score']:.1f} / 100")
            k2.metric("Topluluk Sağlığı", f"{ev['community_health_score']:.1f} / 100")
            k3, k4 = st.columns(2)
            k3.metric("Kutuplaşma Endeksi", f"{ev.get('polarization_index', 0.0):.2f}")
            k4.metric("Örneklem Güven Düzeyi", ev.get("confidence_level", "Orta"))

            st.markdown("#### Değerlendirme Özeti")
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
                st.info("Bu videodaki yorumlarda tanımlı kalite boyutlarına (ses, anlatım, kurgu vb.) yeterli doğrudan atıf bulunamadı.")

    with tab2:
        t_left, t_right = st.columns([1.2, 1.0], gap="medium")
        with t_left:
            topics = data.get("topics", [])
            if topics:
                st.plotly_chart(render_topics_chart(topics), use_container_width=True)
            else:
                st.info("Konu çıkarımı için yeterli kelime yoğunluğu oluşmadı.")
        with t_right:
            st.markdown("#### Kelime Bulutu")
            wc_fig = render_wordcloud(data.get("comments", []))
            if wc_fig is not None:
                st.pyplot(wc_fig, use_container_width=True)
                plt.close(wc_fig)
            else:
                st.info("Kelime bulutu oluşturulamadı.")

        st.divider()
        ts_col, trend_col = st.columns(2, gap="medium")
        with ts_col:
            st.markdown("#### ⏱️ Videonun En Çok Konuşulan Anları")
            timestamps = data.get("timestamps", [])
            if timestamps:
                for ts in timestamps:
                    emoji_icon = "🟢" if ts["avg_sentiment"] > 0.15 else ("🔴" if ts["avg_sentiment"] < -0.15 else "⚪")
                    link = f"{video['url']}&t={ts['seconds']}s"
                    st.markdown(
                        f"- {emoji_icon} **[{ts['time']}]({link})** — {ts['mentions']} yorum "
                        f"(ort. duygu: `{ts['avg_sentiment']:+.2f}`)"
                    )
            else:
                st.info("Yorumlarda belirgin zaman damgası (`mm:ss`) referansı bulunmadı.")

        with trend_col:
            st.markdown("#### 📈 Tarihe Göre Duygu Eğilimi")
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
                    labels={"month": "Ay", "mean": "Ortalama Duygu (-1 ile +1)"},
                )
                fig_trend.update_layout(height=280, yaxis_range=[-1.05, 1.05], margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Zaman serisi grafiği için yeterli tarihli yorum yok.")

    with tab3:
        highlights = data.get("highlights", {})
        h1, h2, h3 = st.columns(3, gap="medium")
        with h1:
            st.markdown("#### 💚 En Pozitif Yorumlar")
            for item in highlights.get("top_positive", []):
                render_comment_card(item)
        with h2:
            st.markdown("#### ❤️‍🩹 En Negatif Yorumlar")
            for item in highlights.get("top_negative", []):
                render_comment_card(item)
        with h3:
            st.markdown("#### 🔥 En Çok Beğenilen Yorumlar")
            for item in highlights.get("top_liked", []):
                render_comment_card(item)

        st.divider()
        st.markdown("#### 📋 Tüm Analiz Edilen Yorumlar")
        df_all = pd.DataFrame(data.get("comments", []))
        if not df_all.empty:
            filter_label = st.multiselect(
                "Duygu filtresi",
                options=["positive", "neutral", "negative"],
                default=["positive", "neutral", "negative"],
            )
            filtered = df_all[df_all["label"].isin(filter_label)]
            st.dataframe(filtered, use_container_width=True, height=320)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "📥 Yorumları CSV Olarak İndir",
                    data=filtered.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{video['id']}_yorum_analizi.csv",
                    mime="text/csv",
                )
            with d2:
                st.download_button(
                    "📥 Tam Raporu JSON Olarak İndir",
                    data=json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"{video['id']}_video_raporu.json",
                    mime="application/json",
                )

    with tab4:
        st.markdown("#### İki Videoyu Yan Yana Karşılaştır")
        cached_list = list_cached_videos()
        if len(cached_list) < 2:
            st.info(
                "Karşılaştırma yapabilmek için en az 2 farklı videoyu analiz edip önbelleğe kaydedin."
            )
        else:
            options = {f"{c['title'][:55]} ({c['score']}/100)": c["id"] for c in cached_list}
            labels_list = list(options.keys())
            c_sel1, c_sel2 = st.columns(2)
            v1_label = c_sel1.selectbox("1. Video", labels_list, index=0)
            v2_label = c_sel2.selectbox("2. Video", labels_list, index=min(1, len(labels_list) - 1))

            d1 = load_cached_analysis(options[v1_label])
            d2 = load_cached_analysis(options[v2_label])
            if d1 and d2:
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Video": d1["video"]["title"][:40],
                            "Genel Skor": d1["evaluation"]["overall_score"],
                            "Duygu Puanı": d1["evaluation"]["sentiment_score"],
                            "Topluluk Sağlığı": d1["evaluation"]["community_health_score"],
                            "Pozitif (%)": d1["evaluation"]["distribution"]["positive"],
                            "Negatif (%)": d1["evaluation"]["distribution"]["negative"],
                            "Karar": d1["evaluation"]["verdict"],
                        },
                        {
                            "Video": d2["video"]["title"][:40],
                            "Genel Skor": d2["evaluation"]["overall_score"],
                            "Duygu Puanı": d2["evaluation"]["sentiment_score"],
                            "Topluluk Sağlığı": d2["evaluation"]["community_health_score"],
                            "Pozitif (%)": d2["evaluation"]["distribution"]["positive"],
                            "Negatif (%)": d2["evaluation"]["distribution"]["negative"],
                            "Karar": d2["evaluation"]["verdict"],
                        },
                    ]
                )
                st.dataframe(cmp_df, use_container_width=True, hide_index=True)

                fig_cmp = px.bar(
                    cmp_df.melt(
                        id_vars="Video",
                        value_vars=["Genel Skor", "Duygu Puanı", "Topluluk Sağlığı"],
                        var_name="Metrik",
                        value_name="Puan",
                    ),
                    x="Metrik",
                    y="Puan",
                    color="Video",
                    barmode="group",
                    range_y=[0, 105],
                )
                st.plotly_chart(fig_cmp, use_container_width=True)


def main() -> None:
    st.title("🎬 Doğal Dil İşleme Tabanlı YouTube Yorum Analizi ve Video Değerlendirme Sistemi")

    with st.sidebar:
        st.header("Analiz Ayarları")
        url_input = st.text_input(
            "YouTube Video URL veya ID",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        max_comments = st.slider(
            "Maksimum Yorum Sayısı",
            min_value=50,
            max_value=500,
            value=150,
            step=50,
            help="CPU üzerinde hızlı analiz için 100-250 arası önerilir.",
        )
        sort_choice = st.radio(
            "Yorum Sıralaması",
            options=["En Popüler", "En Yeni"],
            horizontal=True,
        )
        use_cache = st.checkbox("Önbellekten kullan (varsa)", value=True)
        run_btn = st.button("🚀 Videoyu Analiz Et", type="primary", use_container_width=True)

        st.divider()
        st.subheader("⚡ Kayıtlı / Demo Videolar")
        cached = list_cached_videos()
        if cached:
            selected_cached = st.selectbox(
                "Önbellekten hızlı yükle",
                options=["-- Seçin --"] + [f"{c['title'][:42]} ({c['score']})" for c in cached],
            )
            if selected_cached != "-- Seçin --":
                idx = [f"{c['title'][:42]} ({c['score']})" for c in cached].index(selected_cached)
                if st.button("📂 Seçili Analizi Göster", use_container_width=True):
                    loaded = load_cached_analysis(cached[idx]["id"])
                    if loaded:
                        st.session_state["analysis_result"] = loaded
        else:
            st.caption("Henüz önbelleğe alınmış video yok.")

        if st.button("🧪 Örnek (Mock) Veri ile Önizle", use_container_width=True):
            st.session_state["analysis_result"] = MOCK_ANALYSIS_RESULT

    if run_btn:
        if not url_input.strip():
            st.warning("Lütfen bir YouTube video bağlantısı girin.")
        else:
            progress_bar = st.progress(0.0, text="Başlatılıyor...")
            try:
                engine = get_sentiment_engine(DEFAULT_MODEL_NAME)
                sort_key = "popular" if sort_choice == "En Popüler" else "recent"

                def _update(frac: float, msg: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, frac)), text=msg)

                result = analyze_youtube_video(
                    url_or_id=url_input,
                    max_comments=max_comments,
                    sort_by=sort_key,
                    use_cache=use_cache,
                    engine=engine,
                    progress_callback=_update,
                )
                st.session_state["analysis_result"] = result
                progress_bar.empty()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Analiz sırasında hata oluştu: {exc}")

    if "analysis_result" in st.session_state:
        render_dashboard(st.session_state["analysis_result"])
    else:
        st.info(
            "Sol menüden bir **YouTube video bağlantısı** girip **Videoyu Analiz Et** butonuna basın "
            "veya arayüzü incelemek için **Örnek (Mock) Veri ile Önizle** seçeneğini kullanın."
        )


if __name__ == "__main__":
    main()
