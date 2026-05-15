import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import joblib
import json
import re
import os

st.set_page_config(
    page_title="SentimentIQ",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Design tokens — Light theme ────────────────────────────────────────────────
BG_PAGE  = "#f8f9fc"
BG_CARD  = "#ffffff"
BG_CARD2 = "#f1f4f9"
BORDER   = "#e2e8f0"
BORDER2  = "#cbd5e1"
TEXT_PRI = "#0f172a"
TEXT_MUT = "#64748b"
TEXT_HEAD= "#0f172a"
PRIMARY  = "#6366f1"
SECOND   = "#818cf8"
SUCCESS  = "#059669"
DANGER   = "#dc2626"
WARNING  = "#d97706"
NEUTRAL  = "#0ea5e9"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', sans-serif !important;
    background-color: {BG_PAGE} !important;
    color: {TEXT_PRI} !important;
}}
.stApp {{ background-color: {BG_PAGE} !important; }}

/* Hide sidebar */
section[data-testid="stSidebar"] {{ display: none !important; }}

/* Horizontal pill navigation */
div[data-testid="stHorizontalBlock"] div[data-testid="stRadio"] > div {{
    display: flex !important;
    flex-direction: row !important;
    gap: 6px !important;
    flex-wrap: wrap !important;
}}
div[data-testid="stRadio"] label {{
    background: {BG_CARD} !important;
    border: 1.5px solid {BORDER2} !important;
    border-radius: 30px !important;
    padding: 0.45rem 1.2rem !important;
    color: #0f172a !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
    white-space: nowrap !important;
}}
div[data-testid="stRadio"] label:hover {{
    border-color: {PRIMARY} !important;
    color: {PRIMARY} !important;
    background: rgba(99,102,241,0.05) !important;
}}
div[data-testid="stRadio"] label:has(input:checked) {{
    background: {PRIMARY} !important;
    border-color: {PRIMARY} !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}}
div[data-testid="stRadio"] input {{ display: none !important; }}
div[data-testid="stRadio"] > label {{ display: none !important; }}

/* Cards */
.card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}}
.card-title {{
    font-size: 0.7rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.1em;
    color: {TEXT_MUT}; margin-bottom: 0.8rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
}}

/* Metric tiles */
.metric-tile {{
    background: {BG_CARD}; border: 1px solid {BORDER};
    border-radius: 10px; padding: 1.2rem 1.5rem;
    border-top: 3px solid {PRIMARY};
}}
.metric-label {{ color: {TEXT_MUT}; font-size: 0.72rem;
    font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.08em; margin-bottom: 0.4rem; }}
.metric-value {{ font-size: 1.8rem; font-weight: 700; color: {TEXT_HEAD}; }}
.metric-sub {{ font-size: 0.75rem; color: {TEXT_MUT}; margin-top: 0.2rem; }}

/* Section header */
.section-header {{
    margin-bottom: 1.5rem;
    padding-bottom: 0.8rem;
    border-bottom: 2px solid {BORDER};
}}
.section-title {{
    font-size: 1.3rem; font-weight: 700;
    color: {TEXT_HEAD}; margin: 0;
}}
.section-sub {{
    color: {TEXT_MUT}; font-size: 0.85rem;
    margin-top: 0.3rem;
}}

/* Sentiment result box */
.result-positive {{
    background: rgba(5,150,105,0.07);
    border: 2px solid rgba(5,150,105,0.3);
    border-radius: 12px; padding: 1.5rem;
    text-align: center;
}}
.result-negative {{
    background: rgba(220,38,38,0.07);
    border: 2px solid rgba(220,38,38,0.3);
    border-radius: 12px; padding: 1.5rem;
    text-align: center;
}}
.result-neutral {{
    background: rgba(14,165,233,0.07);
    border: 2px solid rgba(14,165,233,0.3);
    border-radius: 12px; padding: 1.5rem;
    text-align: center;
}}

/* Buttons */
.stButton > button {{
    background: {PRIMARY} !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
}}

/* Plotly axis override */
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text,
.js-plotly-plot .plotly .g-xtitle text,
.js-plotly-plot .plotly .g-ytitle text {{
    fill: {TEXT_PRI} !important;
    font-size: 12px !important;
}}
/* Force nav labels dark */
div[data-testid="stRadio"] label p {{
    color: #0f172a !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}}
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        base = os.path.join(os.path.dirname(__file__), '..', 'models')
        model = joblib.load(os.path.join(base, 'best_model.pkl'))
        tfidf = joblib.load(os.path.join(base, 'tfidf_vectorizer.pkl'))
        lr    = joblib.load(os.path.join(base, 'lr_model.pkl'))
        with open(os.path.join(base, 'model_stats.json')) as f:
            stats = json.load(f)
        return model, tfidf, lr, stats, True
    except Exception as e:
        return None, None, None, None, False


model, tfidf, lr, stats, model_loaded = load_model()


# ── NLP helpers ────────────────────────────────────────────────────────────────
try:
    from nltk.corpus import stopwords
    import nltk
    nltk.download('stopwords', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()


def clean_tweet(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return ' '.join(words)


def predict_sentiment(text, model, tfidf, has_proba=True):
    cleaned = clean_tweet(text)
    if not cleaned.strip():
        return {'sentiment': 'Neutral', 'confidence': 0.5,
                'prob_pos': 0.5, 'cleaned': cleaned}
    X    = tfidf.transform([cleaned])
    pred = model.predict(X)[0]
    if has_proba:
        prob = model.predict_proba(X)[0][1]
    else:
        score = model.decision_function(X)[0]
        prob  = 1 / (1 + np.exp(-score))
    conf = prob if pred == 1 else 1 - prob
    return {
        'sentiment':  'Positive' if pred == 1 else 'Negative',
        'confidence': round(float(conf), 4),
        'prob_pos':   round(float(prob), 4),
        'cleaned':    cleaned,
    }


def pcfg(h=300):
    return dict(
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD2,
        font=dict(color=TEXT_PRI, family='Inter'), height=h,
        margin=dict(t=30, b=30, l=10, r=10),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER2,
                   tickfont=dict(color=TEXT_PRI, size=11),
                   title_font=dict(color=TEXT_HEAD)),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER2,
                   tickfont=dict(color=TEXT_PRI, size=11),
                   title_font=dict(color=TEXT_HEAD)),
        legend=dict(bgcolor='rgba(0,0,0,0)',
                    font=dict(color=TEXT_PRI, size=11)),
    )


# ── Top nav header ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='background:{BG_CARD};border-bottom:1px solid {BORDER};
     padding:1rem 2rem;margin:-1rem -1rem 1.5rem;
     display:flex;align-items:center;justify-content:space-between'>
    <div>
        <span style='font-size:1.1rem;font-weight:700;
            color:{TEXT_HEAD}'>SentimentIQ</span>
        <span style='font-size:0.78rem;color:{TEXT_MUT};
            margin-left:0.8rem'>Twitter Sentiment Analysis</span>
    </div>
    <div style='display:flex;gap:8px;align-items:center'>
        <span style='background:rgba(99,102,241,0.1);
            border:1px solid rgba(99,102,241,0.3);
            color:{PRIMARY};border-radius:20px;
            padding:3px 12px;font-size:0.72rem;font-weight:600'>
            TF-IDF + {stats["best_model"] if model_loaded else "N/A"}
        </span>
        <span style='background:rgba(5,150,105,0.1);
            border:1px solid rgba(5,150,105,0.3);
            color:{SUCCESS};border-radius:20px;
            padding:3px 12px;font-size:0.72rem;font-weight:600'>
            1.6M Tweets
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Navigation ─────────────────────────────────────────────────────────────────
col_nav, _ = st.columns([3, 1])
with col_nav:
    page = st.radio("", options=[
        "Overview", "Analyse Tweet", "Batch Analysis",
        "Word Insights", "Model Performance"
    ], horizontal=True, label_visibility="collapsed")

st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown(f"""
    <div class="section-header">
        <p class="section-title">Twitter Sentiment Analysis</p>
        <p class="section-sub">
            Classic ML pipeline — TF-IDF vectorisation + {stats["best_model"] if model_loaded else "model"}
            trained on 1.6 million tweets
        </p>
    </div>""", unsafe_allow_html=True)

    if not model_loaded:
        st.warning("Run notebooks 01-04 to generate model files.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    best_metrics = stats['metrics']
    model_name   = stats['best_model']
    acc  = best_metrics['Accuracy'][model_name]
    f1   = best_metrics['F1'][model_name]
    auc  = best_metrics['ROC-AUC'][model_name]

    for col, label, val, sub, color in [
        (c1, "Best Model",  model_name.split()[0], "algorithm", PRIMARY),
        (c2, "Accuracy",    f"{float(acc)*100:.1f}%", "on 40K test tweets", SUCCESS),
        (c3, "F1 Score",    str(f1), "harmonic mean", PRIMARY),
        (c4, "ROC-AUC",     str(auc), "discrimination ability", SUCCESS),
    ]:
        col.markdown(f"""
        <div class="metric-tile" style="border-top-color:{color}">
            <p class="metric-label">{label}</p>
            <p class="metric-value" style="color:{color}">{val}</p>
            <p class="metric-sub">{sub}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        # Model comparison bar chart
        models   = list(best_metrics['Accuracy'].keys())
        accs     = [float(best_metrics['Accuracy'][m]) for m in models]
        f1s      = [float(best_metrics['F1'][m]) for m in models]
        short    = [m.split()[0] for m in models]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Accuracy', x=short, y=accs,
            marker_color=PRIMARY, opacity=0.85,
            text=[f'{v*100:.1f}%' for v in accs],
            textposition='outside', textfont=dict(color=TEXT_PRI)
        ))
        fig.add_trace(go.Bar(
            name='F1 Score', x=short, y=f1s,
            marker_color=SUCCESS, opacity=0.85,
            text=[f'{v:.3f}' for v in f1s],
            textposition='outside', textfont=dict(color=TEXT_PRI)
        ))
        cfg = pcfg(h=320)
        cfg['barmode'] = 'group'
        cfg['title']   = dict(text='Model Comparison',
                              font=dict(color=TEXT_HEAD, size=13))
        cfg['yaxis']['range'] = [0.7, 1.0]
        fig.update_layout(**cfg)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Pipeline steps
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="card-title">NLP Pipeline</p>',
                    unsafe_allow_html=True)
        for step, detail in [
            ("1. Text Cleaning",
             "Lowercase, remove URLs, @mentions, punctuation, stopwords"),
            ("2. Tokenisation",
             "Split into words, remove words shorter than 2 characters"),
            ("3. TF-IDF Vectorisation",
             "50,000 features, unigrams + bigrams, sublinear TF"),
            ("4. Classification",
             f"{model_name} — trained on 160,000 tweets"),
        ]:
            st.markdown(f"""
            <div style='display:flex;gap:10px;margin-bottom:10px;
                 padding:0.7rem;background:{BG_CARD2};border-radius:8px;
                 border:1px solid {BORDER}'>
                <div style='width:3px;background:{PRIMARY};border-radius:3px;
                     flex-shrink:0'></div>
                <div>
                    <p style='font-size:0.82rem;font-weight:600;
                       color:{TEXT_HEAD};margin:0'>{step}</p>
                    <p style='font-size:0.78rem;color:{TEXT_MUT};
                       margin:0.2rem 0 0'>{detail}</p>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Top predictive words
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Top Positive Words</p>',
                    unsafe_allow_html=True)
        for w in stats['top_pos_words'][:8]:
            st.markdown(f"""
            <span style='background:rgba(5,150,105,0.1);
                border:1px solid rgba(5,150,105,0.3);
                color:{SUCCESS};border-radius:20px;
                padding:4px 12px;font-size:0.78rem;
                font-weight:500;margin:2px;display:inline-block'>
                {w}
            </span>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Top Negative Words</p>',
                    unsafe_allow_html=True)
        for w in stats['top_neg_words'][:8]:
            st.markdown(f"""
            <span style='background:rgba(220,38,38,0.1);
                border:1px solid rgba(220,38,38,0.3);
                color:{DANGER};border-radius:20px;
                padding:4px 12px;font-size:0.78rem;
                font-weight:500;margin:2px;display:inline-block'>
                {w}
            </span>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ANALYSE TWEET
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analyse Tweet":
    st.markdown(f"""
    <div class="section-header">
        <p class="section-title">Analyse a Tweet</p>
        <p class="section-sub">Enter any tweet to classify its sentiment</p>
    </div>""", unsafe_allow_html=True)

    tweet_input = st.text_area(
        "Enter tweet text:",
        placeholder="Type or paste a tweet here...",
        height=100
    )
    analyse_btn = st.button("Analyse Sentiment")

    if analyse_btn and tweet_input.strip():
        result = predict_sentiment(
            tweet_input, model, tfidf, stats['has_proba']
        )
        sentiment  = result['sentiment']
        confidence = result['confidence']
        prob_pos   = result['prob_pos']

        col1, col2 = st.columns([1, 1])

        with col1:
            if sentiment == 'Positive':
                cls = 'result-positive'
                color = SUCCESS
                emoji = '😊'
            elif sentiment == 'Negative':
                cls = 'result-negative'
                color = DANGER
                emoji = '😞'
            else:
                cls = 'result-neutral'
                color = NEUTRAL
                emoji = '😐'

            st.markdown(f"""
            <div class="{cls}">
                <div style='font-size:2.5rem;margin-bottom:0.5rem'>{emoji}</div>
                <p style='font-size:1.6rem;font-weight:700;
                   color:{color};margin:0'>{sentiment}</p>
                <p style='font-size:1rem;color:{TEXT_MUT};
                   margin:0.3rem 0'>Confidence: <strong
                   style='color:{color}'>{confidence*100:.1f}%</strong></p>
            </div>""", unsafe_allow_html=True)

        with col2:
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode='gauge+number',
                value=prob_pos * 100,
                title=dict(text='P(Positive)', font=dict(color=TEXT_HEAD)),
                gauge=dict(
                    axis=dict(range=[0, 100],
                              tickfont=dict(color=TEXT_PRI)),
                    bar=dict(color=SUCCESS if prob_pos > 0.5 else DANGER),
                    steps=[
                        dict(range=[0, 40], color='rgba(220,38,38,0.1)'),
                        dict(range=[40, 60], color='rgba(14,165,233,0.1)'),
                        dict(range=[60, 100], color='rgba(5,150,105,0.1)'),
                    ],
                    threshold=dict(line=dict(color='black', width=2),
                                   thickness=0.75, value=50)
                ),
                number=dict(suffix='%', font=dict(color=TEXT_HEAD))
            ))
            fig.update_layout(
                paper_bgcolor=BG_CARD, height=260,
                margin=dict(t=30, b=10, l=20, r=20),
                font=dict(color=TEXT_PRI)
            )
            st.plotly_chart(fig, use_container_width=True)

        # Cleaned text breakdown
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Processing Details</p>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div style='display:grid;grid-template-columns:1fr 1fr;gap:1rem'>
            <div>
                <p style='font-size:0.72rem;font-weight:600;
                   color:{TEXT_MUT};text-transform:uppercase;margin:0'>
                   Original Tweet</p>
                <p style='font-size:0.88rem;color:{TEXT_HEAD};
                   margin:0.3rem 0;font-style:italic'>
                   "{tweet_input[:150]}"</p>
            </div>
            <div>
                <p style='font-size:0.72rem;font-weight:600;
                   color:{TEXT_MUT};text-transform:uppercase;margin:0'>
                   After Cleaning</p>
                <p style='font-family:"JetBrains Mono",monospace;
                   font-size:0.82rem;color:{PRIMARY};margin:0.3rem 0'>
                   {result["cleaned"][:150] if result["cleaned"] else "(empty after cleaning)"}</p>
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    elif analyse_btn:
        st.warning("Please enter a tweet first.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — BATCH ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Batch Analysis":
    st.markdown(f"""
    <div class="section-header">
        <p class="section-title">Batch Analysis</p>
        <p class="section-sub">Analyse multiple tweets at once — one per line</p>
    </div>""", unsafe_allow_html=True)
    if not model_loaded:
        st.warning("Run notebooks 01-04 to generate model files.")
        st.stop()

    default_tweets = """I love this product so much, it changed my life!
This is absolutely terrible, worst experience ever
Just had my morning coffee
The concert last night was incredible!! So much fun
Can't believe they cancelled my flight again :(
Really not sure what to think about this
Thank you so much for all your support, means the world!
Stuck in traffic for 2 hours, completely ruined my day"""

    batch_input = st.text_area(
        "Enter tweets (one per line):",
        value=default_tweets, height=200
    )
    batch_btn = st.button("Analyse All")

    if batch_btn and batch_input.strip():
        tweets = [t.strip() for t in batch_input.strip().split('\n')
                  if t.strip()]

        results = []
        for tweet in tweets:
            r = predict_sentiment(tweet, model, tfidf, stats['has_proba'])
            results.append({
                'Tweet':      tweet[:80],
                'Sentiment':  r['sentiment'],
                'Confidence': f"{r['confidence']*100:.1f}%",
                'P(Positive)': r['prob_pos'],
            })

        df_results = pd.DataFrame(results)

        # Summary
        pos_count = (df_results['Sentiment'] == 'Positive').sum()
        neg_count = (df_results['Sentiment'] == 'Negative').sum()

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"""
        <div class="metric-tile" style="border-top-color:{SUCCESS}">
            <p class="metric-label">Positive</p>
            <p class="metric-value" style="color:{SUCCESS}">{pos_count}</p>
            <p class="metric-sub">{pos_count/len(df_results)*100:.0f}% of tweets</p>
        </div>""", unsafe_allow_html=True)
        c2.markdown(f"""
        <div class="metric-tile" style="border-top-color:{DANGER}">
            <p class="metric-label">Negative</p>
            <p class="metric-value" style="color:{DANGER}">{neg_count}</p>
            <p class="metric-sub">{neg_count/len(df_results)*100:.0f}% of tweets</p>
        </div>""", unsafe_allow_html=True)
        c3.markdown(f"""
        <div class="metric-tile" style="border-top-color:{PRIMARY}">
            <p class="metric-label">Total Analysed</p>
            <p class="metric-value" style="color:{PRIMARY}">{len(df_results)}</p>
            <p class="metric-sub">tweets processed</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns([1, 2])
        with col1:
            fig = go.Figure(go.Pie(
                labels=['Positive', 'Negative'],
                values=[pos_count, neg_count],
                hole=0.5,
                marker=dict(colors=[SUCCESS, DANGER],
                            line=dict(color='white', width=2)),
                textfont=dict(color=TEXT_PRI)
            ))
            cfg = pcfg(h=280)
            cfg['title'] = dict(text='Sentiment Split',
                                font=dict(color=TEXT_HEAD, size=13))
            fig.update_layout(**cfg)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Results table with colour coding
            for _, row in df_results.iterrows():
                color = SUCCESS if row['Sentiment'] == 'Positive' else DANGER
                bg    = 'rgba(5,150,105,0.06)' if row['Sentiment'] == 'Positive' \
                        else 'rgba(220,38,38,0.06)'
                border= 'rgba(5,150,105,0.2)' if row['Sentiment'] == 'Positive' \
                        else 'rgba(220,38,38,0.2)'
                st.markdown(f"""
                <div style='display:flex;justify-content:space-between;
                     align-items:center;padding:0.6rem 1rem;
                     background:{bg};border:1px solid {border};
                     border-radius:8px;margin-bottom:6px'>
                    <span style='font-size:0.82rem;color:{TEXT_HEAD};
                        flex:1'>{row["Tweet"]}</span>
                    <span style='background:rgba(0,0,0,0.05);
                        color:{color};border-radius:20px;padding:2px 10px;
                        font-size:0.72rem;font-weight:600;
                        margin-left:1rem;white-space:nowrap'>
                        {row["Sentiment"]} {row["Confidence"]}
                    </span>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — WORD INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Word Insights":
    st.markdown(f"""
    <div class="section-header">
        <p class="section-title">Word Insights</p>
        <p class="section-sub">Most predictive words and bigrams from
        Logistic Regression coefficients</p>
    </div>""", unsafe_allow_html=True)

    if not model_loaded:
        st.warning("Model not loaded.")
        st.stop()

    feature_names = tfidf.get_feature_names_out()
    coefs         = lr.coef_[0]

    top_pos_idx = coefs.argsort()[::-1][:20]
    top_neg_idx = coefs.argsort()[:20]

    col1, col2 = st.columns(2)

    with col1:
        pos_df = pd.DataFrame({
            'word': feature_names[top_pos_idx],
            'coef': coefs[top_pos_idx]
        }).sort_values('coef')
        fig = go.Figure(go.Bar(
            x=pos_df['coef'], y=pos_df['word'],
            orientation='h',
            marker=dict(color=SUCCESS, opacity=0.85)
        ))
        cfg = pcfg(h=420)
        cfg['title'] = dict(text='Top Words → Positive',
                            font=dict(color=TEXT_HEAD, size=13))
        cfg['xaxis']['title'] = 'LR Coefficient'
        fig.update_layout(**cfg)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        neg_df = pd.DataFrame({
            'word': feature_names[top_neg_idx],
            'coef': coefs[top_neg_idx]
        }).sort_values('coef', ascending=False)
        fig = go.Figure(go.Bar(
            x=neg_df['coef'], y=neg_df['word'],
            orientation='h',
            marker=dict(color=DANGER, opacity=0.85)
        ))
        cfg = pcfg(h=420)
        cfg['title'] = dict(text='Top Words → Negative',
                            font=dict(color=TEXT_HEAD, size=13))
        cfg['xaxis']['title'] = 'LR Coefficient'
        fig.update_layout(**cfg)
        st.plotly_chart(fig, use_container_width=True)

    # Bigrams
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="card-title">Top Bigrams</p>',
                unsafe_allow_html=True)

    bigram_mask  = np.array([' ' in f for f in feature_names])
    bigram_coefs = coefs[bigram_mask]
    bigram_names = feature_names[bigram_mask]

    top_pb = bigram_names[bigram_coefs.argsort()[::-1][:10]]
    top_nb = bigram_names[bigram_coefs.argsort()[:10]]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"<p style='font-size:0.78rem;font-weight:600;"
                    f"color:{SUCCESS};margin-bottom:0.5rem'>"
                    f"Positive bigrams</p>", unsafe_allow_html=True)
        for w in top_pb:
            st.markdown(f"""
            <span style='background:rgba(5,150,105,0.1);
                border:1px solid rgba(5,150,105,0.3);
                color:{SUCCESS};border-radius:20px;
                padding:4px 12px;font-size:0.78rem;
                font-family:"JetBrains Mono",monospace;
                margin:2px;display:inline-block'>{w}</span>
            """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"<p style='font-size:0.78rem;font-weight:600;"
                    f"color:{DANGER};margin-bottom:0.5rem'>"
                    f"Negative bigrams</p>", unsafe_allow_html=True)
        for w in top_nb:
            st.markdown(f"""
            <span style='background:rgba(220,38,38,0.1);
                border:1px solid rgba(220,38,38,0.3);
                color:{DANGER};border-radius:20px;
                padding:4px 12px;font-size:0.78rem;
                font-family:"JetBrains Mono",monospace;
                margin:2px;display:inline-block'>{w}</span>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.markdown(f"""
    <div class="section-header">
        <p class="section-title">Model Performance</p>
        <p class="section-sub">Detailed metrics across all trained models</p>
    </div>""", unsafe_allow_html=True)

    if not model_loaded:
        st.warning("Model not loaded.")
        st.stop()

    models_list = list(stats['metrics']['Accuracy'].keys())
    metric_keys = ['Accuracy', 'F1', 'Precision', 'Recall', 'ROC-AUC']

    # Metrics table
    rows = []
    for m in models_list:
        row = {'Model': m}
        for k in metric_keys:
            row[k] = float(stats['metrics'][k][m])
        rows.append(row)
    df_metrics = pd.DataFrame(rows).set_index('Model')

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="card-title">All Models — Full Metrics</p>',
                unsafe_allow_html=True)
    st.dataframe(
        df_metrics.style.highlight_max(
            axis=0, color='rgba(5,150,105,0.2)'
        ).format('{:.4f}'),
        use_container_width=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Radar chart
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        colors_list = [PRIMARY, SUCCESS, WARNING]
        for m, color in zip(models_list, colors_list):
            vals = [float(stats['metrics'][k][m]) for k in metric_keys]
            vals += [vals[0]]
            cats  = metric_keys + [metric_keys[0]]
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=cats,
                fill='toself', name=m.split()[0],
                line=dict(color=color, width=2),
                fillcolor='rgba(99,102,241,0.1)' if color == PRIMARY
                          else 'rgba(5,150,105,0.1)' if color == SUCCESS
                          else 'rgba(215,119,7,0.1)'
            ))
        cfg = dict(
            paper_bgcolor=BG_CARD, height=360,
            margin=dict(t=40, b=40, l=40, r=40),
            font=dict(color=TEXT_PRI, family='Inter'),
            polar=dict(
                bgcolor=BG_CARD2,
                radialaxis=dict(range=[0.7, 1.0],
                                tickfont=dict(color=TEXT_PRI)),
                angularaxis=dict(tickfont=dict(color=TEXT_PRI))
            ),
            legend=dict(font=dict(color=TEXT_PRI)),
            title=dict(text='Radar Chart — Model Comparison',
                       font=dict(color=TEXT_HEAD, size=13))
        )
        fig.update_layout(**cfg)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Why Classic ML Works Here</p>',
                    unsafe_allow_html=True)
        for point, detail in [
            ("Balanced dataset",
             "800K positive + 800K negative — no class imbalance to handle."),
            ("TF-IDF bigrams",
             "Captures negation patterns like 'not good' and 'no fun'."),
            ("Short text advantage",
             "Tweets are short — vocabulary is limited and more discriminative."),
            ("No deep learning needed",
             "Classic ML achieves strong accuracy without GPU or transformer models."),
            ("Interpretable",
             "LR coefficients directly show which words drive each prediction."),
        ]:
            st.markdown(f"""
            <div style='display:flex;gap:8px;margin-bottom:8px'>
                <div style='width:3px;background:{PRIMARY};
                     border-radius:3px;flex-shrink:0;margin-top:2px'></div>
                <div>
                    <p style='font-size:0.82rem;font-weight:600;
                       color:{TEXT_HEAD};margin:0'>{point}</p>
                    <p style='font-size:0.78rem;color:{TEXT_MUT};
                       margin:0.2rem 0 0'>{detail}</p>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
