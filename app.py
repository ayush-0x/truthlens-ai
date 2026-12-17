from pathlib import Path

import joblib
import streamlit as st


ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="TruthLens AI", page_icon="🔎", layout="centered")

if "entered_app" not in st.session_state:
    st.session_state.entered_app = False

if not st.session_state.entered_app:
    st.markdown("""
    <style>
    .welcome { text-align:center; padding: 14vh 1rem 4rem; }
    .welcome h1 { color:#173b70; font-size:clamp(2.8rem, 8vw, 5rem); margin:0; letter-spacing:-.05em; }
    .welcome p { color:#657894; font-size:1.2rem; max-width:620px; margin:1rem auto 2rem; line-height:1.7; }
    </style>
    <div class="welcome">
      <h1>🔎 TruthLens AI</h1>
      <p>Pause, check the claim, and explore the evidence before you share a story.</p>
    </div>
    """, unsafe_allow_html=True)
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        if st.button("Get started", type="primary", use_container_width=True):
            st.session_state.entered_app = True
            st.rerun()
    st.caption("An experimental news text classifier. Its predictions can be wrong.")
    st.stop()


@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "fake_news_model.pkl")
    return model


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp { background: #f5f7fb; color: #182b49; }
[data-testid="stHeader"] { background: rgba(245,247,251,.9); }
.block-container { max-width: 900px; padding-top: 2.5rem; }
h1,h2,h3 { font-family: Manrope, sans-serif; color: #173b70; }
p, label, button { font-family: 'DM Sans', sans-serif; }
.hero { text-align:center; padding: 1.2rem 0 1.8rem; }
.hero h1 { font-size: clamp(2.5rem, 6vw, 4rem); margin:0; letter-spacing:-.05em; }
.hero p { color:#657894; font-size:1.12rem; margin:.5rem 0 0; }
.hint { color:#718096; font-size:.9rem; }
[data-testid="stTextArea"] textarea { border-radius:14px; background:#fff; }
div.stButton > button { border-radius:12px; min-height:3.1rem; font-weight:700; }
.result-card { background:#fff; border:1px solid #e1e8f2; border-radius:20px; padding:1.5rem; box-shadow:0 12px 34px rgba(28,55,94,.08); margin:.6rem 0 1.2rem; }
.result-eyebrow { color:#718096; font-size:.78rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.result-title { color:#173b70; font:800 2rem Manrope,sans-serif; margin:.35rem 0 .25rem; }
.result-copy { color:#657894; margin:0; }
.score-label { display:flex; justify-content:space-between; color:#40536d; font-size:.92rem; margin:.85rem 0 .35rem; }
.score-track { background:#edf1f7; height:9px; border-radius:99px; overflow:hidden; }
.score-fill { height:100%; border-radius:99px; }
.check-card { background:#edf5ff; border-radius:14px; padding:1rem 1.1rem; color:#27466f; margin-top:1rem; }
</style>
<div class="hero"><h1>🔎 TruthLens AI</h1><p>A thoughtful first check for the news you encounter.</p></div>
""", unsafe_allow_html=True)

with st.expander("How this works", expanded=False):
    st.write("TruthLens learns writing patterns from an older dataset (mostly 2016–2017 US political news). It does not check live sources, know whether an event happened, or establish whether a claim is true. Current news and topics outside that dataset may be misclassified. Treat the result only as a rough text-pattern match.")

st.subheader("Check a headline or article")
st.markdown('<p class="hint">Paste a headline or article to analyze it. Your text is analyzed by this app and is not saved by the app.</p>', unsafe_allow_html=True)
news = st.text_area("News text", height=230, placeholder="Paste a headline or article excerpt…", label_visibility="collapsed", max_chars=20000)
analyze = st.button("🔎  Analyze text", type="primary", use_container_width=True)

if analyze:
    if len(news.strip()) < 30:
        st.warning("Add at least 30 characters so the model has enough text to assess.")
    else:
        try:
            model = load_artifacts()
            values = model.predict([news])[0]
            classes = list(model.classes_)
            probabilities = model.predict_proba([news])[0]
            confidence = float(max(probabilities))
            scores = {int(class_label): float(score) for class_label, score in zip(classes, probabilities)}
            label = "REAL" if values == 1 else "FAKE" if values == 0 else str(values).upper()
            st.divider()
            tone = "#16845b" if label == "REAL" else "#c34b52"
            symbol = "✓" if label == "REAL" else "!"
            st.markdown(f"""
            <div class="result-card" style="border-top:5px solid {tone}">
              <div class="result-eyebrow">TruthLens model assessment</div>
              <div class="result-title"><span style="color:{tone}">{symbol}</span> {label}</div>
              <p class="result-copy">The model’s text-pattern classification</p>
              <div class="score-label"><span>FAKE score</span><strong>{scores.get(0, 0):.1%}</strong></div>
              <div class="score-track"><div class="score-fill" style="width:{scores.get(0, 0)*100:.2f}%;background:#c34b52"></div></div>
              <div class="score-label"><span>REAL score</span><strong>{scores.get(1, 0):.1%}</strong></div>
              <div class="score-track"><div class="score-fill" style="width:{scores.get(1, 0)*100:.2f}%;background:#16845b"></div></div>
              <div class="check-card"><strong>Before sharing</strong><br>Check the original source, publication date, and independent coverage. These scores are model estimates, not proof of truth.</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as exc:
            st.error("The model files could not be loaded. Make sure both .pkl files are included next to app.py.")

st.divider()
st.caption("TruthLens AI · Experimental educational project · Built with Python, scikit-learn and Streamlit")
