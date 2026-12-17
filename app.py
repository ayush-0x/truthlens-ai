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
            # Pipeline classes follow the same order as predict_proba outputs.
            classes.index(values)
            label = "REAL" if values == 1 else "FAKE" if values == 0 else str(values).upper()
            st.divider()
            st.subheader("Model assessment")
            if label == "REAL":
                st.success("The model classified this text as **REAL**.")
            elif label == "FAKE":
                st.error("The model classified this text as **FAKE**.")
            else:
                st.info(f"The model classified this text as **{label}**.")
            st.metric("Model confidence", f"{confidence:.0%}")
            st.progress(confidence)
            st.caption("Confidence describes the model’s score for its predicted class. It is not proof that the story is true.")
            st.info("Before sharing, look for the original source, check the date and context, and compare coverage from independent, reliable outlets.")
        except Exception as exc:
            st.error("The model files could not be loaded. Make sure both .pkl files are included next to app.py.")

st.divider()
st.caption("TruthLens AI · Experimental educational project · Built with Python, scikit-learn and Streamlit")
