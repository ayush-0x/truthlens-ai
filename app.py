from pathlib import Path
from io import BytesIO
import re

import joblib
import pytesseract
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="TruthLens AI", page_icon="🔎", layout="centered")

if "entered_app" not in st.session_state:
    st.session_state.entered_app = False
if "access_mode" not in st.session_state:
    st.session_state.access_mode = None

signed_in = bool(getattr(st.user, "is_logged_in", False))
if signed_in:
    st.session_state.entered_app = True
    st.session_state.access_mode = "google"

if not st.session_state.entered_app:
    st.markdown("""
    <style>
    @keyframes welcome-enter { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }
    .welcome { text-align:center; padding: 14vh 1rem 4rem; }
    .welcome h1 { animation:welcome-enter .7s ease-out both; }
    .welcome p { animation:welcome-enter .7s ease-out .16s both; }
    .stApp { background:radial-gradient(ellipse at 50% 10%, #123a5a 0%, #081426 58%, #050b16 100%); color:#e6f6ff; }
    [data-testid="stHeader"] { background:transparent; }
    .welcome h1 { color:#e8f8ff; font-size:clamp(2.8rem, 8vw, 5rem); margin:0; letter-spacing:-.05em; text-shadow:0 0 34px rgba(34,211,238,.22); }
    .welcome p { color:#a7c6d8; font-size:1.2rem; max-width:620px; margin:1rem auto 2rem; line-height:1.7; }
    .stCaption { color:#91aabd; }
    div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#06b6d4,#22d3ee); color:#062033; border:0; }
    div.stButton > button { transition:box-shadow .2s ease, transform .2s ease; }
    div.stButton > button:hover { box-shadow:0 0 22px rgba(34,211,238,.38); transform:translateY(-2px); }
    @media (prefers-reduced-motion: reduce) {
      .welcome h1, .welcome p { animation:none; }
      div.stButton > button { transition:none; }
      div.stButton > button:hover { transform:none; }
    }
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

def google_auth_configured():
    try:
        auth = st.secrets.get("auth", {})
        return all(auth.get(key) for key in (
            "redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url"
        ))
    except (FileNotFoundError, KeyError):
        return False


if not signed_in and st.session_state.access_mode != "guest":
    st.markdown("""
    <style>
    .stApp { background:radial-gradient(ellipse at 50% 10%, #123a5a 0%, #081426 58%, #050b16 100%); color:#e6f6ff; }
    [data-testid="stHeader"] { background:#081426 !important; }
    [data-testid="stToolbar"] { color:#d8f4ff; }
    .access-heading { text-align:center; padding:4vh 0 1rem; color:#e8f8ff; }
    .st-key-access_choices button, .st-key-access_choices a {
      background:#163249 !important; color:#e1f5ff !important;
      border:1px solid #42647a !important; border-radius:12px;
    }
    .st-key-access_choices button p, .st-key-access_choices a p { color:inherit !important; }
    .st-key-access_choices button:disabled { background:#102338 !important; color:#9db6c8 !important; opacity:1; }
    .st-key-access_choices button:hover:not(:disabled), .st-key-access_choices a:hover {
      background:#20445d !important; border-color:#22d3ee !important;
    }
    </style>
    <div class="access-heading"><h1>🔎 TruthLens AI</h1><p>Choose how to continue</p></div>
    """, unsafe_allow_html=True)
    configured = google_auth_configured()
    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.container(key="access_choices"):
            if st.button("Log in with Google", type="primary", use_container_width=True, disabled=not configured):
                st.login()
            st.link_button("Create Google account", "https://accounts.google.com/signup", use_container_width=True)
            if st.button("Continue as guest", use_container_width=True):
                st.session_state.access_mode = "guest"
                st.rerun()
        if configured:
            st.caption("New users can create a Google account, then return here to log in.")
        else:
            st.caption("Google login will be available after the app owner configures Google sign-in. Guest access is ready.")
    st.stop()


with st.container(key="session_controls"):
    status, exit_column = st.columns([3, 1])
    with status:
        if signed_in:
            st.caption(f"Signed in as {getattr(st.user, 'name', None) or 'Google user'}")
        else:
            st.caption("Guest session")
    with exit_column:
        if signed_in:
            if st.button("Log out"):
                st.logout()
        elif st.button("Exit guest mode"):
            for key in ("news_text", "news_image", "processed_image_hash"):
                st.session_state.pop(key, None)
            st.session_state.access_mode = None
            st.session_state.entered_app = False
            st.rerun()


@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "fake_news_model_ifnd.pkl")
    return model


@st.cache_data(show_spinner=False)
def read_image_text(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image.thumbnail((2400, 2400))
    return pytesseract.image_to_string(image).strip()


def looks_like_sports_news(text):
    sports_terms = re.compile(
        r"\b(cricket|odi|t20|test match|football|soccer|basketball|baseball|"
        r"tennis|hockey|rugby|world cup|premier league|ipl|nba|nfl|mlb|"
        r"wicket|innings|wickets|runs|goal|goals|tournament|match|fixture|"
        r"scorecard|championship|playoffs|olympics|athlete|coach|striker|bowler|"
        r"batsman|batter|bowlers|innings|hat-trick|hat trick)\b",
        re.IGNORECASE,
    )
    return bool(sports_terms.search(text))


def mentions_news_after_training_period(text):
    """Avoid REAL/FAKE labels for dates newer than the added dataset covers."""
    post_training_year = re.compile(r"\b(?:202[2-9]|20[3-9]\d)\b")
    recent_context = re.compile(
        r"\b(?:today|yesterday|this morning|this week|this month|latest|breaking)\b",
        re.IGNORECASE,
    )
    return bool(post_training_year.search(text) or recent_context.search(text))


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
@keyframes card-enter { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@keyframes score-enter { from { transform:scaleX(0); } to { transform:scaleX(1); } }
.stApp { background:radial-gradient(ellipse at 50% 0%, #123a5a 0%, #081426 58%, #050b16 100%); color:#e6f6ff; }
[data-testid="stHeader"] { background:rgba(5,11,22,.78); }
[data-testid="stToolbar"] { color:#d8f4ff; }
.block-container { max-width: 900px; padding-top: 2.5rem; }
h1,h2,h3 { font-family: Manrope, sans-serif; color:#e6f6ff; }
p, label, button { font-family: 'DM Sans', sans-serif; color:inherit; }
.hero { text-align:center; padding: 1.2rem 0 1.8rem; }
.hero h1 { font-size: clamp(2.5rem, 6vw, 4rem); margin:0; letter-spacing:-.05em; color:#ecfbff; text-shadow:0 0 32px rgba(34,211,238,.2); }
.hero p { color:#9ab8cb; font-size:1.12rem; margin:.5rem 0 0; }
.hint { color:#9ab8cb; font-size:.9rem; }
[data-testid="stTextArea"] textarea { border-radius:14px; background:#0d1c30; color:#e6f6ff; border:1px solid #24445c; }
[data-testid="stTextArea"] textarea::placeholder { color:#7892a8; }
[data-testid="stFileUploader"] label { color:#cce7f5 !important; }
[data-testid="stFileUploaderDropzone"] { background:#102338 !important; border:1px solid #34546a !important; border-radius:14px; }
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small { color:#b8d3e2 !important; }
[data-testid="stFileUploaderDropzone"] button,
.st-key-session_controls button { background:#163249 !important; color:#e1f5ff !important; border:1px solid #42647a !important; }
[data-testid="stFileUploaderDropzone"] button:hover,
.st-key-session_controls button:hover { background:#20445d !important; border-color:#22d3ee !important; }
[data-testid="stFileUploaderDropzone"] button p,
.st-key-session_controls button p { color:inherit !important; }
div.stButton > button { border-radius:12px; min-height:3.1rem; font-weight:700; }
div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#06b6d4,#22d3ee); color:#062033; border:0; }
div.stButton > button { transition:box-shadow .2s ease, transform .2s ease; }
div.stButton > button:hover { box-shadow:0 0 22px rgba(34,211,238,.38); transform:translateY(-2px); }
.result-card { background:linear-gradient(145deg,#0e2035,#0a1728); border:1px solid #24445c; border-radius:20px; padding:1.5rem; box-shadow:0 16px 40px rgba(0,0,0,.25); margin:.6rem 0 1.2rem; animation:card-enter .45s ease-out both; }
.result-eyebrow { color:#8ba8bc; font-size:.78rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.result-title { color:#e6f6ff; font:800 2rem Manrope,sans-serif; margin:.35rem 0 .25rem; }
.result-copy { color:#a1bacb; margin:0; }
.score-label { display:flex; justify-content:space-between; color:#c6d8e5; font-size:.92rem; margin:.85rem 0 .35rem; }
.score-track { background:#1b3045; height:9px; border-radius:99px; overflow:hidden; }
.score-fill { height:100%; border-radius:99px; transform-origin:left center; animation:score-enter .8s ease-out .12s both; }
.check-card { background:#0d3042; border:1px solid #15546b; border-radius:14px; padding:1rem 1.1rem; color:#c7f4ff; margin-top:1rem; }
.warning-card { background:#3a1721; border:1px solid #e05262; border-left:5px solid #ff596a; border-radius:14px; padding:1rem 1.1rem; color:#ffe7ea; margin-top:1rem; }
.warning-card strong { color:#ff7885; }
@media (prefers-reduced-motion: reduce) {
  .result-card, .score-fill { animation:none; }
  div.stButton > button { transition:none; }
  div.stButton > button:hover { transform:none; }
}
</style>
<div class="hero"><h1>🔎 TruthLens AI</h1><p>A thoughtful first check for the news you encounter.</p></div>
""", unsafe_allow_html=True)

with st.expander("How this works", expanded=False):
    st.write("TruthLens learns writing patterns from labeled news examples dated through 2021, including mostly US political news and a separate Indian news dataset. Text that names a year after 2021 or uses recent-news wording is shown as Not verified. Sports news is also shown as Not verified. The app does not check live sources or establish whether a claim is true. Topics outside the dataset may still be misclassified. Treat any REAL or FAKE result only as a rough text-pattern match.")

st.subheader("Check a headline or article")
st.markdown('<p class="hint">Paste text or upload a news image. Review extracted text before analyzing. Text and images are not saved by this app.</p>', unsafe_allow_html=True)
uploaded_photo = st.file_uploader("Upload a news image", type=["png", "jpg", "jpeg", "webp"], key="news_image")
image_input = uploaded_photo

if image_input is not None:
    image_bytes = image_input.getvalue()
    image_hash = __import__("hashlib").sha256(image_bytes).hexdigest()
    if st.session_state.get("processed_image_hash") != image_hash:
        try:
            extracted = read_image_text(image_bytes)
            st.session_state.news_text = extracted
            st.session_state.processed_image_hash = image_hash
            if extracted:
                st.success("Text extracted. Review or edit it below before analysis.")
            else:
                st.warning("No text was detected. Try a clearer, well-lit image with the text in focus.")
        except Exception:
            st.error("Image text reading is unavailable. Try a clearer image or paste the text manually.")

news = st.text_area("News text", height=230, placeholder="Paste a headline or article excerpt…", label_visibility="collapsed", max_chars=20000, key="news_text")
analyze = st.button("🔎  Analyze text", type="primary", use_container_width=True)

if analyze:
    if len(news.strip()) < 30:
        st.warning("Add at least 30 characters so the model has enough text to assess.")
    else:
        try:
            model = load_artifacts()
            prediction = model.predict([news])[0]
            probabilities = model.predict_proba([news])[0]
            confidence = float(max(probabilities))
            scores = {int(class_label): float(score) for class_label, score in zip(model.classes_, probabilities)}
            label = "REAL" if prediction == 1 else "FAKE"
            st.divider()
            sports_news = looks_like_sports_news(news)
            recent_news = mentions_news_after_training_period(news)
            if sports_news or recent_news or confidence < 0.52:
                if sports_news:
                    reason = "Sports news is outside this model’s reliable coverage."
                elif recent_news:
                    reason = "This text appears to describe current or breaking news, which the model cannot verify."
                else:
                    reason = f"The model score is below the 52% display threshold ({confidence:.0%})."
                st.markdown(f"""
                <div class="result-card" style="border-top:5px solid #22d3ee">
                  <div class="result-eyebrow">TruthLens check</div>
                  <div class="result-title"><span style="color:#22d3ee">◉</span> Not verified</div>
                  <p class="result-copy">{reason} Check the claim using independent, reliable sources.</p>
                  <div class="check-card"><strong>How to check it</strong><br>
                  Find the original source and publication date. Look for independent confirmation; for sports, check the official league or team.
                  </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                tone = "#16845b" if label == "REAL" else "#c34b52"
                symbol = "✓" if label == "REAL" else "!"
                st.markdown(f"""
                <div class="result-card" style="border-top:5px solid {tone}">
                  <div class="result-eyebrow">TruthLens result</div>
                  <div class="result-title"><span style="color:{tone}">{symbol}</span> {label}</div>
                  <p class="result-copy">Model estimate: {confidence:.0%}. This result can still be wrong.</p>
                  <div class="score-label"><span>FAKE score</span><strong>{scores.get(0, 0):.1%}</strong></div>
                  <div class="score-track"><div class="score-fill" style="width:{scores.get(0, 0)*100:.2f}%;background:#c34b52"></div></div>
                  <div class="score-label"><span>REAL score</span><strong>{scores.get(1, 0):.1%}</strong></div>
                  <div class="score-track"><div class="score-fill" style="width:{scores.get(1, 0)*100:.2f}%;background:#16845b"></div></div>
                  <div class="warning-card"><strong>Verify before sharing</strong><br>Check the original source, date, and independent coverage. These scores are not proof that the story is true.</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception:
            st.error("The model could not analyze this text. Check that the model file is available.")

st.divider()
st.caption("TruthLens AI · Experimental educational project · Built with Python, scikit-learn and Streamlit")
