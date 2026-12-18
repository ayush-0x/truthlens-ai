# TruthLens AI

TruthLens AI is an experimental Streamlit app that classifies pasted news text using a TF-IDF and logistic regression pipeline trained on older news data and IFND statements dated through 2021. It is a learning aid, not a fact-checking service: it does not verify claims against current sources. Sports claims and current or post-2021 news are shown as Not verified. Dataset scores do not guarantee performance on new topics, dates, or sources.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Keep `fake_news_model_ifnd.pkl` beside `app.py`. The model pipeline includes its text vectorizer. Image text reading uses Tesseract OCR; Streamlit Community Cloud installs it from `packages.txt`. For local use, install the Tesseract OCR application on your computer as well as the Python packages.

## Publish with Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, `packages.txt`, `README.md`, and `fake_news_model_ifnd.pkl`.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit will install `requirements.txt` and provide a public URL.

The model files are required for predictions. Only publish them if you have the right to distribute them. The app loads trusted pickle files; never replace them with files from an untrusted source.

## Google sign-in and guest access

Guest access works without configuration. Google sign-in requires a Google OAuth web application. New users can create a Google account and return to TruthLens to sign in. TruthLens does not store passwords or analysis history.

1. In Google Cloud Console, configure the OAuth consent screen and create an OAuth client of type **Web application**.
2. Add the callback URL to **Authorized redirect URIs**. For local use, enter `http://localhost:8501/oauth2callback`. For the public app, enter `https://truthlens-ai-algwdkfr24pzcdqp922jc9.streamlit.app/oauth2callback`.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` for local use. Fill in the client ID, client secret and a long random cookie secret. For Streamlit Community Cloud, enter the same `[auth]` settings in the app's **Secrets** settings and use the public callback URL for `redirect_uri`.
4. If the Google consent screen is in testing mode, add your Google account as a test user. Configure the consent screen for public use when ready.

Keep `secrets.toml` private. It is excluded by `.gitignore`. See the [Streamlit authentication guide](https://docs.streamlit.io/develop/concepts/connections/authentication) for details.
