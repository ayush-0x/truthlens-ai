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
