"""About Project page."""
import streamlit as st

from src import config
from src.ui import page_header, section

STEPS = [
    ("Load & clean", "Read spam.csv, keep label + message, drop missing values and duplicates."),
    ("Explore", "Analyse class balance, common words and message length."),
    ("Preprocess", "Lower-case, remove URLs, emails, numbers and symbols."),
    ("Vectorise", "TF-IDF with unigrams + bigrams, English stop words removed."),
    ("Split", "80/20 stratified train-test split (random_state = 42)."),
    ("Train & compare", "Naive Bayes, Logistic Regression and Linear SVM."),
    ("Evaluate", "Accuracy, precision, recall, F1 and confusion matrices on the test set."),
    ("Save & serve", "Best model by F1 is saved with Joblib and used by the app."),
]


def render(metrics: dict) -> None:
    page_header("About Project", "SpamGuard AI: a machine-learning web app that classifies messages as spam or ham.")
    ds = metrics["dataset"]

    st.markdown('<div class="card"><b>Project overview</b><br>SpamGuard AI trains three classic text classifiers '
                'on an SMS dataset, compares them, and serves the best one through a Streamlit web app. '
                'You can test single messages, score whole CSV files, and explore the data and model results.</div>',
                unsafe_allow_html=True)

    section("Dataset")
    a, b = st.columns(2)
    a.markdown(f'<div class="card">• Source file: <code>data/spam.csv</code> (SMS messages labelled ham/spam)<br>'
               f'• Raw rows: <b>{ds["raw_rows"]:,}</b><br>• After cleaning (no blanks/duplicates): <b>{ds["clean_rows"]:,}</b><br>'
               f'• Ham: <b>{ds["ham"]:,}</b> · Spam: <b>{ds["spam"]:,}</b></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="card">• Training messages: <b>{ds["train_size"]:,}</b><br>'
               f'• Test messages: <b>{ds["test_size"]:,}</b><br>• TF-IDF features: <b>{ds["tfidf_features"]:,}</b><br>'
               f'• Best model: <b>{metrics["best_model"]}</b></div>', unsafe_allow_html=True)

    section("Algorithms used")
    a, b, c = st.columns(3)
    a.markdown('<div class="card"><b>Multinomial Naive Bayes</b><br><span style="color:#64748b">Probabilistic model based on word '
               'frequencies; fast and a strong text baseline.</span></div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><b>Logistic Regression</b><br><span style="color:#64748b">Linear model that outputs class '
               'probabilities from TF-IDF features.</span></div>', unsafe_allow_html=True)
    c.markdown('<div class="card"><b>Linear SVM</b><br><span style="color:#64748b">Finds the widest-margin linear boundary '
               'between spam and ham. Does not output probabilities.</span></div>', unsafe_allow_html=True)

    section("Technologies used")
    st.markdown(" ".join(f'<span class="badge info">{t}</span>' for t in
                         ["Python", "Streamlit", "Pandas", "NumPy", "Scikit-learn", "Plotly", "Matplotlib", "Joblib"]),
                unsafe_allow_html=True)

    section("Workflow")
    for i, (title, desc) in enumerate(STEPS, 1):
        st.markdown(f'<div class="step"><div class="num">{i}</div><div class="txt"><b>{title}</b><br><span>{desc}</span></div></div>',
                    unsafe_allow_html=True)
