"""SpamGuard AI - Streamlit entry point.  Run:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="SpamGuard AI", page_icon="🛡️", layout="wide")

from src import config
from src.predict import ModelNotFoundError, load_artifacts, load_metrics
from src.preprocessing import DataError, load_dataset
from src.train_model import train_and_save
from src.ui import inject_css, show_error
from views import about, batch, dashboard, data_analytics, detection, performance

PAGES = ["📊  Dashboard", "🔍  Spam Detection", "📁  Batch Prediction",
         "📈  Data Analytics", "🏆  Model Performance", "ℹ️  About Project"]


@st.cache_data(show_spinner="Loading dataset…")
def get_dataset():
    return load_dataset(config.DATA_PATH)


@st.cache_resource(show_spinner="Loading model…")
def get_artifacts():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_metrics(_mtime: float):
    return load_metrics()


def main() -> None:
    inject_css()

    with st.sidebar:
        st.markdown('<div class="brand"><div class="logo">🛡️</div><div><div class="name">SpamGuard AI</div>'
                    '<div class="tag">SMS &amp; EMAIL SPAM DETECTOR</div></div></div>', unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.markdown('<div class="side-foot">Built with Streamlit &amp; scikit-learn</div>', unsafe_allow_html=True)

    # Make sure a model exists (trained from data/spam.csv, never an old .pkl)
    if not config.MODEL_PATH.exists() or not config.METRICS_PATH.exists():
        st.warning("No trained model found yet. Train one from `data/spam.csv` now (takes a few seconds).")
        if st.button("Train model", type="primary"):
            try:
                with st.spinner("Training models…"):
                    train_and_save(verbose=False)
                get_artifacts.clear()
                st.rerun()
            except DataError as err:
                show_error(str(err))
        st.stop()

    try:
        df = get_dataset()
        artifacts = get_artifacts()
        metrics = get_metrics(config.METRICS_PATH.stat().st_mtime)
    except (DataError, ModelNotFoundError) as err:
        show_error(str(err))
        st.stop()
    except Exception as err:
        show_error(f"Something went wrong while loading the project: {err}")
        st.stop()

    if page == PAGES[0]:
        dashboard.render(df, metrics)
    elif page == PAGES[1]:
        detection.render(artifacts)
    elif page == PAGES[2]:
        batch.render(artifacts)
    elif page == PAGES[3]:
        data_analytics.render(df)
    elif page == PAGES[4]:
        performance.render(metrics)
    else:
        about.render(metrics)


main()
