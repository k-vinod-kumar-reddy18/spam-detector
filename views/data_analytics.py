"""Data Analytics page."""
import pandas as pd
import streamlit as st

from src import analytics, config
from src.ui import page_header, section


@st.cache_data(show_spinner=False)
def _words(df: pd.DataFrame, top_n: int):
    return (analytics.common_words(df[df["label"] == "spam"]["clean_message"], top_n),
            analytics.common_words(df[df["label"] == "ham"]["clean_message"], top_n))


def render(df: pd.DataFrame) -> None:
    page_header("Data Analytics", "Explore class balance, vocabulary and message length in the dataset.")

    tab1, tab2, tab3 = st.tabs(["📊 Distribution", "🔤 Common words", "📏 Message length"])

    with tab1:
        a, b = st.columns(2)
        a.plotly_chart(analytics.distribution_donut(df), width="stretch")
        b.plotly_chart(analytics.distribution_bar(df), width="stretch")

    with tab2:
        top_n = st.slider("Number of words", 5, 30, 15)
        spam_words, ham_words = _words(df, top_n)
        a, b = st.columns(2)
        a.plotly_chart(analytics.common_words_chart(spam_words, "spam", config.COLOR_SPAM), width="stretch")
        b.plotly_chart(analytics.common_words_chart(ham_words, "ham", config.COLOR_HAM), width="stretch")
        with st.expander("Show word tables"):
            c, d = st.columns(2)
            c.write("**Spam**"); c.dataframe(spam_words, width="stretch", hide_index=True)
            d.write("**Ham**"); d.dataframe(ham_words, width="stretch", hide_index=True)
        st.caption("Words are counted after cleaning (lower-cased, numbers/URLs removed) and English stop words are excluded.")

    with tab3:
        metric = st.radio("Measure", ["Characters", "Words"], horizontal=True)
        col = "msg_length" if metric == "Characters" else "word_count"
        a, b = st.columns([3, 2])
        a.plotly_chart(analytics.length_histogram(df, col), width="stretch")
        b.plotly_chart(analytics.length_box(df), width="stretch")
        section("Length statistics")
        st.dataframe(analytics.length_stats(df), width="stretch", hide_index=True)
