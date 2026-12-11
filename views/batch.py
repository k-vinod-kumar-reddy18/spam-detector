"""Batch Prediction page."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics, config
from src.predict import InputError, predict_batch
from src.preprocessing import DataError, read_csv_safely
from src.ui import kpi_card, page_header, section

GUESSES = ["message", "text", "v2", "sms", "email", "body", "content"]
MAX_ROWS = 50000


def _guess_column(columns) -> int:
    lower = [str(c).lower() for c in columns]
    for g in GUESSES:
        if g in lower:
            return lower.index(g)
    return 0


def render(artifacts: dict) -> None:
    page_header("Batch Prediction", "Upload a CSV of messages, get predictions for all of them, and download the results.")

    if config.SAMPLE_BATCH_PATH.exists():
        st.download_button("⬇️ Download a sample CSV", config.SAMPLE_BATCH_PATH.read_bytes(),
                           "sample_batch.csv", "text/csv")

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("The file needs one column that contains the message text (any column name works).")
        return

    try:
        data = read_csv_safely(uploaded)
    except DataError as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Could not read the file: {err}")
        return

    if data.empty or data.shape[1] == 0:
        st.error("The file has no data.")
        return
    if len(data) > MAX_ROWS:
        st.error(f"The file has {len(data):,} rows. The limit is {MAX_ROWS:,}.")
        return

    column = st.selectbox("Column that contains the messages", list(data.columns),
                          index=_guess_column(data.columns))
    st.caption(f"{len(data):,} rows loaded.")

    if st.button("🚀 Predict all messages", type="primary"):
        try:
            with st.spinner("Predicting…"):
                st.session_state["batch_result"] = predict_batch(artifacts, data, column)
        except InputError as err:
            st.session_state.pop("batch_result", None)
            st.warning(str(err))
        except Exception as err:
            st.session_state.pop("batch_result", None)
            st.error(f"Prediction failed: {err}")

    result = st.session_state.get("batch_result")
    if result is None:
        return

    predicted = result[result["prediction"].isin(["Spam", "Ham"])]
    spam = int((predicted["prediction"] == "Spam").sum())
    skipped = len(result) - len(predicted)

    section("Results")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Predicted", f"{len(predicted):,}", "messages", "primary")
    with c2: kpi_card("Spam", f"{spam:,}", f"{spam / max(len(predicted), 1):.1%}", "spam")
    with c3: kpi_card("Ham", f"{len(predicted) - spam:,}", f"{(len(predicted) - spam) / max(len(predicted), 1):.1%}", "ham")
    with c4: kpi_card("Skipped", f"{skipped:,}", "empty messages", "amber")

    st.write("")
    t1, t2 = st.columns([3, 2])
    with t1:
        st.dataframe(result, width="stretch", height=380)
    with t2:
        counts = predicted["prediction"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        fig = px.pie(counts, names="label", values="count", hole=0.55, color="label",
                     color_discrete_map=analytics.COLOR_MAP, title="Predicted distribution")
        st.plotly_chart(analytics.style(fig, 380), width="stretch")

    st.download_button("⬇️ Download results as CSV", result.to_csv(index=False).encode("utf-8"),
                       "spamguard_predictions.csv", "text/csv", type="primary")
