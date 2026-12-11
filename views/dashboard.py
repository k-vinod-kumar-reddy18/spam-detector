"""Dashboard page."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics, config
from src.ui import kpi_card, page_header, section


def render(df: pd.DataFrame, metrics: dict) -> None:
    page_header("Dashboard", "Overview of the dataset and how the trained models perform.")

    total = len(df)
    spam = int((df["label"] == "spam").sum())
    ham = total - spam
    best = next(m for m in metrics["models"] if m["model"] == metrics["best_model"])

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Total messages", f"{total:,}", "after removing duplicates", "primary")
    with c2: kpi_card("Ham messages", f"{ham:,}", f"{ham / total:.1%} of dataset", "ham")
    with c3: kpi_card("Spam messages", f"{spam:,}", f"{spam / total:.1%} of dataset", "spam")
    with c4: kpi_card("Spam percentage", f"{spam / total:.2%}", "class imbalance indicator", "amber")

    section("Model performance summary")
    left, right = st.columns([1, 2])
    with left:
        st.markdown(
            f'<div class="card"><span class="badge best">🏆 Best model (F1)</span>'
            f'<div class="kpi"><div class="value" style="font-size:1.6rem">{best["model"]}</div></div>'
            f'<div style="margin-top:.6rem;line-height:1.9">'
            f'Accuracy: <b>{best["accuracy"]:.2%}</b><br>Precision: <b>{best["precision"]:.2%}</b><br>'
            f'Recall: <b>{best["recall"]:.2%}</b><br>F1-score: <b>{best["f1"]:.2%}</b></div></div>',
            unsafe_allow_html=True)
    with right:
        perf = pd.DataFrame(metrics["models"]).melt(
            id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"],
            var_name="metric", value_name="score")
        perf["metric"] = perf["metric"].map({"accuracy": "Accuracy", "precision": "Precision",
                                             "recall": "Recall", "f1": "F1-score"})
        fig = px.bar(perf, x="metric", y="score", color="model", barmode="group",
                     color_discrete_map=config.MODEL_COLORS, title="Test-set scores by model")
        fig.update_layout(yaxis_range=[0, 1.05], xaxis_title=None, yaxis_title="Score", legend_title=None)
        st.plotly_chart(analytics.style(fig, 320), width="stretch")

    section("Interactive charts")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(analytics.distribution_donut(df), width="stretch")
    with b:
        st.plotly_chart(analytics.length_histogram(df), width="stretch")

    ds = metrics["dataset"]
    st.caption(f"Models were trained on {ds['train_size']:,} messages and evaluated on a held-out "
               f"test set of {ds['test_size']:,} messages.")
