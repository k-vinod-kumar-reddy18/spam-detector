"""Model Performance page."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics, config
from src.ui import page_header, section


def _confusion_fig(cm, title: str, best: bool) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Ham", "Spam"], y=["Ham", "Spam"], text=cm, texttemplate="%{text}",
        colorscale=[[0, "#eef2ff"], [1, config.COLOR_PRIMARY]], showscale=False,
        hovertemplate="Actual %{y} → Predicted %{x}: %{z}<extra></extra>"))
    fig.update_layout(title=("🏆 " if best else "") + title, xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis_autorange="reversed")
    return analytics.style(fig, 340)


def render(metrics: dict) -> None:
    page_header("Model Performance", "All three models were trained on the same split and scored on the same unseen test set.")

    df = pd.DataFrame(metrics["models"])
    best_name = metrics["best_model"]
    best = df[df["model"] == best_name].iloc[0]

    st.success(f"🏆 Best model by F1-score: **{best_name}** (F1 = {best['f1']:.2%}). "
               "This is the model saved and used for predictions.")

    section("Metric comparison")
    table = df[["model", "accuracy", "precision", "recall", "f1"]].rename(columns={
        "model": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"
    }).sort_values("F1-score", ascending=False).reset_index(drop=True)
    styled = (table.style
              .format({c: "{:.2%}" for c in table.columns[1:]})
              .apply(lambda r: ["background-color:#fef3c7;font-weight:700" if r["Model"] == best_name else "" for _ in r], axis=1))
    st.dataframe(styled, width="stretch", hide_index=True)

    long = table.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_map=config.MODEL_COLORS, title="Accuracy, precision, recall and F1 per model")
    fig.update_layout(yaxis_range=[0, 1.05], xaxis_title=None, legend_title=None)
    st.plotly_chart(analytics.style(fig, 380), width="stretch")

    section("Confusion matrices")
    cols = st.columns(len(metrics["models"]))
    for col, m in zip(cols, metrics["models"]):
        col.plotly_chart(_confusion_fig(m["confusion_matrix"], m["model"], m["model"] == best_name),
                         width="stretch")
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        col.caption(f"Missed spam (false negatives): **{fn}** · Ham flagged as spam (false positives): **{fp}**")

    st.caption("Metrics are computed with spam as the positive class on the held-out 20% test set.")
