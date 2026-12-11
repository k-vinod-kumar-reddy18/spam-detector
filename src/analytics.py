"""Data analytics helpers that return DataFrames and Plotly figures."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer

from src import config

COLOR_MAP = {"ham": config.COLOR_HAM, "spam": config.COLOR_SPAM,
             "Ham": config.COLOR_HAM, "Spam": config.COLOR_SPAM}


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply one consistent look to every chart."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0f172a"),
        title=dict(font=dict(size=16)), legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor="#e2e8f0", zeroline=False)
    fig.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    return fig


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0).astype(int)
    return pd.DataFrame({"label": counts.index, "count": counts.values})


def distribution_donut(df: pd.DataFrame) -> go.Figure:
    c = class_counts(df)
    fig = px.pie(c, names="label", values="count", hole=0.6, color="label",
                 color_discrete_map=COLOR_MAP, title="Spam vs Ham")
    fig.update_traces(textinfo="percent+label", hovertemplate="%{label}: %{value:,} messages<extra></extra>")
    return style(fig)


def distribution_bar(df: pd.DataFrame) -> go.Figure:
    c = class_counts(df)
    fig = px.bar(c, x="label", y="count", color="label", color_discrete_map=COLOR_MAP,
                 text="count", title="Message count per class")
    fig.update_traces(texttemplate="%{text:,}")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Messages")
    return style(fig)


def common_words(messages: pd.Series, top_n: int = 15) -> pd.DataFrame:
    """Top words (English stop words removed) in a series of cleaned messages."""
    messages = messages[messages.str.len() > 0]
    if messages.empty:
        return pd.DataFrame({"word": [], "count": []})
    vec = CountVectorizer(stop_words="english", max_features=top_n)
    matrix = vec.fit_transform(messages)
    counts = matrix.sum(axis=0).A1
    return (pd.DataFrame({"word": vec.get_feature_names_out(), "count": counts})
            .sort_values("count", ascending=False).reset_index(drop=True))


def common_words_chart(words: pd.DataFrame, label: str, color: str) -> go.Figure:
    data = words.sort_values("count")
    fig = go.Figure(go.Bar(x=data["count"], y=data["word"], orientation="h", marker_color=color,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_layout(title=f"Top words in {label}", xaxis_title="Occurrences", yaxis_title=None)
    return style(fig, 440)


def length_histogram(df: pd.DataFrame, column: str = "msg_length") -> go.Figure:
    title = "Message length (characters)" if column == "msg_length" else "Word count per message"
    fig = px.histogram(df, x=column, color="label", nbins=50, barmode="overlay", opacity=0.7,
                       color_discrete_map=COLOR_MAP, title=title,
                       category_orders={"label": ["ham", "spam"]})
    fig.update_layout(xaxis_title=title.split(" per")[0], yaxis_title="Messages")
    return style(fig)


def length_box(df: pd.DataFrame) -> go.Figure:
    fig = px.box(df, x="label", y="msg_length", color="label", color_discrete_map=COLOR_MAP,
                 title="Length spread by class", category_orders={"label": ["ham", "spam"]})
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Characters")
    return style(fig)


def length_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby("label")[["msg_length", "word_count"]].agg(["mean", "median", "max"]).round(1)
    stats.columns = [f"{'Characters' if a == 'msg_length' else 'Words'} ({b})" for a, b in stats.columns]
    return stats.reset_index().rename(columns={"label": "Class"})
