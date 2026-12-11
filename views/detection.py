"""Spam Detection page (single message)."""
import html

import plotly.graph_objects as go
import streamlit as st

from src import analytics, config
from src.predict import InputError, predict_message
from src.ui import page_header

EXAMPLES = {
    "Try a spam example": "WINNER!! You have been selected to receive a £900 prize. Call 09061701461 now to claim.",
    "Try a ham example": "Hey, are we still meeting for lunch tomorrow? Let me know what time works.",
}


def render(artifacts: dict) -> None:
    page_header("Spam Detection", "Paste an SMS or email message and check whether it is spam.")

    if "message_text" not in st.session_state:
        st.session_state["message_text"] = ""

    b1, b2, _ = st.columns([1, 1, 3])
    for col, (label, text) in zip((b1, b2), EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state["message_text"] = text
            st.session_state.pop("last_result", None)

    st.text_area("Message", key="message_text", height=170,
                 placeholder="Type or paste a message here…",
                 max_chars=config.MAX_MESSAGE_CHARS)

    if st.button("🔍 Predict", type="primary"):
        try:
            st.session_state["last_result"] = predict_message(artifacts, st.session_state["message_text"])
            st.session_state["last_text"] = st.session_state["message_text"]
        except InputError as err:
            st.session_state.pop("last_result", None)
            st.warning(str(err))
        except Exception as err:
            st.session_state.pop("last_result", None)
            st.error(f"Prediction failed: {err}")

    result = st.session_state.get("last_result")
    if not result:
        return

    st.write("")
    is_spam = result["label"] == "Spam"
    css = "spam" if is_spam else "ham"
    icon = "🚨" if is_spam else "✅"
    verdict = "This looks like SPAM" if is_spam else "This looks like HAM (not spam)"

    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            f'<div class="result {css}"><div class="small">{icon} Prediction · model: {html.escape(result["model"])}</div>'
            f'<div class="big">{html.escape(result["label"])}</div>'
            f'<div class="small">{verdict}</div></div>', unsafe_allow_html=True)
        if not result["usable_text"]:
            st.info("The message has no letters after cleaning (only numbers/symbols), so the model has "
                    "little to go on. Treat this result with caution.")
        if result["score_type"] == "probability":
            st.metric("Confidence", f"{result['confidence']:.1%}")
        elif result["score_type"] == "margin":
            st.metric("Decision margin", f"{result['confidence']:.2f}")
            st.caption(f"{result['model']} does not output probabilities, so no confidence percentage is "
                       "shown. The margin is the distance from the decision boundary: larger means the "
                       "model is more certain.")
    with right:
        if result["spam_probability"] is not None:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=result["spam_probability"] * 100,
                number={"suffix": "%"}, title={"text": "Spam probability"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": config.COLOR_SPAM if is_spam else config.COLOR_HAM}}))
            st.plotly_chart(analytics.style(fig, 260), width="stretch")
