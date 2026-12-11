"""Shared UI helpers: CSS theme, header and metric cards."""
import html

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] > div { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
section[data-testid="stSidebar"] * { color: #e0e7ff; }
.brand { display:flex; align-items:center; gap:.7rem; padding:.4rem .2rem 1.2rem; }
.brand .logo { width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#818cf8,#22d3ee);
  display:flex; align-items:center; justify-content:center; font-size:1.4rem; }
.brand .name { font-weight:800; font-size:1.25rem; color:#fff; line-height:1.1; }
.brand .tag { font-size:.72rem; color:#a5b4fc; letter-spacing:.04em; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap:.25rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding:.65rem .9rem; border-radius:10px; width:100%; cursor:pointer; transition:background .15s; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:rgba(255,255,255,.10); }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display:none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] {
  background:rgba(255,255,255,.18); box-shadow: inset 3px 0 0 #22d3ee; }
section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-weight:600; font-size:.95rem; }
.side-foot { font-size:.75rem; color:#a5b4fc; padding:1rem .3rem 0; border-top:1px solid rgba(255,255,255,.15); margin-top:1.5rem; }

/* ---------- Page header ---------- */
.page-header { margin-bottom:1.3rem; }
.page-header h1 { font-size:1.9rem; font-weight:800; color:#0f172a; margin:0; letter-spacing:-.02em; }
.page-header p { color:#64748b; margin:.25rem 0 0; font-size:1rem; }

/* ---------- Cards ---------- */
.card { background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:1.1rem 1.3rem;
  box-shadow:0 1px 3px rgba(15,23,42,.05); height:100%; }
.kpi .label { font-size:.78rem; font-weight:600; color:#64748b; text-transform:uppercase; letter-spacing:.06em; }
.kpi .value { font-size:2rem; font-weight:800; color:#0f172a; margin-top:.2rem; letter-spacing:-.02em; }
.kpi .sub { font-size:.82rem; color:#64748b; }
.kpi.accent-primary { border-top:4px solid #4f46e5; }
.kpi.accent-ham { border-top:4px solid #0d9488; }
.kpi.accent-spam { border-top:4px solid #e11d48; }
.kpi.accent-amber { border-top:4px solid #f59e0b; }
.section-title { font-size:1.1rem; font-weight:700; color:#0f172a; margin:1.6rem 0 .6rem; }
.badge { display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.75rem; font-weight:700; }
.badge.best { background:#fef3c7; color:#92400e; }
.badge.info { background:#e0e7ff; color:#3730a3; }

/* ---------- Result banner ---------- */
.result { border-radius:16px; padding:1.4rem 1.6rem; color:#fff; }
.result.spam { background:linear-gradient(135deg,#e11d48,#be123c); }
.result.ham { background:linear-gradient(135deg,#0d9488,#0f766e); }
.result .big { font-size:2.2rem; font-weight:800; letter-spacing:-.02em; }
.result .small { opacity:.92; font-size:.92rem; }

/* ---------- Widgets ---------- */
.stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:600; padding:.55rem 1.3rem; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background:linear-gradient(135deg,#4f46e5,#6366f1); border:none; }
div[data-testid="stTextArea"] textarea { border-radius:12px; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
div[data-testid="stDataFrame"] { border:1px solid #e2e8f0; border-radius:12px; overflow:hidden; }
.step { display:flex; gap:.9rem; margin-bottom:.7rem; }
.step .num { flex:0 0 34px; height:34px; border-radius:50%; background:#4f46e5; color:#fff; font-weight:700;
  display:flex; align-items:center; justify-content:center; }
.step .txt b { color:#0f172a; } .step .txt span { color:#64748b; font-size:.9rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "primary") -> None:
    st.markdown(
        f'<div class="card kpi accent-{accent}"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True)


def show_error(message: str) -> None:
    st.error(message, icon="🚫")
