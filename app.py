import json
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, load_diabetes, load_wine
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ML AutoPilot | AI Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- High-Contrast Executive Studio CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg: #f4f6fb;
    --card: #ffffff;
    --ink: #0f172a;
    --ink-soft: #475569;
    --border: #dbe3f0;
    --primary: #4f46e5;
    --accent: #0284c7;
}

/* Base Canvas & Explicit Main Area Text Contrast */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 0% 0%, rgba(79, 70, 229, 0.09), transparent 34%),
        radial-gradient(circle at 100% 0%, rgba(6, 182, 212, 0.10), transparent 34%),
        #f4f6fb;
    color: var(--ink) !important;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1460px;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Force crisp dark text on main canvas elements */
[data-testid="stAppViewContainer"] .main p,
[data-testid="stAppViewContainer"] .main li,
[data-testid="stAppViewContainer"] .main label,
[data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] p,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] .main [data-testid="stCheckbox"] label span,
[data-testid="stAppViewContainer"] .main [data-testid="stRadio"] label p {
    color: #0f172a !important;
}

[data-testid="stAppViewContainer"] .main [data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

/* Inputs, Selectboxes & Dropdown Menus (Always readable dark-on-white) */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input,
.stNumberInput input,
.stTextInput input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border-color: #cbd5e1 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] span,
ul[data-baseweb="menu"] li {
    color: #0f172a !important;
}

div[data-baseweb="popover"],
ul[data-baseweb="menu"] {
    background-color: #ffffff !important;
}

ul[data-baseweb="menu"] li:hover {
    background-color: #eef2ff !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #0f172a !important;
    font-weight: 600;
}

/* Sidebar (Dark Indigo with guaranteed bright white text) */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 58%, #312e81 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.12);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] small {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] code {
    background: rgba(255, 255, 255, 0.14) !important;
    color: #e0e7ff !important;
    padding: 2px 6px;
    border-radius: 6px;
}

.brand-box {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 16px;
    padding: 0.95rem 1rem;
    margin-bottom: 1rem;
}

.brand-box h2 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.32rem;
    font-weight: 800;
    color: #ffffff !important;
    margin: 0;
}

.brand-box p {
    color: #cbd5e1 !important;
    font-size: 0.78rem;
    margin: 0.2rem 0 0 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 5px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 11px;
    padding: 8px 12px;
    margin: 0;
    transition: all 0.18s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(99, 102, 241, 0.42);
    border-color: rgba(165, 180, 252, 0.65);
    transform: translateX(3px);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, #4f46e5, #0284c7);
    border-color: rgba(255, 255, 255, 0.45);
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.40);
}

/* Animated Hero Banner (Explicit white text) */
@keyframes pulseDot {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.75); }
    50% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
}

.hero-card {
    position: relative;
    overflow: hidden;
    padding: 1.7rem 2rem;
    border-radius: 22px;
    background: linear-gradient(120deg, #0f172a 0%, #312e81 52%, #0284c7 100%);
    box-shadow: 0 18px 36px -12px rgba(15, 23, 42, 0.35);
    margin-bottom: 1rem;
}

.hero-card::after {
    content: "";
    position: absolute;
    width: 320px;
    height: 320px;
    right: -70px;
    top: -120px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.30), transparent 68%);
    pointer-events: none;
}

.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #ffffff !important;
    margin-bottom: 0.55rem;
}

.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34d399;
    animation: pulseDot 2s infinite;
}

.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.15rem;
    font-weight: 800;
    color: #ffffff !important;
    margin: 0;
    letter-spacing: -0.025em;
}

.hero-sub {
    color: #e2e8f0 !important;
    font-size: 0.96rem;
    margin: 0.35rem 0 0 0;
}

.status-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1.1rem;
}

.chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #f1f5f9 !important;
}

.chip.active {
    background: rgba(16, 185, 129, 0.24);
    border-color: rgba(110, 231, 183, 0.60);
    color: #d1fae5 !important;
}

/* Horizontal 9-Step Progress Stepper */
.stepper {
    display: grid;
    grid-template-columns: repeat(9, 1fr);
    gap: 7px;
    margin-bottom: 1.35rem;
}

.step-node {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 11px;
    padding: 8px 6px;
    text-align: center;
    font-size: 0.74rem;
    font-weight: 700;
    color: #475569 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

.step-node.done {
    background: #ecfdf5;
    border-color: #6ee7b7;
    color: #065f46 !important;
}

.step-node.current {
    background: linear-gradient(135deg, #4f46e5, #0284c7);
    border-color: #4338ca;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.28);
}

/* Elevated KPI Cards */
.kpi-box {
    background: #ffffff;
    border: 1px solid var(--border);
    border-top: 4px solid var(--c1, #4f46e5);
    border-radius: 16px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    margin-bottom: 0.85rem;
}

.kpi-box:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 28px rgba(15, 23, 42, 0.09);
}

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.76rem;
    font-weight: 700;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.kpi-icon {
    width: 32px;
    height: 32px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 9px;
    background: #eef2ff;
    font-size: 1rem;
}

.kpi-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: #0f172a !important;
    margin-top: 0.35rem;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #64748b !important;
    margin-top: 0.28rem;
}

/* Section Headers */
.sec-head h2 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    color: #0f172a !important;
    margin: 0;
}

.sec-sub {
    color: #475569 !important;
    font-size: 0.94rem;
    margin: 0.2rem 0 1.15rem 0;
}

/* White Elevated Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
    padding: 0.65rem 0.9rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
}

/* Buttons (Guaranteed bright white text on gradient) */
.stButton > button,
.stDownloadButton > button {
    border: 0 !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    padding: 0.58rem 1.2rem !important;
    background: linear-gradient(105deg, #4f46e5 0%, #0284c7 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.24);
    transition: all 0.18s ease;
}

.stButton > button p,
.stDownloadButton > button p,
.stButton > button span,
.stDownloadButton > button span {
    color: #ffffff !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(79, 70, 229, 0.34);
}

/* File Uploader (High contrast dropzone) */
[data-testid="stFileUploader"] {
    background: #f5f7ff !important;
    border: 2px dashed #6366f1 !important;
    border-radius: 16px !important;
    padding: 1rem !important;
}

[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #1e293b !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #4f46e5 !important;
    color: #ffffff !important;
    border: none !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #e2e8f0;
    padding: 5px;
    border-radius: 13px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    color: #334155 !important;
    font-weight: 700;
    padding: 8px 16px;
}

.stTabs [data-baseweb="tab"] p {
    color: #334155 !important;
}

.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

.stTabs [aria-selected="true"] p {
    color: #4f46e5 !important;
}

/* Callout & Prediction Spotlight */
.callout-box {
    background: linear-gradient(100deg, #eef2ff, #ecfeff);
    border: 1px solid #c7d2fe;
    border-left: 5px solid #4f46e5;
    padding: 1rem 1.2rem;
    border-radius: 13px;
    color: #0f172a !important;
    font-size: 0.92rem;
}

.pred-spotlight {
    background: linear-gradient(135deg, #0f172a, #312e81);
    border: 2px solid #6366f1;
    border-radius: 18px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 14px 30px rgba(79, 70, 229, 0.22);
    margin: 1rem 0;
}

.pred-spotlight .label {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #a5b4fc !important;
    font-weight: 700;
}

.pred-spotlight .val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff !important;
    margin-top: 0.35rem;
}

@media (max-width: 900px) {
    .stepper { grid-template-columns: repeat(3, 1fr); }
}
</style>
""", unsafe_allow_html=True)

# ---------- Session State ----------
defaults = {
    "raw_df": None, "df": None, "dataset_name": None,
    "target": None, "task": "Classification",
    "X_train": None, "X_test": None, "y_train": None, "y_test": None,
    "pipeline": None, "predictions": None, "metrics": None,
    "model_name": None, "best_params": None, "feature_cols": None,
    "leaderboard": None
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

steps = [
    "1. Upload Dataset",
    "2. Data Overview",
    "3. Exploratory Analysis",
    "4. Data Cleaning",
    "5. Preprocessing",
    "6. Train-Test Split",
    "7. Model Arena",
    "8. Hyperparameter Tuning",
    "9. Results & Live Predict"
]
short_steps = ["Upload", "Overview", "EDA", "Clean", "Preprocess", "Split", "Arena", "Tune", "Results"]

# ---------- UI Helpers ----------
def kpi_box(label, value, icon="📊", sub="", c1="#4f46e5"):
    st.markdown(f"""
    <div class="kpi-box" style="--c1:{c1};">
        <div class="kpi-top"><span>{label}</span><span class="kpi-icon">{icon}</span></div>
        <div class="kpi-val">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

def section_head(icon, title, subtitle):
    st.markdown(f"""
    <div class="sec-head"><h2>{icon} {title}</h2></div>
    <div class="sec-sub">{subtitle}</div>
    """, unsafe_allow_html=True)

def style_chart(fig):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#0f172a", size=13),
        title_font=dict(family="Plus Jakarta Sans, sans-serif", size=17, color="#0f172a"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        margin=dict(l=24, r=24, t=54, b=24),
        xaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a")),
        yaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a")),
        legend=dict(font=dict(color="#0f172a")),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff")
    )
    return fig

def load_dataset(df, name, target=None, task="Classification"):
    st.session_state.raw_df = df.copy()
    st.session_state.df = df.copy()
    st.session_state.dataset_name = name
    st.session_state.target = target
    st.session_state.task = task
    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.pipeline = None
    st.session_state.predictions = None
    st.session_state.metrics = None
    st.session_state.model_name = None
    st.session_state.best_params = None
    st.session_state.leaderboard = None

def workflow_progress():
    checks = [
        st.session_state.df is not None,
        st.session_state.target is not None,
        st.session_state.X_train is not None,
        st.session_state.pipeline is not None
    ]
    return sum(checks) / len(checks)

# ---------- ML Helpers ----------
def require_data():
    if st.session_state.df is None:
        st.warning("Upload a CSV file or load a Quick-Start sample in **1. Upload Dataset** first.")
        return False
    return True

def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")

def model_options(task):
    if task == "Classification":
        return {
            "Random Forest": RandomForestClassifier(random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1500),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Support Vector Machine": SVC(probability=True)
        }
    return {
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Support Vector Machine": SVR()
    }

def build_pipeline(model, X):
    return Pipeline([("preprocessor", make_preprocessor(X)), ("model", model)])

def evaluate_predictions(task, ytrue, pred):
    if task == "Classification":
        return {
            "Accuracy": accuracy_score(ytrue, pred),
            "Precision": precision_score(ytrue, pred, average="weighted", zero_division=0),
            "Recall": recall_score(ytrue, pred, average="weighted", zero_division=0),
            "F1 Score": f1_score(ytrue, pred, average="weighted", zero_division=0)
        }
    return {
        "MAE": mean_absolute_error(ytrue, pred),
        "RMSE": mean_squared_error(ytrue, pred) ** 0.5,
        "R² Score": r2_score(ytrue, pred)
    }

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <h2>⚡ ML AutoPilot</h2>
        <p>Automated Machine Learning Studio</p>
    </div>
    """, unsafe_allow_html=True)

    prog = workflow_progress()
    st.caption(f"Pipeline Readiness: **{int(prog * 100)}%**")
    st.progress(prog)

    page = st.radio("Navigation", steps, index=0, label_visibility="collapsed")
    active_idx = steps.index(page)

    st.divider()
    st.caption("ACTIVE SESSION")
    st.markdown(f"📁 `{st.session_state.dataset_name or 'No dataset'}`")
    st.markdown(f"🎯 `{st.session_state.target or 'No target'}`")
    st.markdown(f"🧠 `{st.session_state.model_name or 'No model'}`")

    st.write("")
    if st.button("🔄 Reset Workspace", use_container_width=True):
        for key, value in defaults.items():
            st.session_state[key] = value
        st.rerun()

# ---------- Hero Banner ----------
c_data = "active" if st.session_state.df is not None else ""
c_target = "active" if st.session_state.target is not None else ""
c_split = "active" if st.session_state.X_train is not None else ""
c_model = "active" if st.session_state.pipeline is not None else ""

st.markdown(f"""
<div class="hero-card">
    <div class="live-badge"><span class="live-dot"></span> AutoML Engine Ready</div>
    <h1 class="hero-title">ML AutoPilot Studio</h1>
    <p class="hero-sub">Explore data visually, benchmark 6 algorithms in one click, tune hyperparameters, and run live predictions.</p>
    <div class="status-bar">
        <span class="chip {c_data}">{'✓' if c_data else '○'} Dataset: {st.session_state.dataset_name or 'Not Loaded'}</span>
        <span class="chip {c_target}">{'✓' if c_target else '○'} Target: {st.session_state.target or 'Unset'}</span>
        <span class="chip {c_split}">{'✓' if c_split else '○'} Split: {f'{len(st.session_state.X_train)} train / {len(st.session_state.X_test)} test' if c_split else 'Pending'}</span>
        <span class="chip {c_model}">{'✓' if c_model else '○'} Model: {st.session_state.model_name or 'Untrained'}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------- Horizontal 9-Step Progress Stepper ----------
step_done_flags = [
    st.session_state.df is not None,
    st.session_state.df is not None,
    st.session_state.df is not None,
    st.session_state.df is not None,
    st.session_state.target is not None,
    st.session_state.X_train is not None,
    st.session_state.pipeline is not None,
    bool(st.session_state.best_params),
    st.session_state.pipeline is not None
]

stepper_html = '<div class="stepper">'
for i, label in enumerate(short_steps):
    if i == active_idx:
        cls, icon = "step-node current", "✦"
    elif step_done_flags[i]:
        cls, icon = "step-node done", "✓"
    else:
        cls, icon = "step-node", str(i + 1)
    stepper_html += f'<div class="{cls}">{icon} {label}</div>'
stepper_html += "</div>"
st.markdown(stepper_html, unsafe_allow_html=True)

# ---------- 1. Upload ----------
if page == steps[0]:
    section_head("📤", "Upload Dataset", "Import a CSV file or launch a built-in benchmark dataset immediately.")

    col_up, col_quick = st.columns([2, 1], gap="large")
    with col_up:
        with st.container(border=True):
            uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])
            if uploaded is not None:
                try:
                    df = pd.read_csv(uploaded)
                    if df.empty:
                        st.error("The uploaded CSV contains no rows.")
                    else:
                        load_dataset(df, uploaded.name, None, "Classification")
                        st.success(f"Loaded **{uploaded.name}** ({df.shape[0]:,} rows × {df.shape[1]:,} columns)")
                except Exception as e:
                    st.error(f"Could not read CSV: {e}")

    with col_quick:
        with st.container(border=True):
            st.markdown("#### ⚡ Instant Demo Datasets")
            st.caption("Click any dataset to test the full dashboard:")
            if st.button("🌸 Iris Flowers (Classification)", use_container_width=True):
                iris = load_iris(as_frame=True)
                df = iris.frame.copy()
                df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
                load_dataset(df.drop(columns=["target"]), "iris_demo.csv", "species", "Classification")
                st.rerun()
            if st.button("🍷 Wine Quality (Classification)", use_container_width=True):
                wine = load_wine(as_frame=True)
                df = wine.frame.copy()
                df["cultivar"] = df["target"].map(dict(enumerate(wine.target_names)))
                load_dataset(df.drop(columns=["target"]), "wine_demo.csv", "cultivar", "Classification")
                st.rerun()
            if st.button("🩺 Diabetes Progression (Regression)", use_container_width=True):
                diab = load_diabetes(as_frame=True)
                load_dataset(diab.frame.copy(), "diabetes_demo.csv", "target", "Regression")
                st.rerun()

    if st.session_state.df is not None:
        df = st.session_state.df
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi_box("Total Rows", f"{df.shape[0]:,}", "📄", "Loaded observations", "#4f46e5")
        with c2: kpi_box("Columns", f"{df.shape[1]:,}", "🧱", f"{len(df.select_dtypes(include=np.number).columns)} numeric features", "#0284c7")
        with c3: kpi_box("Missing Cells", f"{int(df.isna().sum().sum()):,}", "🩹", "Null entries detected", "#d97706")
        with c4: kpi_box("Memory Size", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB", "💾", "In-memory footprint", "#059669")

        with st.container(border=True):
            st.markdown("#### Live Data Preview")
            st.dataframe(df.head(12), use_container_width=True)
    else:
        st.markdown('<div class="callout-box">💡 <b>Tip:</b> Upload any tabular CSV file, or pick one of the <b>Instant Demo Datasets</b> on the right to see the dashboard in action.</div>', unsafe_allow_html=True)

# ---------- 2. Overview ----------
elif page == steps[1]:
    section_head("📊", "Dataset Health & Overview", "Audit data completeness, schema types, duplicates, and summary statistics.")
    if require_data():
        df = st.session_state.df
        total_cells = max(df.size, 1)
        missing_cells = int(df.isna().sum().sum())
        dup_rows = int(df.duplicated().sum())
        completeness = ((total_cells - missing_cells) / total_cells) * 100

        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi_box("Completeness", f"{completeness:.1f}%", "💎", "Non-null cell ratio", "#059669")
        with c2: kpi_box("Rows", f"{len(df):,}", "📄", "Active records", "#4f46e5")
        with c3: kpi_box("Columns", f"{df.shape[1]:,}", "📐", f"{len(df.select_dtypes(exclude=np.number).columns)} categorical", "#0284c7")
        with c4: kpi_box("Duplicates", f"{dup_rows:,}", "🧬", "Exact duplicate rows", "#db2777")

        col_l, col_r = st.columns([2, 1], gap="large")
        with col_l:
            with st.container(border=True):
                tab1, tab2, tab3 = st.tabs(["📋 Preview", "📈 Statistics", "🩹 Missing Audit"])
                with tab1:
                    st.dataframe(df.head(100), use_container_width=True)
                with tab2:
                    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
                with tab3:
                    miss = df.isna().sum().rename("Missing").to_frame()
                    miss["Missing %"] = (miss["Missing"] / len(df) * 100).round(2)
                    miss["Type"] = df.dtypes.astype(str)
                    st.dataframe(miss, use_container_width=True)
        with col_r:
            with st.container(border=True):
                health_fig = go.Figure(data=[go.Pie(
                    labels=["Valid Cells", "Missing Cells"],
                    values=[total_cells - missing_cells, missing_cells],
                    hole=0.68,
                    marker=dict(colors=["#10b981", "#f43f5e"]),
                    textinfo="percent"
                )])
                health_fig.update_layout(
                    title="Data Integrity Score",
                    annotations=[dict(text=f"{completeness:.0f}%", x=0.5, y=0.5, font_size=26, showarrow=False, font_color="#0f172a")]
                )
                st.plotly_chart(style_chart(health_fig), use_container_width=True)

# ---------- 3. EDA ----------
elif page == steps[2]:
    section_head("🔎", "Visual Exploratory Data Analysis", "Inspect distributions, category frequencies, feature relationships, and correlations.")
    if require_data():
        df = st.session_state.df
        numeric = df.select_dtypes(include=np.number).columns.tolist()
        categorical = df.select_dtypes(exclude=np.number).columns.tolist()

        with st.container(border=True):
            t1, t2, t3 = st.tabs(["📊 Distributions", "🏷️ Categories", "🔗 Relationships"])
            with t1:
                if numeric:
                    c1, c2 = st.columns([2, 1])
                    col = c1.selectbox("Numeric Feature", numeric)
                    chart_type = c2.radio("Chart Style", ["Histogram + Box", "Violin Plot"], horizontal=True)
                    if chart_type == "Histogram + Box":
                        fig = px.histogram(df, x=col, marginal="box", title=f"Distribution of {col}", color_discrete_sequence=["#4f46e5"])
                    else:
                        fig = px.violin(df, y=col, box=True, points="all", title=f"Violin Distribution of {col}", color_discrete_sequence=["#0284c7"])
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                else:
                    st.info("No numeric columns available.")
            with t2:
                if categorical:
                    col = st.selectbox("Categorical Feature", categorical, key="cat_eda")
                    counts = df[col].astype(str).value_counts().head(20).reset_index()
                    counts.columns = [col, "Count"]
                    fig = px.bar(counts, x=col, y="Count", title=f"Top Categories in {col}", color="Count", color_continuous_scale="Tealgrn")
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                else:
                    st.info("No categorical columns available.")
            with t3:
                if len(numeric) >= 2:
                    c1, c2, c3 = st.columns(3)
                    xcol = c1.selectbox("X-Axis", numeric, key="rel_x")
                    ycol = c2.selectbox("Y-Axis", [c for c in numeric if c != xcol], key="rel_y")
                    hue = c3.selectbox("Color Grouping", ["None"] + categorical)
                    fig = px.scatter(
                        df, x=xcol, y=ycol,
                        color=None if hue == "None" else hue,
                        title=f"{ycol} vs {xcol}",
                        color_discrete_sequence=px.colors.qualitative.Vivid
                    )
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                else:
                    st.info("At least two numeric columns are required.")

        if len(numeric) >= 2:
            with st.container(border=True):
                corr = df[numeric].corr(numeric_only=True)
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Feature Correlation Heatmap")
                st.plotly_chart(style_chart(fig), use_container_width=True)

# ---------- 4. Cleaning ----------
elif page == steps[3]:
    section_head("🧹", "Data Cleaning Studio", "Deduplicate rows, remove unwanted columns, and choose how to handle missing values.")
    if require_data():
        df = st.session_state.df.copy()
        with st.container(border=True):
            c1, c2 = st.columns(2)
            dup_action = c1.checkbox("Remove exact duplicate rows", value=True)
            miss_action = c2.selectbox(
                "Missing Value Strategy",
                [
                    "Keep missing values (auto-impute inside pipeline)",
                    "Drop rows with any missing values",
                    "Drop columns with any missing values"
                ]
            )
            drop_cols = st.multiselect("Optional: Drop specific columns (e.g., ID columns)", df.columns.tolist())

            b1, b2 = st.columns(2)
            if b1.button("✨ Apply Cleaning Rules", use_container_width=True):
                if drop_cols:
                    df = df.drop(columns=drop_cols)
                if dup_action:
                    df = df.drop_duplicates()
                if miss_action == "Drop rows with any missing values":
                    df = df.dropna()
                elif miss_action == "Drop columns with any missing values":
                    df = df.dropna(axis=1)
                st.session_state.df = df
                st.session_state.X_train = None
                st.session_state.pipeline = None
                st.session_state.leaderboard = None
                st.success(f"Cleaned dataset: **{df.shape[0]:,} rows × {df.shape[1]:,} columns**.")
            if b2.button("↩️ Restore Original Dataset", use_container_width=True):
                st.session_state.df = st.session_state.raw_df.copy()
                st.session_state.X_train = None
                st.session_state.pipeline = None
                st.rerun()

        with st.container(border=True):
            st.dataframe(st.session_state.df.head(20), use_container_width=True)

# ---------- 5. Preprocessing ----------
elif page == steps[4]:
    section_head("⚙️", "Target & Pipeline Configuration", "Select the column to predict and specify your machine learning task.")
    if require_data():
        df = st.session_state.df
        if len(df.columns) < 2:
            st.error("Dataset must have at least 2 columns.")
        else:
            with st.container(border=True):
                c1, c2 = st.columns(2)
                idx = df.columns.get_loc(st.session_state.target) if st.session_state.target in df.columns else len(df.columns) - 1
                target = c1.selectbox("Target Column (y)", df.columns.tolist(), index=idx)
                task = c2.radio("Learning Task", ["Classification", "Regression"], horizontal=True, index=0 if st.session_state.task == "Classification" else 1)
                st.session_state.target = target
                st.session_state.task = task

            st.markdown("""
            <div class="callout-box">
                <b>Automated Scikit-Learn Preprocessing Blueprint:</b><br>
                • <b>Numeric Features:</b> Median Imputation → StandardScaler<br>
                • <b>Categorical Features:</b> Most-Frequent Imputation → OneHotEncoder (unknown-safe)<br>
                • <b>Leakage Protection:</b> All scalers and encoders fit exclusively inside the training split.
            </div>
            """, unsafe_allow_html=True)

# ---------- 6. Split ----------
elif page == steps[5]:
    section_head("✂️", "Train-Test Split", "Partition your dataset into training and holdout evaluation sets.")
    if require_data():
        df = st.session_state.df
        if not st.session_state.target:
            st.warning("Select a target column in **5. Preprocessing** first.")
        else:
            with st.container(border=True):
                c1, c2 = st.columns(2)
                test_size = c1.slider("Holdout Test Size (%)", 10, 40, 20, 5)
                random_state = c2.number_input("Random Seed", min_value=0, max_value=9999, value=42)

                if st.button("✂️ Generate Train-Test Split", use_container_width=True):
                    target = st.session_state.target
                    work = df.dropna(subset=[target]).copy()
                    X = work.drop(columns=[target])
                    y = work[target]
                    if X.empty:
                        st.error("No feature columns remain.")
                    elif st.session_state.task == "Classification" and y.nunique() < 2:
                        st.error("Classification requires at least two classes.")
                    else:
                        stratify = y if st.session_state.task == "Classification" and y.value_counts().min() >= 2 else None
                        try:
                            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size / 100, random_state=int(random_state), stratify=stratify)
                            st.session_state.X_train, st.session_state.X_test = Xtr, Xte
                            st.session_state.y_train, st.session_state.y_test = ytr, yte
                            st.session_state.feature_cols = X.columns.tolist()
                            st.session_state.pipeline = None
                            st.session_state.metrics = None
                            st.session_state.leaderboard = None
                            st.success("Train-test split created successfully!")
                        except Exception as e:
                            st.error(f"Split failed: {e}")

            if st.session_state.X_train is not None:
                n_tr, n_te = len(st.session_state.X_train), len(st.session_state.X_test)
                total = max(n_tr + n_te, 1)
                c1, c2, c3 = st.columns(3)
                with c1: kpi_box("Training Rows", f"{n_tr:,}", "🏋️", f"{(n_tr/total)*100:.0f}% of dataset", "#4f46e5")
                with c2: kpi_box("Testing Rows", f"{n_te:,}", "🧪", f"{(n_te/total)*100:.0f}% holdout", "#0284c7")
                with c3: kpi_box("Features", f"{len(st.session_state.feature_cols):,}", "🧩", f"Target: {st.session_state.target}", "#059669")

# ---------- 7. Model Arena ----------
elif page == steps[6]:
    section_head("🏟️", "Model Arena & Auto-Benchmark", "Train an individual algorithm or compare all 6 models at once on a ranked leaderboard.")
    if st.session_state.X_train is None:
        st.warning("Create a train-test split in **6. Train-Test Split** first.")
    else:
        options = model_options(st.session_state.task)
        col_a, col_b = st.columns(2, gap="large")

        with col_a:
            with st.container(border=True):
                st.markdown("#### 🎯 Train Single Model")
                model_name = st.selectbox("Choose Algorithm", list(options.keys()))
                if st.button("▶ Train Selected Model", use_container_width=True):
                    try:
                        pipe = build_pipeline(options[model_name], st.session_state.X_train)
                        with st.spinner(f"Training {model_name}..."):
                            pipe.fit(st.session_state.X_train, st.session_state.y_train)
                            pred = pipe.predict(st.session_state.X_test)
                        st.session_state.pipeline = pipe
                        st.session_state.predictions = pred
                        st.session_state.model_name = model_name
                        st.session_state.best_params = {}
                        st.session_state.metrics = evaluate_predictions(st.session_state.task, st.session_state.y_test, pred)
                        st.success(f"**{model_name}** trained and activated!")
                    except Exception as e:
                        st.error(f"Training failed: {e}")

        with col_b:
            with st.container(border=True):
                st.markdown("#### 🏆 Auto-Compare All 6 Models")
                st.caption("Benchmarks all algorithms and automatically activates the winner.")
                if st.button("⚡ Launch Model Arena", use_container_width=True):
                    rows, trained = [], {}
                    primary_metric = "F1 Score" if st.session_state.task == "Classification" else "R² Score"
                    progress = st.progress(0)
                    for idx, (name, estimator) in enumerate(options.items()):
                        try:
                            pipe = build_pipeline(estimator, st.session_state.X_train)
                            pipe.fit(st.session_state.X_train, st.session_state.y_train)
                            pred = pipe.predict(st.session_state.X_test)
                            m = evaluate_predictions(st.session_state.task, st.session_state.y_test, pred)
                            rows.append({"Model": name, **m})
                            trained[name] = (pipe, pred, m)
                        except Exception:
                            pass
                        progress.progress((idx + 1) / len(options))

                    if rows:
                        lb = pd.DataFrame(rows).sort_values(primary_metric, ascending=False).reset_index(drop=True)
                        st.session_state.leaderboard = lb
                        winner = lb.iloc[0]["Model"]
                        st.session_state.pipeline, st.session_state.predictions, st.session_state.metrics = trained[winner]
                        st.session_state.model_name = winner
                        st.session_state.best_params = {}
                        st.success(f"🏆 Top Model: **{winner}** ({primary_metric}: {lb.iloc[0][primary_metric]:.4f})")

        if st.session_state.leaderboard is not None:
            lb = st.session_state.leaderboard
            metric_col = "F1 Score" if st.session_state.task == "Classification" else "R² Score"
            with st.container(border=True):
                c1, c2 = st.columns([1.15, 1], gap="large")
                with c1:
                    fig = px.bar(
                        lb.sort_values(metric_col, ascending=True),
                        x=metric_col, y="Model", orientation="h",
                        color=metric_col, color_continuous_scale="Bluered_r",
                        title=f"Leaderboard Comparison ({metric_col})"
                    )
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                with c2:
                    st.markdown("#### Model Rankings")
                    st.dataframe(lb.style.format({c: "{:.4f}" for c in lb.columns if c != "Model"}), use_container_width=True)

        if st.session_state.metrics:
            colors = ["#4f46e5", "#0284c7", "#059669", "#db2777"]
            cols = st.columns(len(st.session_state.metrics))
            for col, (name, value), clr in zip(cols, st.session_state.metrics.items(), colors):
                with col:
                    kpi_box(name, f"{value:.4f}", "📈", st.session_state.model_name, clr)

# ---------- 8. Optimization ----------
elif page == steps[7]:
    section_head("🚀", "Hyperparameter Tuning", "Run cross-validated GridSearchCV to automatically find the strongest parameters.")
    if st.session_state.X_train is None:
        st.warning("Create a train-test split in **6. Train-Test Split** first.")
    else:
        names = list(model_options(st.session_state.task).keys())
        default_idx = names.index(st.session_state.model_name) if st.session_state.model_name in names else 0
        grids = {
            "Random Forest": {"model__n_estimators": [100, 200], "model__max_depth": [None, 10, 20]},
            "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1]},
            "Decision Tree": {"model__max_depth": [None, 5, 10, 20]},
            "K-Nearest Neighbors": {"model__n_neighbors": [3, 5, 7]},
            "Logistic Regression": {"model__C": [0.1, 1, 10]},
            "Support Vector Machine": {"model__C": [0.1, 1, 10]},
            "Linear Regression": {"model__fit_intercept": [True, False]},
        }

        with st.container(border=True):
            selected = st.selectbox("Select Algorithm to Tune", names, index=default_idx)
            grid = grids.get(selected, {})
            with st.expander("🔍 View Parameter Grid"):
                st.json(grid)

            if st.button("⚡ Execute GridSearchCV", use_container_width=True):
                try:
                    pipe = build_pipeline(model_options(st.session_state.task)[selected], st.session_state.X_train)
                    scoring = "f1_weighted" if st.session_state.task == "Classification" else "r2"
                    cv = min(5, int(st.session_state.y_train.value_counts().min())) if st.session_state.task == "Classification" else 5
                    cv = max(cv, 2)
                    with st.spinner(f"Optimizing {selected} ({cv}-fold CV)..."):
                        search = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
                        search.fit(st.session_state.X_train, st.session_state.y_train)
                    best = search.best_estimator_
                    pred = best.predict(st.session_state.X_test)
                    st.session_state.pipeline = best
                    st.session_state.predictions = pred
                    st.session_state.model_name = selected
                    st.session_state.best_params = search.best_params_
                    st.session_state.metrics = evaluate_predictions(st.session_state.task, st.session_state.y_test, pred)
                    st.success(f"Best CV Score ({scoring}): **{search.best_score_:.4f}**")
                    st.json(search.best_params_)
                except Exception as e:
                    st.error(f"Optimization failed: {e}")

# ---------- 9. Results, Live Predict & Export ----------
elif page == steps[8]:
    section_head("🏆", "Diagnostics, Live Inference & Export", "Inspect model errors, test real-time predictions, and download artifacts.")
    if st.session_state.pipeline is None or st.session_state.predictions is None:
        st.warning("Train a model in **7. Model Arena** or **8. Hyperparameter Tuning** first.")
    else:
        metrics = st.session_state.metrics or {}
        colors = ["#4f46e5", "#0284c7", "#059669", "#db2777"]
        cols = st.columns(len(metrics))
        for col, (name, value), clr in zip(cols, metrics.items(), colors):
            with col:
                kpi_box(name, f"{value:.4f}", "🎯", st.session_state.model_name, clr)

        ytrue = st.session_state.y_test
        pred = st.session_state.predictions

        tab_diag, tab_live, tab_export = st.tabs(["📊 Evaluation Diagnostics", "🔮 Live Prediction Simulator", "📥 Export Artifacts"])

        with tab_diag:
            col_l, col_r = st.columns(2, gap="large")
            with col_l:
                with st.container(border=True):
                    if st.session_state.task == "Classification":
                        labels = sorted(pd.Series(ytrue).astype(str).unique().tolist())
                        cm = confusion_matrix(ytrue.astype(str), pd.Series(pred).astype(str), labels=labels)
                        fig = px.imshow(cm, text_auto=True, x=labels, y=labels, labels={"x": "Predicted", "y": "Actual", "color": "Count"}, title="Confusion Matrix", color_continuous_scale="Blues")
                        st.plotly_chart(style_chart(fig), use_container_width=True)
                    else:
                        res = pd.DataFrame({"Actual": ytrue.reset_index(drop=True), "Predicted": pd.Series(pred)})
                        fig = px.scatter(res, x="Actual", y="Predicted", title="Actual vs Predicted", color_discrete_sequence=["#4f46e5"])
                        lo = float(res[["Actual", "Predicted"]].min().min())
                        hi = float(res[["Actual", "Predicted"]].max().max())
                        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal Fit", line=dict(dash="dash", color="#ef4444", width=2)))
                        st.plotly_chart(style_chart(fig), use_container_width=True)

            with col_r:
                with st.container(border=True):
                    model_step = st.session_state.pipeline.named_steps["model"]
                    prep_step = st.session_state.pipeline.named_steps["preprocessor"]
                    if hasattr(model_step, "feature_importances_"):
                        feat_names = prep_step.get_feature_names_out()
                        imp_df = pd.DataFrame({
                            "Feature": [f.split("__")[-1] for f in feat_names],
                            "Importance": model_step.feature_importances_
                        }).sort_values("Importance", ascending=True).tail(12)
                        fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Top Feature Importances", color="Importance", color_continuous_scale="Purp")
                        st.plotly_chart(style_chart(fig_imp), use_container_width=True)
                    elif st.session_state.task == "Classification":
                        st.markdown("#### Classification Report")
                        rep = classification_report(ytrue, pred, output_dict=True, zero_division=0)
                        st.dataframe(pd.DataFrame(rep).transpose().round(4), use_container_width=True)
                    else:
                        residuals = pd.Series(ytrue.reset_index(drop=True)) - pd.Series(pred)
                        fig_res = px.histogram(residuals, nbins=25, title="Residual Error Distribution", color_discrete_sequence=["#0284c7"])
                        st.plotly_chart(style_chart(fig_res), use_container_width=True)

        with tab_live:
            with st.container(border=True):
                st.markdown("#### 🔮 Test Real-Time Predictions")
                st.caption("Adjust feature values below and click Predict to test your pipeline live.")
                X_ref = st.session_state.X_train
                input_data = {}
                grid_cols = st.columns(3)
                for idx, col_name in enumerate(st.session_state.feature_cols):
                    with grid_cols[idx % 3]:
                        if pd.api.types.is_numeric_dtype(X_ref[col_name]):
                            med = float(X_ref[col_name].median()) if not X_ref[col_name].isna().all() else 0.0
                            input_data[col_name] = st.number_input(col_name, value=round(med, 4), key=f"live_{col_name}")
                        else:
                            opts = X_ref[col_name].dropna().astype(str).unique().tolist() or ["Unknown"]
                            input_data[col_name] = st.selectbox(col_name, opts, key=f"live_{col_name}")

                if st.button("✨ Predict Now", use_container_width=True):
                    sample_df = pd.DataFrame([input_data])
                    live_pred = st.session_state.pipeline.predict(sample_df)[0]
                    formatted = f"{live_pred:.4f}" if isinstance(live_pred, (float, np.floating)) else str(live_pred)
                    st.markdown(f"""
                    <div class="pred-spotlight">
                        <div class="label">Predicted {st.session_state.target}</div>
                        <div class="val">{formatted}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    model_step = st.session_state.pipeline.named_steps["model"]
                    if st.session_state.task == "Classification" and hasattr(st.session_state.pipeline, "predict_proba") and hasattr(model_step, "classes_"):
                        probs = st.session_state.pipeline.predict_proba(sample_df)[0]
                        prob_df = pd.DataFrame({"Class": [str(c) for c in model_step.classes_], "Probability": probs}).sort_values("Probability", ascending=True)
                        fig_p = px.bar(prob_df, x="Probability", y="Class", orientation="h", title="Prediction Confidence", color="Probability", color_continuous_scale="Tealgrn", range_x=[0, 1])
                        st.plotly_chart(style_chart(fig_p), use_container_width=True)

        with tab_export:
            result_df = pd.DataFrame({"Actual": pd.Series(ytrue).reset_index(drop=True), "Predicted": pd.Series(pred).reset_index(drop=True)})
            report_obj = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "dataset": st.session_state.dataset_name,
                "task": st.session_state.task,
                "model": st.session_state.model_name,
                "metrics": {k: float(v) for k, v in metrics.items()},
                "best_parameters": st.session_state.best_params or {}
            }
            with st.container(border=True):
                c1, c2, c3 = st.columns(3)
                c1.download_button("⬇ Download Predictions (.csv)", result_df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv", use_container_width=True)
                c2.download_button("⬇ Download Metrics (.json)", json.dumps(report_obj, indent=2).encode("utf-8"), "model_report.json", "application/json", use_container_width=True)
                c3.download_button("⬇ Download Pipeline (.pkl)", pickle.dumps(st.session_state.pipeline), "trained_model.pkl", "application/octet-stream", use_container_width=True)