from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit import config as st_config

MODEL_PATH = Path(__file__).parent / "overload_model.pkl"
CSV_PATH = Path(__file__).parent / "server_telemetry.csv"


@st.cache_resource
def load_or_train_artifact() -> dict:
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        features = ["cpu", "ram", "gpu", "network"]
        if CSV_PATH.exists():
            df = pd.read_csv(CSV_PATH)
        else:
            rng = np.random.default_rng(42)
            n_samples = 6000
            cpu = rng.integers(15, 101, size=n_samples)
            ram = rng.integers(15, 101, size=n_samples)
            gpu = rng.integers(10, 101, size=n_samples)
            network = rng.integers(10, 101, size=n_samples)
            stress_score = (
                0.42 * cpu
                + 0.28 * ram
                + 0.18 * gpu
                + 0.12 * network
                + np.where((cpu > 85) & (ram > 80), 8.0, 0.0)
                + rng.normal(0, 2.2, size=n_samples)
            )
            df = pd.DataFrame(
                {
                    "cpu": cpu,
                    "ram": ram,
                    "gpu": gpu,
                    "network": network,
                    "overload": (stress_score >= 71.5).astype(int),
                }
            )

        X = df[features]
        y = df["overload"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]
        importances = dict(zip(features, [float(v) for v in clf.feature_importances_]))

        return {
            "model": clf,
            "model_name": "Random Forest",
            "features": features,
            "risk_threshold_pct": 70.0,
            "feature_importances": importances,
            "metrics": {
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision": float(precision_score(y_test, preds)),
                "recall": float(recall_score(y_test, preds)),
                "f1": float(f1_score(y_test, preds)),
                "auc": float(roc_auc_score(y_test, probs)),
            },
            "training_samples": len(df),
        }


model_artifact = load_or_train_artifact()

ml_model = model_artifact["model"]
model_name = model_artifact["model_name"]
feature_cols = model_artifact["features"]
default_threshold = float(model_artifact["risk_threshold_pct"])
feature_importances = model_artifact["feature_importances"]
model_metrics = model_artifact["metrics"]

st.set_page_config(
    page_title="SMART DATA CENTER | AETHER-DC",
    page_icon="⚡",
    layout="wide",
)

if "theme_applied" not in st.session_state:
    st.session_state.theme_applied = True
    if st_config.get_option("theme.primaryColor") != "#76B900":
        st_config.set_option("theme.base", "dark")
        st_config.set_option("theme.primaryColor", "#76B900")
        st_config.set_option("theme.backgroundColor", "#060A08")
        st_config.set_option("theme.secondaryBackgroundColor", "#0C1410")
        st_config.set_option("theme.textColor", "#EDF7F1")
        st.rerun()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --neon: #76B900;
        --neon-bright: #9EE81A;
        --glass-bg: linear-gradient(145deg, rgba(24, 38, 29, 0.72), rgba(11, 18, 14, 0.84));
        --clay-shadow:
            0 16px 32px rgba(0, 0, 0, 0.55),
            0 4px 10px rgba(0, 0, 0, 0.35),
            inset 0 1.5px 2px rgba(255, 255, 255, 0.14),
            inset 0 -4px 10px rgba(0, 0, 0, 0.50);
        --clay-shadow-hover:
            0 22px 40px rgba(0, 0, 0, 0.65),
            0 0 22px rgba(118, 185, 0, 0.18),
            inset 0 2px 3px rgba(255, 255, 255, 0.20),
            inset 0 -4px 10px rgba(0, 0, 0, 0.55);
        --border-luminous: rgba(145, 214, 28, 0.26);
        --text: #EDF7F1;
        --muted: #9EB5A8;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 6%, rgba(118, 185, 0, 0.16), transparent 36%),
            radial-gradient(circle at 88% 14%, rgba(0, 212, 146, 0.09), transparent 34%),
            radial-gradient(circle at 75% 88%, rgba(118, 185, 0, 0.11), transparent 42%),
            linear-gradient(160deg, #050806 0%, #0A110D 52%, #060B08 100%);
        color: var(--text);
    }

    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1420px; padding: 3.4rem 2rem 3rem; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(11, 18, 14, 0.92) 0%, rgba(7, 12, 9, 0.96) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid var(--border-luminous);
        box-shadow: 8px 0 30px rgba(0, 0, 0, 0.45);
    }

    [class*="st-key-panel"], [data-testid="stMetric"] {
        background: var(--glass-bg) !important;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--border-luminous) !important;
        border-radius: 22px !important;
        box-shadow: var(--clay-shadow);
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
                    box-shadow 0.25s ease,
                    border-color 0.25s ease;
    }

    [data-testid="stMetric"]:hover, [class*="st-key-panel"]:hover {
        transform: translateY(-3px);
        box-shadow: var(--clay-shadow-hover);
        border-color: rgba(158, 232, 26, 0.48) !important;
    }

    [data-testid="stMetric"] {
        padding: 18px 20px !important;
        min-height: 8.8rem;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.4px;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.65rem !important;
        font-weight: 800 !important;
        line-height: 1.35 !important;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.4);
    }
    [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }

    h2, h3, [data-testid="stWidgetLabel"] p, [role="radiogroup"] p {
        color: var(--text) !important;
    }
    h3 { font-size: 1.18rem !important; font-weight: 700 !important; }
    [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

    [data-baseweb="tab-list"] {
        background: rgba(12, 20, 15, 0.75);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(118, 185, 0, 0.22);
        border-radius: 18px;
        padding: 6px;
        gap: 8px;
        box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.55);
        margin-bottom: 0.8rem;
    }
    [role="tab"] {
        border-radius: 13px !important;
        padding: 8px 18px !important;
        transition: all 0.2s ease;
    }
    [role="tab"] p {
        color: var(--muted) !important;
        font-weight: 600 !important;
    }
    [role="tab"][aria-selected="true"] {
        background: linear-gradient(145deg, rgba(118, 185, 0, 0.26), rgba(76, 128, 0, 0.18)) !important;
        border: 1px solid rgba(158, 232, 26, 0.45) !important;
        box-shadow:
            0 6px 14px rgba(0, 0, 0, 0.35),
            inset 0 1px 2px rgba(255, 255, 255, 0.18);
    }
    [role="tab"][aria-selected="true"] p {
        color: var(--neon-bright) !important;
        font-weight: 700 !important;
    }
    [data-baseweb="tab-highlight"] { display: none !important; }

    .aether-hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(24, 40, 30, 0.78) 0%, rgba(10, 17, 13, 0.88) 100%);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(158, 232, 26, 0.34);
        border-left: 6px solid var(--neon);
        border-radius: 24px;
        padding: 24px 28px;
        margin-bottom: 1.25rem;
        box-shadow: var(--clay-shadow);
    }
    .aether-hero::after {
        content: "";
        position: absolute;
        top: -40%;
        right: -10%;
        width: 320px;
        height: 320px;
        background: radial-gradient(circle, rgba(118, 185, 0, 0.18) 0%, transparent 70%);
        pointer-events: none;
    }
    .aether-badge {
        display: inline-block;
        background: rgba(118, 185, 0, 0.16);
        border: 1px solid rgba(158, 232, 26, 0.38);
        border-radius: 999px;
        padding: 4px 14px;
        color: var(--neon-bright);
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 1.4px;
        box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.15);
    }
    .aether-title {
        color: #FFFFFF;
        font-size: clamp(1.6rem, 2.7vw, 2.25rem);
        font-weight: 800;
        line-height: 1.25;
        margin: 8px 0 6px;
        letter-spacing: -0.3px;
    }
    .aether-sub {
        color: var(--muted);
        font-size: 0.96rem;
        line-height: 1.55;
        max-width: 860px;
    }

    .spec {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid rgba(118, 185, 0, 0.15);
        font-size: 0.85rem;
    }
    .spec span { color: var(--muted); }
    .spec b { color: var(--text); font-weight: 700; text-align: right; }
    .st-key-panel_engine [data-testid="stCaptionContainer"] { margin-top: 0.75rem; }

    [data-testid="stProgress"] [role="progressbar"] > div {
        background-color: rgba(6, 10, 8, 0.85) !important;
        border-radius: 999px !important;
        height: 8px !important;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.65);
    }
    [data-testid="stProgress"] [role="progressbar"] > div > div {
        background: linear-gradient(90deg, #5A9100, #9EE81A) !important;
        border-radius: 999px !important;
        box-shadow: 0 0 10px rgba(158, 232, 26, 0.45);
    }

    .legend {
        display: flex;
        flex-wrap: wrap;
        gap: 10px 24px;
        padding: 10px 16px;
        margin-bottom: 0.5rem;
        background: rgba(8, 13, 10, 0.65);
        border: 1px solid rgba(118, 185, 0, 0.2);
        border-radius: 14px;
        color: var(--muted);
        font-size: 0.83rem;
        font-weight: 500;
        box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.45);
    }
    .legend i {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 7px;
        box-shadow: 0 0 8px currentColor;
    }

    .st-key-panel_twin [role="radiogroup"] { gap: 12px; flex-wrap: wrap; }
    .st-key-panel_twin [role="radiogroup"] label {
        background: rgba(12, 20, 15, 0.75);
        border: 1px solid rgba(118, 185, 0, 0.26);
        border-radius: 999px;
        padding: 8px 18px 8px 12px;
        margin: 0;
        box-shadow:
            0 6px 14px rgba(0, 0, 0, 0.35),
            inset 0 1px 1.5px rgba(255, 255, 255, 0.12);
        transition: all 0.2s ease;
    }
    .st-key-panel_twin [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(145deg, rgba(118, 185, 0, 0.28), rgba(76, 128, 0, 0.18));
        border-color: var(--neon-bright);
        box-shadow:
            0 8px 18px rgba(118, 185, 0, 0.22),
            inset 0 1.5px 2px rgba(255, 255, 255, 0.22);
    }

    .glass-card {
        background: linear-gradient(145deg, rgba(16, 27, 20, 0.82), rgba(8, 14, 10, 0.90));
        backdrop-filter: blur(14px);
        border: 1px solid rgba(158, 232, 26, 0.32);
        border-left: 5px solid var(--neon);
        border-radius: 18px;
        padding: 20px 24px;
        color: var(--text);
        line-height: 1.75;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        box-shadow: var(--clay-shadow);
    }

    .stButton > button {
        background: linear-gradient(145deg, #96DB12 0%, #6AA800 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.28) !important;
        border-radius: 14px !important;
        min-height: 2.8rem;
        padding: 0.45rem 1rem !important;
        box-shadow:
            0 10px 20px rgba(118, 185, 0, 0.28),
            0 4px 8px rgba(0, 0, 0, 0.45),
            inset 0 2px 2px rgba(255, 255, 255, 0.45),
            inset 0 -3px 6px rgba(38, 64, 0, 0.55) !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button p {
        color: #050806 !important;
        font-weight: 800 !important;
        font-size: 0.85rem !important;
        letter-spacing: 0.2px;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow:
            0 14px 26px rgba(118, 185, 0, 0.42),
            0 6px 12px rgba(0, 0, 0, 0.5),
            inset 0 2px 3px rgba(255, 255, 255, 0.55),
            inset 0 -3px 6px rgba(38, 64, 0, 0.55) !important;
    }
    .stButton > button:active {
        transform: translateY(1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="aether-hero">
        <div class="aether-badge">AETHER-DC • INTELLIGENT CLUSTER ORCHESTRATOR</div>
        <div class="aether-title">⚡ SMART DATA CENTER (DC-A.I)</div>
        <div class="aether-sub">
            Adaptive Energy &amp; Thermal Resource Engine — Predictive Overload Detection,
            3D Rack Digital Twin &amp; Automated Workload Redistribution
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "sim_seed" not in st.session_state:
    st.session_state.sim_seed = 10

if "risk_threshold" not in st.session_state:
    st.session_state.risk_threshold = float(default_threshold)


def randomize_seed() -> None:
    st.session_state.sim_seed = int(np.random.randint(1, 10000))


with st.sidebar:
    with st.container(border=True, key="panel_controls"):
        st.subheader("🎛️ Cluster Controls", anchor=False)

        st.button(
            "🔄 Simulate New Workload Cycle",
            width="stretch",
            on_click=randomize_seed,
        )

        st.number_input(
            "Telemetry Seed",
            min_value=1,
            max_value=99999,
            step=1,
            key="sim_seed",
        )

        risk_threshold = float(
            st.slider(
                "Overload Risk Threshold (%)",
                min_value=50.0,
                max_value=90.0,
                step=5.0,
                key="risk_threshold",
            )
        )

    with st.container(border=True, key="panel_engine"):
        st.subheader("🧠 AETHER-DC ML Engine", anchor=False)
        st.markdown(
            f"""
            <div class="spec"><span>Model</span><b>{model_name}</b></div>
            <div class="spec"><span>Dataset Size</span><b>{model_artifact['training_samples']} snapshots</b></div>
            <div class="spec"><span>Validation Accuracy</span><b>{model_metrics['accuracy'] * 100:.2f}%</b></div>
            <div class="spec"><span>Overload Recall</span><b>{model_metrics['recall'] * 100:.2f}%</b></div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Learned Feature Weights")
        for feat, imp in sorted(feature_importances.items(), key=lambda x: x[1], reverse=True):
            st.progress(float(imp), text=f"{feat.upper()}: {imp * 100:.1f}%")


def get_moderate_floor(threshold: float) -> float:
    return min(45.0, max(25.0, threshold - 15.0))


def predict_overload_risk(cpu: float, ram: float, gpu: float, network: float) -> float:
    sample = pd.DataFrame([[cpu, ram, gpu, network]], columns=feature_cols)
    return float(ml_model.predict_proba(sample)[0][1] * 100.0)


def estimate_thermals_and_power(cpu: float, ram: float, gpu: float, network: float) -> tuple[float, int]:
    peak_penalty = max(0.0, (cpu - 75.0) * 0.65) + max(0.0, (gpu - 75.0) * 0.75)
    power_watts = int(
        round(140 + (cpu * 1.8) + (gpu * 2.4) + (ram * 0.45) + (network * 0.25) + peak_penalty)
    )
    temp_celsius = round(
        34.0 + (cpu * 0.24) + (gpu * 0.22) + (ram * 0.06) + (peak_penalty * 0.08), 1
    )
    return temp_celsius, power_watts


def enrich_cluster_df(raw_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    enriched = raw_df.copy()
    feat_input = enriched[["CPU (%)", "RAM (%)", "GPU (%)", "Network (%)"]].rename(
        columns={
            "CPU (%)": "cpu",
            "RAM (%)": "ram",
            "GPU (%)": "gpu",
            "Network (%)": "network",
        }
    )
    enriched["Overload Risk (%)"] = np.round(ml_model.predict_proba(feat_input)[:, 1] * 100.0, 1)

    temps, powers = [], []
    for _, r in enriched.iterrows():
        t, p = estimate_thermals_and_power(r["CPU (%)"], r["RAM (%)"], r["GPU (%)"], r["Network (%)"])
        temps.append(t)
        powers.append(p)

    enriched["Est. Temp (°C)"] = temps
    enriched["Est. Power (W)"] = powers
    moderate_floor = get_moderate_floor(threshold)
    enriched["Status"] = np.where(
        enriched["Overload Risk (%)"] >= threshold,
        "🔴 HIGH RISK",
        np.where(enriched["Overload Risk (%)"] >= moderate_floor, "🟡 MODERATE", "🟢 OPTIMAL"),
    )
    return enriched


def status_color(risk: float, threshold: float) -> str:
    moderate_floor = get_moderate_floor(threshold)
    if risk >= threshold:
        return "#FF3B5C"
    if risk >= moderate_floor:
        return "#FFB020"
    return "#76B900"


def line_trace(segments: list, color: str, width: int) -> go.Scatter3d:
    xs, ys, zs = [], [], []
    for start, end in segments:
        xs += [start[0], end[0], None]
        ys += [start[1], end[1], None]
        zs += [start[2], end[2], None]
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line=dict(color=color, width=width),
        hoverinfo="skip",
        showlegend=False,
    )


def build_3d_datacenter_figure(cluster_df: pd.DataFrame, threshold: float, title_suffix: str) -> go.Figure:
    fig = go.Figure()

    rack_width, rack_depth, spacing = 1.32, 1.22, 2.8
    x_min, x_max = -0.95, (len(cluster_df) - 1) * spacing + 2.15
    y_min, y_max = -2.05, 2.05

    fig.add_trace(
        go.Mesh3d(
            x=[x_min, x_max, x_max, x_min],
            y=[y_min, y_min, y_max, y_max],
            z=[0, 0, 0, 0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#0B140F",
            hoverinfo="skip",
        )
    )
    grid = [((gx, y_min, 0.01), (gx, y_max, 0.01)) for gx in np.linspace(x_min, x_max, 16)]
    grid += [((x_min, gy, 0.01), (x_max, gy, 0.01)) for gy in np.linspace(y_min, y_max, 5)]
    fig.add_trace(line_trace(grid, "rgba(118, 185, 0, 0.24)", 2))

    floor_border = [
        ((x_min, y_min, 0.02), (x_max, y_min, 0.02)),
        ((x_max, y_min, 0.02), (x_max, y_max, 0.02)),
        ((x_max, y_max, 0.02), (x_min, y_max, 0.02)),
        ((x_min, y_max, 0.02), (x_min, y_min, 0.02)),
    ]
    fig.add_trace(line_trace(floor_border, "rgba(158, 232, 26, 0.45)", 3))

    beacon_x, beacon_z, beacon_colors, hover_texts, labels = [], [], [], [], []
    label_z = 4.6

    for pos, (_, row) in enumerate(cluster_df.iterrows()):
        cx = pos * spacing + 0.6
        risk = float(row["Overload Risk (%)"])
        height = 1.45 + (risk / 100.0) * 2.55
        color = status_color(risk, threshold)

        x0, x1 = cx - rack_width / 2, cx + rack_width / 2
        y0, y1 = -rack_depth / 2, rack_depth / 2
        z0, z1 = 0.02, height

        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [y0, y0, y1, y1, y0, y0, y1, y1]
        vz = [z0, z0, z0, z0, z1, z1, z1, z1]

        fig.add_trace(
            go.Mesh3d(
                x=vx,
                y=vy,
                z=vz,
                i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
                j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                color=color,
                flatshading=True,
                lighting=dict(ambient=0.72, diffuse=0.68, specular=0.35),
                hoverinfo="skip",
            )
        )

        corners = list(zip(vx, vy, vz))
        edge_pairs = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        fig.add_trace(line_trace([(corners[a], corners[b]) for a, b in edge_pairs], "rgba(255,255,255,0.5)", 2))

        slots = [
            ((x0 + 0.15, face, z), (x1 - 0.15, face, z))
            for face in (y0 - 0.06, y1 + 0.06)
            for z in np.arange(0.3, height - 0.15, 0.3)
        ]
        fig.add_trace(line_trace(slots, "rgba(5, 12, 7, 0.88)", 5))

        px0, px1, py0, py1 = x0 - 0.24, x1 + 0.24, y0 - 0.32, y1 + 0.32
        pad = [
            ((px0, py0, 0.03), (px1, py0, 0.03)),
            ((px1, py0, 0.03), (px1, py1, 0.03)),
            ((px1, py1, 0.03), (px0, py1, 0.03)),
            ((px0, py1, 0.03), (px0, py0, 0.03)),
        ]
        fig.add_trace(line_trace(pad, color, 4))

        fig.add_trace(line_trace([((cx, 0, height + 0.18), (cx, 0, label_z))], color, 3))
        beacon_x.append(cx)
        beacon_z.append(height + 0.18)
        beacon_colors.append(color)
        hover_texts.append(
            f"<b>{row['Server']} ({row['Status']})</b><br>"
            f"Overload Risk: <b>{risk:.1f}%</b><br>"
            f"CPU: {row['CPU (%)']}% | RAM: {row['RAM (%)']}%<br>"
            f"GPU: {row['GPU (%)']}% | Net: {row['Network (%)']}%<br>"
            f"Est. Temp: {row['Est. Temp (°C)']}°C | Power: {row['Est. Power (W)']} W"
        )
        labels.append(
            dict(
                x=cx,
                y=0,
                z=label_z,
                text=f"<b>{row['Server']}</b><br>{risk:.1f}% risk",
                showarrow=False,
                yanchor="bottom",
                font=dict(color="#F4FBF6", size=12),
                bgcolor="rgba(7, 13, 9, 0.94)",
                bordercolor=color,
                borderwidth=1.5,
                borderpad=5,
            )
        )

    beacon_y = [0] * len(beacon_x)
    fig.add_trace(
        go.Scatter3d(
            x=beacon_x,
            y=beacon_y,
            z=beacon_z,
            mode="markers",
            marker=dict(size=18, color=beacon_colors, opacity=0.28),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=beacon_x,
            y=beacon_y,
            z=beacon_z,
            mode="markers",
            marker=dict(size=7, color=beacon_colors, line=dict(color="#FFFFFF", width=2)),
            hovertext=hover_texts,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=f"{title_suffix} (Threshold: {threshold:.0f}%)",
            font=dict(color="#9EB5A8", size=13),
            x=0.01,
            y=0.98,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=30, b=0),
        height=500,
        hoverlabel=dict(bgcolor="#0B130E", bordercolor="#76B900", font=dict(color="#EDF7F1")),
        scene=dict(
            xaxis=dict(visible=False, range=[x_min - 0.1, x_max + 0.1]),
            yaxis=dict(visible=False, range=[y_min - 0.1, y_max + 0.1]),
            zaxis=dict(visible=False, range=[0, 5.45]),
            bgcolor="rgba(0,0,0,0)",
            aspectmode="manual",
            aspectratio=dict(x=2.8, y=0.85, z=1.1),
            camera=dict(
                eye=dict(x=-0.6, y=-1.75, z=0.9),
                center=dict(x=0.0, y=0.0, z=-0.04),
                projection=dict(type="orthographic"),
            ),
            dragmode="turntable",
            annotations=labels,
        ),
    )
    return fig


def generate_aether_diagnosis(
    server_name: str,
    cpu: int,
    ram: int,
    gpu: int,
    network: int,
    before_risk: float,
    target_summary: str,
    cpu_moved: int,
    ram_moved: int,
    gpu_moved: int,
    deferred_cpu: int,
    new_cpu: int,
    after_risk: float,
    temp_before: float,
    temp_after: float,
    threshold: float,
) -> str:
    metrics = {"CPU": cpu, "RAM": ram, "GPU": gpu, "Network": network}
    sorted_m = sorted(metrics.items(), key=lambda x: x[1], reverse=True)
    primary, secondary = sorted_m[0], sorted_m[1]

    workload_desc = (
        "parallel accelerator compute and high-bandwidth fabric traffic"
        if primary[0] in ("GPU", "Network")
        else "heavy compute thread contention and memory saturation"
    )

    p1 = (
        f"<strong>1. Bottleneck Identification:</strong> <b>{server_name}</b> registered a "
        f"<b>{before_risk:.1f}%</b> overload risk (above the <b>{threshold:.0f}%</b> alert threshold), "
        f"driven by elevated <b>{primary[0]} ({primary[1]}%)</b> and <b>{secondary[0]} ({secondary[1]}%)</b> "
        f"utilization, indicating {workload_desc}."
    )

    if cpu_moved > 0 or ram_moved > 0 or gpu_moved > 0:
        defer_note = (
            f" Additionally, <b>{deferred_cpu}% CPU</b> non-urgent batch burst load was queued for off-peak "
            f"execution to preserve low-risk headroom across all peer racks."
            if deferred_cpu > 0
            else ""
        )
        p2 = (
            f"<strong>2. AETHER-DC Redistribution Plan:</strong> Migrated <b>{cpu_moved}% CPU</b>, "
            f"<b>{ram_moved}% RAM</b>, and <b>{gpu_moved}% GPU</b> active containers from "
            f"<b>{server_name}</b> to <b>{target_summary}</b>.{defer_note}"
        )
    else:
        p2 = (
            f"<strong>2. AETHER-DC Redistribution Plan:</strong> Peer racks were already near optimal capacity, "
            f"so AETHER-DC engaged <b>Burst Queue Deferral ({deferred_cpu}% CPU)</b> to shed non-critical batch load."
        )

    p3 = (
        f"<strong>3. Simulated Post-Migration Outcome:</strong> {server_name} CPU drops from "
        f"<b>{cpu}% → {new_cpu}%</b>, estimated rack temperature eases from "
        f"<b>{temp_before}°C → {temp_after}°C</b>, and predicted overload risk falls from "
        f"<b>{before_risk:.1f}% → {after_risk:.1f}%</b> (Low Risk / Optimal)."
    )

    return f"{p1}<br><br>{p2}<br><br>{p3}"


rng = np.random.default_rng(int(st.session_state.sim_seed))
raw_servers = []

for i in range(1, 6):
    raw_servers.append({
        "Server": f"Server {i:02d}",
        "CPU (%)": int(rng.integers(25, 101)),
        "RAM (%)": int(rng.integers(25, 101)),
        "GPU (%)": int(rng.integers(20, 101)),
        "Network (%)": int(rng.integers(20, 101)),
    })

df_before = enrich_cluster_df(pd.DataFrame(raw_servers), risk_threshold)

moderate_floor = get_moderate_floor(risk_threshold)
low_risk_target = max(18.0, moderate_floor - 6.0)
peer_safe_ceiling = max(22.0, moderate_floor - 4.0)

df_after_raw = pd.DataFrame(raw_servers).copy()
high_risk_before = df_before[df_before["Overload Risk (%)"] >= risk_threshold].sort_values(
    by="Overload Risk (%)", ascending=False
)

pair_transfers = {}
deferred_by_source = {}

for idx in df_after_raw.index:
    for _ in range(30):
        cur_row = df_after_raw.loc[idx]
        cur_risk = predict_overload_risk(
            cur_row["CPU (%)"], cur_row["RAM (%)"], cur_row["GPU (%)"], cur_row["Network (%)"]
        )
        if cur_risk <= low_risk_target:
            break

        best_peer = None
        best_peer_risk = 101.0
        for p_idx in df_after_raw.index:
            if p_idx == idx:
                continue
            p_row = df_after_raw.loc[p_idx]
            p_risk = predict_overload_risk(
                p_row["CPU (%)"], p_row["RAM (%)"], p_row["GPU (%)"], p_row["Network (%)"]
            )
            if p_risk < peer_safe_ceiling and p_risk < best_peer_risk:
                best_peer = p_idx
                best_peer_risk = p_risk

        c_step = 4 if df_after_raw.loc[idx, "CPU (%)"] > 22 else 0
        r_step = 4 if df_after_raw.loc[idx, "RAM (%)"] > 22 else 0
        g_step = 4 if df_after_raw.loc[idx, "GPU (%)"] > 20 else 0
        n_step = 3 if df_after_raw.loc[idx, "Network (%)"] > 20 else 0

        if c_step == 0 and r_step == 0 and g_step == 0 and n_step == 0:
            break

        if best_peer is not None:
            cand_cpu = min(68, df_after_raw.loc[best_peer, "CPU (%)"] + c_step)
            cand_ram = min(68, df_after_raw.loc[best_peer, "RAM (%)"] + r_step)
            cand_gpu = min(68, df_after_raw.loc[best_peer, "GPU (%)"] + g_step)
            cand_net = min(72, df_after_raw.loc[best_peer, "Network (%)"] + n_step)
            cand_peer_risk = predict_overload_risk(cand_cpu, cand_ram, cand_gpu, cand_net)

            if cand_peer_risk < peer_safe_ceiling:
                actual_c = cand_cpu - df_after_raw.loc[best_peer, "CPU (%)"]
                actual_r = cand_ram - df_after_raw.loc[best_peer, "RAM (%)"]
                actual_g = cand_gpu - df_after_raw.loc[best_peer, "GPU (%)"]
                actual_n = cand_net - df_after_raw.loc[best_peer, "Network (%)"]

                if actual_c > 0 or actual_r > 0 or actual_g > 0:
                    df_after_raw.loc[idx, "CPU (%)"] -= actual_c
                    df_after_raw.loc[idx, "RAM (%)"] -= actual_r
                    df_after_raw.loc[idx, "GPU (%)"] -= actual_g
                    df_after_raw.loc[idx, "Network (%)"] -= actual_n

                    df_after_raw.loc[best_peer, "CPU (%)"] = cand_cpu
                    df_after_raw.loc[best_peer, "RAM (%)"] = cand_ram
                    df_after_raw.loc[best_peer, "GPU (%)"] = cand_gpu
                    df_after_raw.loc[best_peer, "Network (%)"] = cand_net

                    pair_key = (idx, best_peer)
                    if pair_key not in pair_transfers:
                        pair_transfers[pair_key] = {"cpu": 0, "ram": 0, "gpu": 0}
                    pair_transfers[pair_key]["cpu"] += actual_c
                    pair_transfers[pair_key]["ram"] += actual_r
                    pair_transfers[pair_key]["gpu"] += actual_g
                    continue

        df_after_raw.loc[idx, "CPU (%)"] -= c_step
        df_after_raw.loc[idx, "RAM (%)"] -= r_step
        df_after_raw.loc[idx, "GPU (%)"] -= g_step
        df_after_raw.loc[idx, "Network (%)"] -= n_step
        deferred_by_source[idx] = deferred_by_source.get(idx, 0) + c_step

optimization_actions = []
for idx in high_risk_before.index:
    targets_list = []
    tot_cpu, tot_ram, tot_gpu = 0, 0, 0
    for (s_idx, t_idx), moved in pair_transfers.items():
        if s_idx == idx:
            targets_list.append(f"{df_before.loc[t_idx, 'Server']} (+{moved['cpu']}% CPU)")
            tot_cpu += moved["cpu"]
            tot_ram += moved["ram"]
            tot_gpu += moved["gpu"]

    deferred_cpu = deferred_by_source.get(idx, 0)
    target_text = ", ".join(targets_list) if targets_list else "Off-Peak Burst Queue"
    if targets_list and deferred_cpu > 0:
        target_text += f" + Burst Queue (-{deferred_cpu}% CPU)"

    optimization_actions.append({
        "source_idx": idx,
        "source": df_before.loc[idx, "Server"],
        "target": target_text,
        "cpu_move": tot_cpu,
        "ram_move": tot_ram,
        "gpu_move": tot_gpu,
        "deferred_cpu": deferred_cpu,
        "src_cpu_before": int(df_before.loc[idx, "CPU (%)"]),
        "src_cpu_after": int(df_after_raw.loc[idx, "CPU (%)"]),
        "src_ram_before": int(df_before.loc[idx, "RAM (%)"]),
        "src_ram_after": int(df_after_raw.loc[idx, "RAM (%)"]),
    })

df_after = enrich_cluster_df(df_after_raw, risk_threshold)
high_risk_after = df_after[df_after["Overload Risk (%)"] >= risk_threshold]

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Active Server Racks", f"{len(df_before)} Nodes")
with kpi2:
    risk_delta = len(high_risk_after) - len(high_risk_before)
    st.metric(
        "High-Risk Racks",
        f"{len(high_risk_before)} Flagged",
        delta=f"{risk_delta} post-opt" if risk_delta != 0 else "0 post-opt",
        delta_color="inverse" if risk_delta != 0 else "off",
        delta_arrow="auto" if risk_delta != 0 else "off",
    )
with kpi3:
    avg_temp_before = df_before["Est. Temp (°C)"].mean()
    avg_temp_after = df_after["Est. Temp (°C)"].mean()
    temp_changed = round(avg_temp_after - avg_temp_before, 1) != 0
    st.metric(
        "Avg Cluster Temp (Est.)",
        f"{avg_temp_before:.1f} °C",
        delta=f"{avg_temp_after - avg_temp_before:.1f} °C post-opt",
        delta_color="inverse" if temp_changed else "off",
        delta_arrow="auto" if temp_changed else "off",
    )
with kpi4:
    total_power_before = int(df_before["Est. Power (W)"].sum())
    total_power_after = int(df_after["Est. Power (W)"].sum())
    power_changed = total_power_after != total_power_before
    st.metric(
        "Cluster Power (Est.)",
        f"{total_power_before} W",
        delta=f"{total_power_after - total_power_before} W post-opt",
        delta_color="inverse" if power_changed else "off",
        delta_arrow="auto" if power_changed else "off",
    )

twin_tab, optimize_tab, advisor_tab = st.tabs(
    ["🏢 3D Digital Twin", "🤖 Workload Optimization", "🧠 Operations Advisor"]
)

with twin_tab:
    with st.container(border=True, key="panel_twin"):
        st.subheader("🏢 3D Data Center Digital Twin", anchor=False)
        view_state = st.radio(
            "Digital Twin State",
            ["Before Optimization (Live Telemetry)", "After Optimization (Simulated Redistribution)"],
            horizontal=True,
            key="twin_view_state",
        )
        active_df = df_before if "Before" in view_state else df_after
        fig_3d = build_3d_datacenter_figure(active_df, risk_threshold, view_state)
        chart_key = (
            f"twin_3d_{st.session_state.sim_seed}_{int(risk_threshold)}_"
            f"{'pre' if 'Before' in view_state else 'post'}"
        )
        st.plotly_chart(fig_3d, width="stretch", config={"displaylogo": False}, key=chart_key)
        st.markdown(
            f"""
            <div class="legend">
                <span><i style="background:#76B900; color:#76B900"></i>Optimal (Low Risk): below {moderate_floor:.0f}%</span>
                <span><i style="background:#FFB020; color:#FFB020"></i>Moderate: {moderate_floor:.0f}% to below {risk_threshold:.0f}%</span>
                <span><i style="background:#FF3B5C; color:#FF3B5C"></i>High risk: {risk_threshold:.0f}% and above</span>
                <span>Taller rack = higher overload risk</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True, key="panel_telemetry"):
        st.subheader("📋 Rack Telemetry Matrix", anchor=False)
        styled_df = active_df.style.apply(
            lambda col: [f"color: {status_color(v, risk_threshold)}; font-weight: 700" for v in col],
            subset=["Overload Risk (%)"],
        )
        st.dataframe(
            styled_df,
            width="stretch",
            hide_index=True,
            column_config={
                "CPU (%)": st.column_config.NumberColumn("CPU", format="%d%%"),
                "RAM (%)": st.column_config.NumberColumn("RAM", format="%d%%"),
                "GPU (%)": st.column_config.NumberColumn("GPU", format="%d%%"),
                "Network (%)": st.column_config.NumberColumn("Network", format="%d%%"),
                "Overload Risk (%)": st.column_config.NumberColumn("Risk", format="%.1f%%"),
                "Est. Temp (°C)": st.column_config.NumberColumn("Est. Temp", format="%.1f °C"),
                "Est. Power (W)": st.column_config.NumberColumn("Est. Power", format="%d W"),
                "Status": st.column_config.TextColumn("Status", width="medium"),
            },
        )
        st.caption(
            "Drag to rotate the 3D server room, scroll to zoom, and hover over any rack beacon "
            "to inspect CPU, RAM, GPU, Network, Temperature, and Random Forest Overload Risk."
        )

with optimize_tab:
    st.subheader("🤖 AETHER-DC Workload Optimization", anchor=False)

    if len(high_risk_before) > 0:
        for act in optimization_actions:
            idx = act["source_idx"]
            before_risk = float(df_before.loc[idx, "Overload Risk (%)"])
            after_risk = float(df_after.loc[idx, "Overload Risk (%)"])
            before_temp = float(df_before.loc[idx, "Est. Temp (°C)"])
            after_temp = float(df_after.loc[idx, "Est. Temp (°C)"])

            with st.container(border=True, key=f"panel_action_{idx}"):
                st.error(
                    f"⚠️ **{act['source']}** exceeded the {risk_threshold:.0f}% risk threshold "
                    f"(Predicted Risk: **{before_risk:.1f}%**)"
                )
                if act["cpu_move"] > 0 or act["ram_move"] > 0 or act["gpu_move"] > 0:
                    st.info(
                        f"💡 **AETHER-DC Action:** Migrated **~{act['cpu_move']}% CPU**, "
                        f"**~{act['ram_move']}% RAM**, and **~{act['gpu_move']}% GPU** workload from "
                        f"**{act['source']}** → **{act['target']}**"
                    )
                else:
                    st.info(
                        f"💡 **AETHER-DC Action:** Deferred **~{act['deferred_cpu']}% CPU** non-urgent burst jobs "
                        f"on **{act['source']}** to keep all cluster racks in the low-risk green zone."
                    )

                c1, c2, c3, c4 = st.columns([1.6, 1.1, 1, 1])
                with c1:
                    st.metric("Target Allocation", act["target"])
                with c2:
                    st.metric("CPU Reduction", f"{act['src_cpu_before']}% → {act['src_cpu_after']}%")
                with c3:
                    st.metric(
                        "Overload Risk",
                        f"{after_risk:.1f}%",
                        delta=f"{after_risk - before_risk:.1f}%",
                        delta_color="inverse",
                    )
                with c4:
                    st.metric(
                        "Est. Rack Temp",
                        f"{after_temp:.1f} °C",
                        delta=f"{after_temp - before_temp:.1f} °C",
                        delta_color="inverse",
                    )
    else:
        st.success(
            f"✅ All 5 server racks are already operating in the low-risk zone below the {risk_threshold:.0f}% threshold."
        )

with advisor_tab:
    with st.container(border=True, key="panel_advisor"):
        st.subheader("🧠 AETHER-DC Operations Advisor", anchor=False)

        if len(high_risk_before) > 0:
            pick_col, run_col = st.columns([1.8, 1], vertical_alignment="bottom")
            with pick_col:
                selected_server_name = st.selectbox(
                    "Select a flagged server rack for root-cause diagnosis",
                    high_risk_before["Server"].tolist(),
                )

            sel_idx = high_risk_before[high_risk_before["Server"] == selected_server_name].index[0]
            row_b = df_before.loc[sel_idx]
            row_a = df_after.loc[sel_idx]

            matching_act = next((a for a in optimization_actions if a["source_idx"] == sel_idx), None)

            if matching_act:
                target_srv = matching_act["target"]
                c_moved = matching_act["cpu_move"]
                r_moved = matching_act["ram_move"]
                g_moved = matching_act["gpu_move"]
                d_cpu = matching_act["deferred_cpu"]
            else:
                target_srv = "Off-Peak Burst Queue"
                c_moved = 0
                r_moved = 0
                g_moved = 0
                d_cpu = 0

            with run_col:
                run_diagnosis = st.button("⚡ Run AETHER-DC Root-Cause Diagnosis", width="stretch")

            if run_diagnosis:
                report_html = generate_aether_diagnosis(
                    server_name=selected_server_name,
                    cpu=int(row_b["CPU (%)"]),
                    ram=int(row_b["RAM (%)"]),
                    gpu=int(row_b["GPU (%)"]),
                    network=int(row_b["Network (%)"]),
                    before_risk=float(row_b["Overload Risk (%)"]),
                    target_summary=target_srv,
                    cpu_moved=c_moved,
                    ram_moved=r_moved,
                    gpu_moved=g_moved,
                    deferred_cpu=d_cpu,
                    new_cpu=int(row_a["CPU (%)"]),
                    after_risk=float(row_a["Overload Risk (%)"]),
                    temp_before=float(row_b["Est. Temp (°C)"]),
                    temp_after=float(row_a["Est. Temp (°C)"]),
                    threshold=risk_threshold,
                )
                st.markdown(f'<div class="glass-card">{report_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No flagged server racks require root-cause intervention in this cycle.")
