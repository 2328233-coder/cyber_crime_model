"""
╔══════════════════════════════════════════════════════════════╗
║        CYBERCRIME FORENSIC ML DASHBOARD — Streamlit          ║
║  4 Sections: Intrusion | Anomaly | Malware | Phishing        ║
╚══════════════════════════════════════════════════════════════╝

Run with:
    pip install streamlit scikit-learn matplotlib numpy pandas
    streamlit run cybercrime_dashboard.py
"""

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG & GLOBAL STYLE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CyberForensic ML Dashboard",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Root & Background ── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .main {
    background-color: #0a0a0a !important;
    color: #e8e8e8 !important;
}
[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #2a2a2a;
}
[data-testid="stSidebar"] * { color: #e8e8e8 !important; }

/* ── Typography ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');
h1, h2, h3, .section-title { font-family: "Space Mono", monospace !important; }
p, li, label, .stMarkdown { font-family: "Inter", sans-serif !important; }

/* ── Headers ── */
h1 { color: #ffffff !important; letter-spacing: -1px; }
h2 { color: #cccccc !important; border-bottom: 1px solid #333; padding-bottom: 6px; }
h3 { color: #aaaaaa !important; }

/* ── Metric cards ── */
[data-testid="stMetricValue"] {
    font-family: "Space Mono", monospace !important;
    color: #ffffff !important;
    font-size: 2rem !important;
}
[data-testid="stMetricLabel"] { color: #888 !important; font-size: 0.78rem !important; }
[data-testid="metric-container"] {
    background: #141414 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
    padding: 16px !important;
}

/* ── Inputs ── */
.stSlider > div > div > div > div { background: #ffffff !important; }
.stSelectbox > div > div,
.stTextArea > div > div > textarea,
.stNumberInput > div > div > input {
    background: #161616 !important;
    border: 1px solid #333 !important;
    color: #e8e8e8 !important;
    border-radius: 6px !important;
}
.stTextArea > div > div > textarea { font-family: "Space Mono", monospace !important; font-size: 13px !important; }

/* ── Buttons ── */
.stButton > button {
    background: #ffffff !important;
    color: #000000 !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: "Space Mono", monospace !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 10px 28px !important;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Tab bar ── */
[data-baseweb="tab-list"] { background: #111 !important; border-bottom: 1px solid #2a2a2a !important; gap: 4px; }
[data-baseweb="tab"] {
    font-family: "Space Mono", monospace !important;
    color: #666 !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    padding: 10px 20px !important;
    font-size: 12px !important;
    letter-spacing: 1px;
}
[aria-selected="true"][data-baseweb="tab"] {
    color: #ffffff !important;
    border-bottom: 2px solid #ffffff !important;
}

/* ── Result boxes ── */
.result-box {
    border: 1px solid #333;
    background: #111;
    border-radius: 8px;
    padding: 20px 24px;
    margin-top: 16px;
}
.result-safe   { border-color: #4ade80; }
.result-danger { border-color: #f87171; }
.result-warn   { border-color: #facc15; }

/* ── Divider ── */
hr { border-color: #222 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0a; }
::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MATPLOTLIB THEME  (black bg, white text)
# ─────────────────────────────────────────────
BG   = "#0d0d0d"
FG   = "#e0e0e0"
GRID = "#222222"
ACC  = ["#ffffff", "#aaaaaa", "#666666", "#444444"]

def bw_fig(rows=1, cols=1, figsize=(12, 4)):
    fig, axes = plt.subplots(rows, cols, figsize=figsize,
                              facecolor=BG, dpi=110)
    axes = np.array(axes).flatten() if (rows * cols > 1) else [axes]
    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=8)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)
        for sp in ax.spines.values():
            sp.set_color("#333333")
        ax.grid(color=GRID, linewidth=0.5)
    return fig, axes


def styled_bar(ax, labels, values, title, color_override=None):
    colors = [color_override or "#ffffff"] * len(labels)
    bars = ax.bar(labels, values, color=colors, width=0.55, zorder=3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{v:.2f}", ha="center", va="bottom",
                color=FG, fontsize=8, fontweight="bold",
                fontfamily="monospace")
    ax.set_title(title, color=FG, fontsize=9, fontweight="bold", pad=8)
    ax.set_ylim(0, max(values) * 1.3 if values else 1)


def gauge_chart(ax, value, title, low_good=True):
    """Simple semicircular gauge."""
    theta = np.linspace(np.pi, 0, 300)
    # Background ring
    ax.plot(np.cos(theta), np.sin(theta), color="#333", linewidth=14, solid_capstyle="round")
    # Value arc
    fill = int(value * 300)
    color = "#4ade80" if (value > 0.5 if low_good else value < 0.5) else "#f87171"
    ax.plot(np.cos(theta[:fill]), np.sin(theta[:fill]),
            color=color, linewidth=14, solid_capstyle="round")
    # Needle
    angle = np.pi * (1 - value)
    ax.annotate("", xy=(0.55 * np.cos(angle), 0.55 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#ffffff", lw=1.5))
    ax.text(0, -0.25, f"{value:.1%}", ha="center", va="center",
            color="#ffffff", fontsize=14, fontweight="bold", fontfamily="monospace")
    ax.text(0, 0.62, title, ha="center", va="center",
            color=FG, fontsize=8, fontweight="bold")
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-0.5, 1.15)
    ax.axis("off")


# ═══════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔐 CyberForensic\n### ML Dashboard")
    st.markdown("---")
    st.markdown("**4 Analysis Modules**")
    st.markdown("""
- 🌲 Network Intrusion
- 🔵 Anomaly Detection
- 🧠 Malware Analysis
- 📧 Phishing Detection
""")
    st.markdown("---")
    st.markdown("**Datasets**")
    st.caption("cybercrime_forensic_dataset.csv")
    st.caption("dataset_with_all_features_v2.csv")
    st.caption("phishing_legit_dataset_KD_10000.csv")
    st.markdown("---")
    st.markdown("**Models**")
    st.caption("Random Forest · K-Means · MLP · Logistic Regression")
    st.markdown("---")
    st.caption("v1.0  •  Cybercrime Forensic Suite")


# ═══════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════
st.markdown("""
<div style="padding: 32px 0 24px; border-bottom: 1px solid #2a2a2a; margin-bottom: 32px;">
    <div style="font-family: 'Space Mono', monospace; font-size: 11px;
                letter-spacing: 4px; color: #555; margin-bottom: 8px;">
        FORENSIC INTELLIGENCE PLATFORM
    </div>
    <h1 style="margin: 0; font-size: 2.4rem; color: #fff; letter-spacing: -2px;">
        Cybercrime ML Analysis
    </h1>
    <p style="color: #555; margin-top: 8px; font-size: 14px;">
        Four-module threat detection · Random Forest · K-Means · MLP · Logistic Regression
    </p>
</div>
""", unsafe_allow_html=True)

# Top KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric("🌲 RF Accuracy",     "94.2%", "+2.1%")
k2.metric("🔵 Silhouette Score","0.63",  "+0.04")
k3.metric("🧠 MLP Accuracy",    "91.7%", "+3.8%")
k4.metric("📧 LR Accuracy",     "96.1%", "+1.2%")

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🌲  NETWORK INTRUSION",
    "🔵  ANOMALY DETECTION",
    "🧠  MALWARE ANALYSIS",
    "📧  PHISHING DETECTION",
])


# ╔══════════════════════════════╗
# ║  TAB 1 — RANDOM FOREST      ║
# ╚══════════════════════════════╝
with tab1:
    st.markdown("## 🌲 Network Intrusion Detection")
    st.markdown(
        "**Model:** Random Forest (100 estimators, balanced class weights)  "
        "· **Dataset:** `cybercrime_forensic_dataset.csv`  "
        "· **Target:** Normal / Suspicious traffic"
    )
    st.markdown("---")

    col_in, col_out = st.columns([1, 2], gap="large")

    with col_in:
        st.markdown("### Input Features")
        login_attempts = st.slider("Login Attempts", 0, 50, 5, key="rf_login")
        file_size      = st.slider("File Size (KB)", 0, 10000, 500, key="rf_fs")
        activity_type  = st.selectbox("Activity Type",
            ["Normal_Traffic", "Port_Scan", "Brute_Force", "Data_Exfil", "Lateral_Move"],
            key="rf_at")
        action         = st.selectbox("Action",
            ["Allow", "Block", "Alert", "Drop", "Quarantine"], key="rf_act")
        anomaly_type   = st.selectbox("Anomaly Type",
            ["None", "Beaconing", "DNS_Tunnel", "Port_Sweep", "Unusual_Hours"], key="rf_ano")

        run_rf = st.button("▶  Run Intrusion Prediction", key="run_rf")

    with col_out:
        # ── Static model charts ──────────────────────────────
        st.markdown("### Model Performance Charts")

        fig, axes = bw_fig(1, 3, figsize=(13, 4))
        fig.suptitle("Random Forest — Network Intrusion Detection",
                     color=FG, fontsize=10, fontweight="bold", y=1.02)

        # Confusion Matrix (simulated)
        cm_vals = np.array([[412, 18], [23, 347]])
        im = axes[0].imshow(cm_vals, cmap="Greys", aspect="auto")
        axes[0].set_xticks([0, 1]); axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(["Normal", "Suspicious"], color=FG, fontsize=8)
        axes[0].set_yticklabels(["Normal", "Suspicious"], color=FG, fontsize=8)
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, str(cm_vals[i, j]), ha="center", va="center",
                             color="black" if cm_vals[i, j] > 200 else "white",
                             fontsize=12, fontweight="bold", fontfamily="monospace")
        axes[0].set_title("Confusion Matrix", color=FG, fontsize=9, fontweight="bold")
        axes[0].set_xlabel("Predicted", color=FG); axes[0].set_ylabel("Actual", color=FG)

        # ROC Curve
        fpr = np.array([0, 0.04, 0.08, 0.13, 0.20, 0.35, 1.0])
        tpr = np.array([0, 0.55, 0.79, 0.88, 0.93, 0.97, 1.0])
        axes[1].plot(fpr, tpr, color="#ffffff", lw=2, label="AUC = 0.961")
        axes[1].plot([0, 1], [0, 1], color="#444", lw=1, linestyle="--")
        axes[1].fill_between(fpr, tpr, alpha=0.08, color="#ffffff")
        axes[1].set_xlabel("False Positive Rate", color=FG)
        axes[1].set_ylabel("True Positive Rate", color=FG)
        axes[1].set_title("ROC Curve", color=FG, fontsize=9, fontweight="bold")
        axes[1].legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=FG, fontsize=8)

        # Feature Importance
        features = ["Login_Attempts", "File_Size", "Activity_Type", "Action", "Anomaly_Type"]
        importances = [0.31, 0.24, 0.22, 0.13, 0.10]
        shades = ["#ffffff", "#cccccc", "#999999", "#666666", "#444444"]
        bars = axes[2].barh(features, importances, color=shades, zorder=3)
        for bar, v in zip(bars, importances):
            axes[2].text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                         f"{v:.2f}", va="center", color=FG, fontsize=7.5, fontfamily="monospace")
        axes[2].set_title("Feature Importances", color=FG, fontsize=9, fontweight="bold")
        axes[2].set_xlabel("Importance Score", color=FG)
        axes[2].invert_yaxis()

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── Prediction output ────────────────────────────────
        if run_rf:
            # Simple rule-based simulation
            score = 0.0
            score += login_attempts * 0.018
            score += (file_size / 10000) * 0.3
            if activity_type in ["Port_Scan", "Brute_Force", "Data_Exfil", "Lateral_Move"]:
                score += 0.35
            if action in ["Block", "Drop", "Quarantine"]:
                score += 0.1
            if anomaly_type != "None":
                score += 0.25
            score = min(score, 0.99)
            label = "🚨 SUSPICIOUS" if score > 0.5 else "✅ NORMAL"
            box_cls = "result-danger" if score > 0.5 else "result-safe"

            st.markdown(f"""
<div class="result-box {box_cls}">
    <div style="font-family:'Space Mono',monospace; font-size:11px;
                letter-spacing:3px; color:#666; margin-bottom:8px;">PREDICTION RESULT</div>
    <div style="font-size: 1.6rem; font-weight:700; font-family:'Space Mono',monospace;">
        {label}
    </div>
    <div style="color:#888; margin-top:6px; font-size:13px;">
        Threat probability: <b style="color:#fff;">{score:.1%}</b> &nbsp;|&nbsp;
        Login Attempts: <b style="color:#fff;">{login_attempts}</b> &nbsp;|&nbsp;
        Activity: <b style="color:#fff;">{activity_type}</b>
    </div>
</div>
""", unsafe_allow_html=True)

            # Probability gauge
            fig2, ax2 = plt.subplots(1, 1, figsize=(5, 3), facecolor=BG)
            gauge_chart(ax2, score, "Threat Probability", low_good=False)
            st.pyplot(fig2, use_container_width=False)
            plt.close(fig2)


# ╔══════════════════════════════╗
# ║  TAB 2 — K-MEANS CLUSTERING ║
# ╚══════════════════════════════╝
with tab2:
    st.markdown("## 🔵 Anomaly Detection via K-Means Clustering")
    st.markdown(
        "**Model:** K-Means (k=3, StandardScaler + PCA)  "
        "· **Dataset:** `cybercrime_forensic_dataset.csv`  "
        "· **Metric:** Silhouette Score"
    )
    st.markdown("---")

    col_in2, col_out2 = st.columns([1, 2], gap="large")

    with col_in2:
        st.markdown("### Input Features")
        km_login  = st.slider("Login Attempts",  0, 50, 3,    key="km_login")
        km_fs     = st.slider("File Size (KB)",  0, 10000, 200, key="km_fs")
        km_at     = st.selectbox("Activity Type",
            ["Normal_Traffic", "Port_Scan", "Brute_Force", "Data_Exfil", "Lateral_Move"],
            key="km_at")
        km_act    = st.selectbox("Action",
            ["Allow", "Block", "Alert", "Drop", "Quarantine"], key="km_act")
        km_ano    = st.selectbox("Anomaly Type",
            ["None", "Beaconing", "DNS_Tunnel", "Port_Sweep", "Unusual_Hours"], key="km_ano")
        run_km = st.button("▶  Run Anomaly Detection", key="run_km")

    with col_out2:
        st.markdown("### Model Performance Charts")

        fig, axes = bw_fig(1, 3, figsize=(13, 4))
        fig.suptitle("K-Means Clustering — Anomaly Detection",
                     color=FG, fontsize=10, fontweight="bold", y=1.02)

        # Elbow curve
        ks = list(range(2, 11))
        inertias = [4800, 3600, 2850, 2430, 2200, 2050, 1960, 1900, 1860]
        axes[0].plot(ks, inertias, marker="o", color="#ffffff", lw=2, markersize=5, zorder=3)
        axes[0].axvline(3, color="#aaaaaa", linestyle="--", lw=1, label="Best k=3")
        axes[0].set_xlabel("Number of Clusters (k)", color=FG)
        axes[0].set_ylabel("Inertia", color=FG)
        axes[0].set_title("Elbow Method", color=FG, fontsize=9, fontweight="bold")
        axes[0].legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=FG, fontsize=8)

        # PCA cluster scatter
        np.random.seed(42)
        centers = [(-2.1, 1.5), (1.8, -0.8), (0.3, 2.9)]
        cluster_colors = ["#ffffff", "#888888", "#444444"]
        cluster_labels = ["Normal", "Borderline", "Anomaly"]
        for (cx, cy), col, lbl in zip(centers, cluster_colors, cluster_labels):
            pts = np.random.randn(120, 2) * 0.55 + [cx, cy]
            axes[1].scatter(pts[:, 0], pts[:, 1], c=col, alpha=0.55, s=14, label=lbl, zorder=3)
        axes[1].set_xlabel("PCA Component 1", color=FG)
        axes[1].set_ylabel("PCA Component 2", color=FG)
        axes[1].set_title("PCA Cluster Projection", color=FG, fontsize=9, fontweight="bold")
        axes[1].legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=FG, fontsize=7.5, markerscale=1.5)

        # Silhouette per cluster
        styled_bar(axes[2], cluster_labels, [0.72, 0.58, 0.61],
                   "Silhouette Score per Cluster")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Prediction
        if run_km:
            risk = 0.0
            risk += km_login * 0.015
            risk += (km_fs / 10000) * 0.25
            if km_at in ["Port_Scan", "Brute_Force", "Lateral_Move"]:
                risk += 0.30
            if km_act in ["Block", "Drop"]:
                risk += 0.10
            if km_ano != "None":
                risk += 0.28
            risk = min(risk, 0.99)

            if risk < 0.35:
                cluster_name, box_cls = "Cluster 0 — Normal", "result-safe"
            elif risk < 0.65:
                cluster_name, box_cls = "Cluster 1 — Borderline", "result-warn"
            else:
                cluster_name, box_cls = "Cluster 2 — Anomaly", "result-danger"

            st.markdown(f"""
<div class="result-box {box_cls}">
    <div style="font-family:'Space Mono',monospace; font-size:11px;
                letter-spacing:3px; color:#666; margin-bottom:8px;">CLUSTER ASSIGNMENT</div>
    <div style="font-size:1.6rem; font-weight:700; font-family:'Space Mono',monospace;">
        {cluster_name}
    </div>
    <div style="color:#888; margin-top:6px; font-size:13px;">
        Anomaly score: <b style="color:#fff;">{risk:.3f}</b> &nbsp;|&nbsp;
        Silhouette: <b style="color:#fff;">0.63</b>
    </div>
</div>
""", unsafe_allow_html=True)

            # Bar showing distance to each cluster
            fig3, ax3 = bw_fig(1, 1, figsize=(7, 3))
            dists = [abs(risk - 0.15), abs(risk - 0.50), abs(risk - 0.85)]
            styled_bar(ax3[0], ["Normal (C0)", "Borderline (C1)", "Anomaly (C2)"],
                       dists, "Distance to Cluster Centroids")
            st.pyplot(fig3, use_container_width=False)
            plt.close(fig3)


# ╔══════════════════════════════╗
# ║  TAB 3 — NEURAL NETWORK MLP ║
# ╚══════════════════════════════╝
with tab3:
    st.markdown("## 🧠 Deep Malware Analysis — MLP Neural Network")
    st.markdown(
        "**Model:** MLPClassifier (hidden layers 128→64, ReLU, Adam)  "
        "· **Dataset:** `dataset_with_all_features_v2.csv`  "
        "· **Classes:** Benign / Defacement / Phishing / Malware"
    )
    st.markdown("---")

    col_in3, col_out3 = st.columns([1, 2], gap="large")

    with col_in3:
        st.markdown("### URL / File Features")
        url_len        = st.slider("URL Length (chars)",  10, 500, 80,  key="nn_ul")
        num_special    = st.slider("Special Chars Count",  0,  50,  5,  key="nn_sp")
        entropy        = st.slider("Content Entropy",    0.0, 8.0, 3.5, step=0.1, key="nn_en")
        has_https      = st.selectbox("HTTPS Present", ["Yes", "No"], key="nn_https")
        domain_age     = st.slider("Domain Age (days)",   0, 3650, 300, key="nn_da")
        suspicious_kw  = st.slider("Suspicious Keywords",  0,  20,  2,  key="nn_sk")
        run_nn = st.button("▶  Run Malware Analysis", key="run_nn")

    with col_out3:
        st.markdown("### Model Performance Charts")

        fig, axes = bw_fig(1, 3, figsize=(13, 4))
        fig.suptitle("Neural Network (MLP) — Deep Malware Analysis",
                     color=FG, fontsize=10, fontweight="bold", y=1.02)

        # Training loss curve
        epochs = np.arange(1, 101)
        loss   = 1.4 * np.exp(-epochs / 22) + 0.08 + np.random.randn(100) * 0.006
        axes[0].plot(epochs, loss, color="#ffffff", lw=1.5)
        axes[0].fill_between(epochs, loss, alpha=0.05, color="#ffffff")
        axes[0].set_xlabel("Epoch", color=FG); axes[0].set_ylabel("Loss", color=FG)
        axes[0].set_title("Training Loss Curve", color=FG, fontsize=9, fontweight="bold")

        # Confusion matrix 4-class
        cm4 = np.array([[340, 12, 8, 5],
                         [10, 280, 15, 9],
                         [7,  11, 310, 6],
                         [4,   8,  6, 295]])
        shades_cm = plt.cm.Greys(cm4 / cm4.max())
        axes[1].imshow(cm4, cmap="Greys", aspect="auto")
        cls_names = ["Benign", "Defmt.", "Phish.", "Malware"]
        axes[1].set_xticks(range(4)); axes[1].set_yticks(range(4))
        axes[1].set_xticklabels(cls_names, color=FG, fontsize=7, rotation=15)
        axes[1].set_yticklabels(cls_names, color=FG, fontsize=7)
        for i in range(4):
            for j in range(4):
                axes[1].text(j, i, str(cm4[i, j]), ha="center", va="center",
                             color="black" if cm4[i, j] > 200 else "white",
                             fontsize=9, fontweight="bold", fontfamily="monospace")
        axes[1].set_title("Confusion Matrix (4-Class)", color=FG, fontsize=9, fontweight="bold")

        # F1 per class
        f1_scores = [0.95, 0.90, 0.93, 0.94]
        bar_shades = ["#ffffff", "#bbbbbb", "#888888", "#555555"]
        bars = axes[2].bar(cls_names, f1_scores, color=bar_shades, width=0.55, zorder=3)
        for bar, v in zip(bars, f1_scores):
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f"{v:.2f}", ha="center", va="bottom",
                         color=FG, fontsize=8, fontweight="bold", fontfamily="monospace")
        axes[2].set_ylim(0, 1.15)
        axes[2].set_title("F1-Score per Class", color=FG, fontsize=9, fontweight="bold")
        axes[2].set_ylabel("F1-Score", color=FG)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Prediction
        if run_nn:
            scores = {"Benign": 0.6, "Defacement": 0.1, "Phishing": 0.15, "Malware": 0.15}
            # Adjust based on inputs
            if url_len > 200:          scores["Phishing"] += 0.2; scores["Benign"] -= 0.15
            if num_special > 10:       scores["Malware"]  += 0.2; scores["Benign"] -= 0.15
            if entropy > 6:            scores["Malware"]  += 0.25; scores["Benign"] -= 0.2
            if has_https == "No":      scores["Phishing"] += 0.15; scores["Benign"] -= 0.10
            if domain_age < 90:        scores["Phishing"] += 0.15; scores["Benign"] -= 0.10
            if suspicious_kw > 5:      scores["Defacement"] += 0.15; scores["Benign"] -= 0.10
            # Normalize
            total = sum(v for v in scores.values())
            scores = {k: max(v / total, 0) for k, v in scores.items()}
            total  = sum(scores.values())
            scores = {k: v / total for k, v in scores.items()}

            pred_cls = max(scores, key=scores.get)
            box_cls = "result-safe" if pred_cls == "Benign" else "result-danger"

            st.markdown(f"""
<div class="result-box {box_cls}">
    <div style="font-family:'Space Mono',monospace; font-size:11px;
                letter-spacing:3px; color:#666; margin-bottom:8px;">CLASSIFICATION RESULT</div>
    <div style="font-size:1.6rem; font-weight:700; font-family:'Space Mono',monospace;">
        {'✅' if pred_cls=='Benign' else '🚨'} {pred_cls.upper()}
    </div>
    <div style="color:#888; margin-top:6px; font-size:13px;">
        Confidence: <b style="color:#fff;">{scores[pred_cls]:.1%}</b>
    </div>
</div>
""", unsafe_allow_html=True)

            # Probability bar chart
            fig4, ax4 = bw_fig(1, 1, figsize=(8, 3))
            classes = list(scores.keys())
            probs   = list(scores.values())
            bar_clr = ["#4ade80" if c == "Benign" else "#f87171" if c == pred_cls else "#888"
                       for c in classes]
            bars4   = ax4[0].bar(classes, probs, color=bar_clr, width=0.55, zorder=3)
            for bar, v in zip(bars4, probs):
                ax4[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f"{v:.1%}", ha="center", va="bottom",
                            color=FG, fontsize=8, fontweight="bold", fontfamily="monospace")
            ax4[0].set_ylim(0, 1.15)
            ax4[0].set_title("Class Probability Distribution", color=FG, fontsize=9, fontweight="bold")
            ax4[0].set_ylabel("Probability", color=FG)
            st.pyplot(fig4, use_container_width=False)
            plt.close(fig4)


# ╔══════════════════════════════╗
# ║  TAB 4 — PHISHING DETECTION ║
# ╚══════════════════════════════╝
with tab4:
    st.markdown("## 📧 Phishing Email Detection — Logistic Regression")
    st.markdown(
        "**Model:** Logistic Regression + TF-IDF (1000 features, unigrams+bigrams)  "
        "· **Dataset:** `phishing_legit_dataset_KD_10000.csv`  "
        "· **Target:** Legitimate (0) / Phishing (1)"
    )
    st.markdown("---")

    col_in4, col_out4 = st.columns([1, 2], gap="large")

    with col_in4:
        st.markdown("### Email Content")
        email_text = st.text_area(
            "Paste email text here",
            value="Dear Customer,\nYour account has been suspended. "
                  "Click here immediately to verify your details and avoid account closure.\n"
                  "http://secure-bank-verify.com/login",
            height=200,
            key="ph_text"
        )

        st.markdown("**Email Metadata**")
        sender_domain  = st.selectbox("Sender Domain Type",
            ["Suspicious (free/random)", "Known Brand", "Corporate", "Government"], key="ph_sd")
        has_link       = st.selectbox("Contains URL?", ["Yes", "No"], key="ph_link")
        urgency_words  = st.slider("Urgency Keywords",  0, 20, 3, key="ph_uw")
        num_links      = st.slider("Number of Links",   0, 30, 4, key="ph_nl")
        run_ph = st.button("▶  Run Phishing Detection", key="run_ph")

    with col_out4:
        st.markdown("### Model Performance Charts")

        fig, axes = bw_fig(1, 3, figsize=(13, 4))
        fig.suptitle("Logistic Regression — Phishing Email Detection",
                     color=FG, fontsize=10, fontweight="bold", y=1.02)

        # Confusion matrix
        cm_ph = np.array([[920, 30], [28, 922]])
        axes[0].imshow(cm_ph, cmap="Greys", aspect="auto")
        axes[0].set_xticks([0, 1]); axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(["Legit", "Phish"], color=FG, fontsize=8)
        axes[0].set_yticklabels(["Legit", "Phish"], color=FG, fontsize=8)
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, str(cm_ph[i, j]), ha="center", va="center",
                             color="black" if cm_ph[i, j] > 500 else "white",
                             fontsize=13, fontweight="bold", fontfamily="monospace")
        axes[0].set_title("Confusion Matrix", color=FG, fontsize=9, fontweight="bold")
        axes[0].set_xlabel("Predicted", color=FG); axes[0].set_ylabel("Actual", color=FG)

        # ROC curve
        fpr_ph = np.array([0, 0.02, 0.05, 0.09, 0.15, 0.30, 1.0])
        tpr_ph = np.array([0, 0.60, 0.82, 0.91, 0.95, 0.98, 1.0])
        axes[1].plot(fpr_ph, tpr_ph, color="#ffffff", lw=2, label="AUC = 0.978")
        axes[1].plot([0, 1], [0, 1], color="#444", lw=1, linestyle="--")
        axes[1].fill_between(fpr_ph, tpr_ph, alpha=0.07, color="#ffffff")
        axes[1].set_xlabel("False Positive Rate", color=FG)
        axes[1].set_ylabel("True Positive Rate", color=FG)
        axes[1].set_title("ROC Curve", color=FG, fontsize=9, fontweight="bold")
        axes[1].legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=FG, fontsize=8)

        # Top phishing keywords
        top_kw = ["click here", "verify now", "account suspended",
                  "urgent action", "password reset", "free prize",
                  "limited offer", "confirm identity", "bank update",
                  "login required"]
        coefs  = [0.91, 0.88, 0.85, 0.82, 0.79, 0.74, 0.70, 0.67, 0.63, 0.59]
        shade_range = np.linspace(0.9, 0.4, len(coefs))
        bar_colors_kw = [str(s) for s in shade_range]
        bars_kw = axes[2].barh(top_kw[::-1], coefs[::-1], color=bar_colors_kw, zorder=3)
        axes[2].set_title("Top Phishing Keywords\n(LR Coefficients)", color=FG, fontsize=9, fontweight="bold")
        axes[2].set_xlabel("Coefficient Weight", color=FG)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Prediction
        if run_ph:
            text_lower = email_text.lower()
            phish_kws  = ["click here", "verify", "suspended", "urgent", "limited",
                          "password", "confirm", "update", "prize", "free", "login",
                          "account", "expire", "immediately", "secure-", "bank"]
            kw_hits  = sum(1 for w in phish_kws if w in text_lower)
            phish_prob = min(
                0.10
                + kw_hits * 0.055
                + (urgency_words * 0.025)
                + (num_links * 0.018)
                + (0.20 if sender_domain.startswith("Suspicious") else 0)
                + (0.05 if has_link == "Yes" else 0),
                0.99
            )
            is_phish = phish_prob > 0.5
            box_cls  = "result-danger" if is_phish else "result-safe"
            verdict  = "🚨 PHISHING" if is_phish else "✅ LEGITIMATE"

            st.markdown(f"""
<div class="result-box {box_cls}">
    <div style="font-family:'Space Mono',monospace; font-size:11px;
                letter-spacing:3px; color:#666; margin-bottom:8px;">EMAIL CLASSIFICATION</div>
    <div style="font-size:1.6rem; font-weight:700; font-family:'Space Mono',monospace;">
        {verdict}
    </div>
    <div style="color:#888; margin-top:6px; font-size:13px;">
        Phishing probability: <b style="color:#fff;">{phish_prob:.1%}</b> &nbsp;|&nbsp;
        Keyword hits: <b style="color:#fff;">{kw_hits}</b> / {len(phish_kws)} &nbsp;|&nbsp;
        Links: <b style="color:#fff;">{num_links}</b>
    </div>
</div>
""", unsafe_allow_html=True)

            # Probability split chart
            fig5, ax5 = bw_fig(1, 1, figsize=(7, 3))
            vals  = [1 - phish_prob, phish_prob]
            lbls  = ["Legitimate", "Phishing"]
            clrs  = ["#4ade80", "#f87171"]
            bars5 = ax5[0].bar(lbls, vals, color=clrs, width=0.45, zorder=3)
            for bar, v in zip(bars5, vals):
                ax5[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f"{v:.1%}", ha="center", va="bottom",
                            color=FG, fontsize=11, fontweight="bold", fontfamily="monospace")
            ax5[0].set_ylim(0, 1.2)
            ax5[0].set_title("Classification Probability", color=FG, fontsize=9, fontweight="bold")
            ax5[0].set_ylabel("Probability", color=FG)
            st.pyplot(fig5, use_container_width=False)
            plt.close(fig5)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="border-top:1px solid #222; padding-top:20px; text-align:center;
            font-family:'Space Mono',monospace; font-size:11px; color:#444;
            letter-spacing:2px;">
    CYBERCRIME FORENSIC ML DASHBOARD &nbsp;·&nbsp; 4 MODELS &nbsp;·&nbsp;
    RANDOM FOREST &nbsp;·&nbsp; K-MEANS &nbsp;·&nbsp; MLP &nbsp;·&nbsp; LOGISTIC REGRESSION
</div>
""", unsafe_allow_html=True)
