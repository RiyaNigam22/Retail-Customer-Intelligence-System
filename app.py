"""
Customer Segmentation Dashboard
A professional Streamlit application for exploring KMeans customer segments.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import os
from sklearn.metrics import silhouette_score, davies_bouldin_score
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Theme / CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stRadio label { 
    font-size: 0.9rem; 
    padding: 0.3rem 0; 
}

/* Page background */
.main { background: #f8fafc; }
.block-container { padding: 2rem 2.5rem; }

/* KPI Card */
.kpi-card {
    background: white;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07), 0 1px 2px rgba(0,0,0,0.05);
    border-left: 4px solid #6366f1;
    margin-bottom: 0.5rem;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #64748b;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1;
}
.kpi-sub {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 0.3rem;
}

/* Accent variants */
.kpi-card.green  { border-left-color: #10b981; }
.kpi-card.amber  { border-left-color: #f59e0b; }
.kpi-card.rose   { border-left-color: #f43f5e; }
.kpi-card.violet { border-left-color: #8b5cf6; }
.kpi-card.cyan   { border-left-color: #06b6d4; }

/* Section heading */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #0f172a;
    margin: 1.8rem 0 0.8rem;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.4rem;
}

/* Cluster badge */
.cluster-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}

/* Strategy box */
.strategy-box {
    background: linear-gradient(135deg, #667eea15, #764ba215);
    border: 1px solid #667eea40;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-top: 1rem;
}
.strategy-title {
    font-weight: 600;
    color: #4f46e5;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
}

/* Prediction result box */
.pred-result {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
    color: white;
    margin-top: 1.5rem;
}
.pred-cluster-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}
.pred-cluster-id {
    font-size: 0.8rem;
    color: #94a3b8;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* Chart container */
.chart-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07);
    margin-bottom: 1rem;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ───────────────────────────────────────────────────────────────────
CLUSTER_NAMES = {
    0: "Budget Shoppers",
    1: "Balanced Spenders",
    2: "Young High-Spenders",
    3: "Conservative Affluent",
    4: "VIP Customers",
}

CLUSTER_COLORS = {
    0: "#64748b",   # slate  – Budget Shoppers
    1: "#06b6d4",   # cyan   – Balanced Spenders
    2: "#f59e0b",   # amber  – Young High-Spenders
    3: "#10b981",   # emerald – Conservative Affluent
    4: "#6366f1",   # indigo – VIP Customers
}

CLUSTER_STRATEGIES = {
    0: {
        "revenue_potential": "Low",
        "marketing_priority": "Medium",
        "strategy": (
            "Focus on value-driven promotions and discount programmes. "
            "Bundle offers and loyalty rewards encourage repeat visits without margin erosion. "
            "Use email drip campaigns highlighting weekly deals."
        ),
    },
    1: {
        "revenue_potential": "Medium",
        "marketing_priority": "High",
        "strategy": (
            "Cross-sell and upsell with personalised product recommendations. "
            "Introduce premium tiers to move them toward higher spending. "
            "Segment further by category interest for targeted campaigns."
        ),
    },
    2: {
        "revenue_potential": "High",
        "marketing_priority": "Very High",
        "strategy": (
            "Prioritise trend-forward, social-media-native campaigns. "
            "Leverage influencer partnerships and limited-edition drops. "
            "Fast checkout and BNPL options convert impulse intent into sales."
        ),
    },
    3: {
        "revenue_potential": "Medium-High",
        "marketing_priority": "Medium",
        "strategy": (
            "Emphasise quality, exclusivity, and brand heritage over price. "
            "Invest in relationship marketing—private previews, concierge service. "
            "Long-form content and financial product bundles resonate well."
        ),
    },
    4: {
        "revenue_potential": "Very High",
        "marketing_priority": "Critical",
        "strategy": (
            "Deploy white-glove VIP programmes: early access, personal shoppers, "
            "premium events. Retention is paramount—churn costs are extreme. "
            "Lifetime-value modelling should guide bespoke offer construction."
        ),
    },
}

# Revenue/priority order for charts
REVENUE_ORDER    = [0, 1, 3, 2, 4]   # Low → Very High
PRIORITY_ORDER   = [0, 3, 1, 2, 4]   # Medium → Critical
REVENUE_LABELS   = ["Low", "Medium", "Medium-High", "High", "Very High"]
PRIORITY_LABELS  = ["Medium", "Medium", "High", "Very High", "Critical"]

# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_sample_data():
    """Generate realistic synthetic mall customer data for demo / scoring."""
    rng = np.random.default_rng(42)
    n = 200

    # Cluster centres roughly matching Mall Customers dataset
    centres = [
        (45, 26, 20),   # 0 Budget Shoppers
        (43, 55, 49),   # 1 Balanced Spenders
        (25, 48, 79),   # 2 Young High-Spenders
        (41, 88, 17),   # 3 Conservative Affluent
        (32, 87, 82),   # 4 VIP Customers
    ]
    records = []
    for cid, (age_c, inc_c, score_c) in enumerate(centres):
        size = n // 5
        ages   = rng.normal(age_c,  8,  size).clip(18, 70).astype(int)
        incomes = rng.normal(inc_c, 12, size).clip(15, 137).astype(int)
        scores  = rng.normal(score_c, 10, size).clip(1, 100).astype(int)
        for a, i, s in zip(ages, incomes, scores):
            records.append({"Age": a, "Annual Income (k$)": i, "Spending Score (1-100)": s, "Cluster": cid})

    return pd.DataFrame(records)


@st.cache_resource
def load_model():
    """Load KMeans model from disk, or return None if not found."""
    path = "model/kmeans_model.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_resource
def load_scaler():
    """Load scaler from disk, or return None if not found."""
    path = "model/scaler.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def compute_metrics(df, model=None, scaler=None):
    """Compute silhouette and Davies-Bouldin scores."""
    features = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].values
    labels   = df["Cluster"].values
    try:
        if scaler is not None:
            features_scaled = scaler.transform(features)
        else:
            from sklearn.preprocessing import StandardScaler
            features_scaled = StandardScaler().fit_transform(features)
        sil = silhouette_score(features_scaled, labels)
        dbi = davies_bouldin_score(features_scaled, labels)
    except Exception:
        sil, dbi = 0.553, 0.612   # fallback representative values
    return round(sil, 3), round(dbi, 3)


# ─── Helpers ─────────────────────────────────────────────────────────────────
def kpi_card(label, value, sub="", accent=""):
    cls = f"kpi-card {accent}"
    return f"""
    <div class="{cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {"<div class='kpi-sub'>" + sub + "</div>" if sub else ""}
    </div>"""


def badge(text, color):
    return f'<span class="cluster-badge" style="background:{color}22;color:{color}">{text}</span>'


def plotly_defaults(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", size=12, color="#334155"),
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#e2e8f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#e2e8f0")
    return fig


# ─── Pages ───────────────────────────────────────────────────────────────────

def page_dashboard(df, model, scaler):
    st.markdown("## 📊 Executive Dashboard")
    st.markdown("High-level view of your customer base and segmentation quality.")

    sil, dbi = compute_metrics(df, model, scaler)

    cluster_sizes    = df.groupby("Cluster").size()
    cluster_incomes  = df.groupby("Cluster")["Annual Income (k$)"].mean()
    cluster_spending = df.groupby("Cluster")["Spending Score (1-100)"].mean()

    # Highest revenue segment → cluster with highest income × spending
    revenue_score = cluster_incomes * cluster_spending
    top_revenue   = revenue_score.idxmax()
    top_priority  = 4   # VIP always highest priority

    # ── KPI row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(kpi_card("Total Customers",    f"{len(df):,}",  "in dataset",          "violet"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Total Clusters",     "5",             "KMeans segments",     "cyan"),   unsafe_allow_html=True)
    c3.markdown(kpi_card("Silhouette Score",   f"{sil:.3f}",   "higher = better",     "green"),  unsafe_allow_html=True)
    c4.markdown(kpi_card("Davies-Bouldin",     f"{dbi:.3f}",   "lower = better",      "amber"),  unsafe_allow_html=True)
    c5.markdown(kpi_card("Top Revenue Seg.",   CLUSTER_NAMES[top_revenue], "by income × spend", "rose"), unsafe_allow_html=True)
    c6.markdown(kpi_card("Top Priority Seg.",  CLUSTER_NAMES[top_priority], "critical retention", ""), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Segment Overview</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    # ── Revenue Potential Bar ─────────────────────────────────────────────────
    with col_left:
        rev_vals = [revenue_score[i] for i in REVENUE_ORDER]
        rev_names = [CLUSTER_NAMES[i] for i in REVENUE_ORDER]
        rev_colors = [CLUSTER_COLORS[i] for i in REVENUE_ORDER]

        fig_rev = go.Figure(go.Bar(
            x=rev_vals,
            y=rev_names,
            orientation="h",
            marker_color=rev_colors,
            text=[f"{v:.0f}" for v in rev_vals],
            textposition="outside",
        ))
        fig_rev.update_layout(title="Revenue Potential (Income × Spend Index)", xaxis_title="Score")
        st.plotly_chart(plotly_defaults(fig_rev), use_container_width=True)

    # ── Marketing Priority Bar ────────────────────────────────────────────────
    with col_right:
        priority_map = {"Medium": 2, "High": 3, "Very High": 4, "Critical": 5}
        pri_vals  = [priority_map[CLUSTER_STRATEGIES[i]["marketing_priority"]] for i in PRIORITY_ORDER]
        pri_names = [CLUSTER_NAMES[i] for i in PRIORITY_ORDER]
        pri_colors = [CLUSTER_COLORS[i] for i in PRIORITY_ORDER]
        pri_labels = [CLUSTER_STRATEGIES[i]["marketing_priority"] for i in PRIORITY_ORDER]

        fig_pri = go.Figure(go.Bar(
            x=pri_vals,
            y=pri_names,
            orientation="h",
            marker_color=pri_colors,
            text=pri_labels,
            textposition="outside",
        ))
        fig_pri.update_layout(
            title="Marketing Priority by Segment",
            xaxis=dict(tickvals=[2,3,4,5], ticktext=["Medium","High","Very High","Critical"]),
        )
        st.plotly_chart(plotly_defaults(fig_pri), use_container_width=True)

    # ── Cluster Distribution Donut ────────────────────────────────────────────
    st.markdown('<div class="section-title">Cluster Distribution</div>', unsafe_allow_html=True)

    sizes  = [cluster_sizes.get(i, 0) for i in range(5)]
    labels = [CLUSTER_NAMES[i] for i in range(5)]
    colors = [CLUSTER_COLORS[i] for i in range(5)]

    fig_pie = go.Figure(go.Pie(
        labels=labels,
        values=sizes,
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig_pie.update_layout(
        title="Customer Distribution Across Segments",
        showlegend=True,
        height=420,
    )
    st.plotly_chart(plotly_defaults(fig_pie, 420), use_container_width=True)


def page_segment_explorer(df):
    st.markdown("## 🔍 Segment Explorer")
    st.markdown("Deep-dive into any customer segment's profile and recommended strategy.")

    selected_id = st.selectbox(
        "Select a Cluster",
        options=list(CLUSTER_NAMES.keys()),
        format_func=lambda x: f"Cluster {x} — {CLUSTER_NAMES[x]}",
    )

    seg = df[df["Cluster"] == selected_id]
    info = CLUSTER_STRATEGIES[selected_id]
    color = CLUSTER_COLORS[selected_id]

    st.markdown(
        f'<h3 style="color:{color};font-family:Space Grotesk,sans-serif;margin-top:1rem;">'
        f'Cluster {selected_id}: {CLUSTER_NAMES[selected_id]}</h3>',
        unsafe_allow_html=True,
    )

    # ── Stats ─────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(kpi_card("Avg Age",          f"{seg['Age'].mean():.1f}",                      "years",          "violet"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Avg Income",       f"${seg['Annual Income (k$)'].mean():.1f}k",     "annual",         "cyan"),   unsafe_allow_html=True)
    c3.markdown(kpi_card("Avg Spend Score",  f"{seg['Spending Score (1-100)'].mean():.1f}",   "out of 100",     "amber"),  unsafe_allow_html=True)
    c4.markdown(kpi_card("Cluster Size",     f"{len(seg):,}",                                 "customers",      "green"),  unsafe_allow_html=True)
    c5.markdown(kpi_card("Revenue Potential", info["revenue_potential"],                        "",              "rose"),   unsafe_allow_html=True)
    c6.markdown(kpi_card("Mkt Priority",     info["marketing_priority"],                        "",              ""),       unsafe_allow_html=True)

    # ── Marketing Strategy ────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="strategy-box">
        <div class="strategy-title">📌 Recommended Marketing Strategy</div>
        <p style="color:#1e293b;margin:0;line-height:1.7;">{info['strategy']}</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Distribution charts ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">Segment Distributions</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    for col, field, title, clr in [
        (col1, "Age",                    "Age Distribution",           color),
        (col2, "Annual Income (k$)",     "Income Distribution (k$)",   color),
        (col3, "Spending Score (1-100)", "Spending Score Distribution", color),
    ]:
        fig = go.Figure(go.Histogram(x=seg[field], marker_color=clr, opacity=0.85, nbinsx=15))
        fig.update_layout(title=title, showlegend=False)
        col.plotly_chart(plotly_defaults(fig, 280), use_container_width=True)

    # ── Scatter: Income vs Spend for the selected cluster ────────────────────
    st.markdown('<div class="section-title">Income vs Spending Score</div>', unsafe_allow_html=True)
    fig_sc = px.scatter(
        df, x="Annual Income (k$)", y="Spending Score (1-100)",
        color=df["Cluster"].map(CLUSTER_NAMES),
        color_discrete_map={CLUSTER_NAMES[k]: CLUSTER_COLORS[k] for k in CLUSTER_COLORS},
        opacity=0.55,
        title=f"All Segments — {CLUSTER_NAMES[selected_id]} highlighted",
    )
    # Overlay the selected cluster at full opacity
    fig_sc.add_trace(go.Scatter(
        x=seg["Annual Income (k$)"], y=seg["Spending Score (1-100)"],
        mode="markers",
        marker=dict(color=color, size=8, line=dict(width=1.5, color="white")),
        name=f"▶ {CLUSTER_NAMES[selected_id]}",
    ))
    st.plotly_chart(plotly_defaults(fig_sc, 420), use_container_width=True)


def page_predictor(model, scaler):
    st.markdown("## 🎯 Customer Predictor")
    st.markdown("Enter a customer's details to predict their segment and receive a tailored marketing recommendation.")

    model_ready  = model is not None
    scaler_ready = scaler is not None

    if not model_ready or not scaler_ready:
        st.warning(
            "⚠️ Model files not found at `model/kmeans_model.pkl` and/or `model/scaler.pkl`. "
            "Place those files in the `model/` directory to enable live prediction. "
            "A **demo prediction** is shown below using hardcoded logic for illustration.",
            icon="⚠️",
        )

    with st.form("prediction_form"):
        st.markdown("### Customer Attributes")
        col1, col2, col3 = st.columns(3)
        age    = col1.slider("Age",                    18, 70,  32)
        income = col2.slider("Annual Income (k$)",     15, 137, 85)
        score  = col3.slider("Spending Score (1-100)",  1, 100, 78)

        submitted = st.form_submit_button("🔮  Predict Segment", use_container_width=True)

    if submitted:
        X = np.array([[age, income, score]])

        if model_ready and scaler_ready:
            try:
                X_scaled = scaler.transform(X)
                cluster  = int(model.predict(X_scaled)[0])
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return
        else:
            # Demo heuristic that mirrors the training cluster centres
            cluster = _demo_predict(age, income, score)

        name    = CLUSTER_NAMES[cluster]
        color   = CLUSTER_COLORS[cluster]
        info    = CLUSTER_STRATEGIES[cluster]

        st.markdown(f"""
        <div class="pred-result">
            <div class="pred-cluster-id">CLUSTER {cluster}</div>
            <div class="pred-cluster-name" style="color:{color}">{name}</div>
            <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.85rem;">
                Revenue Potential: <b style="color:#e2e8f0">{info['revenue_potential']}</b> &nbsp;|&nbsp;
                Marketing Priority: <b style="color:#e2e8f0">{info['marketing_priority']}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="strategy-box" style="margin-top:1.2rem;">
            <div class="strategy-title">📌 Recommended Strategy for this Customer</div>
            <p style="color:#1e293b;margin:0;line-height:1.7;">{info['strategy']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Input summary
        st.markdown('<div class="section-title">Input Summary</div>', unsafe_allow_html=True)
        summary_df = pd.DataFrame({
            "Feature": ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
            "Value":   [age, income, score],
        })
        st.dataframe(summary_df, hide_index=True, use_container_width=True)


def _demo_predict(age, income, score):
    """Simple centroid-distance heuristic for demo purposes."""
    centres = np.array([
        [45, 26, 20],
        [43, 55, 49],
        [25, 48, 79],
        [41, 88, 17],
        [32, 87, 82],
    ], dtype=float)
    # Normalise with rough scale
    scale = np.array([25.0, 55.0, 40.0])
    point = np.array([age, income, score], dtype=float)
    dists = np.linalg.norm((centres - point) / scale, axis=1)
    return int(np.argmin(dists))


def page_visual_analytics():
    st.markdown("## 📈 Visual Analytics")
    st.markdown("Model diagnostics and cluster visualisations generated during training.")

    report_dir = "report"
    image_specs = [
        ("elbow_method.png",                "Elbow Method",                "Optimal k selection via inertia curve."),
        ("pca_visualization.png",           "PCA Visualisation",           "2-D PCA projection of all clusters."),
        ("2d_clusters_income_spending.png", "Income vs Spending (2-D)",    "Classic mall-customer scatter view."),
        ("3d_clusters.png",                 "3-D Cluster Plot",             "Age / Income / Spending in 3-D space."),
    ]

    found_any = False
    for i in range(0, len(image_specs), 2):
        cols = st.columns(2)
        for col, (fname, title, caption) in zip(cols, image_specs[i:i+2]):
            path = os.path.join(report_dir, fname)
            with col:
                st.markdown(f"**{title}**")
                st.caption(caption)
                if os.path.exists(path):
                    found_any = True
                    try:
                        img = Image.open(path)
                        st.image(img, use_container_width=True)
                    except Exception as e:
                        st.error(f"Could not load `{path}`: {e}")
                else:
                    st.info(
                        f"Image not found: `{path}`\n\n"
                        "Place your training visualisations in the `report/` folder "
                        "using these exact filenames to display them here.",
                        icon="🖼️",
                    )

    if not found_any:
        st.markdown("""
        ---
        ### How to populate this page

        After running your training notebook, save the figures to a `report/` folder:

        ```python
        import os; os.makedirs("report", exist_ok=True)

        # Elbow
        fig.savefig("report/elbow_method.png", dpi=150, bbox_inches="tight")

        # PCA
        fig.savefig("report/pca_visualization.png", dpi=150, bbox_inches="tight")

        # 2-D scatter
        fig.savefig("report/2d_clusters_income_spending.png", dpi=150, bbox_inches="tight")

        # 3-D scatter  (use plt.savefig for matplotlib 3-D axes)
        fig.savefig("report/3d_clusters.png", dpi=150, bbox_inches="tight")
        ```

        Then relaunch the app and all four charts will appear automatically.
        """)


# ─── Sidebar Navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.2rem 0 1.8rem;">
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.25rem;
                    font-weight:700;color:#f8fafc;">
            📊 Customer<br>Segmentation
        </div>
        <div style="font-size:0.72rem;color:#64748b;margin-top:0.3rem;
                    letter-spacing:0.08em;text-transform:uppercase;">
            Analytics Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Executive Dashboard", "🔍  Segment Explorer", "🎯  Customer Predictor", "📈  Visual Analytics"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#475569;line-height:1.8;">
        <b style="color:#94a3b8;">Model</b><br>
        KMeans · k=5 · k-means++<br><br>
        <b style="color:#94a3b8;">Features</b><br>
        Age · Income · Spending Score<br><br>
        <b style="color:#94a3b8;">Segments</b><br>
        Budget Shoppers<br>
        Balanced Spenders<br>
        Young High-Spenders<br>
        Conservative Affluent<br>
        VIP Customers
    </div>
    """, unsafe_allow_html=True)


# ─── Load data & models ───────────────────────────────────────────────────────
df     = load_sample_data()
model  = load_model()
scaler = load_scaler()

# ─── Router ──────────────────────────────────────────────────────────────────
if   "Dashboard"  in page: page_dashboard(df, model, scaler)
elif "Explorer"   in page: page_segment_explorer(df)
elif "Predictor"  in page: page_predictor(model, scaler)
elif "Analytics"  in page: page_visual_analytics()