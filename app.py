"""
Customer Segmentation Dashboard
A professional Streamlit application for exploring KMeans customer segments.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.9rem;
    padding: 0.3rem 0;
}

.main { background: #f8fafc; }
.block-container { padding: 2rem 2.5rem; }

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

.kpi-card.green  { border-left-color: #10b981; }
.kpi-card.amber  { border-left-color: #f59e0b; }
.kpi-card.rose   { border-left-color: #f43f5e; }
.kpi-card.violet { border-left-color: #8b5cf6; }
.kpi-card.cyan   { border-left-color: #06b6d4; }

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: #0f172a;
    margin: 1.8rem 0 0.8rem;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.4rem;
}

.cluster-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}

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

.chart-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07);
    margin-bottom: 1rem;
}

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
    0: "#64748b",
    1: "#06b6d4",
    2: "#f59e0b",
    3: "#10b981",
    4: "#6366f1",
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

# ── Accurate cluster stats from training output (image provided) ──────────────
# Cluster | Age_Mean | Age_Std | Income_Mean | Income_Std | Spending_Mean | Spending_Std | Count
CLUSTER_STATS = {
    0: {"age_mean": 55.3, "age_std": 8.6,  "income_mean": 47.6, "income_std": 13.4, "spend_mean": 41.7, "spend_std": 15.7, "count": 58},
    1: {"age_mean": 32.9, "age_std": 3.9,  "income_mean": 86.1, "income_std": 16.3, "spend_mean": 81.5, "spend_std": 10.0, "count": 40},
    2: {"age_mean": 25.8, "age_std": 5.4,  "income_mean": 26.1, "income_std": 8.6,  "spend_mean": 74.8, "spend_std": 15.1, "count": 26},
    3: {"age_mean": 26.7, "age_std": 7.1,  "income_mean": 54.3, "income_std": 16.2, "spend_mean": 40.9, "spend_std": 16.3, "count": 45},
    4: {"age_mean": 44.4, "age_std": 8.2,  "income_mean": 89.8, "income_std": 16.8, "spend_mean": 18.5, "spend_std": 10.2, "count": 31},
}

# Marketing Priority numeric mapping (from image: 1=3260, 0=2418.6, 2=1944.8, 3=1840.5, 4=573.5)
REVENUE_ORDER   = [2, 1, 3, 0, 4]   # ascending revenue potential
PRIORITY_ORDER  = [4, 3, 2, 0, 1]   # ascending marketing priority

TOTAL_CUSTOMERS = sum(s["count"] for s in CLUSTER_STATS.values())  # 200
SILHOUETTE      = 0.408
DAVIES_BOULDIN  = 0.889


# ─── Data Generation aligned with real cluster stats ─────────────────────────
@st.cache_data
def load_sample_data():
    rng = np.random.default_rng(42)
    records = []
    for cid, s in CLUSTER_STATS.items():
        ages    = rng.normal(s["age_mean"],    s["age_std"],    s["count"]).clip(18, 70).astype(int)
        incomes = rng.normal(s["income_mean"], s["income_std"], s["count"]).clip(15, 137).astype(int)
        scores  = rng.normal(s["spend_mean"],  s["spend_std"],  s["count"]).clip(1, 100).astype(int)
        for a, i, sc in zip(ages, incomes, scores):
            records.append({"Age": a, "Annual Income (k$)": i, "Spending Score (1-100)": sc, "Cluster": cid})
    return pd.DataFrame(records)


@st.cache_resource
def load_model():
    path = "model/kmeans_model.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_resource
def load_scaler():
    path = "model/scaler.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


# ─── Shared Helpers ──────────────────────────────────────────────────────────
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


def navigate_to(page_key: str):
    st.session_state["page"] = page_key


# ─── Pages ───────────────────────────────────────────────────────────────────

def page_dashboard():
    st.markdown("## 📊 Executive Dashboard")
    st.markdown("High-level view of your customer base and segmentation quality.")

    # Revenue potential = income_mean × spend_mean
    revenue_score = {cid: CLUSTER_STATS[cid]["income_mean"] * CLUSTER_STATS[cid]["spend_mean"]
                     for cid in CLUSTER_STATS}
    top_revenue = max(revenue_score, key=revenue_score.get)   # Cluster 1 (Balanced Spenders) = 86.1*81.5
    top_priority = 1  # Cluster 1 has highest Marketing Priority value (3260)

    # ── KPI Row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(kpi_card("Total Customers",   f"{TOTAL_CUSTOMERS:,}",          "in dataset",           "violet"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Total Clusters",    "5",                              "KMeans · k-means++",   "cyan"),   unsafe_allow_html=True)
    c3.markdown(kpi_card("Silhouette Score",  f"{SILHOUETTE:.3f}",             "higher = better",      "green"),  unsafe_allow_html=True)
    c4.markdown(kpi_card("Davies-Bouldin",    f"{DAVIES_BOULDIN:.3f}",         "lower = better",       "amber"),  unsafe_allow_html=True)
    c5.markdown(kpi_card("Top Revenue Seg.",  CLUSTER_NAMES[top_revenue],       "by income × spend",    "rose"),   unsafe_allow_html=True)
    c6.markdown(kpi_card("Top Priority Seg.", CLUSTER_NAMES[top_priority],      "critical retention",   ""),       unsafe_allow_html=True)

    # ── Quick-Navigate Buttons ────────────────────────────────────────────────
    st.markdown('<div class="section-title">Quick Actions</div>', unsafe_allow_html=True)
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button("🔍 Explore Segments", use_container_width=True):
            navigate_to("🔍  Segment Explorer")
            st.rerun()
    with qa2:
        if st.button("🎯 Predict a Customer", use_container_width=True):
            navigate_to("🎯  Customer Predictor")
            st.rerun()
    with qa3:
        if st.button("📈 View Analytics", use_container_width=True):
            navigate_to("📈  Visual Analytics")
            st.rerun()

    st.markdown('<div class="section-title">Segment Overview</div>', unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    # ── Revenue Potential Bar ─────────────────────────────────────────────────
    with col_left:
        rev_vals   = [revenue_score[i] for i in REVENUE_ORDER]
        rev_names  = [CLUSTER_NAMES[i] for i in REVENUE_ORDER]
        rev_colors = [CLUSTER_COLORS[i] for i in REVENUE_ORDER]
        fig_rev = go.Figure(go.Bar(
            x=rev_vals, y=rev_names, orientation="h",
            marker_color=rev_colors,
            text=[f"{v:.0f}" for v in rev_vals],
            textposition="outside",
        ))
        fig_rev.update_layout(title="Revenue Potential (Income × Spend Index)", xaxis_title="Score")
        st.plotly_chart(plotly_defaults(fig_rev), use_container_width=True)

    # ── Marketing Priority Bar (values from training output image) ────────────
    with col_right:
        # Actual marketing priority scores from cluster analysis output
        priority_scores = {1: 3260.0, 0: 2418.6, 2: 1944.8, 3: 1840.5, 4: 573.5}
        pri_order  = [4, 3, 2, 0, 1]   # ascending
        pri_vals   = [priority_scores[i] for i in pri_order]
        pri_names  = [CLUSTER_NAMES[i]   for i in pri_order]
        pri_colors = [CLUSTER_COLORS[i]  for i in pri_order]
        pri_labels = [CLUSTER_STRATEGIES[i]["marketing_priority"] for i in pri_order]

        fig_pri = go.Figure(go.Bar(
            x=pri_vals, y=pri_names, orientation="h",
            marker_color=pri_colors,
            text=pri_labels,
            textposition="outside",
        ))
        fig_pri.update_layout(
            title="Marketing Priority Score by Segment",
            xaxis_title="Priority Score",
        )
        st.plotly_chart(plotly_defaults(fig_pri), use_container_width=True)

    # ── Cluster Distribution Donut + Bubble Chart ─────────────────────────────
    st.markdown('<div class="section-title">Cluster Distribution & Bubble Analysis</div>', unsafe_allow_html=True)
    col_donut, col_bubble = st.columns(2)

    with col_donut:
        sizes  = [CLUSTER_STATS[i]["count"] for i in range(5)]
        labels = [CLUSTER_NAMES[i]          for i in range(5)]
        colors = [CLUSTER_COLORS[i]         for i in range(5)]
        fig_pie = go.Figure(go.Pie(
            labels=labels, values=sizes, hole=0.55,
            marker=dict(colors=colors),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_pie.update_layout(title="Customer Distribution Across Segments", showlegend=True, height=420)
        st.plotly_chart(plotly_defaults(fig_pie, 420), use_container_width=True)

    with col_bubble:
        bubble_data = pd.DataFrame([{
            "Cluster":      cid,
            "Name":         CLUSTER_NAMES[cid],
            "Avg Income":   CLUSTER_STATS[cid]["income_mean"],
            "Avg Spending": CLUSTER_STATS[cid]["spend_mean"],
            "Size":         CLUSTER_STATS[cid]["count"],
            "Color":        CLUSTER_COLORS[cid],
        } for cid in range(5)])

        fig_bubble = go.Figure()
        for _, row in bubble_data.iterrows():
            fig_bubble.add_trace(go.Scatter(
                x=[row["Avg Income"]], y=[row["Avg Spending"]],
                mode="markers+text",
                marker=dict(size=row["Size"] * 0.9, color=row["Color"],
                            opacity=0.75, line=dict(width=2, color="white")),
                text=[row["Name"]], textposition="top center",
                name=row["Name"],
                hovertemplate=(
                    f"<b>{row['Name']}</b><br>"
                    f"Avg Income: ${row['Avg Income']:.1f}k<br>"
                    f"Avg Spending: {row['Avg Spending']:.1f}<br>"
                    f"Customers: {int(row['Size'])}<extra></extra>"
                ),
            ))
        fig_bubble.update_layout(
            title="Income vs Spending (bubble size = cluster size)",
            xaxis_title="Average Annual Income (k$)",
            yaxis_title="Average Spending Score",
            showlegend=False, height=420,
        )
        st.plotly_chart(plotly_defaults(fig_bubble, 420), use_container_width=True)


def page_segment_explorer(df):
    st.markdown("## 🔍 Segment Explorer")
    st.markdown("Deep-dive into any customer segment's profile and recommended strategy.")

    # Support pre-selection from Predictor page
    preselect = st.session_state.pop("explorer_preselect", 0)

    selected_id = st.selectbox(
        "Select a Cluster",
        options=list(CLUSTER_NAMES.keys()),
        format_func=lambda x: f"Cluster {x} — {CLUSTER_NAMES[x]}",
        index=preselect,
        key="explorer_cluster_select",
    )

    seg   = df[df["Cluster"] == selected_id]
    info  = CLUSTER_STRATEGIES[selected_id]
    stats = CLUSTER_STATS[selected_id]
    color = CLUSTER_COLORS[selected_id]

    st.markdown(
        f'<h3 style="color:{color};font-family:Space Grotesk,sans-serif;margin-top:1rem;">'
        f'Cluster {selected_id}: {CLUSTER_NAMES[selected_id]}</h3>',
        unsafe_allow_html=True,
    )

    # ── Stats (use authoritative values from training output) ─────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(kpi_card("Avg Age",           f"{stats['age_mean']:.1f}",         "years",      "violet"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Avg Income",        f"${stats['income_mean']:.1f}k",    "annual",     "cyan"),   unsafe_allow_html=True)
    c3.markdown(kpi_card("Avg Spend Score",   f"{stats['spend_mean']:.1f}",       "out of 100", "amber"),  unsafe_allow_html=True)
    c4.markdown(kpi_card("Cluster Size",      f"{stats['count']:,}",              "customers",  "green"),  unsafe_allow_html=True)
    c5.markdown(kpi_card("Revenue Potential", info["revenue_potential"],           "",           "rose"),   unsafe_allow_html=True)
    c6.markdown(kpi_card("Mkt Priority",      info["marketing_priority"],          "",           ""),       unsafe_allow_html=True)

    # ── Strategy ──────────────────────────────────────────────────────────────
    with st.expander("📌 View Recommended Marketing Strategy", expanded=True):
        st.markdown(f"""
        <div class="strategy-box">
            <div class="strategy-title">📌 Recommended Marketing Strategy</div>
            <p style="color:#1e293b;margin:0;line-height:1.7;">{info['strategy']}</p>
        </div>
        """, unsafe_allow_html=True)

    # ── All Clusters Comparison Table ─────────────────────────────────────────
    with st.expander("📊 Compare All Clusters", expanded=False):
        comparison_rows = [{
            "Cluster":           f"{cid} — {CLUSTER_NAMES[cid]}",
            "Size":              CLUSTER_STATS[cid]["count"],
            "Avg Age":           CLUSTER_STATS[cid]["age_mean"],
            "Avg Income (k$)":   CLUSTER_STATS[cid]["income_mean"],
            "Avg Spend Score":   CLUSTER_STATS[cid]["spend_mean"],
            "Revenue Potential": CLUSTER_STRATEGIES[cid]["revenue_potential"],
            "Mkt Priority":      CLUSTER_STRATEGIES[cid]["marketing_priority"],
        } for cid in range(5)]
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, use_container_width=True)

    # ── Distribution Charts ────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Segment Distributions</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    for col, field, title in [
        (col1, "Age",                    "Age Distribution"),
        (col2, "Annual Income (k$)",     "Income Distribution (k$)"),
        (col3, "Spending Score (1-100)", "Spending Score Distribution"),
    ]:
        fig = go.Figure(go.Histogram(x=seg[field], marker_color=color, opacity=0.85, nbinsx=15))
        fig.update_layout(title=title, showlegend=False)
        col.plotly_chart(plotly_defaults(fig, 280), use_container_width=True)

    # ── Scatter: All clusters, selected highlighted ───────────────────────────
    st.markdown('<div class="section-title">Income vs Spending Score</div>', unsafe_allow_html=True)
    fig_sc = px.scatter(
        df, x="Annual Income (k$)", y="Spending Score (1-100)",
        color=df["Cluster"].map(CLUSTER_NAMES),
        color_discrete_map={CLUSTER_NAMES[k]: CLUSTER_COLORS[k] for k in CLUSTER_COLORS},
        opacity=0.45,
        title=f"All Segments — {CLUSTER_NAMES[selected_id]} highlighted",
    )
    fig_sc.add_trace(go.Scatter(
        x=seg["Annual Income (k$)"], y=seg["Spending Score (1-100)"],
        mode="markers",
        marker=dict(color=color, size=9, line=dict(width=1.5, color="white")),
        name=f"▶ {CLUSTER_NAMES[selected_id]}",
    ))
    st.plotly_chart(plotly_defaults(fig_sc, 420), use_container_width=True)

    st.markdown("---")
    if st.button("🎯 Predict a customer into this segment →"):
        navigate_to("🎯  Customer Predictor")
        st.rerun()


# ── Prediction helpers ────────────────────────────────────────────────────────
def _demo_predict(age, income, score):
    """Centroid-distance fallback when model files are absent."""
    centres = np.array([
        [CLUSTER_STATS[i]["age_mean"], CLUSTER_STATS[i]["income_mean"], CLUSTER_STATS[i]["spend_mean"]]
        for i in range(5)
    ], dtype=float)
    # Use std devs for normalisation so distance is meaningful
    scale = np.array([
        np.mean([CLUSTER_STATS[i]["age_std"]    for i in range(5)]),
        np.mean([CLUSTER_STATS[i]["income_std"] for i in range(5)]),
        np.mean([CLUSTER_STATS[i]["spend_std"]  for i in range(5)]),
    ])
    point = np.array([age, income, score], dtype=float)
    dists = np.linalg.norm((centres - point) / scale, axis=1)
    return int(np.argmin(dists))


def _confidence_message(cluster_id: int) -> str:
    msgs = {
        0: "Older age with moderate income and low spending closely matches the Budget Shopper profile.",
        1: "High income paired with a very high spending score is the hallmark of our Balanced Spenders.",
        2: "Young age combined with low income but high spending is a strong signal for Young High-Spenders.",
        3: "Younger profile with moderate income and low spending aligns with Conservative Affluent customers.",
        4: "High income with notably low spending identifies a classic VIP Customer with untapped potential.",
    }
    return msgs.get(cluster_id, "Profile matched to the nearest cluster centroid.")


def page_predictor(model, scaler):
    st.markdown("## 🎯 Customer Predictor")
    st.markdown("Enter a customer's details to predict their segment and receive a tailored marketing recommendation.")

    model_ready  = model is not None
    scaler_ready = scaler is not None

    if not model_ready or not scaler_ready:
        st.warning(
            "⚠️ Model files not found at `model/kmeans_model.pkl` and/or `model/scaler.pkl`. "
            "A **demo prediction** is shown using centroid-distance heuristics aligned with real training stats.",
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
                source   = "live model"
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return
        else:
            cluster = _demo_predict(age, income, score)
            source  = "demo heuristic"

        name  = CLUSTER_NAMES[cluster]
        color = CLUSTER_COLORS[cluster]
        info  = CLUSTER_STRATEGIES[cluster]
        stats = CLUSTER_STATS[cluster]

        st.markdown(f"""
        <div class="pred-result">
            <div class="pred-cluster-id">CLUSTER {cluster} · {source.upper()}</div>
            <div class="pred-cluster-name" style="color:{color}">{name}</div>
            <div style="margin-top:0.5rem;color:#94a3b8;font-size:0.85rem;">
                Revenue Potential: <b style="color:#e2e8f0">{info['revenue_potential']}</b>
                &nbsp;|&nbsp;
                Marketing Priority: <b style="color:#e2e8f0">{info['marketing_priority']}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.info(f"💡 {_confidence_message(cluster)}", icon="💡")

        st.markdown(f"""
        <div class="strategy-box" style="margin-top:1.2rem;">
            <div class="strategy-title">📌 Recommended Strategy for this Customer</div>
            <p style="color:#1e293b;margin:0;line-height:1.7;">{info['strategy']}</p>
        </div>
        """, unsafe_allow_html=True)

        # ── Segment benchmark comparison ──────────────────────────────────────
        st.markdown('<div class="section-title">Your Customer vs Segment Benchmark</div>', unsafe_allow_html=True)
        bench_df = pd.DataFrame({
            "Feature": ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
            "Your Customer": [age, income, score],
            f"Cluster Avg ({name})": [
                round(stats["age_mean"], 1),
                round(stats["income_mean"], 1),
                round(stats["spend_mean"], 1),
            ],
        })
        st.dataframe(bench_df, hide_index=True, use_container_width=True)

        # ── Radar chart: input vs segment centroid ────────────────────────────
        categories = ["Age (norm)", "Income (norm)", "Spending (norm)"]
        max_vals   = [70, 137, 100]
        input_norm = [age / max_vals[0], income / max_vals[1], score / max_vals[2]]
        bench_norm = [stats["age_mean"] / max_vals[0],
                      stats["income_mean"] / max_vals[1],
                      stats["spend_mean"]  / max_vals[2]]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=input_norm + [input_norm[0]], theta=categories + [categories[0]],
            fill="toself", name="Your Customer",
            line_color="#6366f1", fillcolor="rgba(99,102,241,0.2)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=bench_norm + [bench_norm[0]], theta=categories + [categories[0]],
            fill="toself", name=f"{name} Avg",
            line_color=color, fillcolor=f"{color}33",
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Customer Profile vs Segment Centroid",
            height=350,
            paper_bgcolor="white",
            font=dict(family="Inter", size=12),
            margin=dict(l=40, r=40, t=60, b=40),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.markdown("---")
        if st.button(f"🔍 Explore the full '{name}' segment →"):
            st.session_state["explorer_preselect"] = cluster
            navigate_to("🔍  Segment Explorer")
            st.rerun()


def page_visual_analytics():
    st.markdown("## 📈 Visual Analytics")
    st.markdown("Model diagnostics and cluster visualisations generated during training.")

    report_dir  = "report"
    image_specs = [
        ("elbow_method.png",                "Elbow Method",             "Optimal k selection via inertia curve."),
        ("pca_visualization.png",           "PCA Visualisation",        "2-D PCA projection of all clusters."),
        ("2d_clusters_income_spending.png", "Income vs Spending (2-D)", "Classic mall-customer scatter view."),
        ("3d_clusters.png",                 "3-D Cluster Plot",          "Age / Income / Spending in 3-D space."),
    ]

    tab_labels = [spec[1] for spec in image_specs]
    tabs       = st.tabs(tab_labels)

    found_any = False
    for tab, (fname, title, caption) in zip(tabs, image_specs):
        path = os.path.join(report_dir, fname)
        with tab:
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

        fig.savefig("report/elbow_method.png",                dpi=150, bbox_inches="tight")
        fig.savefig("report/pca_visualization.png",           dpi=150, bbox_inches="tight")
        fig.savefig("report/2d_clusters_income_spending.png", dpi=150, bbox_inches="tight")
        fig.savefig("report/3d_clusters.png",                 dpi=150, bbox_inches="tight")
        ```

        Then relaunch the app and all four charts will appear automatically.
        """)


# ─── Sidebar Navigation ───────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state["page"] = "🏠  Executive Dashboard"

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

    NAV_OPTIONS = [
        "🏠  Executive Dashboard",
        "🔍  Segment Explorer",
        "🎯  Customer Predictor",
        "📈  Visual Analytics",
    ]

    current_index = NAV_OPTIONS.index(st.session_state["page"]) \
        if st.session_state["page"] in NAV_OPTIONS else 0

    page = st.radio(
        "Navigate",
        NAV_OPTIONS,
        index=current_index,
        label_visibility="collapsed",
        key="sidebar_nav",
    )

    if page != st.session_state["page"]:
        st.session_state["page"] = page

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#475569;line-height:1.8;">
        <b style="color:#94a3b8;">Model</b><br>
        KMeans · k=5 · k-means++<br><br>
        <b style="color:#94a3b8;">Features</b><br>
        Age · Income · Spending Score<br><br>
        <b style="color:#94a3b8;">Dataset</b><br>
        Mall Customers · 200 records<br><br>
        <b style="color:#94a3b8;">Segments</b><br>
        Budget Shoppers (58)<br>
        Balanced Spenders (40)<br>
        Young High-Spenders (26)<br>
        Conservative Affluent (45)<br>
        VIP Customers (31)
    </div>
    """, unsafe_allow_html=True)


# ─── Load Data & Models ───────────────────────────────────────────────────────
df     = load_sample_data()
model  = load_model()
scaler = load_scaler()

# ─── Router ──────────────────────────────────────────────────────────────────
active = st.session_state["page"]

if   "Dashboard"  in active: page_dashboard()
elif "Explorer"   in active: page_segment_explorer(df)
elif "Predictor"  in active: page_predictor(model, scaler)
elif "Analytics"  in active: page_visual_analytics()
