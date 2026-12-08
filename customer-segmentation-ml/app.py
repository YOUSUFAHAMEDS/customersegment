from pathlib import Path
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="Customer Segmentation", page_icon="👥", layout="wide")

ROOT = Path(__file__).parent
DEFAULT_DATA = ROOT / "data" / "customers.csv"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

st.markdown("""
<style>
.main {background:#f6f7fb}
[data-testid="stMetric"] {background:white;padding:18px;border-radius:12px;border:1px solid #e8ebf2}
.block-container {padding-top:2rem}
</style>
""", unsafe_allow_html=True)

st.title("Customer Segmentation Dashboard")
st.caption("Discover customer groups with data preprocessing, K-Means clustering and interactive analytics.")

@st.cache_data
def load_default():
    return pd.read_csv(DEFAULT_DATA)

def clean_data(data):
    data = data.copy()
    data.columns = [str(c).strip() for c in data.columns]
    required = FEATURES
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required)
    data = data[(data["Age"] > 0) & (data["Annual Income (k$)"] >= 0)]
    if len(data) < 3:
        raise ValueError("Please provide at least 3 valid customer rows.")
    return data.reset_index(drop=True)

with st.sidebar:
    st.header("Data & model settings")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    k = st.slider("Number of customer groups (K)", min_value=2, max_value=10, value=5)
    st.info("Expected columns: Age, Annual Income (k$), Spending Score (1-100). CustomerID and Gender are optional.")
    st.caption("The included sample data is synthetic and intended for learning.")

try:
    raw = pd.read_csv(uploaded) if uploaded else load_default()
    data = clean_data(raw)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if k >= len(data):
    st.error("K must be smaller than the number of valid rows.")
    st.stop()

# Standardization makes the three numeric features comparable before clustering.
scaler = StandardScaler()
X = scaler.fit_transform(data[FEATURES])
model = KMeans(n_clusters=k, random_state=42, n_init=10)
data["Cluster"] = model.fit_predict(X).astype(str)
score = silhouette_score(X, model.labels_) if 1 < k < len(data) else float("nan")

# PCA is used only to project the three-feature data into a 2D chart.
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)
data["PCA 1"] = coords[:, 0]
data["PCA 2"] = coords[:, 1]

st.subheader("Customer overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(data):,}")
c2.metric("Customer groups", k)
c3.metric("Average income", f"${data['Annual Income (k$)'].mean():.1f}k")
c4.metric("Silhouette score", f"{score:.3f}" if np.isfinite(score) else "N/A")
st.caption("Silhouette score is a clustering quality indicator. A higher value generally means better-separated clusters.")

left, right = st.columns([1.3, 1])
with left:
    st.subheader("Customer groups")
    fig = px.scatter(
        data, x="PCA 1", y="PCA 2", color="Cluster",
        hover_data=[c for c in ["CustomerID", "Gender", *FEATURES] if c in data.columns],
        title="K-Means clusters (PCA projection)",
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig.update_layout(height=440, legend_title_text="Cluster")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Cluster sizes")
    counts = data["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
    fig2 = px.bar(counts, x="Cluster", y="Customers", color="Cluster", text="Customers",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    fig2.update_layout(height=440, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Customer group profiles")
profile = data.groupby("Cluster")[FEATURES].mean().round(1)
st.dataframe(profile, use_container_width=True)
p1, p2 = st.columns(2)
with p1:
    fig3 = px.bar(profile.reset_index().melt(id_vars="Cluster", var_name="Metric", value_name="Average"),
                  x="Metric", y="Average", color="Cluster", barmode="group",
                  title="Average customer metrics by group",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig3, use_container_width=True)
with p2:
    fig4 = px.box(data, x="Cluster", y="Spending Score (1-100)", color="Cluster",
                  title="Spending score distribution by group",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig4, use_container_width=True)

st.subheader("Explore customer records")
cluster_filter = st.multiselect("Filter by cluster", sorted(data["Cluster"].unique()), default=sorted(data["Cluster"].unique()))
view = data[data["Cluster"].isin(cluster_filter)]
st.dataframe(view.drop(columns=["PCA 1", "PCA 2"]), use_container_width=True, height=300)

csv_bytes = view.drop(columns=["PCA 1", "PCA 2"]).to_csv(index=False).encode("utf-8")
st.download_button("Download segmented customer data (CSV)", data=csv_bytes,
                   file_name="customer_segments.csv", mime="text/csv")

with st.expander("How this project works"):
    st.markdown("""
    1. **Load data:** Read the included CSV or upload your own customer CSV.
    2. **Preprocess:** Convert the required columns to numeric values and remove incomplete or invalid rows.
    3. **Scale features:** StandardScaler puts age, income and spending score on comparable scales.
    4. **Cluster:** K-Means groups customers based on similarity in the selected features.
    5. **Evaluate:** The silhouette score gives a simple measure of how separated the groups are.
    6. **Visualize:** PCA projects the three scaled features into two dimensions for the scatter plot.
    """)
