import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Reddit Influence Network", layout="wide")
st.title("🕸️ Reddit Subreddit Influence Network")
st.caption("SNA & AI Semester Project — Project 1: Network of a Trending Topic")

# ---------------- LOAD DATA & MODELS ----------------
@st.cache_data
def load_data():
    # Make sure the filename matches exactly what is on GitHub
    edges = pd.read_csv("reddit_core_edges.csv") 
    metrics = pd.read_csv("reddit_core_metrics.csv")
    ml_results = pd.read_csv("ml_results.csv")
    importances = pd.read_csv("feature_importances.csv", index_col=0)["importance"]
    return edges, metrics, ml_results, importances

@st.cache_resource
def load_models():
    rf = joblib.load("rf_model.joblib")
    lr = joblib.load("lr_model.joblib")
    scaler = joblib.load("scaler.joblib")
    return rf, lr, scaler

try:
    edges, metrics, ml_results, importances = load_data()
    rf, lr, scaler = load_models()
except Exception as e:
    st.error(f"Error loading files. Make sure all CSVs and .joblib files are uploaded to GitHub. Error: {e}")
    st.stop()

FEATURES = ["out_degree", "pagerank", "betweenness", "clustering", "neg_sentiment_ratio", "community"]

# --- COMMUNITY NAMES (Based on your data) ---
COMMUNITY_NAMES = {
    1: "Mainstream & Ask",
    5: "Gaming & Tech",
    25: "Meta & Controversy",
    14: "Music & Arts",
    6: "Sports",
    10: "Technology",
    20: "Movies & TV",
    4: "Politics",
    9: "Science",
    17: "Education"
}
# Fill in the rest, defaulting to "Community X"
for c in metrics["community"].unique():
    if c not in COMMUNITY_NAMES:
        COMMUNITY_NAMES[c] = f"Community {c}"

# Map the names to the metrics dataframe
metrics["community_name"] = metrics["community"].map(COMMUNITY_NAMES)

# ---------------- HELPER FUNCTIONS ----------------
def draw_graph(top_n, measure, community_name):
    if community_name == "All":
        df = metrics.sort_values(measure, ascending=False).head(int(top_n))
    else:
        df = metrics[metrics["community_name"] == community_name]
        df = df.sort_values(measure, ascending=False).head(int(top_n))
    
    keep = set(df["subreddit"])
    e = edges[edges["SOURCE_SUBREDDIT"].isin(keep) & edges["TARGET_SUBREDDIT"].isin(keep)]
    
    G = nx.from_pandas_edgelist(e, "SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", create_using=nx.DiGraph()).subgraph(keep)
    
    pos = nx.spring_layout(G, seed=42, k=0.3)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    
    pr = metrics.set_index("subreddit")["pagerank"]
    sizes = [50 + 800 * (pr.get(n, 0) / pr.max()) for n in G.nodes()]
    
    # Use the community name for the legend/colors
    comm_names_in_graph = [metrics.set_index("subreddit")["community_name"].get(n, "Unknown") for n in G.nodes()]
    unique_names = list(set(comm_names_in_graph))
    color_map = {name: i for i, name in enumerate(unique_names)}
    colors = [color_map[name] for name in comm_names_in_graph]
    
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, arrows=False, edge_color="#8fa8c8")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors, cmap="tab20", alpha=0.9)
    
    labels = {n: n for n in df.head(15)["subreddit"] if n in G}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=8, font_color="white")
    ax.set_title(f"Top {len(G)} subreddits by {measure}", color="white")
    ax.axis("off")
    
    # Add a legend
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=plt.cm.tab20(color_map[name]/20), label=name) for name in unique_names]
    ax.legend(handles=patches, loc='upper right', bbox_to_anchor=(1.15, 1), facecolor="#0e1117", labelcolor="white")
    
    return fig

def predict_from_features(out_degree, pagerank, betweenness, clustering, neg_ratio, community):
    x = pd.DataFrame([[out_degree, pagerank, betweenness, clustering, neg_ratio, community]], columns=FEATURES)
    p_rf = rf.predict_proba(x)[0, 1]
    p_lr = lr.predict_proba(scaler.transform(x))[0, 1]
    
    res_rf = f"🌟 TOP INFLUENCER (prob={p_rf:.2f})" if p_rf >= 0.5 else f"not an influencer (prob={p_rf:.2f})"
    res_lr = f"🌟 TOP INFLUENCER (prob={p_lr:.2f})" if p_lr >= 0.5 else f"not an influencer (prob={p_lr:.2f})"
    return res_rf, res_lr

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Controls")
top_n = st.sidebar.slider("Max nodes in graph", 10, 600, 250, step=50)
measure = st.sidebar.selectbox("Rank graph by", ["pagerank", "in_degree", "betweenness"])
community_filter = st.sidebar.selectbox("Filter by Community", ["All"] + sorted(metrics["community_name"].unique()))

# ---------------- KEY METRICS STRIP ----------------
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Nodes", f"{len(metrics):,}")
c2.metric("Edges", f"{len(edges):,}")
c3.metric("Density", "0.0138")
c4.metric("Clustering", "0.368")
c5.metric("Communities", "31")
c6.metric("Modularity", "0.498")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["🌐 Network Graph", "🏆 Influencers & Bridges", "🤖 ML Results & Predict"])

with tab1:
    st.subheader("Interactive Network Graph")
    st.markdown("Node size = PageRank, Node color = Community Name.")
    fig = draw_graph(top_n, measure, community_filter)
    st.pyplot(fig)

with tab2:
    st.subheader("Top Influencers & Bridges")
    k = st.slider("Select Top K", 5, 50, 15)
    tbl = metrics.sort_values(measure, ascending=False).head(k)[["subreddit", "in_degree", "out_degree", "pagerank", "betweenness", "community_name"]]
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.info("**Hubs vs bridges:** `askreddit` / `iama` rank high on all measures (both hubs and bridges). `subredditdrama` is a pure **bridge** — highest betweenness despite moderate in-degree, connecting separate communities.")

with tab3:
    st.subheader("ML Results")
    st.dataframe(ml_results, use_container_width=True, hide_index=True)
    st.markdown("**Random Forest** is more precise (P=0.90); **Logistic Regression** has higher recall (R=0.82). AUC ≈ 0.95 for both. PageRank is the strongest feature (~48%).")
    
    st.subheader("Feature Importances")
    fig_imp, ax_imp = plt.subplots(figsize=(8, 4))
    importances.sort_values().plot.barh(ax=ax_imp, color="#4c78a8")
    ax_imp.set_xlabel("Importance")
    st.pyplot(fig_imp)
    
    st.divider()
    st.subheader("🔮 Predict Influencer Status")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            out_degree = st.number_input("out_degree", value=100)
            pagerank = st.number_input("pagerank", value=0.005, format="%.5f")
        with col2:
            betweenness = st.number_input("betweenness", value=0.01, format="%.4f")
            clustering = st.number_input("clustering", value=0.3, format="%.2f")
        with col3:
            neg_ratio = st.number_input("neg_sentiment_ratio", value=0.05, format="%.2f")
            community = st.number_input("community (number)", value=1)
            
        submitted = st.form_submit_button("Predict")
        if submitted:
            res_rf, res_lr = predict_from_features(out_degree, pagerank, betweenness, clustering, neg_ratio, community)
            st.success(f"**Random Forest:** {res_rf}")
            st.info(f"**Logistic Regression:** {res_lr}")
