import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Reddit Influence Network", page_icon="🕸️", layout="wide")

# ---------------- CUSTOM CSS FOR BEAUTIFUL LAYOUT ----------------
st.markdown("""
    <style>
    /* Main background and text */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Beautiful Metric Cards */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    [data-testid="stMetricValue"] {
        color: #58a6ff;
        font-weight: bold;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #161b22;
        border-radius: 5px 5px 0 0;
        padding: 10px 20px;
        color: #8b949e;
    }
    .stTabs [aria-selected="true"] {
        background-color: #58a6ff;
        color: white;
        font-weight: bold;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🕸️ Reddit Subreddit Influence Network")
st.caption("SNA & AI Semester Project — Project 1: Network of a Trending Topic")

# ---------------- LOAD DATA & MODELS ----------------
@st.cache_data
def load_data():
    # Note: Ensure this matches your GitHub file name (tiny_edges.csv or reddit_core_edges.csv)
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
    st.error(f"Error loading files. Please check file names. Error: {e}")
    st.stop()

FEATURES = ["out_degree", "pagerank", "betweenness", "clustering", "neg_sentiment_ratio", "community"]

# --- COMMUNITY NAMES ---
COMMUNITY_NAMES = {
    1: "Mainstream & Ask", 5: "Gaming & Tech", 25: "Meta & Controversy",
    14: "Music & Arts", 6: "Sports", 10: "Technology",
    20: "Movies & TV", 4: "Politics", 9: "Science", 17: "Education"
}
for c in metrics["community"].unique():
    if c not in COMMUNITY_NAMES:
        COMMUNITY_NAMES[c] = f"Community {c}"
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
    
    comm_names_in_graph = [metrics.set_index("subreddit")["community_name"].get(n, "Unknown") for n in G.nodes()]
    unique_names = list(set(comm_names_in_graph))
    color_map = {name: i for i, name in enumerate(unique_names)}
    colors = [color_map[name] for name in comm_names_in_graph]
    
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, arrows=False, edge_color="#8fa8c8")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors, cmap="tab20", alpha=0.9)
    
    labels = {n: n for n in df.head(15)["subreddit"] if n in G}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=9, font_color="white", font_weight="bold")
    ax.set_title(f"Top {len(G)} Subreddits by {measure.capitalize()}", color="white", fontsize=14)
    ax.axis("off")
    
    patches = [mpatches.Patch(color=plt.cm.tab20(color_map[name]/20), label=name) for name in unique_names]
    legend = ax.legend(handles=patches, loc='upper right', bbox_to_anchor=(1.2, 1), facecolor="#0e1117", labelcolor="white", title="Communities", title_fontsize=12)
    plt.setp(legend.get_title(), color='white')
    
    return fig

def predict_from_features(out_degree, pagerank, betweenness, clustering, neg_ratio, community):
    x = pd.DataFrame([[out_degree, pagerank, betweenness, clustering, neg_ratio, community]], columns=FEATURES)
    p_rf = rf.predict_proba(x)[0, 1]
    p_lr = lr.predict_proba(scaler.transform(x))[0, 1]
    
    res_rf = f"🌟 TOP INFLUENCER (prob={p_rf:.2f})" if p_rf >= 0.5 else f"not an influencer (prob={p_rf:.2f})"
    res_lr = f"🌟 TOP INFLUENCER (prob={p_lr:.2f})" if p_lr >= 0.5 else f"not an influencer (prob={p_lr:.2f})"
    return res_rf, res_lr

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/58/Reddit_logo_new.svg/1200px-Reddit_logo_new.svg.png", width=100)
    st.header("⚙️ Controls")
    top_n = st.slider("Max nodes in graph", 10, 600, 250, step=50)
    measure = st.selectbox("Rank graph by", ["pagerank", "in_degree", "betweenness"])
    community_filter = st.selectbox("Filter by Community", ["All"] + sorted(metrics["community_name"].unique()))

# ---------------- KEY METRICS STRIP ----------------
st.markdown("### 📊 Network Overview")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Nodes", f"{len(metrics):,}")
c2.metric("Edges", f"{len(edges):,}")
c3.metric("Density", "0.0138")
c4.metric("Clustering", "0.368")
c5.metric("Communities", "31")
c6.metric("Modularity", "0.498")

st.markdown("---")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["🌐 Network Graph", "🏆 Influencers & Bridges", "🤖 ML Results & Predict"])

with tab1:
    st.subheader("Interactive Network Graph")
    st.markdown("Node size = PageRank, Node color = Community.")
    fig = draw_graph(top_n, measure, community_filter)
    st.pyplot(fig)

with tab2:
    st.subheader("Top Influencers & Bridges")
    k = st.slider("Select Top K", 5, 50, 15)
    tbl = metrics.sort_values(measure, ascending=False).head(k)[["subreddit", "in_degree", "out_degree", "pagerank", "betweenness", "community_name"]]
    tbl.columns = ["Subreddit", "In-Degree", "Out-Degree", "PageRank", "Betweenness", "Community"]
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    
    st.info("**Hubs vs Bridges:** `askreddit` / `iama` rank high on all measures (hubs). `subredditdrama` is a pure **bridge** — highest betweenness despite moderate in-degree, connecting separate communities.")

with tab3:
    st.subheader("Machine Learning Models")
    ml_results.columns = ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "AUC"]
    st.dataframe(ml_results, use_container_width=True, hide_index=True)
    
    st.markdown("> **Insight:** Random Forest is more precise (P=0.90); Logistic Regression has higher recall (R=0.82). AUC ≈ 0.95 for both. PageRank is the strongest feature (~48%).")
    
    st.subheader("Feature Importances")
    fig_imp, ax_imp = plt.subplots(figsize=(8, 4), facecolor="#0e1117")
    ax_imp.set_facecolor("#0e1117")
    importances.sort_values().plot.barh(ax=ax_imp, color="#58a6ff")
    ax_imp.set_xlabel("Importance", color="white")
    ax_imp.tick_params(colors="white")
    for spine in ax_imp.spines.values():
        spine.set_edgecolor("#30363d")
    st.pyplot(fig_imp)
    
    st.divider()
    st.subheader("🔮 Predict Influencer Status")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            out_degree = st.number_input("Out-Degree", value=100)
            pagerank = st.number_input("PageRank", value=0.005, format="%.5f")
        with col2:
            betweenness = st.number_input("Betweenness", value=0.01, format="%.4f")
            clustering = st.number_input("Clustering", value=0.3, format="%.2f")
        with col3:
            neg_ratio = st.number_input("Negative Sentiment Ratio", value=0.05, format="%.2f")
            community = st.number_input("Community ID", value=1)
            
        submitted = st.form_submit_button("Predict Influencer", use_container_width=True)
        
        if submitted:
            res_rf, res_lr = predict_from_features(out_degree, pagerank, betweenness, clustering, neg_ratio, community)
            st.success(f"**Random Forest:** {res_rf}")
            st.info(f"**Logistic Regression:** {res_lr}")
