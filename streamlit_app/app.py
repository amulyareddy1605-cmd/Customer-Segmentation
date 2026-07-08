import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MODEL_PATH = PROJECT_ROOT / "models" / "segmentation_pipeline.pkl"
SEGMENTED_DATA_PATH = PROJECT_ROOT / "dataset" / "customer_dataset_segmented.csv"
DATASET_PATH = PROJECT_ROOT / "dataset" / "customer_dataset.csv"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "cluster_summary.csv"

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if SEGMENTED_DATA_PATH.exists():
        df = pd.read_csv(SEGMENTED_DATA_PATH)
    else:
        df = pd.read_csv(DATASET_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    return df, summary


def load_model() -> dict:
    with MODEL_PATH.open("rb") as handle:
        return pickle.load(handle)

st.title("Customer Segmentation Dashboard")
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "EDA", "Clusters", "Predict"])

df, summary = load_data()
model = load_model()

if "Cluster" not in df.columns and "kmeans" in model and "pipeline" in model:
    cleaned = model["pipeline"].preprocess(df)
    features = model["pipeline"].transform(cleaned)
    cleaned["Cluster"] = model["kmeans"].predict(features)
    df = cleaned

if page == "Overview":
    st.subheader("Dataset overview")
    st.metric("Records", df.shape[0])
    st.metric("Features", df.shape[1])
    st.dataframe(df.head(10), use_container_width=True)
elif page == "EDA":
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(), use_container_width=True)
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().to_frame("Missing"), use_container_width=True)
elif page == "Clusters":
    st.subheader("Cluster summary")
    st.dataframe(summary, use_container_width=True)
    st.subheader("Segmented customer sample")
    if "Cluster" in df.columns:
        st.dataframe(df[["Customer_ID", "Cluster", "Annual_Income", "Spending_Score", "Loyalty_Score"]].head(20), use_container_width=True)
    else:
        st.info("Run the training pipeline to generate cluster labels for the dataset.")
elif page == "Predict":
    st.subheader("Predict customer segment")
    st.write("Upload a CSV file with the same schema as the training dataset to assign a cluster.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        incoming = pd.read_csv(uploaded)
        st.dataframe(incoming.head(), use_container_width=True)
        st.info("Prediction is available after the training pipeline has generated a saved model.")
