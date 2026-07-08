"""Preprocessing, clustering, evaluation, and utilities for customer segmentation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import zscore
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold


class CustomerSegmentationPipeline:
    def __init__(self) -> None:
        self.numeric_features = [
            "Age",
            "Annual_Income",
            "Spending_Score",
            "Family_Size",
            "Purchase_Frequency",
            "Average_Purchase_Value",
            "Last_Purchase_Days",
            "Loyalty_Score",
        ]
        self.categorical_features = [
            "Gender",
            "Education",
            "Occupation",
            "Marital_Status",
            "Preferred_Category",
            "City",
        ]
        self.feature_names_: list[str] = []
        self.selected_features_: list[str] = []
        self.preprocessor = None
        self.selector = None

    def fit(self, df: pd.DataFrame) -> "CustomerSegmentationPipeline":
        X = df[self.numeric_features + self.categorical_features].copy()
        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.numeric_features,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    self.categorical_features,
                ),
            ]
        )
        transformed = self.preprocessor.fit_transform(X)
        self.feature_names_ = list(self.preprocessor.get_feature_names_out())
        self.selector = VarianceThreshold(threshold=0.01)
        transformed = self.selector.fit_transform(transformed)
        self.selected_features_ = [name for keep, name in zip(self.selector.get_support(), self.feature_names_) if keep]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.preprocessor is None or self.selector is None:
            raise ValueError("The pipeline must be fitted before transforming data.")
        X = df[self.numeric_features + self.categorical_features].copy()
        transformed = self.preprocessor.transform(X)
        transformed = self.selector.transform(transformed)
        return pd.DataFrame(transformed, columns=self.selected_features_, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def treat_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        for column in self.numeric_features:
            z = zscore(cleaned[column].fillna(cleaned[column].median()), nan_policy="omit")
            cleaned.loc[np.abs(z) > 3, column] = np.nan
        cleaned[self.numeric_features] = cleaned[self.numeric_features].fillna(cleaned[self.numeric_features].median())
        return cleaned

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        cleaned = cleaned.drop_duplicates(subset=["Customer_ID"], keep="first")
        cleaned = cleaned.reset_index(drop=True)
        cleaned = self.treat_outliers(cleaned)
        cleaned[self.numeric_features] = cleaned[self.numeric_features].fillna(cleaned[self.numeric_features].median())
        cleaned[self.categorical_features] = cleaned[self.categorical_features].fillna(cleaned[self.categorical_features].mode().iloc[0])
        return cleaned

    def evaluate_kmeans(self, X: pd.DataFrame, min_clusters: int = 2, max_clusters: int = 8) -> dict[str, Any]:
        inertias: list[float] = []
        silhouettes: list[float] = []
        for k in range(min_clusters, max_clusters + 1):
            model = KMeans(n_clusters=k, random_state=42, n_init=20)
            labels = model.fit_predict(X)
            inertias.append(model.inertia_)
            silhouettes.append(silhouette_score(X, labels))
        best_k = int(np.argmax(silhouettes) + min_clusters)
        return {"inertias": inertias, "silhouettes": silhouettes, "best_k": best_k}

    def cluster(self, X: pd.DataFrame, n_clusters: int) -> dict[str, np.ndarray]:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        kmeans_labels = kmeans.fit_predict(X)
        hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        hierarchical_labels = hierarchical.fit_predict(X)
        dbscan = DBSCAN(eps=1.2, min_samples=10)
        dbscan_labels = dbscan.fit_predict(X)
        return {
            "kmeans": kmeans_labels,
            "hierarchical": hierarchical_labels,
            "dbscan": dbscan_labels,
        }

    def evaluate_clusters(self, X: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
        return {
            "silhouette_score": float(silhouette_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        }

    def create_cluster_summary(self, df: pd.DataFrame, labels: np.ndarray, cluster_col: str) -> pd.DataFrame:
        summary_df = df.copy()
        summary_df[cluster_col] = labels
        summary = (
            summary_df.groupby(cluster_col)
            .agg(
                Customers=("Customer_ID", "count"),
                Avg_Income=("Annual_Income", "mean"),
                Avg_Spending=("Spending_Score", "mean"),
                Avg_Purchase_Frequency=("Purchase_Frequency", "mean"),
                Avg_Loyalty=("Loyalty_Score", "mean"),
                Preferred_Category=("Preferred_Category", lambda x: x.value_counts().idxmax()),
                Avg_Age=("Age", "mean"),
            )
            .reset_index()
        )
        return summary

    def save_plot(self, path: str, fig: plt.Figure) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def plot_elbow(self, results: dict[str, Any], output_path: str) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(2, 9), results["inertias"], marker="o")
        ax.set_title("Elbow Method")
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel("Within-cluster sum of squares")
        self.save_plot(output_path, fig)

    def plot_silhouette(self, results: dict[str, Any], output_path: str) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(2, 9), results["silhouettes"], marker="o", color="green")
        ax.set_title("Silhouette Scores")
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel("Silhouette Score")
        self.save_plot(output_path, fig)

    def plot_cluster_scatter(self, df: pd.DataFrame, output_path: str) -> None:
        fig = px.scatter(
            df,
            x="Annual_Income",
            y="Spending_Score",
            color="Cluster",
            size="Loyalty_Score",
            hover_data=["Customer_ID", "Age", "Preferred_Category"],
            title="Customer Segments",
        )
        fig.write_image(output_path)

    def create_radar_chart(self, summary: pd.DataFrame, output_path: str) -> None:
        # Normalize the summary for radar-like visualization.
        scaled = summary[["Avg_Income", "Avg_Spending", "Avg_Purchase_Frequency", "Avg_Loyalty"]].copy()
        scaled = scaled / scaled.max()
        scaled.index = [f"Cluster {i}" for i in summary["cluster_kmeans"]]
        fig = px.line_polar(scaled, r=scaled.columns, theta=scaled.columns, line_close=True, title="Cluster Characteristics")
        fig.write_image(output_path)

    def generate_summary_report(self, summary: pd.DataFrame, metrics: dict[str, Any], output_path: str) -> None:
        report = []
        report.append("# Customer Segmentation Report")
        report.append("")
        report.append("## Executive Summary")
        report.append("This project segmented customers into actionable groups using clustering algorithms.")
        report.append("")
        report.append("## Cluster Summary")
        report.append("```text")
        report.append(summary.to_string(index=False))
        report.append("```")
        report.append("")
        report.append("## Metrics")
        report.append(json.dumps(metrics, indent=2))
        Path(output_path).write_text("\n".join(report), encoding="utf-8")
