"""Train and save the customer segmentation model and related artifacts."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.cluster import KMeans
from src.customer_segmentation import CustomerSegmentationPipeline
from src.generate_data import generate_customer_dataset
from src.generate_artifacts import generate_pdf_report, generate_presentation


DATASET_PATH = PROJECT_ROOT / "dataset" / "customer_dataset.csv"
SEGMENTED_DATA_PATH = PROJECT_ROOT / "dataset" / "customer_dataset_segmented.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "segmentation_pipeline.pkl"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "cluster_summary.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "segmentation_report.md"


def main() -> None:
    df = generate_customer_dataset(str(DATASET_PATH), n_records=6000)
    pipe = CustomerSegmentationPipeline()
    processed = pipe.preprocess(df)
    features = pipe.fit_transform(processed)

    evaluation = pipe.evaluate_kmeans(features, min_clusters=2, max_clusters=8)
    best_k = evaluation["best_k"]
    labels = pipe.cluster(features, best_k)["kmeans"]
    metrics = pipe.evaluate_clusters(features, labels)

    processed = processed.copy()
    processed["Cluster"] = labels
    processed.to_csv(SEGMENTED_DATA_PATH, index=False)
    summary = pipe.create_cluster_summary(processed, labels, "cluster_kmeans")
    summary.to_csv(SUMMARY_PATH, index=False)
    pipe.generate_summary_report(summary, metrics, str(REPORT_PATH))

    pipe.plot_elbow(evaluation, str(PROJECT_ROOT / "images" / "elbow_method.png"))
    pipe.plot_silhouette(evaluation, str(PROJECT_ROOT / "images" / "silhouette_scores.png"))
    pipe.plot_cluster_scatter(processed[["Customer_ID", "Annual_Income", "Spending_Score", "Loyalty_Score", "Cluster", "Preferred_Category", "Age"]].rename(columns={"Customer_ID": "Customer_ID"}), str(PROJECT_ROOT / "images" / "cluster_scatter.png"))

    report_text = REPORT_PATH.read_text(encoding="utf-8")
    generate_pdf_report(report_text, str(PROJECT_ROOT / "reports" / "customer_segmentation_report.pdf"))
    generate_presentation(str(SUMMARY_PATH), str(PROJECT_ROOT / "presentation" / "customer_segmentation_presentation.pptx"))

    model_payload = {
        "pipeline": pipe,
        "kmeans": KMeans(n_clusters=best_k, random_state=42, n_init=20).fit(features),
        "features": features,
        "labels": labels,
        "cluster_count": best_k,
        "metrics": metrics,
        "summary": summary,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as handle:
        pickle.dump(model_payload, handle)

    print(f"Saved dataset to {DATASET_PATH}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved summary to {SUMMARY_PATH}")
    print(f"Saved report to {REPORT_PATH}")
    print(f"Best cluster count: {best_k}")


if __name__ == "__main__":
    main()
