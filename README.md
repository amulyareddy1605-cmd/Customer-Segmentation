# Customer Segmentation using Machine Learning

This project builds an end-to-end customer segmentation pipeline with a realistic synthetic dataset, preprocessing, clustering, evaluation, interactive dashboard, report, and presentation.

## Project Structure

- dataset/: generated customer dataset and segmented outputs
- notebooks/: Jupyter notebook for experimentation
- src/: reusable Python modules for data generation, preprocessing, training, and reporting
- streamlit_app/: interactive Streamlit dashboard
- reports/: Markdown and PDF report
- presentation/: PowerPoint deck
- images/: plots and visualizations
- models/: trained clustering artifacts

## Setup

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train_model.py
streamlit run streamlit_app/app.py
```

## Features

- Synthetic dataset with 6,000 customers and 15 attributes
- Missing value handling, duplicate removal, outlier treatment, and encoding
- K-Means, Hierarchical, and DBSCAN clustering
- Cluster evaluation with silhouette, Davies-Bouldin, and Calinski-Harabasz scores
- Interactive dashboard for exploration and prediction
- Report and presentation generation
