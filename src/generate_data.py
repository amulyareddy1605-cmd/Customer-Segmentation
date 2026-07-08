"""Generate a realistic synthetic customer dataset for segmentation."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate_customer_dataset(path: str | None = None, n_records: int = 6000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = n_records

    customer_ids = [f"CUST{i:05d}" for i in range(1, n + 1)]
    genders = np.random.choice(["Female", "Male"], size=n, p=[0.49, 0.51])
    ages = np.clip(rng.normal(36, 11, n).round().astype(int), 18, 70)

    income_base = rng.normal(65000, 22000, n)
    income = np.clip(np.round(income_base + rng.normal(0, 5000, n), 2), 20000, 180000)

    spending_score = np.clip(
        np.round(
            20 + 0.00045 * income + rng.normal(0, 10, n) + np.where(genders == "Female", 5, -3), 2
        ),
        1,
        100,
    )

    education_levels = ["High School", "Bachelor's", "Master's", "PhD"]
    educations = np.random.choice(education_levels, size=n, p=[0.25, 0.45, 0.22, 0.08])

    occupations = np.random.choice(
        ["Engineer", "Teacher", "Manager", "Doctor", "Sales", "Student", "Designer", "Analyst"],
        size=n,
        p=[0.15, 0.12, 0.14, 0.08, 0.16, 0.10, 0.11, 0.14],
    )

    marital_status = np.random.choice(["Single", "Married", "Divorced"], size=n, p=[0.35, 0.5, 0.15])
    family_size = np.random.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.12, 0.18, 0.24, 0.2, 0.16, 0.10])
    purchase_frequency = np.clip(
        np.round(rng.normal(10, 4, n) + 0.00005 * income + rng.normal(0, 1.5, n), 0),
        2,
        40,
    ).astype(int)

    avg_purchase_value = np.clip(
        np.round(80 + 0.0012 * income + rng.normal(0, 15, n) + spending_score * 0.6, 2),
        30,
        3000,
    )

    categories = ["Electronics", "Fashion", "Home", "Beauty", "Groceries", "Sports"]
    preferred_category = np.random.choice(categories, size=n, p=[0.2, 0.18, 0.16, 0.14, 0.16, 0.16])
    last_purchase_days = np.clip(np.round(rng.exponential(40, n), 0).astype(int), 1, 365)
    loyalty_score = np.clip(np.round(40 + 0.002 * income + rng.normal(0, 10, n), 2), 10, 100)
    cities = ["New York", "Los Angeles", "Chicago", "Houston", "Miami", "Seattle", "Denver", "Austin"]
    city = np.random.choice(cities, size=n, p=[0.18, 0.13, 0.12, 0.11, 0.09, 0.08, 0.08, 0.21])

    df = pd.DataFrame(
        {
            "Customer_ID": customer_ids,
            "Gender": genders,
            "Age": ages,
            "Annual_Income": income,
            "Spending_Score": spending_score,
            "Education": educations,
            "Occupation": occupations,
            "Marital_Status": marital_status,
            "Family_Size": family_size,
            "Purchase_Frequency": purchase_frequency,
            "Average_Purchase_Value": avg_purchase_value,
            "Preferred_Category": preferred_category,
            "Last_Purchase_Days": last_purchase_days,
            "Loyalty_Score": loyalty_score,
            "City": city,
        }
    )

    missing_mask = rng.random(size=df.shape) < 0.015
    df = df.mask(missing_mask)
    duplicate_rows = df.sample(n=60, replace=True, random_state=7)
    df = pd.concat([df, duplicate_rows], ignore_index=True)
    df = df.drop_duplicates(subset=["Customer_ID"], keep="first")
    df = df.reset_index(drop=True)

    output_path = Path(path or "dataset/customer_dataset.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generate_customer_dataset()
