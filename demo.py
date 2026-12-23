"""
demo.py — end-to-end demo of the Data Cleaning & EDA Toolkit.

Run:  python demo.py
Outputs:
  data/cleaned_sales.csv   cleaned dataset
  reports/insights.pdf     PDF insights report
  images/*.png             charts (used in README / LinkedIn / video)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eda_toolkit import (
    clean_dataframe, eda_summary, format_summary, generate_report,
    plot_categorical_counts, plot_correlation_heatmap, plot_distributions,
    plot_missing, plot_monthly_trend,
)

ROOT = Path(__file__).parent


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "messy_sales.csv")
    print(f"RAW   : {raw.shape[0]} rows x {raw.shape[1]} cols")
    print(raw.head(3).to_string(), "\n")

    clean, log = clean_dataframe(raw)
    print("CLEANING LOG")
    print(log.summary(), "\n")
    print(f"CLEAN : {clean.shape[0]} rows x {clean.shape[1]} cols")
    print(clean.dtypes.to_string(), "\n")
    print(format_summary(eda_summary(clean)), "\n")

    # Key business insights from the cleaned data
    print("KEY INSIGHTS")
    print("Revenue by category:")
    print(clean.groupby("category")["total_amount"].sum()
          .sort_values(ascending=False).round(0).to_string())
    print("\nRevenue by city (top 3):")
    print(clean.groupby("city")["total_amount"].sum()
          .sort_values(ascending=False).head(3).round(0).to_string())
    print("\nOrders by channel:")
    print(clean["sales_channel"].value_counts().to_string())
    print(f"\nAverage order value: ₹{clean['total_amount'].mean():,.0f}   "
          f"Median: ₹{clean['total_amount'].median():,.0f}   "
          f"Avg rating: {clean['customer_rating'].mean():.2f}/5")

    # Save outputs
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "images").mkdir(exist_ok=True)
    clean.to_csv(ROOT / "data" / "cleaned_sales.csv", index=False)
    generate_report(raw, clean, log, ROOT / "reports" / "insights.pdf")

    charts = {
        "missing_values.png": plot_missing(raw),
        "distributions.png": plot_distributions(clean),
        "correlation_heatmap.png": plot_correlation_heatmap(clean),
        "category_counts.png": plot_categorical_counts(clean),
        "monthly_trend.png": plot_monthly_trend(clean),
    }
    for name, fig in charts.items():
        if fig is not None:
            fig.savefig(ROOT / "images" / name, dpi=160, bbox_inches="tight")
            plt.close(fig)

    print("\nSaved: data/cleaned_sales.csv, reports/insights.pdf, images/*.png")


if __name__ == "__main__":
    main()
