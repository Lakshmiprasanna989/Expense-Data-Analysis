"""
Expense Data Cleaning & Exploratory Analysis
Run: python main.py
Dependencies: pandas, numpy, matplotlib
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
INPUT_FILE = DATA_DIR / "expenses.csv"
CLEAN_FILE = DATA_DIR / "clean.csv"
SUMMARY_FILE = DATA_DIR / "category_totals.csv"
CHART_FILE = DATA_DIR / "expense_chart.png"


def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the expense data."""
    required = {"transaction_id", "date", "category", "amount", "description"}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    cleaned = data.copy()

    # Standardize text fields.
    for column in ["transaction_id", "category", "description"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    # A transaction without an ID cannot be reliably identified.
    cleaned = cleaned.dropna(subset=["transaction_id"])
    cleaned = cleaned[cleaned["transaction_id"] != ""]

    # Keep the first occurrence of each transaction ID.
    cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first")

    # Parse dates and amounts safely.
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")

    # Remove rows with invalid/missing dates or invalid/negative amounts.
    cleaned = cleaned.dropna(subset=["date"])
    cleaned = cleaned[cleaned["amount"].isna() | (cleaned["amount"] >= 0)]

    # Replace blank/missing categories with Other.
    cleaned["category"] = cleaned["category"].replace("", pd.NA).fillna("Other")

    # Fill missing amounts with the median of valid amounts.
    valid_amounts = cleaned["amount"].dropna()
    if valid_amounts.empty:
        raise ValueError("No valid expense amounts are available to calculate a median.")
    median_amount = float(valid_amounts.median())
    cleaned["amount"] = cleaned["amount"].fillna(median_amount).round(2)

    # Keep a consistent output format.
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    cleaned = cleaned.sort_values(["date", "transaction_id"]).reset_index(drop=True)
    return cleaned


def category_summary(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Calculate total expenses for each category."""
    return (
        cleaned.groupby("category", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "total_expense"})
        .sort_values("total_expense", ascending=False)
        .reset_index(drop=True)
    )


def create_bar_chart(summary: pd.DataFrame, output_path: Path) -> None:
    """Create and save a labelled category-wise bar chart."""
    plt.figure(figsize=(9, 5))
    bars = plt.bar(summary["category"], summary["total_expense"])
    plt.title("Category-wise Expense Analysis")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Expense")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    for bar in bars:
        height = bar.get_height()
        plt.annotate(
            f"{height:.2f}",
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    original = pd.read_csv(INPUT_FILE)
    cleaned = clean_expenses(original)
    summary = category_summary(cleaned)

    cleaned.to_csv(CLEAN_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    create_bar_chart(summary, CHART_FILE)

    print("Expense analysis completed successfully.")
    print(f"Original records: {len(original)}")
    print(f"Cleaned records:  {len(cleaned)}")
    print("\nCategory-wise expense totals:")
    print(summary.to_string(index=False))
    print(f"\nSaved: {CLEAN_FILE.name}, {SUMMARY_FILE.name}, {CHART_FILE.name}")


if __name__ == "__main__":
    main()
