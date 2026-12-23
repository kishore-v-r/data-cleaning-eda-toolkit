"""
generate_dataset.py — create the synthetic messy sales dataset.

The data is 100% synthetic (fixed seed = reproducible). It deliberately
contains the problems the toolkit must fix:
  * missing values written as '', 'NA', '-', '?' and 'unknown'
  * exact duplicate rows
  * money stored as text: '₹1,299', 'Rs. 450' style values, stray spaces
  * three different date formats in one column
  * inconsistent category spellings / capitalisation
  * extreme outliers in quantity and amount

Run:  python generate_dataset.py   ->  data/messy_sales.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 600
rng = np.random.default_rng(SEED)

CITIES = ["Chennai", "Bengaluru", "Hyderabad", "Coimbatore", "Madurai", "Pune"]
CATEGORIES = {  # category -> (products, base price range in INR)
    "Electronics": (["Wireless Earbuds", "Smart Watch", "Bluetooth Speaker",
                     "Laptop Stand", "USB-C Hub"], (799, 4999)),
    "Fashion": (["Cotton T-Shirt", "Running Shoes", "Denim Jacket",
                 "Sunglasses"], (499, 2999)),
    "Home & Kitchen": (["Mixer Grinder", "Air Fryer", "Steel Bottle",
                        "Non-Stick Pan"], (599, 6499)),
    "Books": (["Python Crash Course", "Atomic Habits", "Data Science Handbook",
               "Ikigai"], (299, 1299)),
    "Fitness": (["Yoga Mat", "Dumbbell Set", "Resistance Bands",
                 "Skipping Rope"], (349, 2499)),
}
CHANNELS = ["Online", "Retail Store", "Marketplace"]
PAYMENTS = ["UPI", "Card", "Cash on Delivery", "Net Banking"]
MISSING_TOKENS = ["", "NA", "-", "?", "unknown", None]


def messy_case(text: str) -> str:
    r = rng.random()
    if r < 0.12:
        return text.upper()
    if r < 0.24:
        return text.lower()
    if r < 0.30:
        return f"  {text} "
    return text


def messy_date(ts: pd.Timestamp) -> str:
    fmt = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y"])
    return ts.strftime(fmt)


def main() -> None:
    cats = list(CATEGORIES)
    cat_weights = [0.32, 0.24, 0.18, 0.12, 0.14]
    start = pd.Timestamp("2026-01-01")
    rows = []
    for i in range(N):
        cat = rng.choice(cats, p=cat_weights)
        products, (lo, hi) = CATEGORIES[cat]
        product = rng.choice(products)
        qty = int(rng.choice([1, 1, 1, 2, 2, 3, 4, 5]))
        unit_price = round(float(rng.uniform(lo, hi)), 2)
        discount = float(rng.choice([0, 0, 5, 10, 10, 15, 20, 25]))
        amount = round(qty * unit_price * (1 - discount / 100), 2)
        date = start + pd.Timedelta(days=int(rng.integers(0, 181)))  # Jan–Jun 2026
        rating = round(float(np.clip(rng.normal(4.1, 0.7), 1, 5)), 1)
        rows.append({
            "Order ID": f"ORD{10001 + i}",
            "Order Date": messy_date(date),
            "City": messy_case(str(rng.choice(CITIES))),
            "Category": messy_case(str(cat)),
            "Product": product,
            "Quantity": qty,
            "Unit Price (INR)": unit_price,
            "Discount %": discount,
            "Total Amount": amount,
            "Payment Method": rng.choice(PAYMENTS, p=[0.45, 0.25, 0.2, 0.1]),
            "Sales Channel": rng.choice(CHANNELS, p=[0.55, 0.25, 0.2]),
            "Customer Rating": rating,
        })
    df = pd.DataFrame(rows).astype(object)  # columns will hold mixed mess

    # --- inject mess ------------------------------------------------------- #
    # 1) Money as formatted text in ~40% of rows
    mask = rng.random(N) < 0.40
    df.loc[mask, "Total Amount"] = [
        f"₹{v:,.2f}" for v in df.loc[mask, "Total Amount"]]
    mask = rng.random(N) < 0.30
    df.loc[mask, "Unit Price (INR)"] = [
        f"₹{v:,.2f}" for v in df.loc[mask, "Unit Price (INR)"]]

    # 2) Missing values (different token styles per column)
    def inject_missing(col, frac):
        idx = rng.choice(df.index, size=int(N * frac), replace=False)
        df.loc[idx, col] = [MISSING_TOKENS[i % len(MISSING_TOKENS)]
                            for i in range(len(idx))]

    inject_missing("Customer Rating", 0.14)
    inject_missing("City", 0.06)
    inject_missing("Payment Method", 0.05)
    inject_missing("Discount %", 0.08)
    inject_missing("Order Date", 0.03)

    # 3) Extreme outliers
    out_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[out_idx[:4], "Quantity"] = [250, 400, 999, 175]
    df.loc[out_idx[4:], "Total Amount"] = [999999, 750000, 1234567, 888888]

    # 4) Exact duplicate rows (~4%)
    dupes = df.sample(n=25, random_state=SEED)
    df = pd.concat([df, dupes], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle

    out = Path(__file__).parent / "data" / "messy_sales.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}  ({len(df)} rows x {df.shape[1]} cols, seed={SEED})")
    print("Missing cells (raw tokens included):",
          int(df.isin(["", "NA", "-", "?", "unknown"]).sum().sum()
              + df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))


if __name__ == "__main__":
    main()
