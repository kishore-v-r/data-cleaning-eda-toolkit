# 📊 Data Cleaning & EDA Toolkit

**Sapphire IQ AI/ML Internship · Project 1**
**Author: Kishore V R** — AI & Data Science, Velammal Engineering College · Founder, K28 Studios

A reusable Python toolkit (pandas · NumPy · Matplotlib · Seaborn) that takes
**any messy CSV** and cleans it, summarises it, visualises it, and
auto-generates a PDF insights report — in a few lines of code.

![Monthly revenue trend](images/monthly_trend.png)

## ✨ Features

| Step | What it does |
|---|---|
| **Clean** | Normalises column names · standardises missing tokens (`NA`, `-`, `?`, `unknown`) · fixes capitalisation (`CHENNAI`/`chennai` → `Chennai`) · coerces money-as-text (`₹1,299`) to float and mixed date formats to datetime · removes exact duplicates · imputes missing values (median/mean/zero/drop for numeric, mode/unknown/drop for categorical) · caps or removes IQR outliers |
| **Summarise** | Shape, dtypes, missing % per column, duplicate count, numeric statistics, top category values, strongest correlations |
| **Visualise** | Missing-value chart · numeric distributions with median lines · correlation heatmap · categorical count plots · monthly trend (auto-detected date + value columns) |
| **Report** | Multi-page PDF with cover, cleaning log, **written insights**, charts and summary statistics |

Every cleaning run returns a **cleaning log**, so each change is auditable —
important when someone asks "why did the row count change?"

## 🚀 How to run

```bash
pip install -r requirements.txt

# Option A — full demo on the bundled messy dataset
python demo.py

# Option B — clean your own CSV from the command line
python eda_toolkit.py your_file.csv --out cleaned.csv --report insights.pdf

# Option C — use it as a library
python -c "
import pandas as pd
from eda_toolkit import clean_dataframe, generate_report
raw = pd.read_csv('data/messy_sales.csv')
clean, log = clean_dataframe(raw)
print(log.summary())
generate_report(raw, clean, log, 'reports/insights.pdf')
"
```

Or open **`EDA_Toolkit_Demo.ipynb`** for the documented walkthrough with charts.

## 🗂️ Project structure

```
project1-eda-toolkit/
├── eda_toolkit.py          # the reusable toolkit (clean / summary / plots / report)
├── demo.py                 # end-to-end demo
├── generate_dataset.py     # creates the synthetic messy dataset (seed = 42)
├── EDA_Toolkit_Demo.ipynb  # documented notebook with outputs
├── data/
│   ├── messy_sales.csv     # raw synthetic data (625 rows, deliberately messy)
│   └── cleaned_sales.csv   # cleaned output (600 rows, 0 missing, 0 duplicates)
├── reports/
│   └── insights.pdf        # auto-generated insights report
├── images/                 # charts used below
├── linkedin-post.md        # ready-to-post LinkedIn update
└── demo-video-script.md    # 2–3 minute demo video script
```

## 🧹 What the cleaning fixed (demo dataset)

```
Rows: 625 -> 600   Columns: 12 -> 12
Duplicate rows removed: 25
Missing cells: 223 -> 0
Types fixed: order_date -> datetime, unit_price -> numeric,
             discount -> numeric, total_amount -> numeric,
             customer_rating -> numeric
Outliers capped (IQR): quantity=4, unit_price=17, total_amount=42,
                       customer_rating=9
```

![Missing values by column](images/missing_values.png)

## 🔍 Key insights from the cleaned data

- **Electronics drives revenue** — ₹10.5L of ₹27.2L total (39%), ahead of
  Home & Kitchen (₹7.5L) and Fashion (₹5.4L).
- **Bengaluru is the top city** (₹8.2L), well ahead of Hyderabad (₹4.5L)
  and Madurai (₹4.2L).
- **Online dominates** — 341 of 600 orders (57%); UPI is the most-used
  payment method.
- **Average order value ₹4,539 vs median ₹3,145** — `total_amount` is
  right-skewed, so the median is the honest "typical order" number.
- **`unit_price` (r = 0.67) and `quantity` (r = 0.62)** drive order value;
  discount (r = -0.13) barely matters, and customer rating (avg 4.06/5) is
  unrelated to spend.
- **Data quality changed the story:** 25 duplicate rows and extreme outliers
  (amounts up to ₹12.3L, quantities up to 999) would have badly distorted
  every revenue total if left in.

![Correlation heatmap](images/correlation_heatmap.png)
![Numeric distributions](images/distributions.png)
![Category counts](images/category_counts.png)

> Note: the demo dataset is **synthetic** (generated with a fixed seed in
> `generate_dataset.py`) so the project is fully reproducible. The toolkit
> itself works on any real CSV.

## 🛠️ Tech stack

Python 3 · pandas · NumPy · Matplotlib · Seaborn

## 🔭 Future improvements

- Streamlit upload UI (drag-and-drop CSV → cleaned file + report)
- Automated data-quality score before/after cleaning
- Excel / JSON input support
- ML-ready export (one-hot encoding + scaling pipeline)

---

*Built by **Kishore V R** as Project 1 of the Sapphire IQ AI/ML Internship.*
