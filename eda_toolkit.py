"""
eda_toolkit.py — Data Cleaning & EDA Toolkit
=============================================
Sapphire IQ AI/ML Internship · Project 1
Author: Kishore V R

A small, reusable toolkit that takes any messy CSV and:
  1. Cleans it   — duplicates, missing values, wrong types, outliers.
  2. Summarises  — shape, dtypes, missing %, numeric stats, correlations.
  3. Visualises  — missing-value chart, distributions, correlation heatmap,
                   categorical counts, and (if a date + value column exist)
                   a monthly trend.
  4. Reports     — writes a multi-page PDF insights report with written
                   findings, not just charts.

Quick start
-----------
>>> import pandas as pd
>>> from eda_toolkit import clean_dataframe, eda_summary, generate_report
>>> raw = pd.read_csv("data/messy_sales.csv")
>>> clean, log = clean_dataframe(raw)
>>> print(eda_summary(clean))
>>> generate_report(raw, clean, log, "reports/insights.pdf")

CLI
---
$ python eda_toolkit.py data/messy_sales.csv --out data/cleaned_sales.csv \
        --report reports/insights.pdf
"""

from __future__ import annotations

import argparse
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe; must come before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

__version__ = "1.0.0"
__all__ = [
    "clean_dataframe",
    "eda_summary",
    "plot_missing",
    "plot_distributions",
    "plot_correlation_heatmap",
    "plot_categorical_counts",
    "plot_monthly_trend",
    "generate_report",
    "CleaningLog",
]

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
NAVY = "#07142E"
GOLD = "#C9962E"
CYAN = "#1B9AAA"
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
    }
)

# Strings that commonly mean "no value" in messy CSVs.
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown"}


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
@dataclass
class CleaningLog:
    """Human-readable record of every change clean_dataframe() made."""

    steps: list[str] = field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0
    cols_before: int = 0
    cols_after: int = 0
    duplicates_removed: int = 0
    missing_before: int = 0
    missing_after: int = 0
    outliers_capped: dict[str, int] = field(default_factory=dict)
    types_fixed: dict[str, str] = field(default_factory=dict)
    columns_dropped: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Rows: {self.rows_before} -> {self.rows_after}   "
            f"Columns: {self.cols_before} -> {self.cols_after}",
            f"Duplicate rows removed: {self.duplicates_removed}",
            f"Missing cells: {self.missing_before} -> {self.missing_after}",
        ]
        if self.types_fixed:
            lines.append("Types fixed: " + ", ".join(
                f"{c} -> {t}" for c, t in self.types_fixed.items()))
        if self.outliers_capped:
            lines.append("Outliers capped (IQR): " + ", ".join(
                f"{c}={n}" for c, n in self.outliers_capped.items()))
        if self.columns_dropped:
            lines.append("Columns dropped: " + ", ".join(self.columns_dropped))
        lines += [f"  - {s}" for s in self.steps]
        return "\n".join(lines)


def _normalise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """' Order Date ' / 'Unit-Price ($)' -> 'order_date' / 'unit_price'."""
    new = []
    for col in df.columns:
        name = str(col).strip().lower()
        name = re.sub(r"\(.*?\)", "", name)          # drop "(inr)", "($)" …
        name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
        new.append(name or "column")
    # de-duplicate names if normalisation collided
    seen: dict[str, int] = {}
    unique = []
    for name in new:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    df.columns = unique
    return df


def _clean_numeric_series(s: pd.Series) -> pd.Series | None:
    """
    Try to interpret a text column as numbers.
    Handles '₹1,299', '$45.50', '12%', '1,000 units', '(500)' (accounting -).
    Returns None if <70% of non-empty values parse as numbers.
    """
    text = s.astype("string").str.strip()
    non_empty = text.notna() & (text.str.lower().isin(MISSING_TOKENS) == False)  # noqa: E712
    if non_empty.sum() == 0:
        return None
    cleaned = (
        text.str.replace(r"[₹$€£,]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)   # (500) -> -500
        # whole value must be a number (optional % / unit suffix), so dates
        # like '13/02/2026' are NOT mistaken for the number 13
        .str.extract(r"^([-+]?\d*\.?\d+)\s*(?:%|units?|pcs?)?$",
                     expand=False, flags=re.IGNORECASE)
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    parsed = numeric[non_empty].notna().mean()
    return numeric if parsed >= 0.70 else None


def _try_parse_dates(s: pd.Series) -> pd.Series | None:
    """Parse a text column as dates if >=70% of values look like dates."""
    text = s.astype("string").str.strip()
    non_empty = text.notna() & (text.str.lower().isin(MISSING_TOKENS) == False)  # noqa: E712
    if non_empty.sum() == 0:
        return None
    # Require a date-ish shape so plain numbers/words are not coerced.
    looks_datelike = text.str.contains(
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
        r"\d{1,2}[-\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
        case=False, na=False,
    )
    if looks_datelike[non_empty].mean() < 0.70:
        return None
    # dayfirst=True: '13/02/2026' is 13 Feb (Indian convention); ISO dates
    # like '2026-02-20' are unambiguous and unaffected.
    parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    if parsed[non_empty].notna().mean() >= 0.70:
        return parsed
    return None


def clean_dataframe(
    df: pd.DataFrame,
    *,
    numeric_strategy: str = "median",      # median | mean | zero | drop
    categorical_strategy: str = "mode",    # mode | unknown | drop
    outlier_method: str = "cap",           # cap | remove | none
    iqr_factor: float = 1.5,
    drop_high_missing: float | None = 0.90,
) -> tuple[pd.DataFrame, CleaningLog]:
    """
    Clean any messy DataFrame and return (clean_df, log).

    Steps: normalise column names -> standardise missing tokens -> trim text
    -> fix types (numbers hidden in text, dates) -> drop exact duplicates ->
    drop near-empty columns -> impute missing values -> cap/remove outliers
    with the IQR rule. The input frame is never modified.
    """
    if numeric_strategy not in {"median", "mean", "zero", "drop"}:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}")
    if categorical_strategy not in {"mode", "unknown", "drop"}:
        raise ValueError(f"Unknown categorical_strategy: {categorical_strategy}")
    if outlier_method not in {"cap", "remove", "none"}:
        raise ValueError(f"Unknown outlier_method: {outlier_method}")

    token_missing = sum(
        int(df[c].astype("string").str.strip().str.lower()
            .isin(MISSING_TOKENS).sum())
        for c in df.columns if df[c].dtype == object)
    log = CleaningLog(rows_before=len(df), cols_before=df.shape[1],
                      missing_before=int(df.isna().sum().sum()) + token_missing)
    out = _normalise_column_names(df.copy())
    log.steps.append("Normalised column names to snake_case.")

    # --- standardise missing tokens + trim text -------------------------- #
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            s = out[col].astype("string").str.strip()
            s = s.mask(s.str.lower().isin(MISSING_TOKENS))
            out[col] = s
    log.steps.append("Trimmed text and standardised missing-value tokens "
                     "(NA, -, ?, unknown, …) to NaN.")

    # --- standardise capitalisation of label-like text columns ------------ #
    # 'CHENNAI' / 'chennai' / 'Chennai' must count as one city. ID-like and
    # high-cardinality free-text columns are left untouched.
    for col in out.columns:
        if (out[col].dtype == object or str(out[col].dtype) == "string") \
                and "id" not in col and out[col].nunique(dropna=True) <= 50:
            out[col] = out[col].astype("string").str.title()
    log.steps.append("Standardised capitalisation of categorical labels "
                     "(e.g. 'CHENNAI'/'chennai' -> 'Chennai').")

    # --- type coercion ---------------------------------------------------- #
    for col in out.columns:
        if out[col].dtype != object and str(out[col].dtype) != "string":
            continue
        dates = _try_parse_dates(out[col])   # dates first: '2026-01-05'
        if dates is not None:                # must not become a number
            out[col] = dates
            log.types_fixed[col] = "datetime"
            continue
        numeric = _clean_numeric_series(out[col])
        if numeric is not None:
            out[col] = numeric
            log.types_fixed[col] = "numeric"
    if log.types_fixed:
        log.steps.append(f"Coerced {len(log.types_fixed)} text column(s) "
                         "to numeric/datetime.")

    # --- duplicates -------------------------------------------------------- #
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    log.duplicates_removed = before - len(out)
    if log.duplicates_removed:
        log.steps.append(f"Removed {log.duplicates_removed} exact duplicate rows.")

    # --- drop near-empty columns ------------------------------------------ #
    if drop_high_missing is not None:
        frac = out.isna().mean()
        drop_cols = frac[frac > drop_high_missing].index.tolist()
        if drop_cols:
            out = out.drop(columns=drop_cols)
            log.columns_dropped = drop_cols
            log.steps.append(f"Dropped {len(drop_cols)} column(s) with "
                             f">{drop_high_missing:.0%} missing values.")

    # --- missing values ---------------------------------------------------- #
    drop_rows_mask = pd.Series(False, index=out.index)
    for col in out.columns:
        if not out[col].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            if numeric_strategy == "drop":
                drop_rows_mask |= out[col].isna()
            elif numeric_strategy == "zero":
                out[col] = out[col].fillna(0)
            elif numeric_strategy == "mean":
                out[col] = out[col].fillna(out[col].mean())
            else:
                out[col] = out[col].fillna(out[col].median())
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            # Dates: forward-fill in file order, else median date.
            out[col] = out[col].ffill().bfill()
        else:
            if categorical_strategy == "drop":
                drop_rows_mask |= out[col].isna()
            elif categorical_strategy == "unknown":
                out[col] = out[col].fillna("Unknown")
            else:
                mode = out[col].mode(dropna=True)
                out[col] = out[col].fillna(mode.iloc[0] if len(mode) else "Unknown")
    if drop_rows_mask.any():
        out = out.loc[~drop_rows_mask].reset_index(drop=True)
        log.steps.append(f"Dropped {int(drop_rows_mask.sum())} rows with "
                         "missing values (strategy=drop).")
    log.steps.append(f"Imputed missing values "
                     f"(numeric={numeric_strategy}, categorical={categorical_strategy}).")

    # --- outliers (IQR) ---------------------------------------------------- #
    if outlier_method != "none":
        numeric_cols = out.select_dtypes(include="number").columns
        remove_mask = pd.Series(False, index=out.index)
        for col in numeric_cols:
            q1, q3 = out[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr == 0 or pd.isna(iqr):
                continue
            lo, hi = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
            mask = (out[col] < lo) | (out[col] > hi)
            n = int(mask.sum())
            if n == 0:
                continue
            log.outliers_capped[col] = n
            if outlier_method == "cap":
                out[col] = out[col].clip(lower=lo, upper=hi)
            else:
                remove_mask |= mask
        if outlier_method == "remove" and remove_mask.any():
            out = out.loc[~remove_mask].reset_index(drop=True)
        if log.outliers_capped:
            verb = "Capped" if outlier_method == "cap" else "Removed rows with"
            log.steps.append(f"{verb} IQR outliers in "
                             f"{len(log.outliers_capped)} numeric column(s).")

    # --- tidy dtypes ------------------------------------------------------- #
    for col in out.columns:
        if str(out[col].dtype) == "string":
            out[col] = out[col].astype(object)
        if str(out[col].dtype) in {"Float64", "Int64"} and out[col].notna().all():
            out[col] = out[col].astype("float64")  # plain float: seaborn-safe
        if pd.api.types.is_float_dtype(out[col]) and out[col].notna().all() \
                and (out[col] % 1 == 0).all():
            out[col] = out[col].astype("int64")

    log.rows_after, log.cols_after = len(out), out.shape[1]
    log.missing_after = int(out.isna().sum().sum())
    return out, log


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return a structured EDA summary dict (also printable via format_summary)."""
    numeric = df.select_dtypes(include="number")
    categorical = df.select_dtypes(include=["object", "category", "bool"])
    dates = df.select_dtypes(include="datetime64")

    summary: dict[str, Any] = {
        "shape": df.shape,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": df.isna().sum().to_dict(),
        "missing_pct_per_column": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": list(numeric.columns),
        "categorical_columns": list(categorical.columns),
        "datetime_columns": list(dates.columns),
        "numeric_stats": numeric.describe().T.round(2) if not numeric.empty else None,
        "categorical_top": {
            c: df[c].value_counts(dropna=False).head(5).to_dict()
            for c in categorical.columns
        },
        "correlations": None,
    }
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        summary["correlations"] = corr.round(2)
        pairs = (
            corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
            .stack().rename("r").reset_index()
        )
        pairs["abs_r"] = pairs["r"].abs()
        summary["top_correlations"] = (
            pairs.sort_values("abs_r", ascending=False).head(5)
            .drop(columns="abs_r").values.tolist()
        )
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    rows, cols = summary["shape"]
    lines = [f"Shape: {rows} rows x {cols} columns",
             f"Duplicate rows: {summary['duplicate_rows']}",
             f"Numeric: {summary['numeric_columns']}",
             f"Categorical: {summary['categorical_columns']}",
             f"Datetime: {summary['datetime_columns']}", ""]
    if summary["numeric_stats"] is not None:
        lines += ["Numeric statistics:", summary["numeric_stats"].to_string(), ""]
    if summary.get("top_correlations"):
        lines.append("Strongest correlations:")
        for a, b, r in summary["top_correlations"]:
            lines.append(f"  {a} vs {b}: r = {r:.2f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Plots (each returns a Figure; save with fig.savefig(...) if needed)
# --------------------------------------------------------------------------- #
def plot_missing(df: pd.DataFrame) -> plt.Figure:
    pct = (df.isna().mean() * 100).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.45 * len(pct))))
    colours = [GOLD if v > 0 else CYAN for v in pct]
    ax.barh(pct.index, pct.values, color=colours, edgecolor=NAVY, linewidth=0.6)
    for i, v in enumerate(pct.values):
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=10)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing values by column")
    ax.set_xlim(0, max(10, pct.max() * 1.18))
    fig.tight_layout()
    return fig


def plot_distributions(df: pd.DataFrame, max_cols: int = 6) -> plt.Figure:
    numeric = df.select_dtypes(include="number").columns[:max_cols]
    n = max(len(numeric), 1)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), squeeze=False)
    for ax, col in zip(axes[0], numeric):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color=CYAN,
                     edgecolor=NAVY, linewidth=0.4)
        ax.axvline(df[col].median(), color=GOLD, linestyle="--",
                   label=f"median={df[col].median():,.1f}")
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("Numeric distributions (after cleaning)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure | None:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(numeric.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    return fig


def plot_categorical_counts(df: pd.DataFrame, max_cols: int = 3,
                            top_n: int = 8) -> plt.Figure | None:
    cats = [c for c in df.select_dtypes(include=["object", "category"]).columns
            if 1 < df[c].nunique() <= 30][:max_cols]
    if not cats:
        return None
    fig, axes = plt.subplots(1, len(cats), figsize=(4.2 * len(cats), 3.8),
                             squeeze=False)
    for ax, col in zip(axes[0], cats):
        counts = df[col].value_counts().head(top_n)
        sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax,
                    color=CYAN, edgecolor=NAVY, linewidth=0.5)
        ax.set_title(f"{col} (top {len(counts)})")
        ax.set_xlabel("count")
    fig.tight_layout()
    return fig


def plot_monthly_trend(df: pd.DataFrame) -> plt.Figure | None:
    """If there's a date column + a money-ish numeric column, plot monthly sum."""
    dates = df.select_dtypes(include="datetime64").columns
    numeric = df.select_dtypes(include="number").columns
    if len(dates) == 0 or len(numeric) == 0:
        return None
    date_col = dates[0]
    # Prefer a total/revenue column over a per-unit price column.
    value_col = next(
        (c for key in ("total", "revenue", "sales", "amount", "price")
         for c in numeric if key in c),
        numeric[-1])
    monthly = (df.dropna(subset=[date_col])
                 .set_index(date_col)[value_col]
                 .resample("M").sum())  # "M" works on pandas >=1.1 ("ME" is 2.2+)
    if len(monthly) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(monthly.index, monthly.values, marker="o", color=NAVY, linewidth=2)
    ax.fill_between(monthly.index, monthly.values, alpha=0.18, color=CYAN)
    for x, y in zip(monthly.index, monthly.values):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set_title(f"Monthly {value_col} trend")
    ax.set_ylabel(value_col)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Insights + PDF report
# --------------------------------------------------------------------------- #
def _written_insights(raw: pd.DataFrame, clean: pd.DataFrame,
                      log: CleaningLog) -> list[str]:
    insights: list[str] = []
    insights.append(
        f"The raw file had {log.rows_before:,} rows and {log.cols_before} columns; "
        f"after cleaning it has {log.rows_after:,} rows and {log.cols_after} columns "
        f"with {log.missing_after} missing cells remaining.")
    if log.duplicates_removed:
        insights.append(f"{log.duplicates_removed} exact duplicate rows were removed — "
                        "duplicates silently inflate totals, so this step matters "
                        "before any aggregation.")
    if log.types_fixed:
        insights.append("Type fixes were needed for: " +
                        ", ".join(f"{c} ({t})" for c, t in log.types_fixed.items()) +
                        ". Values like '₹1,299' or mixed date formats cannot be "
                        "analysed until they are real numbers/dates.")
    if log.outliers_capped:
        insights.append("IQR outlier capping affected: " +
                        ", ".join(f"{c} ({n} values)" for c, n in log.outliers_capped.items()) +
                        ". Capping (winsorising) keeps the rows but stops a few "
                        "extreme values from distorting averages.")

    summary = eda_summary(clean)
    for a, b, r in summary.get("top_correlations", [])[:3]:
        strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
        direction = "positive" if r > 0 else "negative"
        insights.append(f"{a} and {b} show a {strength} {direction} correlation "
                        f"(r = {r:.2f}). Correlation is not causation, but it is a "
                        "good candidate feature relationship for modelling.")
    for col, top in list(summary["categorical_top"].items())[:3]:
        if top:
            value, count = next(iter(top.items()))
            share = count / max(len(clean), 1) * 100
            insights.append(f"In '{col}', the most common value is '{value}' "
                            f"({count:,} rows, {share:.1f}% of the data).")
    numeric = clean.select_dtypes(include="number")
    for col in numeric.columns[:4]:
        skew = clean[col].skew()
        if abs(skew) > 1:
            insights.append(f"'{col}' is highly skewed (skew = {skew:.2f}); the median "
                            f"({clean[col].median():,.2f}) describes a typical value "
                            f"better than the mean ({clean[col].mean():,.2f}).")
    return insights


def _text_page(pdf: PdfPages, title: str, body: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.94, title, fontsize=19, fontweight="bold", color=NAVY)
    fig.text(0.08, 0.925, "─" * 72, fontsize=10, color=GOLD)
    wrapped = "\n".join(
        textwrap.fill(line, width=96) if line.strip() else ""
        for line in body.split("\n")
    )
    fig.text(0.08, 0.90, wrapped, fontsize=10.5, va="top", family="DejaVu Sans",
             linespacing=1.55)
    pdf.savefig(fig)
    plt.close(fig)


def generate_report(raw: pd.DataFrame, clean: pd.DataFrame, log: CleaningLog,
                    out_path: str | Path,
                    title: str = "Data Cleaning & EDA — Insights Report",
                    author: str = "Kishore V R") -> Path:
    """Write a multi-page PDF: cover, cleaning log, insights, charts, stats."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = eda_summary(clean)
    insights = _written_insights(raw, clean, log)

    with PdfPages(out_path) as pdf:
        _text_page(pdf, title,
                   f"Author: {author}\n"
                   "Sapphire IQ AI/ML Internship — Project 1: "
                   "Build a Data Cleaning & EDA Toolkit\n\n"
                   f"Dataset: {log.rows_before:,} raw rows x {log.cols_before} columns "
                   f"-> {log.rows_after:,} cleaned rows x {log.cols_after} columns.\n\n"
                   "What this report contains\n"
                   "  1. Cleaning log — every change the toolkit made, and why.\n"
                   "  2. Written insights — findings in plain language.\n"
                   "  3. Charts — missing values, distributions, correlations,\n"
                   "     category counts and monthly trend.\n"
                   "  4. Summary statistics table.\n\n"
                   "Tools: Python, pandas, NumPy, Matplotlib, Seaborn.")

        _text_page(pdf, "1 · Cleaning log", log.summary())

        _text_page(pdf, "2 · Written insights",
                   "\n\n".join(f"• {i}" for i in insights))

        for fig in (plot_missing(raw), plot_distributions(clean),
                    plot_correlation_heatmap(clean),
                    plot_categorical_counts(clean), plot_monthly_trend(clean)):
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)

        stats = summary["numeric_stats"]
        _text_page(pdf, "3 · Summary statistics",
                   format_summary(summary) if stats is not None
                   else "No numeric columns found.")
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean a messy CSV and generate an EDA insights PDF.")
    parser.add_argument("input", help="Path to the messy CSV")
    parser.add_argument("--out", default="cleaned.csv", help="Cleaned CSV path")
    parser.add_argument("--report", default="insights.pdf", help="PDF report path")
    parser.add_argument("--numeric-strategy", default="median",
                        choices=["median", "mean", "zero", "drop"])
    parser.add_argument("--categorical-strategy", default="mode",
                        choices=["mode", "unknown", "drop"])
    parser.add_argument("--outlier-method", default="cap",
                        choices=["cap", "remove", "none"])
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.input)
    clean, log = clean_dataframe(
        raw, numeric_strategy=args.numeric_strategy,
        categorical_strategy=args.categorical_strategy,
        outlier_method=args.outlier_method)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.out, index=False)
    generate_report(raw, clean, log, args.report)
    print(log.summary())
    print(f"\nCleaned CSV : {args.out}  ({len(clean)} rows)")
    print(f"PDF report  : {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
