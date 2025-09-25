#!/usr/bin/env python3
"""
911 Call Data Analysis
Saves summary tables and plots to /mnt/data/911_analysis_outputs

Usage:
    python /mnt/data/911_analysis.py

Expectations:
    - Input CSV at /mnt/data/911.csv
    - Outputs saved to /mnt/data/911_analysis_outputs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

DATA_PATH = Path("/mnt/data/911.csv")
OUTPUT_DIR = Path("/mnt/data/911_analysis_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    if not DATA_PATH.exists():
        print(f"Error: Expected dataset at {DATA_PATH} but it was not found.", file=sys.stderr)
        print("Please upload 911.csv to /mnt/data and retry.", file=sys.stderr)
        sys.exit(1)

    # 1. Load data
    df = pd.read_csv(DATA_PATH)
    info = {"rows": df.shape[0], "columns": df.shape[1], "columns_list": df.columns.tolist()}

    # 2. Cleaning & type conversion
    df.columns = [c.strip() for c in df.columns]

    for col in ["lat", "lng"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "timeStamp" in df.columns:
        df["timeStamp"] = pd.to_datetime(df["timeStamp"], errors="coerce")
    else:
        for alt in ["timestamp", "date", "datetime"]:
            if alt in df.columns:
                df["timeStamp"] = pd.to_datetime(df[alt], errors="coerce")
                break

    # Guard: if timeStamp not found or all NaT
    if "timeStamp" not in df.columns or df["timeStamp"].isna().all():
        print("Error: No valid timestamp column found after parsing. Ensure the dataset contains a valid time column.", file=sys.stderr)
        sys.exit(1)

    df["year"] = df["timeStamp"].dt.year
    df["month"] = df["timeStamp"].dt.month
    df["day"] = df["timeStamp"].dt.day
    df["hour"] = df["timeStamp"].dt.hour
    # .dt.day_name may return NaN for NaT; safe fill
    df["dayofweek"] = df["timeStamp"].dt.day_name()

    if "zip" in df.columns:
        df["zip"] = df["zip"].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})
        df["zip"] = df["zip"].str.extract(r'(\d{5})', expand=False)

    if "twp" in df.columns:
        df["twp"] = df["twp"].astype(str).str.strip()

    # 3. Missing values summary
    missing_summary = df.isnull().sum().to_frame("missing_count").sort_values("missing_count", ascending=False)
    missing_summary["missing_pct"] = missing_summary["missing_count"] / df.shape[0]

    # Drop rows without timeStamp (temporal analyses require timestamps)
    df = df.dropna(subset=["timeStamp"]).copy()

    # 4. Extract 'reason' from title field (pattern: "REASON: DETAILS")
    if "title" in df.columns:
        df["reason"] = df["title"].astype(str).apply(lambda x: x.split(":")[0].strip())
    else:
        df["reason"] = np.nan

    # 5. Basic analyses
    top_zip = df["zip"].value_counts().head(10).rename_axis("zip").reset_index(name="call_count")
    top_twp = df["twp"].value_counts().head(10).rename_axis("twp").reset_index(name="call_count")
    top_reasons = df["reason"].value_counts().head(15).rename_axis("reason").reset_index(name="count")

    by_hour = df.groupby("hour").size().rename("count").reset_index()
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    # Group then reindex to ensure consistent order even if some days missing
    by_dayofweek = df.groupby("dayofweek").size().rename("count").reindex(dow_order).fillna(0).reset_index()
    by_month = df.groupby("month").size().rename("count").reset_index()

    # Crosstab reasons by zip for top zips
    reasons_by_zip = pd.crosstab(df["zip"], df["reason"])
    top_zip_list = top_zip["zip"].tolist()
    reasons_by_top_zips = reasons_by_zip.loc[reasons_by_zip.index.intersection(top_zip_list)]

    # 6. Geospatial sample (to avoid plotting millions of points)
    geo_df = df.dropna(subset=["lat", "lng"]).copy()
    SAMPLE_LIMIT = 50000
    if geo_df.shape[0] > SAMPLE_LIMIT:
        geo_sample = geo_df.sample(SAMPLE_LIMIT, random_state=42)
    else:
        geo_sample = geo_df.copy()

    # 7. Save summary tables
    top_zip.to_csv(OUTPUT_DIR / "top_zip_codes.csv", index=False)
    top_twp.to_csv(OUTPUT_DIR / "top_townships.csv", index=False)
    top_reasons.to_csv(OUTPUT_DIR / "top_reasons.csv", index=False)
    missing_summary.to_csv(OUTPUT_DIR / "missing_summary.csv")
    by_hour.to_csv(OUTPUT_DIR / "calls_by_hour.csv", index=False)
    by_dayofweek.to_csv(OUTPUT_DIR / "calls_by_dayofweek.csv", index=False)
    by_month.to_csv(OUTPUT_DIR / "calls_by_month.csv", index=False)
    reasons_by_top_zips.to_csv(OUTPUT_DIR / "reasons_by_top_zips.csv")

    # 8. Create plots
    plt.style.use('default')  # do not force custom styles

    # Plot 1: Top zip codes bar chart
    plt.figure(figsize=(10,6))
    plt.bar(top_zip["zip"].astype(str), top_zip["call_count"])
    plt.title("Top 10 Zip Codes by 911 Call Count")
    plt.xlabel("Zip Code")
    plt.ylabel("Number of Calls")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_zip_codes.png")
    plt.close()

    # Plot 2: Top townships bar chart
    plt.figure(figsize=(10,6))
    plt.bar(top_twp["twp"].astype(str), top_twp["call_count"])
    plt.title("Top 10 Townships by 911 Call Count")
    plt.xlabel("Township")
    plt.ylabel("Number of Calls")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_townships.png")
    plt.close()

    # Plot 3: Top reasons bar chart
    plt.figure(figsize=(10,6))
    plt.bar(top_reasons["reason"].astype(str), top_reasons["count"])
    plt.title("Top 15 Reasons for 911 Calls")
    plt.xlabel("Reason")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_reasons.png")
    plt.close()

    # Plot 4: Calls by hour
    plt.figure(figsize=(10,6))
    plt.plot(by_hour["hour"], by_hour["count"], marker='o')
    plt.title("911 Calls by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Number of Calls")
    plt.xticks(range(0,24))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "calls_by_hour.png")
    plt.close()

    # Plot 5: Calls by day of week
    plt.figure(figsize=(10,6))
    plt.plot(by_dayofweek["dayofweek"], by_dayofweek["count"], marker='o')
    plt.title("911 Calls by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Number of Calls")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "calls_by_dayofweek.png")
    plt.close()

    # Plot 6: Calls by month
    plt.figure(figsize=(10,6))
    plt.plot(by_month["month"], by_month["count"], marker='o')
    plt.title("911 Calls by Month")
    plt.xlabel("Month")
    plt.ylabel("Number of Calls")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "calls_by_month.png")
    plt.close()

    # Plot 7: Geospatial scatter (lat vs lng)
    if not geo_sample.empty:
        plt.figure(figsize=(8,8))
        plt.scatter(geo_sample["lng"], geo_sample["lat"], s=1, alpha=0.4)
        plt.title("Geospatial Distribution of 911 Calls (sample)")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "geospatial_scatter.png")
        plt.close()

    # 9. Save a textual summary
    summary_text = f\"\"\"\n911 Call Data Analysis Summary\nRows loaded: {info['rows']}\nColumns: {info['columns']}\nTop columns: {', '.join(info['columns_list'][:6])}\n\nTop 10 Zip Codes (by calls):\n{top_zip.to_string(index=False)}\n\nTop 10 Townships (by calls):\n{top_twp.to_string(index=False)}\n\nTop 10 Reasons (by count):\n{top_reasons.to_string(index=False)}\n\nMissing values summary saved to missing_summary.csv\nPlots saved to {OUTPUT_DIR}\n\"\"\"\n    with open(OUTPUT_DIR / \"summary.txt\", \"w\") as f:\n        f.write(summary_text)\n\n    # Print top-line insights\n    print(\"Created outputs in:\", OUTPUT_DIR)\n    print(\"Top 3 zip codes:\")\n    print(top_zip.head(3).to_string(index=False))\n    print(\"\\nTop 4 townships:\")\n    print(top_twp.head(4).to_string(index=False))\n\nif __name__ == '__main__':\n    main()\n