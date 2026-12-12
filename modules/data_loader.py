import pandas as pd
import numpy as np
from pathlib import Path


def load_data(uploaded_file) -> pd.DataFrame:
    """
    Loads a CSV or Excel file into a pandas DataFrame.
    Accepts either a Streamlit UploadedFile object or a local file path (str/Path).
    Includes fallback encoding handling for CSV files.
    """
    # Determine filename and read function based on input type
    if isinstance(uploaded_file, (str, Path)):
        filename = str(uploaded_file).lower()
        if filename.endswith(".csv"):
            try:
                return pd.read_csv(uploaded_file)
            except Exception:
                return pd.read_csv(
                    uploaded_file, sep=None, engine="python", encoding="latin-1"
                )
        elif filename.endswith((".xlsx", ".xls")):
            return pd.read_excel(uploaded_file)
        else:
            raise ValueError("Unsupported file format. Please use a .csv or .xlsx file.")
    else:
        # Streamlit UploadedFile object
        filename = uploaded_file.name.lower()

        if filename.endswith(".csv"):
            try:
                return pd.read_csv(uploaded_file)
            except Exception:
                uploaded_file.seek(0)
                return pd.read_csv(
                    uploaded_file, sep=None, engine="python", encoding="latin-1"
                )

        elif filename.endswith((".xlsx", ".xls")):
            return pd.read_excel(uploaded_file)

        else:
            raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Dynamically categorizes DataFrame columns into numeric, categorical, and datetime.
    Booleans are treated as categorical to avoid misleading numeric aggregations.
    """
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
        elif pd.api.types.is_bool_dtype(df[col]):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
    }


def get_smart_insights(df: pd.DataFrame) -> dict:
    """
    Returns smart analyst insights:
      - top_correlations: top 3 numeric column pairs with highest |r| (excluding self-correlations).
      - outliers: dict of numeric columns with IQR outlier counts (count > 0 only).
      - id_like_cols: columns where nunique()/len(df) >= 0.95 and dtype is object/string or integer.
    """
    insights = {
        "top_correlations": [],
        "outliers": {},
        "id_like_cols": [],
    }

    # --- Top correlations among numeric columns ---
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(num_cols) >= 2:
        corr_matrix = df[num_cols].corr().abs()
        # Upper triangle excluding diagonal
        pairs = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                col_a = num_cols[i]
                col_b = num_cols[j]
                r = corr_matrix.loc[col_a, col_b]
                pairs.append((col_a, col_b, float(r)))
        pairs.sort(key=lambda x: x[2], reverse=True)
        insights["top_correlations"] = pairs[:3]

    # --- IQR-based outlier counts ---
    for col in num_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out_count = int(((series < lower) | (series > upper)).sum())
        if out_count > 0:
            insights["outliers"][col] = out_count

    # --- ID-like columns ---
    total_rows = len(df)
    if total_rows > 0:
        for col in df.columns:
            unique_ratio = df[col].nunique(dropna=True) / total_rows
            dtype = df[col].dtype
            is_obj_or_int = (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or pd.api.types.is_integer_dtype(dtype)
            )
            if unique_ratio >= 0.95 and is_obj_or_int:
                insights["id_like_cols"].append(col)

    return insights


def get_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a per-column data quality summary table.
    """
    total_rows = len(df)
    report_rows = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        unique_count = int(df[col].nunique(dropna=True))

        # Grab first non-null value as a preview sample
        non_null_vals = df[col].dropna()
        sample_val = str(non_null_vals.iloc[0]) if not non_null_vals.empty else "N/A"

        report_rows.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Missing Values": missing_count,
            "Missing (%)": missing_pct,
            "Unique Values": unique_count,
            "Sample Value": sample_val,
        })

    return pd.DataFrame(report_rows)