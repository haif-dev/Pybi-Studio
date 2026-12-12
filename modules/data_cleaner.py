import pandas as pd


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Removes exact duplicate rows and returns (cleaned_df, num_removed)."""
    before = len(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(cleaned)
    return cleaned, removed


def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Drops the selected columns from the DataFrame."""
    return df.drop(columns=columns, errors="ignore")


def handle_missing_values(
    df: pd.DataFrame,
    column: str,
    strategy: str,
    custom_value: str | None = None,
) -> pd.DataFrame:
    """
    Handles missing values in a single column using the chosen strategy:
    'drop_rows', 'mean', 'median', 'mode', or 'custom'.
    """
    cleaned = df.copy()

    if strategy == "drop_rows":
        cleaned = cleaned.dropna(subset=[column]).reset_index(drop=True)
    elif strategy == "mean":
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].mean())
        else:
            raise ValueError(f"Column '{column}' is not numeric; cannot fill with mean.")
    elif strategy == "median":
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        else:
            raise ValueError(f"Column '{column}' is not numeric; cannot fill with median.")
    elif strategy == "mode":
        mode_vals = cleaned[column].mode(dropna=True)
        if not mode_vals.empty:
            cleaned[column] = cleaned[column].fillna(mode_vals.iloc[0])
    elif strategy == "custom":
        cleaned[column] = cleaned[column].fillna(custom_value)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return cleaned


def generate_cleaning_script(cleaning_log: list[dict], file_name: str) -> str:
    """
    Generates a standalone, runnable Python/pandas script that reproduces
    all logged cleaning steps in order.
    """
    lines = [
        "import pandas as pd",
        "",
        f'file_name = "{file_name}"',
        f'df = pd.read_csv(file_name)',  # assumes CSV; user can adjust for Excel
        "",
        "# --- Applied Cleaning Steps ---",
    ]

    for step in cleaning_log:
        action = step.get("action", "")
        params = step.get("params", {})
        desc = step.get("description", "")

        lines.append(f"# Step: {desc}")

        if action == "drop_duplicates":
            lines.append("df = df.drop_duplicates().reset_index(drop=True)")
        elif action == "drop_columns":
            cols = params.get("columns", [])
            cols_repr = ", ".join(repr(c) for c in cols)
            lines.append(f"df = df.drop(columns=[{cols_repr}], errors='ignore')")
        elif action == "handle_missing_values":
            column = params.get("column", "")
            strategy = params.get("strategy", "")
            custom_val = params.get("custom_value", None)
            if strategy == "drop_rows":
                lines.append(f"df = df.dropna(subset=[{repr(column)}]).reset_index(drop=True)")
            elif strategy == "mean":
                lines.append(f"df[{repr(column)}] = df[{repr(column)}].fillna(df[{repr(column)}].mean())")
            elif strategy == "median":
                lines.append(f"df[{repr(column)}] = df[{repr(column)}].fillna(df[{repr(column)}].median())")
            elif strategy == "mode":
                lines.append(f"df[{repr(column)}] = df[{repr(column)}].fillna(df[{repr(column)}].mode(dropna=True).iloc[0])")
            elif strategy == "custom":
                lines.append(f"df[{repr(column)}] = df[{repr(column)}].fillna({repr(custom_val)})")
        elif action == "convert_column_type":
            column = params.get("column", "")
            target_type = params.get("target_type", "")
            if target_type == "numeric":
                lines.append(f"df[{repr(column)}] = pd.to_numeric(df[{repr(column)}], errors='coerce')")
            elif target_type == "datetime":
                lines.append(f"df[{repr(column)}] = pd.to_datetime(df[{repr(column)}], errors='coerce')")
            elif target_type == "categorical":
                lines.append(f"df[{repr(column)}] = df[{repr(column)}].astype(str)")

        lines.append("")

    lines.append("# --- End of Cleaning Script ---")
    lines.append("print(f'Cleaned dataset shape: {df.shape}')")
    lines.append('df.to_csv("cleaned_" + file_name, index=False)')

    return "\n".join(lines)


def convert_column_type(df: pd.DataFrame, column: str, target_type: str) -> pd.DataFrame:
    """
    Casts a column to 'numeric', 'datetime', or 'categorical' (string).
    Uses errors='coerce' for numeric/datetime so invalid values become NaN instead of crashing.
    """
    cleaned = df.copy()

    if target_type == "numeric":
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    elif target_type == "datetime":
        cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
    elif target_type == "categorical":
        cleaned[column] = cleaned[column].astype(str)
    else:
        raise ValueError(f"Unsupported target type: {target_type}")

    return cleaned