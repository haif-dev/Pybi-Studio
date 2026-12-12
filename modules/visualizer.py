import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Filters the DataFrame based on a dictionary of active column filters:
      - Numeric: (min_val, max_val)
      - Categorical: list of selected values
      - Datetime: (start_date, end_date)
    """
    filtered = df.copy()

    for col, condition in filters.items():
        if col not in filtered.columns or condition is None:
            continue

        if pd.api.types.is_datetime64_any_dtype(filtered[col]):
            start_dt, end_dt = condition
            filtered = filtered[
                (filtered[col] >= pd.to_datetime(start_dt))
                & (filtered[col] <= pd.to_datetime(end_dt))
            ]
        elif pd.api.types.is_numeric_dtype(filtered[col]) and not pd.api.types.is_bool_dtype(filtered[col]):
            min_val, max_val = condition
            filtered = filtered[(filtered[col] >= min_val) & (filtered[col] <= max_val)]
        else:
            if len(condition) > 0:
                filtered = filtered[filtered[col].isin(condition)]

    return filtered


def compute_kpi(df: pd.DataFrame, column: str, agg: str) -> float:
    """Computes a single summary indicator for a numeric column."""
    series = df[column].dropna()
    if series.empty:
        return 0.0

    agg_map = {
        "Sum": series.sum,
        "Mean": series.mean,
        "Median": series.median,
        "Min": series.min,
        "Max": series.max,
        "Count": series.count,
    }
    if agg not in agg_map:
        raise ValueError(f"Unsupported aggregation: {agg}")

    return float(agg_map[agg]())


def build_chart(df: pd.DataFrame, config: dict) -> go.Figure:
    """
    Builds a Plotly figure from a standardized config dictionary:
    {
        'chart_type': str,
        'x': str | None,
        'y': str | None,
        'color': str | None,
        'agg': str,
        'title': str,
    }
    """
    chart_type = config.get("chart_type")
    x = config.get("x")
    y = config.get("y")
    color = config.get("color")
    agg = config.get("agg", "None")
    title = config.get("title") or f"{chart_type} Chart"

    if chart_type == "Correlation Heatmap":
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] < 2:
            raise ValueError("Need at least 2 numeric columns for a correlation heatmap.")
        corr = num_df.corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=title,
        )
        return fig

    plot_df = df.copy()

    # Optional grouping/aggregation for Bar, Line, and Pie charts
    if chart_type in ("Bar", "Line", "Pie") and agg != "None" and x and y:
        group_cols = [x] + ([color] if color and color != x else [])
        agg_func = agg.lower()
        plot_df = plot_df.groupby(group_cols, dropna=False)[y].agg(agg_func).reset_index()

    if chart_type == "Bar":
        fig = px.bar(plot_df, x=x, y=y, color=color, title=title, barmode="group")
    elif chart_type == "Line":
        if x:
            plot_df = plot_df.sort_values(by=x)
        fig = px.line(plot_df, x=x, y=y, color=color, title=title, markers=True)
    elif chart_type == "Scatter":
        fig = px.scatter(plot_df, x=x, y=y, color=color, title=title)
    elif chart_type == "Histogram":
        fig = px.histogram(plot_df, x=x, color=color, title=title, marginal="box")
    elif chart_type == "Box":
        fig = px.box(plot_df, x=x, y=y, color=color, title=title)
    elif chart_type == "Pie":
        fig = px.pie(plot_df, names=x, values=y, title=title, hole=0.35)
    else:
        raise ValueError(f"Unsupported chart type: {chart_type}")

    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=50, b=20))
    return fig