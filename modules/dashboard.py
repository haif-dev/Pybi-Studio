import json
import html
import pandas as pd
from modules.visualizer import compute_kpi, build_chart


def export_config_json(items: list[dict]) -> str:
    """Serializes pinned dashboard items to a formatted JSON string."""
    return json.dumps(items, indent=2)


def load_config_json(uploaded_json) -> list[dict]:
    """Loads and validates a dashboard configuration JSON file."""
    data = json.load(uploaded_json)
    if not isinstance(data, list):
        raise ValueError("Invalid dashboard config: expected a list of items.")
    return data


def export_cleaned_csv(df: pd.DataFrame) -> bytes:
    """Converts the active DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def generate_html_report(df: pd.DataFrame, items: list[dict], title: str = "PyBI Studio Report") -> str:
    """
    Builds a standalone, interactive HTML report containing all pinned KPIs and Plotly charts.
    Uses Plotly CDN so the file stays lightweight and works in any browser.
    """
    safe_title = html.escape(title)
    kpis = [item for item in items if item.get("kind") == "kpi"]
    charts = [item for item in items if item.get("kind") == "chart"]

    kpi_html_parts = []
    for kpi in kpis:
        col = kpi.get("column")
        agg = kpi.get("agg")
        label = html.escape(kpi.get("title", f"{agg} of {col}"))
        if col in df.columns:
            val = compute_kpi(df, col, agg)
            val_str = f"{val:,.2f}"
        else:
            val_str = "N/A (Column missing)"

        kpi_html_parts.append(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val_str}</div>
            </div>
            """
        )

    chart_html_parts = []
    for idx, chart_cfg in enumerate(charts):
        try:
            fig = build_chart(df, chart_cfg)
            fig.update_layout(autosize=True, width=None)
            chart_div = fig.to_html(
                full_html=False,
                include_plotlyjs=False,
                default_width="100%",
                default_height="420px",
                config={"responsive": True},
            )
            chart_html_parts.append(f'<div class="chart-card">{chart_div}</div>')
        except Exception as e:
            err_msg = html.escape(str(e))
            chart_html_parts.append(f'<div class="chart-card"><p>Could not render chart: {err_msg}</p></div>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{safe_title}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; background: #f8f9fa; color: #222; }}
        h1 {{ margin-bottom: 4px; }}
        .meta {{ color: #666; margin-bottom: 24px; }}
        .kpi-grid {{ display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 24px; }}
        .kpi-card {{ background: #fff; padding: 16px 24px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); min-width: 180px; }}
        .kpi-label {{ font-size: 14px; color: #666; }}
        .kpi-value {{ font-size: 26px; font-weight: bold; margin-top: 6px; }}
        .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 20px; }}
        .chart-card {{ background: #fff; padding: 16px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); min-width: 0; overflow: hidden; }}
        .chart-card .plotly-graph-div {{ width: 100% !important; }}
    </style>
</head>
<body>
    <h1>{safe_title}</h1>
    <div class="meta">Dataset shape: {df.shape[0]:,} rows &times; {df.shape[1]:,} columns</div>
    <div class="kpi-grid">{''.join(kpi_html_parts)}</div>
    <div class="chart-grid">{''.join(chart_html_parts)}</div>
    <script>
        window.addEventListener('load', function() {{
            setTimeout(function() {{
                window.dispatchEvent(new Event('resize'));
            }}, 150);
        }});
    </script>
</body>
</html>"""