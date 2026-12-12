import pandas as pd
import streamlit as st
import os
from modules.data_loader import load_data, detect_column_types, get_quality_report, get_smart_insights
from modules.data_cleaner import (
    drop_duplicates,
    drop_columns,
    handle_missing_values,
    convert_column_type,
    generate_cleaning_script,
)
from modules.visualizer import apply_filters, compute_kpi, build_chart
from modules.dashboard import (
    export_config_json,
    load_config_json,
    export_cleaned_csv,
    generate_html_report,
)

import plotly.express as px
from modules.ml_engine import detect_task_type, train_and_evaluate, detect_ml_warnings, compare_models

st.set_page_config(
    page_title="PyBI Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Initialize Session State ---
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "df" not in st.session_state:
    st.session_state["df"] = None
if "file_name" not in st.session_state:
    st.session_state["file_name"] = None
if "dashboard_items" not in st.session_state:
    st.session_state["dashboard_items"] = []
if "cleaning_log" not in st.session_state:
    st.session_state["cleaning_log"] = []
if "ml_result" not in st.session_state:
    st.session_state["ml_result"] = None

# --- Sidebar: Upload & Navigation ---
with st.sidebar:
    st.title("PyBI Studio")
    st.caption("Self-Service Business Intelligence")

    uploaded_file = st.file_uploader(
        "Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Works with any tabular CSV or Excel file.",
    )

    # Load file only when a new file is uploaded
    if uploaded_file is not None and uploaded_file.name != st.session_state["file_name"]:
        try:
            loaded_df = load_data(uploaded_file)
            st.session_state["raw_df"] = loaded_df.copy()
            st.session_state["df"] = loaded_df.copy()
            st.session_state["file_name"] = uploaded_file.name
            st.session_state["dashboard_items"] = []
            st.session_state["cleaning_log"] = []
            st.session_state["ml_result"] = None
            st.session_state["demo_loaded"] = None
            st.success(f"Loaded: {uploaded_file.name}")
        except Exception as e:
            st.error(f"Error loading file: {e}")

    st.divider()

    # --- Built-in Demo Dataset Loader ---
    demo_options = {
        "None": None,
        "Business Sales (sample_data/business_sales.csv)": "sample_data/business_sales.csv",
        "Education Students (sample_data/education_students.csv)": "sample_data/education_students.csv",
        "Engineering Sensors (sample_data/engineering_sensors.csv)": "sample_data/engineering_sensors.csv",
    }
    demo_choice = st.selectbox(
        "Load Built-in Demo Dataset",
        options=list(demo_options.keys()),
        index=0,
        help="Load a sample dataset to explore PyBI Studio features.",
    )
    demo_path = demo_options[demo_choice]

    if demo_path is not None and st.session_state.get("demo_loaded") != demo_path:
        try:
            demo_df = load_data(demo_path)
            st.session_state["raw_df"] = demo_df.copy()
            st.session_state["df"] = demo_df.copy()
            st.session_state["file_name"] = os.path.basename(demo_path)
            st.session_state["dashboard_items"] = []
            st.session_state["cleaning_log"] = []
            st.session_state["ml_result"] = None
            st.session_state["demo_loaded"] = demo_path
            st.success(f"Loaded demo: {os.path.basename(demo_path)}")
            st.rerun()
        except Exception as e:
            st.error(f"Error loading demo dataset: {e}")
    elif demo_path is None:
        st.session_state["demo_loaded"] = None

    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "1. Data Overview",
            "2. Data Preparation",
            "3. Visual Explorer",
            "4. Dashboard & Export",
            "5. Machine Learning",
        ],
    )

    if st.session_state["df"] is not None:
        st.divider()
        if st.button("Reset to Original Data", use_container_width=True):
            st.session_state["df"] = st.session_state["raw_df"].copy()
            st.session_state["cleaning_log"] = []
            st.session_state["ml_result"] = None
            st.rerun()

# --- Main Workspace ---
if st.session_state["df"] is None:
    st.title("Welcome to PyBI Studio")
    st.info("Upload a CSV or Excel dataset from the sidebar to start exploring.")
    st.stop()

df = st.session_state["df"]
col_types = detect_column_types(df)

if page == "1. Data Overview":
    st.header("Data Overview & Quality Profile")
    st.caption(f"Active file: **{st.session_state['file_name']}**")

    # Top-level KPIs
    total_missing = int(df.isna().sum().sum())
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{df.shape[0]:,}")
    k2.metric("Columns", f"{df.shape[1]:,}")
    k3.metric("Missing Cells", f"{total_missing:,}", delta=f"{missing_pct:.1f}%", delta_color="inverse")
    k4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    st.divider()

    # Column Type Summary
    st.subheader("Detected Schema")
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Numeric ({len(col_types['numeric'])}):**")
    c1.write(col_types["numeric"] if col_types["numeric"] else "None")

    c2.write(f"**Categorical ({len(col_types['categorical'])}):**")
    c2.write(col_types["categorical"] if col_types["categorical"] else "None")

    c3.write(f"**Datetime ({len(col_types['datetime'])}):**")
    c3.write(col_types["datetime"] if col_types["datetime"] else "None")

    st.divider()

    # Tabbed Inspection Views
    tab1, tab2, tab3 = st.tabs(["Data Preview", "Quality Report", "Summary Statistics"])

    with tab1:
        n_rows = st.slider("Rows to preview", min_value=5, max_value=min(100, len(df)), value=min(10, len(df)))
        st.dataframe(df.head(n_rows), use_container_width=True)

    with tab2:
        quality_df = get_quality_report(df)
        st.dataframe(quality_df, use_container_width=True, hide_index=True)

    with tab3:
        if col_types["numeric"]:
            st.write("**Numeric Columns**")
            st.dataframe(df[col_types["numeric"]].describe().T, use_container_width=True)
        if col_types["categorical"]:
            st.write("**Categorical Columns**")
            st.dataframe(df[col_types["categorical"]].describe().T.astype(str), use_container_width=True)

    st.divider()

    # --- Smart Analyst Insights ---
    st.subheader("Smart Analyst Insights")
    insights = get_smart_insights(df)

    ins_c1, ins_c2, ins_c3 = st.columns(3)

    with ins_c1:
        st.write("**Top Correlations**")
        if insights["top_correlations"]:
            for col_a, col_b, r in insights["top_correlations"]:
                st.write(f"• {col_a} ↔ {col_b}: |r| = {r:.2f}")
        else:
            st.write("Not enough numeric columns.")

    with ins_c2:
        st.write("**Outlier Flags (IQR)**")
        if insights["outliers"]:
            for col, count in insights["outliers"].items():
                st.write(f"• {col}: {count} outliers")
        else:
            st.write("No significant outliers detected.")

    with ins_c3:
        st.write("**ID-like Columns**")
        if insights["id_like_cols"]:
            for col in insights["id_like_cols"]:
                st.write(f"• {col}")
        else:
            st.write("No ID-like columns detected.")

elif page == "2. Data Preparation":
    st.header("Data Preparation & Cleaning")
    st.caption("All changes apply to your active dataset. Use 'Reset to Original Data' in the sidebar to undo.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Current Rows", f"{len(df):,}")
    m2.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    m3.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    st.divider()

    tab_miss, tab_dup, tab_type, tab_cols = st.tabs([
        "Missing Values",
        "Duplicates",
        "Type Conversion",
        "Drop Columns",
    ])

    with tab_miss:
        cols_with_na = [c for c in df.columns if df[c].isna().sum() > 0]
        if not cols_with_na:
            st.success("No missing values remaining in the dataset.")
        else:
            target_col = st.selectbox("Select column with missing values", cols_with_na)
            na_count = int(df[target_col].isna().sum())
            st.write(f"**{target_col}** has **{na_count}** missing values (`{df[target_col].dtype}`).")

            is_num = target_col in col_types["numeric"]
            strategies = ["drop_rows", "mean", "median", "mode", "custom"] if is_num else ["drop_rows", "mode", "custom"]
            strategy = st.selectbox("Strategy", strategies)

            custom_val = None
            if strategy == "custom":
                custom_val = st.text_input("Custom fill value", value="Unknown")

            if st.button("Apply Missing Value Fix"):
                try:
                    st.session_state["df"] = handle_missing_values(df, target_col, strategy, custom_val)
                    st.session_state["cleaning_log"].append({
                        "action": "handle_missing_values",
                        "params": {"column": target_col, "strategy": strategy, "custom_value": custom_val},
                        "description": f"Handle missing values in '{target_col}' using '{strategy}'",
                    })
                    st.success(f"Applied '{strategy}' to '{target_col}'.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    with tab_dup:
        dup_count = int(df.duplicated().sum())
        if dup_count == 0:
            st.success("No duplicate rows found.")
        else:
            st.warning(f"Found **{dup_count}** exact duplicate rows.")
            if st.button("Remove Duplicate Rows"):
                cleaned_df, removed = drop_duplicates(df)
                st.session_state["df"] = cleaned_df
                st.session_state["cleaning_log"].append({
                    "action": "drop_duplicates",
                    "params": {},
                    "description": f"Remove {removed} duplicate rows",
                })
                st.success(f"Removed {removed} duplicate rows.")
                st.rerun()

    with tab_type:
        conv_col = st.selectbox("Select column to convert", df.columns)
        st.write(f"Current type: `{df[conv_col].dtype}`")
        target_type = st.selectbox("Convert to", ["datetime", "numeric", "categorical"])

        if st.button("Convert Column Type"):
            try:
                st.session_state["df"] = convert_column_type(df, conv_col, target_type)
                st.session_state["cleaning_log"].append({
                    "action": "convert_column_type",
                    "params": {"column": conv_col, "target_type": target_type},
                    "description": f"Convert '{conv_col}' to {target_type}",
                })
                st.success(f"Converted '{conv_col}' to {target_type}.")
                st.rerun()
            except Exception as e:
                st.error(str(e))

    with tab_cols:
        cols_to_drop = st.multiselect("Select columns to remove", df.columns)
        if st.button("Drop Selected Columns", disabled=len(cols_to_drop) == 0):
            st.session_state["df"] = drop_columns(df, cols_to_drop)
            st.session_state["cleaning_log"].append({
                "action": "drop_columns",
                "params": {"columns": cols_to_drop},
                "description": f"Drop columns: {', '.join(cols_to_drop)}",
            })
            st.success(f"Dropped: {', '.join(cols_to_drop)}")
            st.rerun()

    st.divider()

    # --- Applied Steps Panel ---
    st.subheader("Applied Steps")
    cleaning_log = st.session_state["cleaning_log"]
    if not cleaning_log:
        st.info("No cleaning steps applied yet.")
    else:
        for i, step in enumerate(cleaning_log, 1):
            st.write(f"{i}. {step['description']}")

        script = generate_cleaning_script(cleaning_log, st.session_state["file_name"] or "dataset.csv")
        st.download_button(
            "Download Cleaning Script (.py)",
            data=script,
            file_name="cleaning_script.py",
            mime="text/python",
            use_container_width=True,
        )

elif page == "3. Visual Explorer":
    st.header("Visual Explorer: Filters, KPIs & Charts")

    # --- Dynamic Filters ---
    with st.expander("Filter Data", expanded=False):
        filter_cols = st.multiselect("Select columns to filter on", df.columns)
        active_filters = {}

        for col in filter_cols:
            if col in col_types["datetime"]:
                min_d = df[col].dropna().min().date()
                max_d = df[col].dropna().max().date()
                if min_d < max_d:
                    active_filters[col] = st.date_input(f"{col} range", value=(min_d, max_d))
            elif col in col_types["numeric"]:
                min_v = float(df[col].dropna().min())
                max_v = float(df[col].dropna().max())
                if min_v < max_v:
                    active_filters[col] = st.slider(f"{col} range", min_v, max_v, (min_v, max_v))
            else:
                unique_vals = sorted(df[col].dropna().astype(str).unique().tolist())
                active_filters[col] = st.multiselect(f"{col} values", unique_vals, default=unique_vals)

    filtered_df = apply_filters(df, active_filters)
    st.caption(f"Showing **{len(filtered_df):,}** of **{len(df):,}** rows after filtering.")

    st.divider()

    # --- Summary Indicator (KPI) Builder ---
    st.subheader("Summary Indicator (KPI)")
    if col_types["numeric"]:
        k_col1, k_col2, k_col3, k_col4 = st.columns([2, 2, 2, 1])
        kpi_col = k_col1.selectbox("KPI Column", col_types["numeric"])
        kpi_agg = k_col2.selectbox("Aggregation", ["Sum", "Mean", "Median", "Min", "Max", "Count"])
        kpi_val = compute_kpi(filtered_df, kpi_col, kpi_agg)
        k_col3.metric(f"{kpi_agg} of {kpi_col}", f"{kpi_val:,.2f}")

        if k_col4.button("Pin KPI", use_container_width=True):
            st.session_state["dashboard_items"].append({
                "kind": "kpi",
                "column": kpi_col,
                "agg": kpi_agg,
                "title": f"{kpi_agg} of {kpi_col}",
            })
            st.success("KPI pinned to Dashboard!")
    else:
        st.info("No numeric columns available for KPIs.")

    st.divider()

    # --- Interactive Chart Builder ---
    st.subheader("Chart Builder")
    chart_type = st.selectbox(
        "Chart Type",
        ["Bar", "Line", "Scatter", "Histogram", "Box", "Pie", "Correlation Heatmap"],
    )

    c1, c2, c3, c4 = st.columns(4)
    all_cols = df.columns.tolist()
    num_cols = col_types["numeric"]

    x_col = None
    y_col = None
    color_col = None
    agg_choice = "None"

    if chart_type != "Correlation Heatmap":
        x_col = c1.selectbox("X-Axis / Category", all_cols)
        if chart_type != "Histogram":
            y_options = num_cols if num_cols else all_cols
            y_col = c2.selectbox("Y-Axis / Value", y_options)
        if chart_type != "Pie":
            color_choice = c3.selectbox("Color / Group By", ["None"] + all_cols)
            color_col = None if color_choice == "None" else color_choice
        if chart_type in ("Bar", "Line", "Pie"):
            agg_choice = c4.selectbox("Aggregation", ["Sum", "Mean", "Median", "Count", "None"])

    chart_title = st.text_input("Chart Title", value=f"{chart_type}: {y_col or x_col or 'Correlation'}")

    chart_config = {
        "kind": "chart",
        "chart_type": chart_type,
        "x": x_col,
        "y": y_col,
        "color": color_col,
        "agg": agg_choice,
        "title": chart_title,
    }

    try:
        fig = build_chart(filtered_df, chart_config)
        st.plotly_chart(fig, use_container_width=True)

        if st.button("Pin Chart to Dashboard"):
            st.session_state["dashboard_items"].append(chart_config)
            st.success(f"Pinned '{chart_title}' to Dashboard! ({len(st.session_state['dashboard_items'])} items total)")
    except Exception as e:
        st.warning(f"Could not render chart: {e}")
elif page == "4. Dashboard & Export":
    st.header("Analytical Dashboard & Export")

    items = st.session_state["dashboard_items"]

    # --- Dashboard Slicers (Filter All Visuals) ---
    with st.expander("Dashboard Slicers (Filter All Visuals)", expanded=False):
        slice_cols = st.multiselect("Select columns to slice on", df.columns)
        active_slicers = {}
        for col in slice_cols:
            if col in col_types["datetime"]:
                min_d = df[col].dropna().min().date()
                max_d = df[col].dropna().max().date()
                if min_d < max_d:
                    active_slicers[col] = st.date_input(f"{col} range", value=(min_d, max_d), key=f"slice_{col}")
            elif col in col_types["numeric"]:
                min_v = float(df[col].dropna().min())
                max_v = float(df[col].dropna().max())
                if min_v < max_v:
                    active_slicers[col] = st.slider(f"{col} range", min_v, max_v, (min_v, max_v), key=f"slice_{col}")
            else:
                unique_vals = sorted(df[col].dropna().astype(str).unique().tolist())
                active_slicers[col] = st.multiselect(f"{col} values", unique_vals, default=unique_vals, key=f"slice_{col}")

    filtered_df = apply_filters(df, active_slicers)
    if active_slicers:
        st.caption(f"Showing **{len(filtered_df):,}** of **{len(df):,}** rows after slicing.")

    # --- Top Bar: Reuse & Export Controls ---
    c_load, c_save, c_html, c_csv = st.columns(4)

    with c_load:
        uploaded_cfg = st.file_uploader("Load Dashboard (.json)", type=["json"], label_visibility="collapsed")
        if uploaded_cfg is not None:
            try:
                st.session_state["dashboard_items"] = load_config_json(uploaded_cfg)
                st.success("Dashboard config loaded!")
                st.rerun()
            except Exception as e:
                st.error(f"Invalid config: {e}")

    with c_save:
        st.download_button(
            "Save Config (.json)",
            data=export_config_json(items),
            file_name="pybi_dashboard_config.json",
            mime="application/json",
            disabled=len(items) == 0,
            use_container_width=True,
        )

    with c_html:
        if len(items) > 0:
            html_report = generate_html_report(
                filtered_df, items, title=f"PyBI Report - {st.session_state['file_name']}"
            )
        else:
            html_report = ""
        st.download_button(
            "Export Report (.html)",
            data=html_report,
            file_name="pybi_report.html",
            mime="text/html",
            disabled=len(items) == 0,
            use_container_width=True,
        )

    with c_csv:
        st.download_button(
            "Export Cleaned Data (.csv)",
            data=export_cleaned_csv(df),
            file_name=f"cleaned_{st.session_state['file_name']}",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()

    if not items:
        st.info("No items pinned yet. Go to **3. Visual Explorer** to pin KPIs and charts, or upload a saved `.json` config above.")
    else:
        if st.button("Clear Dashboard"):
            st.session_state["dashboard_items"] = []
            st.rerun()

        # --- Render Pinned KPIs ---
        kpis = [(i, item) for i, item in enumerate(items) if item.get("kind") == "kpi"]
        if kpis:
            st.subheader("Key Performance Indicators")
            kpi_cols = st.columns(min(4, len(kpis)))
            for idx, (orig_idx, kpi) in enumerate(kpis):
                with kpi_cols[idx % len(kpi_cols)]:
                    col = kpi["column"]
                    agg = kpi["agg"]
                    if col in filtered_df.columns:
                        val = compute_kpi(filtered_df, col, agg)
                        st.metric(kpi.get("title", f"{agg} of {col}"), f"{val:,.2f}")
                    else:
                        st.warning(f"Column '{col}' not found in dataset.")
                    if st.button("Remove", key=f"rm_kpi_{orig_idx}"):
                        st.session_state["dashboard_items"].pop(orig_idx)
                        st.rerun()

        # --- Render Pinned Charts (2-column grid) ---
        charts = [(i, item) for i, item in enumerate(items) if item.get("kind") == "chart"]
        if charts:
            st.subheader("Visualizations")
            for row_start in range(0, len(charts), 2):
                grid_cols = st.columns(2)
                for offset in range(2):
                    if row_start + offset < len(charts):
                        orig_idx, chart_cfg = charts[row_start + offset]
                        with grid_cols[offset]:
                            try:
                                fig = build_chart(filtered_df, chart_cfg)
                                st.plotly_chart(fig, use_container_width=True)
                            except Exception as e:
                                st.warning(f"Could not render '{chart_cfg.get('title', 'Chart')}': {e}")
                            if st.button("Remove Chart", key=f"rm_chart_{orig_idx}"):
                                st.session_state["dashboard_items"].pop(orig_idx)
                                st.rerun()

elif page == "5. Machine Learning":
    st.header("Introductory Machine Learning")
    st.caption("Train a prediction or classification model on your active dataset with automatic preprocessing.")

    all_cols = df.columns.tolist()
    if len(all_cols) < 2:
        st.warning("Need at least 2 columns (1 target + 1 feature) to train a model.")
        st.stop()

    c1, c2 = st.columns(2)
    target_col = c1.selectbox("1. Select Target Column (What to predict)", all_cols, index=len(all_cols) - 1)
    suggested_task = detect_task_type(df[target_col])
    task_type = c2.radio(
        "2. Task Type (auto-detected)",
        options=["Regression", "Classification"],
        index=0 if suggested_task == "Regression" else 1,
        horizontal=True,
    )

    available_features = [c for c in all_cols if c != target_col]
    feature_cols = st.multiselect(
        "3. Select Feature Columns (Inputs)",
        options=available_features,
        default=available_features,
    )

    # --- ML Guardrails ---
    if feature_cols:
        ml_warnings = detect_ml_warnings(df, target_col, feature_cols)
        if ml_warnings:
            st.warning(
                "**ML Guardrails:**\n\n" + "\n".join(f"- {w}" for w in ml_warnings)
            )

    c3, c4 = st.columns(2)
    model_options = (
        ["Linear Regression", "Decision Tree", "Random Forest"]
        if task_type == "Regression"
        else ["Logistic Regression", "Decision Tree", "Random Forest"]
    )
    model_name = c3.selectbox("4. Select Model", model_options)
    test_size = c4.slider("Test Split Size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

    if st.button("Train & Evaluate Model", type="primary", disabled=len(feature_cols) == 0):
        with st.spinner("Training model..."):
            try:
                res = train_and_evaluate(
                    df=df,
                    target_col=target_col,
                    feature_cols=feature_cols,
                    task_type=task_type,
                    model_name=model_name,
                    test_size=test_size,
                )

                # Store in session state for What-If simulator
                st.session_state["ml_result"] = res

                st.success(f"Model trained on **{res['train_rows']:,}** rows and evaluated on **{res['test_rows']:,}** rows.")

                # --- Metrics Row ---
                metric_cols = st.columns(len(res["metrics"]))
                for idx, (m_name, m_val) in enumerate(res["metrics"].items()):
                    metric_cols[idx].metric(m_name, f"{m_val}")

                st.divider()

                # --- Evaluation Visual + Feature Importance ---
                v1, v2 = st.columns(2)

                with v1:
                    if task_type == "Regression":
                        pred_df = res["pred_df"]
                        fig_eval = px.scatter(
                            pred_df,
                            x="Actual",
                            y="Predicted",
                            title="Actual vs. Predicted Values",
                            trendline=None,
                        )
                        min_val = min(pred_df["Actual"].min(), pred_df["Predicted"].min())
                        max_val = max(pred_df["Actual"].max(), pred_df["Predicted"].max())
                        fig_eval.add_shape(
                            type="line",
                            x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                            line=dict(color="red", dash="dash"),
                        )
                        fig_eval.update_layout(template="plotly_white")
                        st.plotly_chart(fig_eval, use_container_width=True)
                    else:
                        fig_cm = px.imshow(
                            res["confusion_matrix"],
                            x=res["labels"],
                            y=res["labels"],
                            text_auto=True,
                            color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual", color="Count"),
                            title="Confusion Matrix",
                        )
                        st.plotly_chart(fig_cm, use_container_width=True)

                with v2:
                    imp_df = res["importance_df"].sort_values(by="Importance", ascending=True)
                    fig_imp = px.bar(
                        imp_df,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        title="Top Feature Importances",
                    )
                    fig_imp.update_layout(template="plotly_white")
                    st.plotly_chart(fig_imp, use_container_width=True)

            except Exception as e:
                st.error(f"Training failed: {e}")

    st.divider()

    # --- Compare All 3 Models ---
    st.subheader("Model Comparison Arena")
    comp_c1, comp_c2 = st.columns([3, 1])
    with comp_c2:
        if st.button("Compare All 3 Models", disabled=len(feature_cols) == 0):
            with st.spinner("Training all models..."):
                try:
                    comp_df = compare_models(
                        df=df,
                        target_col=target_col,
                        feature_cols=feature_cols,
                        task_type=task_type,
                        test_size=test_size,
                    )
                    st.session_state["ml_compare"] = comp_df
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

    if "ml_compare" in st.session_state and st.session_state["ml_compare"] is not None:
        comp_df = st.session_state["ml_compare"]

        # Only highlight columns that actually exist in the current comparison table
        max_cols = [c for c in ["R² Score", "Accuracy", "F1 Score (Weighted)"] if c in comp_df.columns]
        min_cols = [c for c in ["MAE", "RMSE", "Train Time (ms)"] if c in comp_df.columns]

        styled = comp_df.style
        if max_cols:
            styled = styled.highlight_max(subset=max_cols, axis=0, color="#d4edda")
        if min_cols:
            styled = styled.highlight_min(subset=min_cols, axis=0, color="#d4edda")

        st.dataframe(styled, use_container_width=True, hide_index=True)

        # Safely pick the best model based on the active metric column
        primary_metric = "R² Score" if "R² Score" in comp_df.columns else ("Accuracy" if "Accuracy" in comp_df.columns else None)
        if primary_metric:
            best_idx = comp_df[primary_metric].idxmax()
            st.caption(f"Best model: **{comp_df.loc[best_idx, 'Model']}** (highlighted in green)")

    st.divider()

    # --- Live What-If Prediction Simulator ---
    st.subheader("Live What-If Prediction Simulator")
    ml_result = st.session_state.get("ml_result")
    if ml_result is not None:
        pipeline = ml_result["pipeline"]
        saved_features = ml_result["feature_cols"]
        saved_task = ml_result["task_type"]

        st.caption(f"Using trained **{saved_task}** model to make live predictions.")

        with st.form("what_if_form"):
            input_values = {}
            feat_c1, feat_c2 = st.columns(2)
            for idx, col in enumerate(saved_features):
                col_obj = feat_c1 if idx % 2 == 0 else feat_c2
                if pd.api.types.is_numeric_dtype(df[col]):
                    default_val = float(df[col].median())
                    input_values[col] = col_obj.number_input(
                        f"{col}", value=default_val, key=f"wif_{col}"
                    )
                else:
                    mode_val = str(df[col].mode(dropna=True).iloc[0]) if not df[col].mode(dropna=True).empty else ""
                    options = sorted(df[col].dropna().astype(str).unique().tolist())
                    input_values[col] = col_obj.selectbox(
                        f"{col}", options=options, index=options.index(mode_val) if mode_val in options else 0,
                        key=f"wif_{col}",
                    )

            predict_btn = st.form_submit_button("Predict", type="primary")

        if predict_btn:
            try:
                input_df = pd.DataFrame([input_values])
                # Convert datetime columns to numeric Unix timestamps (same as during training)
                for col in input_df.columns:
                    is_dt_col = (
                        (col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]))
                        or pd.api.types.is_datetime64_any_dtype(input_df[col])
                        or isinstance(input_df[col].iloc[0], pd.Timestamp)
                    )
                    if is_dt_col:
                        input_df[col] = input_df[col].apply(
                            lambda v: pd.to_datetime(v).timestamp() if pd.notna(v) else float("nan")
                        ).astype(float)
                prediction = pipeline.predict(input_df)[0]

                if saved_task == "Classification":
                    proba = pipeline.predict_proba(input_df)[0]
                    classes = pipeline.classes_
                    st.success(f"**Predicted Class:** {prediction}")
                    prob_df = pd.DataFrame({"Class": classes, "Probability": proba})
                    st.bar_chart(prob_df.set_index("Class"))
                else:
                    target_series = pd.to_numeric(df[target_col], errors="coerce")
                    dataset_mean = float(target_series.mean())
                    diff = float(prediction) - dataset_mean
                    st.success(f"**Predicted {target_col}:** {float(prediction):,.2f}")
                    st.info(f"Difference from dataset mean ({dataset_mean:,.2f}): {diff:+,.2f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    else:
        st.info("Train a model first to enable the What-If Prediction Simulator.")