"""
Analytix AI
General-purpose interactive data analytics and machine learning dashboard.
"""

import io
import hashlib
import traceback
import analytix_report

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import data_engine
import analytics_pipeline
import ml_engine


# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Analytix AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# THEME
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: #F5F8FA; color: #1E293B; }
    h1, h2, h3, h4 { color: #14243A; }
    [data-testid="stSidebar"] { background: #14243A; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        border-radius: 7px;
        padding: 5px 8px;
    }
    .brand-card {
        background: linear-gradient(135deg, #14243A, #0F766E);
        padding: 18px 12px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 18px;
    }
    .brand-card h2 { color: white !important; margin: 0; font-size: 22px; }
    .brand-card p { color: #D9F4F0 !important; margin: 5px 0 0 0; font-size: 12px; }
    .section-header {
        background: linear-gradient(135deg, #14243A, #0F766E);
        color: white;
        padding: 11px 17px;
        border-radius: 7px;
        margin: 20px 0 12px 0;
        font-size: 16px;
        font-weight: 650;
    }
    .metric-card {
        background: white;
        border-left: 4px solid #14B8A6;
        border-radius: 8px;
        padding: 15px 17px;
        box-shadow: 0 2px 7px rgba(20,36,58,.07);
        min-height: 92px;
    }
    .metric-label { color: #64748B; font-size: 12px; }
    .metric-value { color: #0F766E; font-size: 25px; font-weight: 750; }
    .muted { color: #64748B; font-size: 12px; }
    div.stButton > button[kind="primary"] {
        background: #0F766E; border-color: #0F766E; color: white;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #115E59; border-color: #115E59; color: white;
    }

/* ===== FIX SIDEBAR TEXT VISIBILITY ===== */

/* Expandable section headers */
[data-testid="stSidebar"] [data-testid="stExpander"] details summary {
    background-color: #1E3550 !important;
    color: #FFFFFF !important;
    border: 1px solid #36506B !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] details summary * {
    color: #FFFFFF !important;
}

/* Inactive submenu buttons */
[data-testid="stSidebar"] .stButton > button {
    background-color: #1E3550 !important;
    color: #FFFFFF !important;
    border: 1px solid #36506B !important;
    border-radius: 8px !important;
}

/* Ensure button text is visible */
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span {
    color: #FFFFFF !important;
}

/* Hover effect */
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #0F766E !important;
    border-color: #14B8A6 !important;
    color: #FFFFFF !important;
}

/* Selected buttons */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #0F766E !important;
    border-color: #14B8A6 !important;
    color: #FFFFFF !important;
}

    </style>
    """,
    unsafe_allow_html=True,
)


def section_header(text):
    st.markdown(f"<div class='section-header'>{text}</div>", unsafe_allow_html=True)


def metric_card(label, value, detail=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="muted">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clear_analysis_state():
    for key in (
        "pipeline_results", "predictions_df", "last_target",
        "last_task", "cleaned_df", "cleaning_summary",
    ):
        st.session_state.pop(key, None)


def safe_display(value):
    if value is None:
        return "Not available"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.4f}"
    return str(value)


# ---------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------
defaults = {
    "raw_df": None,
    "uploaded_name": None,
    "pipeline_results": None,
    "predictions_df": None,
    "last_target": None,
    "last_task": None,
    "last_dataset_fingerprint": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <h2>📊 Analytix AI</h2>
            <p>Intelligent Data Analytics Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "🏠 Upload & Overview"

    active_page = st.session_state["active_page"]

    with st.expander("📁 Data Management", expanded=active_page in ["🏠 Upload & Overview", "🧹 Data Cleaning", "📈 Exploratory Analysis"]):
        if st.button("✓ Upload & Overview" if active_page == "🏠 Upload & Overview" else "Upload & Overview", key="nav_upload", use_container_width=True, type="primary" if active_page == "🏠 Upload & Overview" else "secondary"):
            st.session_state["active_page"] = "🏠 Upload & Overview"
            st.rerun()
        if st.button("✓ Data Cleaning" if active_page == "🧹 Data Cleaning" else "Data Cleaning", key="nav_clean", use_container_width=True, type="primary" if active_page == "🧹 Data Cleaning" else "secondary"):
            st.session_state["active_page"] = "🧹 Data Cleaning"
            st.rerun()
        if st.button("✓ Exploratory Data Analysis" if active_page == "📈 Exploratory Analysis" else "Exploratory Data Analysis", key="nav_eda", use_container_width=True, type="primary" if active_page == "📈 Exploratory Analysis" else "secondary"):
            st.session_state["active_page"] = "📈 Exploratory Analysis"
            st.rerun()

    with st.expander("🤖 AI & Machine Learning", expanded=active_page in ["🤖 Model Training", "🎯 Feature Importance", "🧠 AI Expert Insights"]):
        if st.button("✓ Model Training" if active_page == "🤖 Model Training" else "Model Training", key="nav_model", use_container_width=True, type="primary" if active_page == "🤖 Model Training" else "secondary"):
            st.session_state["active_page"] = "🤖 Model Training"
            st.rerun()
        if st.button("✓ Feature Importance" if active_page == "🎯 Feature Importance" else "Feature Importance", key="nav_feature", use_container_width=True, type="primary" if active_page == "🎯 Feature Importance" else "secondary"):
            st.session_state["active_page"] = "🎯 Feature Importance"
            st.rerun()
        if st.button("✓ AI Expert Insights" if active_page == "🧠 AI Expert Insights" else "AI Expert Insights", key="nav_expert", use_container_width=True, type="primary" if active_page == "🧠 AI Expert Insights" else "secondary"):
            st.session_state["active_page"] = "🧠 AI Expert Insights"
            st.rerun()

    with st.expander("📊 Visualization", expanded=active_page == "📊 Custom Visualization"):
        if st.button("✓ Custom Visualization" if active_page == "📊 Custom Visualization" else "Custom Visualization", key="nav_visual", use_container_width=True, type="primary" if active_page == "📊 Custom Visualization" else "secondary"):
            st.session_state["active_page"] = "📊 Custom Visualization"
            st.rerun()

    with st.expander("📥 Reports & Downloads", expanded=active_page == "📥 Predictions & Downloads"):
        if st.button("✓ Predictions & Downloads" if active_page == "📥 Predictions & Downloads" else "Predictions & Downloads", key="nav_reports", use_container_width=True, type="primary" if active_page == "📥 Predictions & Downloads" else "secondary"):
            st.session_state["active_page"] = "📥 Predictions & Downloads"
            st.rerun()

    st.divider()
    if st.button("✓ Dashboard" if active_page == "📊 Dashboard" else "📊 Dashboard", key="nav_dashboard", use_container_width=True, type="primary" if active_page == "📊 Dashboard" else "secondary"):
        st.session_state["active_page"] = "📊 Dashboard"
        st.rerun()

    if st.session_state["raw_df"] is None:
        st.caption("No dataset loaded")
    else:
        st.caption(f"Dataset: {st.session_state['uploaded_name']}")
        st.caption(
            f"{st.session_state['raw_df'].shape[0]:,} rows × "
            f"{st.session_state['raw_df'].shape[1]:,} columns"
        )

section = st.session_state.get("active_page", "🏠 Upload & Overview")

# ---------------------------------------------------------------------
# UPLOAD & OVERVIEW
# ---------------------------------------------------------------------
if section == "🏠 Upload & Overview":
    st.title("Analytix AI")
    st.markdown("**Upload a structured dataset and explore it with analytics, machine learning, and AI-assisted rules.**")

    uploaded = st.file_uploader(
        "Upload your dataset",
        type=["csv", "tsv", "txt", "xlsx"],
        help="Supported formats: CSV, TSV, TXT, and XLSX.",
    )

    if uploaded is not None:
        try:
            file_bytes = uploaded.getvalue()
            fingerprint = hashlib.sha256(file_bytes).hexdigest()
            if fingerprint != st.session_state.get("last_dataset_fingerprint"):
                uploaded.seek(0)
                loaded_df = data_engine.load_dataset(uploaded)
                if loaded_df.empty:
                    st.error("The uploaded file contains no data rows.")
                else:
                    st.session_state["raw_df"] = loaded_df
                    st.session_state["uploaded_name"] = uploaded.name
                    st.session_state["last_dataset_fingerprint"] = fingerprint
                    clear_analysis_state()
                    st.success("Dataset loaded successfully.")
        except Exception as exc:
            st.error(f"Unable to load this file: {exc}")

    df = st.session_state["raw_df"]
    if df is not None:
        section_header("📋 Dataset Preview")
        st.dataframe(df.head(50), use_container_width=True, height=310)

        profile = data_engine.analyze_dataset(df)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Total Records", f"{len(df):,}")
        with c2:
            metric_card("Total Columns", f"{len(df.columns):,}")
        with c3:
            metric_card("Missing Values", f"{int(df.isna().sum().sum()):,}")
        with c4:
            metric_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

        section_header("🔎 Column Overview")
        st.dataframe(profile["column_details"], use_container_width=True)

        section_header("🧭 Getting Started")
        st.write(
            "Use **Data Cleaning** to prepare the dataset, **Exploratory Analysis** "
            "to inspect patterns, and **Model Training** to train a classification, "
            "regression, or clustering workflow."
        )
    else:
        st.info("Upload a CSV, TSV, TXT, or XLSX file to begin.")
        # ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------
elif section == "📊 Dashboard":
    st.title("📊 Analytics Dashboard")
    st.markdown(
        "A unified overview of your dataset, data quality, and model performance."
    )

    df = st.session_state["raw_df"]

    if df is None:
        st.info("Please upload a dataset first using Upload & Overview.")
    else:
        section_header("📌 Dataset Overview")

        total_rows = len(df)
        total_columns = len(df.columns)
        missing_values = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Total Records", f"{total_rows:,}")

        with c2:
            metric_card("Total Features", f"{total_columns:,}")

        with c3:
            metric_card("Missing Values", f"{missing_values:,}")

        with c4:
            metric_card("Duplicate Rows", f"{duplicate_rows:,}")

        section_header("📊 Data Composition")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        c1, c2 = st.columns(2)

        with c1:
            fig = go.Figure(
                data=[go.Pie(
                    labels=["Numerical", "Categorical"],
                    values=[len(numeric_cols), len(categorical_cols)],
                    hole=0.55,
                )]
            )
            fig.update_layout(title="Feature Type Distribution")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            quality_data = pd.DataFrame({
                "Data Quality": ["Complete Values", "Missing Values"],
                "Count": [
                    int(df.notna().sum().sum()),
                    missing_values,
                ],
            })
            fig = px.pie(
                quality_data,
                names="Data Quality",
                values="Count",
                hole=0.55,
                title="Data Completeness",
            )
            st.plotly_chart(fig, use_container_width=True)

        section_header("📈 Feature Analysis")

        if numeric_cols:
            selected_feature = st.selectbox(
                "Select a numerical feature",
                numeric_cols,
                key="dashboard_feature",
            )

            fig = px.histogram(
                df,
                x=selected_feature,
                marginal="box",
                title=f"Distribution of {selected_feature}",
                color_discrete_sequence=["#14B8A6"],
            )
            st.plotly_chart(fig, use_container_width=True)

        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig = px.imshow(
                corr,
                text_auto=".2f",
                title="Feature Correlation Heatmap",
                color_continuous_scale="Teal",
                aspect="auto",
            )
            st.plotly_chart(fig, use_container_width=True)

        section_header("🤖 Machine Learning Performance")

        results = st.session_state.get("pipeline_results")

        if results and results.get("ml_results"):
            model_rows = []

            for name, metrics in results["ml_results"].items():
                row = {"Model": name}

                for metric, value in metrics.items():
                    if metric != "model" and isinstance(
                        value, (int, float, np.number)
                    ):
                        row[metric.replace("_", " ").title()] = value

                model_rows.append(row)

            if model_rows:
                st.dataframe(
                    pd.DataFrame(model_rows),
                    use_container_width=True,
                    hide_index=True,
                )

        else:
            st.info(
                "Train a machine-learning model in Model Training "
                "to display performance metrics here."
            )

        section_header("🧠 AI Expert Insights")

        if results and results.get("expert_recommendations"):
            for item in results["expert_recommendations"]:
                if isinstance(item, dict):
                    st.markdown(
                        f"**{item.get('Rule', 'Expert Finding')}**"
                    )
                    st.write(item.get("Conclusion", ""))
                    st.info(item.get("Recommendation", ""))
                else:
                    st.write(item)
        else:
            st.info(
                "Run the analytics pipeline to generate AI expert insights."
            )

        section_header("📋 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)


# ---------------------------------------------------------------------
# DATA CLEANING
# ---------------------------------------------------------------------
elif section == "🧹 Data Cleaning":
    st.title("Data Cleaning & Preprocessing")
    df = st.session_state["raw_df"]

    if df is None:
        st.warning("Please upload a dataset first.")
    else:
        section_header("🧹 Data Quality Assessment")
        profile = data_engine.analyze_dataset(df)

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Missing Values", f"{int(df.isna().sum().sum()):,}")
        with c2:
            metric_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
        with c3:
            metric_card("Columns", f"{len(df.columns):,}")

        st.dataframe(profile["column_details"], use_container_width=True)

        section_header("⚙️ Clean Dataset")
        st.write("The cleaning process handles missing values and duplicate records.")

        if st.button("Run Data Cleaning", type="primary"):
            try:
                cleaned_df, cleaning_summary = data_engine.clean_dataset(df)
                st.session_state["cleaned_df"] = cleaned_df
                st.session_state["cleaning_summary"] = cleaning_summary
                st.success("Data cleaning completed successfully.")
            except Exception as exc:
                st.error(f"Cleaning failed: {exc}")

        if st.session_state.get("cleaned_df") is not None:
            cleaned_df = st.session_state["cleaned_df"]
            section_header("✅ Cleaning Results")

            c1, c2, c3 = st.columns(3)
            with c1:
                metric_card("Original Rows", f"{len(df):,}")
            with c2:
                metric_card("Cleaned Rows", f"{len(cleaned_df):,}")
            with c3:
                metric_card(
                    "Remaining Missing Values",
                    f"{int(cleaned_df.isna().sum().sum()):,}",
                )
                summary = st.session_state.get("cleaning_summary", {})
                summary_labels = {
                "duplicates_removed": "Duplicate Rows Removed",
                "missing_before": "Missing Values Before Cleaning",
                "missing_after": "Missing Values After Cleaning",
                "rows_before": "Original Number of Rows",
                "rows_after": "Number of Rows After Cleaning",
            }

            summary_table = pd.DataFrame([
                {
                    "Cleaning Operation": label,
                    "Result": summary.get(key, "N/A")
                }
                for key, label in summary_labels.items()
            ])

            st.dataframe(
                summary_table,
                use_container_width=True,
                hide_index=True
            )

            st.dataframe(cleaned_df.head(50), use_container_width=True)

            csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Cleaned Dataset",
                data=csv_data,
                file_name="analytix_ai_cleaned_data.csv",
                mime="text/csv"
            )
                
#---------------------------------------------------------------
# EXPLORATORY DATA ANALYSIS
#---------------------------------------------------------------
elif section == "📈 Exploratory Analysis":
    st.title("Exploratory Data Analysis")
    df = st.session_state["raw_df"]

    if df is None:
        st.warning("Please upload a dataset first.")
    else:
        section_header("📊 Statistical Summary")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        insights = data_engine.generate_statistical_insights(df)
        section_header("💡 Statistical Insights")
        if insights:
            for insight in insights:
                st.write(f"• {insight}")
        else:
            st.info("No additional statistical insights were generated.")

        section_header("🚨 Outlier Detection")
        outlier_results = data_engine.detect_outliers(df)
        if outlier_results is not None and not outlier_results.empty:
            st.dataframe(outlier_results, use_container_width=True)
        else:
            st.info("No outlier results are available.")

        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        section_header("📉 Numerical Distributions")
        if numeric_columns:
            selected_numeric = st.selectbox(
                "Select a numerical column",
                numeric_columns,
                key="eda_numeric",
            )
            fig = px.histogram(
                df,
                x=selected_numeric,
                marginal="box",
                title=f"Distribution of {selected_numeric}",
                template="plotly_white",
                color_discrete_sequence=["#14B8A6"],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numerical columns found in this dataset.")

        section_header("📊 Categorical Analysis")
        if categorical_columns:
            selected_category = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="eda_category",
            )
            counts = (
                df[selected_category]
                .astype(str)
                .value_counts()
                .head(20)
                .reset_index()
            )
            counts.columns = [selected_category, "Count"]
            fig = px.bar(
                counts,
                x=selected_category,
                y="Count",
                title=f"Distribution of {selected_category}",
                template="plotly_white",
                color_discrete_sequence=["#0F766E"],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical columns found in this dataset.")

        section_header("🔗 Correlation Analysis")
        if len(numeric_columns) >= 2:
            corr = df[numeric_columns].corr(numeric_only=True)
            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Teal",
                title="Numerical Feature Correlation Heatmap",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least two numerical columns are required for correlation analysis.")
            # ---------------------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------------------
elif section == "🤖 Model Training":
    st.title("Machine Learning Studio")
    df = st.session_state["raw_df"]

    if df is None:
        st.warning("Please upload a dataset first.")
    else:
        section_header("⚙️ Configure Machine Learning")

        task = st.selectbox(
            "Choose an analysis task",
            ["EDA Only", "Classification", "Regression", "Clustering"],
        )

        model_df = st.session_state.get("cleaned_df")
        if model_df is None:
            model_df = df.copy()

        target = None
        if task in ["Classification", "Regression"]:
            target = st.selectbox(
                "Select the target column",
                model_df.columns.tolist(),
                key="model_target",
            )
            st.caption("Choose the column you want the model to predict.")
            if task == "Classification":
                st.write("Target Column Distribution:")
                st.write(model_df[target].value_counts())

        cluster_count = 3
        if task == "Clustering":
            cluster_count = st.slider("Number of clusters", min_value=2, max_value=10, value=3)

        if st.button("▶ Run Analytics Pipeline", type="primary"):
            try:
                with st.spinner("Analyzing data and training models..."):
                    # The pipeline currently defaults clustering to three groups.
                    results = analytics_pipeline.run_analytics_pipeline(
                        model_df,
                        target_column=target,
                        ml_task=task,
                    )
                    if task == "Clustering" and results.get("clustering_results") is not None:
                        # Re-run only when a non-default cluster count is requested.
                        if cluster_count != 3:
                            results["clustering_results"] = ml_engine.perform_clustering(
                                model_df, n_clusters=cluster_count
                            )
                    st.session_state["pipeline_results"] = results
                    st.session_state["last_target"] = target
                    st.session_state["last_task"] = task
                    st.session_state.pop("predictions_df", None)
                st.success("Analytics pipeline completed.")
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())

        results = st.session_state.get("pipeline_results")
        if results is not None:
            section_header("Pipeline Summary")
            st.write(f"**Task:** {results.get('ml_task', 'Not specified')}")
            st.write(f"**Rows analyzed:** {len(results.get('cleaned_data', model_df)):,}")

            ml_results = results.get("ml_results")
            if ml_results:
                rows = []
                for model_name, details in ml_results.items():
                    row = {"Model": model_name}
                    for metric in ("accuracy", "mae", "mse", "rmse", "r2"):
                        if metric in details:
                            row[metric.upper()] = details[metric]
                    rows.append(row)
                if rows:
                    section_header("Model Comparison")
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            clustering = results.get("clustering_results")
            if clustering:
                section_header("Clustering Results")
                st.write("Cluster sizes")
                st.dataframe(clustering.get("cluster_counts"), use_container_width=True)
                st.write("Cluster profiles")
                st.dataframe(clustering.get("cluster_profiles"), use_container_width=True)
                score = clustering.get("silhouette_score")
                if score is not None:
                    st.metric("Silhouette Score", safe_display(score))

            section_header("Cleaning Summary")
            st.json(results.get("cleaning_summary", {}))


# ---------------------------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------------------------
elif section == "🎯 Feature Importance":
    st.title("🎯 Feature Importance")
    results = st.session_state.get("pipeline_results")
    if not results:
        st.info("Run the analytics pipeline first.")
    else:
        importance = results.get("feature_importance")
        if importance is None or importance.empty:
            st.info("Feature importance is available after successful classification or regression training with a supported model.")
        else:
            st.dataframe(importance, use_container_width=True, hide_index=True)
            fig = px.bar(
                importance.head(20).sort_values("Importance"),
                x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale=["#CCFBF1", "#0F766E"],
                title="Most Influential Features",
            )
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------
# AI EXPERT SYSTEM
# ---------------------------------------------------------------------

elif section == "🧠 AI Expert Insights":
    st.title("🧠 AI Expert Insights")

    results = st.session_state.get("pipeline_results")

    if not results:
        st.info(
            "Run the analytics pipeline first to generate "
            "expert-system findings."
        )

    else:
        section_header("AI-Powered Dataset Analysis")

        st.markdown(
            "Analytix AI examines your dataset using its knowledge "
            "base, IF–THEN rules, facts, and inference engine to "
            "generate actionable recommendations."
        )

        recommendations = results.get(
            "expert_recommendations", []
        ) or []

        if recommendations:
            st.subheader("Expert Findings")

            for item in recommendations:

                if isinstance(item, dict):
                    title = item.get(
                        "Rule", item.get(
                            "title", item.get("name", "Expert Insight")
                        )
                    )

                    condition = item.get(
                        "Condition", item.get("condition", "")
                    )

                    conclusion = item.get(
                        "Conclusion", item.get(
                            "conclusion", item.get("message", "")
                        )
                    )

                    recommendation = item.get(
                        "Recommendation",
                        item.get("recommendation", "")
                    )

                else:
                    title = "Expert Insight"
                    condition = ""
                    conclusion = str(item)
                    recommendation = ""

                title = str(title)
                condition = str(condition)
                conclusion = str(conclusion)
                recommendation = str(recommendation)

                text_to_check = (
                    title + " " + condition + " " + conclusion
                ).lower()

                if "outlier" in text_to_check or "missing" in text_to_check:
                    status = "Attention Required"
                    icon = "⚠️"

                elif "risk" in text_to_check or "high" in text_to_check:
                    status = "Review Recommended"
                    icon = "🔎"

                else:
                    status = "Insight Generated"
                    icon = "✓"

                st.markdown("---")

                st.markdown(f"### {icon} {title}")
                st.caption(status)

                if condition:
                    st.markdown(f"**Rule condition:** `{condition}`")

                if conclusion:
                    st.write(conclusion)

                if recommendation:
                    st.markdown("**Recommended Action**")
                    st.success(recommendation)

        else:
            st.success(
                "No expert-system rules were triggered "
                "by the current dataset."
            )

        st.divider()

        st.subheader("Facts Considered by the AI")

        expert_facts = results.get("expert_facts", {}) or {}

        if isinstance(expert_facts, dict) and expert_facts:
            for fact_name, fact_value in expert_facts.items():

                readable_name = str(fact_name).replace(
                    "_", " "
                ).title()

                with st.expander(readable_name):
                    st.write(fact_value)

        else:
            st.info("No additional facts are available.")

# ---------------------------------------------------------------------
# PREDICTIONS & DOWNLOADS
# ---------------------------------------------------------------------
elif section == "📥 Predictions & Downloads":
    st.title("📥 Predictions & Downloads")
    results = st.session_state.get("pipeline_results")
    if not results:
        st.info("Run Classification or Regression in Model Training before generating predictions.")
    else:
        task = results.get("ml_task")
        ml_results = results.get("ml_results") or {}
        if task not in ("Classification", "Regression") or not ml_results:
            st.info("Predictions for this task are not available. Choose Classification or Regression and train a model first.")
        else:
            model_names = list(ml_results.keys())
            selected_model = st.selectbox("Choose a trained model", model_names)
            new_file = st.file_uploader(
                "Optional: upload new records to predict",
                type=["csv", "tsv", "txt", "xlsx"],
                key="prediction_upload",
            )
            if st.button("Generate Predictions", type="primary"):
                try:
                    chosen_pipeline = ml_results[selected_model]["model"]
                    if new_file is not None:
                        prediction_df = data_engine.load_dataset(new_file)
                    else:
                        prediction_df = results["cleaned_data"].copy()
                        target = st.session_state.get("last_target")
                        if target in prediction_df.columns:
                            prediction_df = prediction_df.drop(columns=[target])

                    predictions = ml_engine.make_predictions(chosen_pipeline, prediction_df)
                    st.session_state["predictions_df"] = predictions
                    st.success("Predictions generated.")
                except Exception as exc:
                    st.error(f"Could not generate predictions: {exc}")

            predictions = st.session_state.get("predictions_df")
            if predictions is not None:
                section_header("Prediction Preview")
                st.dataframe(predictions.head(100), use_container_width=True)
                csv_data = predictions.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇ Download Predictions CSV",
                    data=csv_data,
                    file_name="analytix_ai_predictions.csv",
                    mime="text/csv",
                )
                pdf_data = analytix_report.generate_analytix_pdf(
                    predictions_df=predictions,
                    results=results,
                    dataset_name=st.session_state.get("uploaded_name", "Dataset")
                )

                st.download_button(
                    "⬇ Download PDF Report",
                    data=pdf_data,
                    file_name="analytix_ai_report.pdf",
                    mime="application/pdf",
                    key="download_analytix_pdf"
                )


# ---------------------------------------------------------------------
# CUSTOM VISUALIZATION
# ---------------------------------------------------------------------
elif section == "📊 Custom Visualization":
    st.title("📊 Custom Visualization Builder")
    raw_df = st.session_state["raw_df"]
    cleaned = st.session_state.get("cleaned_df")
    viz_df = cleaned if cleaned is not None else raw_df

    if viz_df is None:
        st.info("Please upload a dataset first.")
    else:
        numeric_cols = viz_df.select_dtypes(include=np.number).columns.tolist()
        all_cols = viz_df.columns.tolist()

        chart_type = st.selectbox(
            "Chart type",
            ["Histogram", "Bar Chart", "Scatter Plot", "Line Chart", "Box Plot"],
        )
        x_col = st.selectbox("X-axis / category", all_cols)
        y_col = None
        if chart_type in ("Scatter Plot", "Line Chart", "Box Plot"):
            y_options = numeric_cols if numeric_cols else all_cols
            y_col = st.selectbox("Y-axis / numerical value", y_options)

        if st.button("Create Visualization", type="primary"):
            try:
                fig = data_engine.create_custom_visualization(
                    viz_df, chart_type, x_col, y_col
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not create this chart: {exc}")


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#64748B;font-size:12px;'>"
    "Analytix AI · Intelligent Data Analytics Platform"
    "</div>",
    unsafe_allow_html=True,
)