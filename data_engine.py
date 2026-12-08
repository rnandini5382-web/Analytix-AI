
import csv
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff


def load_dataset(uploaded_file):
    """Load CSV, TSV, TXT or Excel datasets."""

    filename = uploaded_file.name.lower()
    uploaded_file.seek(0)

    if filename.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)

    elif filename.endswith((".csv", ".tsv", ".txt")):
        uploaded_file.seek(0)
        content = uploaded_file.read()

        # Try common text encodings
        decoded = None
        for encoding in ["utf-8-sig", "utf-8", "latin-1"]:
            try:
                decoded = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            raise ValueError("Unable to decode this file.")

        # Detect the delimiter
        sample = decoded[:10000]
        try:
            delimiter = csv.Sniffer().sniff(
                sample, delimiters=",\t;|"
            ).delimiter
        except csv.Error:
            delimiter = "\t" if filename.endswith(".tsv") else ","

        from io import StringIO
        df = pd.read_csv(StringIO(decoded), sep=delimiter)

    else:
        raise ValueError(
            "Unsupported file. Upload CSV, TSV, TXT or XLSX."
        )

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    # Remove completely empty rows and columns
    df = df.dropna(how="all").dropna(axis=1, how="all")

    # Clean column names
    df.columns = [
        str(col).strip().replace(" ", "_")
        for col in df.columns
    ]

       # Handle duplicate column names
    seen = {}
    new_columns = []

    for col in df.columns:
        count = seen.get(col, 0)
        new_columns.append(col if count == 0 else f"{col}_{count}")
        seen[col] = count + 1

    df.columns = new_columns
    return df


def analyze_dataset(df):
    """Generate an automatic dataset profile."""

    numerical = df.select_dtypes(include=np.number).columns.tolist()

    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    date_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    column_details = []

    for col in df.columns:
        column_details.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Non-Null Values": int(df[col].count()),
            "Missing Values": int(df[col].isnull().sum()),
            "Unique Values": int(df[col].nunique())
        })

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numerical": numerical,
        "categorical": categorical,
        "date": date_columns,
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "column_details": pd.DataFrame(column_details)
    }

def clean_dataset(df):
    """Automatically clean missing values and duplicate rows."""

    cleaned_df = df.copy()

    # Count issues before cleaning
    duplicates_removed = int(cleaned_df.duplicated().sum())
    missing_before = int(cleaned_df.isnull().sum().sum())

    # Remove duplicate rows
    cleaned_df = cleaned_df.drop_duplicates()

    # Identify numerical and categorical columns
    numerical_columns = cleaned_df.select_dtypes(
        include=np.number
    ).columns

    categorical_columns = cleaned_df.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns

    # Fill missing numerical values with median
    for col in numerical_columns:
        if cleaned_df[col].isnull().any():
            cleaned_df[col] = cleaned_df[col].fillna(
                cleaned_df[col].median()
            )

    # Fill missing categorical values with mode
    for col in categorical_columns:
        if cleaned_df[col].isnull().any():
            mode_value = cleaned_df[col].mode()

            if not mode_value.empty:
                cleaned_df[col] = cleaned_df[col].fillna(
                    mode_value[0]
                )
            else:
                cleaned_df[col] = cleaned_df[col].fillna("Unknown")

    missing_after = int(cleaned_df.isnull().sum().sum())

    summary = {
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "rows_before": len(df),
        "rows_after": len(cleaned_df)
    }

    return cleaned_df, summary
    
def create_histograms(df):
    """Create histograms for all numerical columns."""

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    charts = {}

    for col in numerical_columns:
        fig = px.histogram(
            df,
            x=col,
            title=f"Distribution of {col}",
            color_discrete_sequence=["#4F46E5"],
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Count",
            bargap=0.1
        )

        charts[col] = fig

    return charts

def create_categorical_charts(df):
    """Create bar charts for categorical columns."""

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    charts = {}

    for col in categorical_columns:
        counts = df[col].fillna("Missing").astype(str).value_counts().reset_index()
        counts.columns = [col, "Count"]

        fig = px.bar(
            counts,
            x=col,
            y="Count",
            title=f"Distribution of {col}",
            template="plotly_white"
        )

        charts[col] = fig

    return charts

def create_correlation_heatmap(df):
    """Create a correlation heatmap for numerical columns."""

    numerical_df = df.select_dtypes(include=np.number)

    if numerical_df.shape[1] < 2:
        return None

    correlation = numerical_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap",
        template="plotly_white"
    )

    return fig

def create_scatter_plots(df):
    """Create scatter plots for numerical column pairs."""

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    charts = {}

    if len(numerical_columns) < 2:
        return charts

    for i in range(len(numerical_columns)):
        for j in range(i + 1, len(numerical_columns)):

            x_col = numerical_columns[i]
            y_col = numerical_columns[j]

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                title=f"{x_col} vs {y_col}",
                template="plotly_white"
            )

            charts[f"{x_col} vs {y_col}"] = fig

    return charts

def generate_eda(df):
    """Generate all available EDA visualizations."""

    eda_results = {
        "histograms": create_histograms(df),
        "categorical_charts": create_categorical_charts(df),
        "correlation_heatmap": create_correlation_heatmap(df),
        "scatter_plots": create_scatter_plots(df)
    }

    return eda_results

def detect_outliers(df):
    """Detect numerical outliers using the IQR method."""

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    outlier_results = []

    for col in numerical_columns:

        series = df[col].dropna()

        if len(series) < 4 or series.nunique() < 2:
            continue

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = series[
            (series < lower_bound) |
            (series > upper_bound)
        ]

        outlier_results.append({
            "Column": col,
            "Outlier Count": len(outliers),
            "Outlier Percentage": round(
                (len(outliers) / len(series)) * 100, 2
            ),
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2)
        })

    return pd.DataFrame(outlier_results)

def generate_statistical_insights(df):
    """Generate useful statistical insights from a dataset."""

    insights = []

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    # Numerical column insights
    for col in numerical_columns:

        series = df[col].dropna()

        if series.empty:
            continue

        insights.append(
            f"{col}: Average = {series.mean():.2f}, "
            f"Minimum = {series.min():.2f}, "
            f"Maximum = {series.max():.2f}"
        )

    # Categorical column insights
    for col in categorical_columns:

        series = df[col].dropna()

        if series.empty:
            continue

        most_common = series.mode()

        if not most_common.empty:
            insights.append(
                f"{col}: Most frequent value is "
                f"'{most_common.iloc[0]}' "
                f"({series.value_counts().iloc[0]} records)"
            )

    # Missing value insights
    for col in df.columns:

        missing_count = int(df[col].isnull().sum())

        if missing_count > 0:
            percentage = (
                missing_count / len(df)
            ) * 100

            insights.append(
                f"{col}: {missing_count} missing values "
                f"({percentage:.2f}%)"
            )

    # Strong numerical correlations
    if len(numerical_columns) >= 2:

        correlation = df[numerical_columns].corr()

        for i in range(len(numerical_columns)):
            for j in range(i + 1, len(numerical_columns)):

                value = correlation.iloc[i, j]

                if pd.notna(value) and abs(value) >= 0.7:
                    insights.append(
                        f"Strong correlation between "
                        f"{numerical_columns[i]} and "
                        f"{numerical_columns[j]}: {value:.2f}"
                    )

    return insights

def recommend_visualizations(df):
    """Recommend suitable visualizations based on column types."""

    recommendations = []

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    date_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    # Numerical column recommendations
    for col in numerical_columns:
        recommendations.append({
            "Chart Type": "Histogram",
            "Columns": col,
            "Purpose": f"Understand the distribution of {col}"
        })

    # Categorical column recommendations
    for col in categorical_columns:
        recommendations.append({
            "Chart Type": "Bar Chart",
            "Columns": col,
            "Purpose": f"Compare categories in {col}"
        })

    # Numerical relationships
    for i in range(len(numerical_columns)):
        for j in range(i + 1, len(numerical_columns)):
            recommendations.append({
                "Chart Type": "Scatter Plot",
                "Columns": (
                    f"{numerical_columns[i]}, "
                    f"{numerical_columns[j]}"
                ),
                "Purpose": "Analyze numerical relationships"
            })

    # Date-based recommendations
    for date_col in date_columns:
        for num_col in numerical_columns:
            recommendations.append({
                "Chart Type": "Line Chart",
                "Columns": f"{date_col}, {num_col}",
                "Purpose": f"Analyze {num_col} over time"
            })

    return pd.DataFrame(recommendations)

def create_custom_visualization(
    df, chart_type, x_column, y_column=None
):
    """Create a custom Plotly visualization."""

    if x_column not in df.columns:
        raise ValueError("Selected X-axis column does not exist.")

    if y_column is not None and y_column not in df.columns:
        raise ValueError("Selected Y-axis column does not exist.")

    if chart_type == "Histogram":
        fig = px.histogram(
            df,
            x=x_column,
            title=f"Distribution of {x_column}",
            template="plotly_white"
        )

    elif chart_type == "Bar Chart":
        counts = (
            df[x_column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .reset_index()
        )

        counts.columns = [x_column, "Count"]

        fig = px.bar(
            counts,
            x=x_column,
            y="Count",
            title=f"Distribution of {x_column}",
            template="plotly_white"
        )

    elif chart_type == "Scatter Plot":
        if y_column is None:
            raise ValueError("Scatter Plot requires a Y-axis column.")

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}",
            template="plotly_white"
        )

    elif chart_type == "Line Chart":
        if y_column is None:
            raise ValueError("Line Chart requires a Y-axis column.")

        fig = px.line(
            df.sort_values(by=x_column),
            x=x_column,
            y=y_column,
            title=f"{y_column} over {x_column}",
            template="plotly_white"
        )

    elif chart_type == "Box Plot":
        fig = px.box(
            df,
            x=x_column,
            y=y_column,
            title=f"Box Plot of {y_column or x_column}",
            template="plotly_white"
        )

    else:
        raise ValueError("Unsupported chart type.")

    return fig
