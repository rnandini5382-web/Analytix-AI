import numpy as np
# ==========================================
# AI&R EXPERT SYSTEM
# Module 1: Knowledge Base
# ==========================================

def create_knowledge_base():
    """Store domain knowledge for dataset analysis."""

    knowledge_base = {
        "data_quality": {
            "missing_values": {
                "good": 5,
                "moderate": 20
            },

            "outliers": {
                "acceptable": 5,
                "high": 10
            }
        },

        "clustering": {
            "silhouette_score": {
                "good": 0.5,
                "moderate": 0.25
            }
        },

        "correlation": {
            "strong": 0.7,
            "moderate": 0.4
        },

        "model_performance": {
            "classification_accuracy": {
                "good": 0.80,
                "moderate": 0.60
            }
        }
    }

    return knowledge_base

# ==========================================
# Module 2: IF-THEN Rule Base
# ==========================================

def create_rule_base():
    """Define rules used by the expert system."""

    rules = [

        {
            "name": "Poor Data Quality",
            "condition": "missing_values > 20",
            "conclusion": "Data quality is poor.",
            "recommendation": "Clean missing values before analysis."
        },

        {
            "name": "Moderate Data Quality",
            "condition": "5 < missing_values <= 20",
            "conclusion": "Data quality is moderate.",
            "recommendation": "Review and handle missing values."
        },

        {
            "name": "High Outlier Percentage",
            "condition": "outlier_percentage > 10",
            "conclusion": "High number of outliers detected.",
            "recommendation": "Investigate unusual records."
        },

        {
            "name": "Good Clustering Quality",
            "condition": "silhouette_score > 0.5",
            "conclusion": "Clusters are well separated.",
            "recommendation": "Review cluster profiles for useful patterns."
        },

        {
            "name": "Weak Clustering Quality",
            "condition": "silhouette_score < 0.25",
            "conclusion": "Clusters have weak separation.",
            "recommendation": "Try different cluster counts or features."
        },
        {
    "name": "Strong Correlation",
    "condition": "correlation >= 0.7",
    "conclusion": "A strong relationship exists between numerical variables.",
    "recommendation": "Investigate the relationship further and check whether it is positive or negative."
},

        {
            "name": "Good Classification Performance",
            "condition": "accuracy >= 0.8",
            "conclusion": "Classification accuracy is good.",
            "recommendation": "Evaluate additional performance metrics."
        }

    ]

    return rules

# ==========================================
# Module 3: Inference Engine
# Forward Chaining
# ==========================================

def run_inference(facts, rules):
    """Evaluate rules against facts using forward chaining."""

    results = []

    for rule in rules:

        condition = rule["condition"]

        try:
            matched = eval(condition, {"__builtins__": {}}, facts)

        except (NameError, TypeError, ValueError):
            matched = False

        if matched:
            results.append({
                "Rule": rule["name"],
                "Condition": condition,
                "Conclusion": rule["conclusion"],
                "Recommendation": rule["recommendation"]
            })

    return results

# ==========================================
# Module 4: Automatic Fact Generation
# ==========================================

def generate_facts(
    dataset_profile,
    outlier_results=None,
    clustering_results=None,
    model_results=None
):
    """Convert analytics outputs into facts for the expert system."""

    facts = {}

    # 1. Missing value percentage
    total_cells = (
        dataset_profile["rows"] *
        dataset_profile["columns"]
    )

    if total_cells > 0:
        facts["missing_values"] = (
            dataset_profile["missing"] / total_cells
        ) * 100
    else:
        facts["missing_values"] = 0

    # 2. Outlier percentage
    if outlier_results is not None and not outlier_results.empty:
        total_outliers = outlier_results["Outlier Count"].sum()
        total_records = dataset_profile["rows"]

        if total_records > 0:
            facts["outlier_percentage"] = (
                total_outliers / total_records
            ) * 100
        else:
            facts["outlier_percentage"] = 0
    else:
        facts["outlier_percentage"] = 0

    # 3. Clustering silhouette score
    if clustering_results is not None:
        facts["silhouette_score"] = (
            clustering_results.get("silhouette_score")
        )

    # 4. Strongest absolute correlation
    correlation = dataset_profile.get("correlation")

    if correlation is not None:
        values = correlation.to_numpy(dtype=float).copy()
        np.fill_diagonal(values, np.nan)

        if np.isfinite(values).any():
            facts["correlation"] = float(
                np.nanmax(np.abs(values))
            )

    # 5. Classification accuracy
    if model_results is not None:
        accuracies = [
            result["accuracy"]
            for result in model_results.values()
            if "accuracy" in result
        ]

        if accuracies:
            facts["accuracy"] = max(accuracies)

    return facts
