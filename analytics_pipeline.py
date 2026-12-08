
import pandas as pd

# Import the existing project modules
import data_engine
import ml_engine
import expert_system


def run_analytics_pipeline(df, target_column=None, ml_task=None):
    """
    Coordinate dataset profiling, cleaning, EDA,
    machine learning, and AI&R expert-system analysis.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    # ==========================================
    # 1. ORIGINAL DATASET PROFILING
    # ==========================================

    profile = data_engine.analyze_dataset(df)

    # ==========================================
    # 2. DATA CLEANING
    # ==========================================

    cleaned_df, cleaning_summary = data_engine.clean_dataset(df)

    # ==========================================
    # 3. EXPLORATORY DATA ANALYSIS
    # ==========================================

    statistical_insights = (
        data_engine.generate_statistical_insights(cleaned_df)
    )

    outlier_results = data_engine.detect_outliers(cleaned_df)

    visualization_recommendations = (
        data_engine.recommend_visualizations(cleaned_df)
    )

    eda_results = data_engine.generate_eda(cleaned_df)

    
    # ==========================================
    # 4. MACHINE LEARNING
    # ==========================================

    ml_results = None
    clustering_results = None
    model_comparison = None
    feature_importance = None

    if ml_task is None:
        ml_task = ml_engine.detect_ml_task(
            cleaned_df, target_column
        )

    if ml_task == "Classification" and target_column:

        ml_results = ml_engine.train_classification_models(
            cleaned_df, target_column
        )

        model_comparison = ml_engine.compare_models(
            ml_results, "Classification"
        )

        best_model_name = model_comparison.get("best_model")

        if best_model_name:
            best_model_data = ml_results[best_model_name]

            feature_importance = (
                ml_engine.get_feature_importance(
                    best_model_data["model"]
                )
            )

    elif ml_task == "Regression" and target_column:

        ml_results = ml_engine.train_regression_models(
            cleaned_df, target_column
        )

        model_comparison = ml_engine.compare_models(
            ml_results, "Regression"
        )

        best_model_name = model_comparison.get("best_model")

        if best_model_name:
            best_model_data = ml_results[best_model_name]

            feature_importance = (
                ml_engine.get_feature_importance(
                    best_model_data["model"]
                )
            )

    elif ml_task == "Clustering":

        clustering_results = ml_engine.perform_clustering(
            cleaned_df
        )

    # ==========================================
    # 5. AI&R EXPERT SYSTEM
    # ==========================================

    correlation = cleaned_df.select_dtypes(
        include="number"
    ).corr()

    expert_profile = {
        **profile,
        "correlation": correlation
    }

    facts = expert_system.generate_facts(
        expert_profile,
        outlier_results=outlier_results,
        clustering_results=clustering_results,
        model_results=ml_results
    )

    rules = expert_system.create_rule_base()

    expert_results = expert_system.run_inference(
        facts, rules
    )

    # ==========================================
    # 6. FINAL RESULTS
    # ==========================================

    return {
        "original_profile": profile,
        "cleaned_data": cleaned_df,
        "cleaning_summary": cleaning_summary,
        "statistical_insights": statistical_insights,
        "outlier_results": outlier_results,
        "visualization_recommendations": visualization_recommendations,
        "eda_results": eda_results,
        "ml_task": ml_task,
        "ml_results": ml_results,
        "clustering_results": clustering_results,
        "model_comparison": model_comparison,
        "feature_importance": feature_importance,
        "expert_facts": facts,
        "expert_recommendations": expert_results
    }
