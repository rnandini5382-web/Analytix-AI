
import pandas as pd

from analytics_pipeline import run_analytics_pipeline

# Create a sample customer dataset
df = pd.DataFrame({
    "Age": [
        22, 25, 28, 30, 32, 35, 38, 40, 42, 45,
        48, 50, 52, 55, 58, 60, 62, 65, 68, 70,
        24, 29, 34, 39, 44, 49, 54, 59, 64, 69
    ],
    "Monthly_Spend": [
        2000, 2500, 2800, 3000, 3200, 3500, 3800, 4000,
        4200, 4500, 4800, 5000, 5200, 5500, 5800, 6000,
        6200, 6500, 6800, 7000, 2200, 2900, 3400, 3900,
        4400, 4900, 5400, 5900, 6400, 6900
    ],
    "Purchase_Count": [
        2, 3, 3, 4, 4, 5, 5, 6, 6, 7,
        7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11
    ],
    "Churn": [
        "No", "No", "No", "No", "No", "No", "No", "No",
        "No", "Yes", "No", "No", "Yes", "No", "Yes",
        "No", "Yes", "Yes", "Yes", "Yes", "No", "No",
        "No", "No", "No", "Yes", "No", "Yes", "Yes", "Yes"
    ]
})

print("Running complete analytics pipeline...")

results = run_analytics_pipeline(
    df,
    target_column="Churn",
    ml_task="Classification"
)

print("\n===== PIPELINE TEST RESULTS =====")

print("\n1. Dataset Profile:")
print(results["original_profile"]["rows"], "rows")
print(results["original_profile"]["columns"], "columns")

print("\n2. Cleaning Summary:")
print(results["cleaning_summary"])

print("\n3. Statistical Insights:")
for insight in results["statistical_insights"][:5]:
    print("-", insight)

print("\n4. Outlier Results:")
print(results["outlier_results"])

print("\n5. Machine Learning Task:")
print(results["ml_task"])

print("\n6. Expert Facts:")
print(results["expert_facts"])

print("\n7. Expert Recommendations:")
for recommendation in results["expert_recommendations"]:
    print("-", recommendation["Conclusion"])

print("\nPIPELINE TEST COMPLETED!")
