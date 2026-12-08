# Analytix AI – Intelligent Data Analytics & Machine Learning Platform

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B?logo=streamlit&logoColor=white)


An interactive, general-purpose Data Analytics and Machine Learning application built using Python and Streamlit. Analytix AI allows users to upload datasets, perform automated data analysis, train machine learning models, generate AI-powered insights, and download analytical reports.

## Project Overview

Analytix AI simplifies the process of understanding datasets by combining Data Analytics, Machine Learning, Data Visualization, and Rule-Based Expert Systems in a single platform.

Users can upload different structured datasets and explore their characteristics without manually writing analysis code.

## Key Features

| Module | Features |
|---|---|
| Data Management | CSV, TSV, TXT and Excel dataset uploads |
| Data Cleaning | Missing-value handling, duplicate removal and preprocessing |
| Exploratory Data Analysis | Statistical summaries, distributions and correlation analysis |
| Machine Learning | Classification, Regression and Clustering |
| Model Comparison | Compare model performance using evaluation metrics |
| Feature Importance | Identify influential features |
| AI Expert System | Generate insights using facts, IF–THEN rules and inference |
| Custom Visualization | Create interactive charts using Plotly |
| Analytics Dashboard | View dataset statistics, quality and model results |
| Predictions | Generate predictions using trained models |
| CSV Export | Download prediction results |
| PDF Reports | Generate downloadable analytical reports |

## Technologies Used

- **Programming Language:** Python
- **Frontend and Application Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Plotly
- **PDF Generation:** ReportLab

## Machine Learning Algorithms

### 1. Classification
Used to predict categorical outcomes.

Algorithms:
- Logistic Regression
- Random Forest Classifier

### 2. Regression
Used to predict continuous numerical values.

Algorithms:
- Linear Regression
- Random Forest Regressor

### 3. Clustering
Used to group similar data points without predefined target labels.

Techniques:
- K-Means Clustering
- Silhouette Score for cluster evaluation

## AI Concepts Implemented

Analytix AI incorporates concepts from Artificial Intelligence through a rule-based expert system.

### Rule-Based Expert System

The expert system uses:

- **Knowledge Base:** Stores predefined rules and domain knowledge.
- **Facts:** Extracts information from dataset analysis.
- **IF–THEN Rules:** Applies logical conditions to identify patterns.
- **Inference Engine:** Evaluates rules against available facts.
- **Recommendations:** Generates insights and suggested actions.

Example:

IF a dataset contains missing values, THEN recommend appropriate data-cleaning operations.

This allows the application to generate interpretable, rule-based insights from uploaded datasets.

## Project Structure

```text
marketing_campaign_intelligence/
│
├── app.py
├── data_engine.py
├── ml_engine.py
├── analytics_pipeline.py
├── expert_system.py
├── analytix_report.py
├── report_generator.py
├── requirements.txt
└── README.md
```

### Main Components

| File | Responsibility |
|---|---|
| app.py | Streamlit interface and application navigation |
| data_engine.py | Dataset loading, cleaning, analysis and visualization |
| ml_engine.py | Machine learning model training and predictions |
| analytics_pipeline.py | Coordinates the complete analytics workflow |
| expert_system.py | Rule-based AI insights and inference |
| analytix_report.py | Generates general-purpose PDF reports |
| report_generator.py | Earlier marketing campaign report generator |

## Application Workflow

1. Upload a structured dataset.
2. Explore dataset statistics and column information.
3. Clean and preprocess the data.
4. Perform Exploratory Data Analysis.
5. Select a machine learning task.
6. Train and compare machine learning models.
7. Analyze feature importance.
8. Generate AI Expert System insights.
9. Create interactive visualizations.
10. Generate predictions and download CSV/PDF reports.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- ReportLab

## Installation and Execution

### Prerequisites

- Python 3.10 or later
- pip
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd marketing_campaign_intelligence
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Dataset Compatibility

Analytix AI is designed to work with different structured datasets.

Supported formats:

- CSV
- TSV
- TXT
- XLSX

Example datasets suitable for testing include:

- Iris Dataset
- Titanic Dataset
- Superstore Sales Dataset
- Customer Churn Dataset
- Wine Quality Dataset

The available machine learning task depends on the dataset's columns and selected target variable.

## Future Enhancements

- Advanced hyperparameter tuning
- Additional machine learning algorithms
- Improved automated model selection
- Advanced prediction evaluation
- More detailed PDF reports
- Cloud deployment
- Real-time analytics capabilities

## Project Objective

The main objective of Analytix AI is to make data analytics and machine learning more accessible through an interactive platform that combines automated data processing, predictive modeling, visualization, and rule-based artificial intelligence.

## License

Developed for educational purposes, academic project work, and portfolio demonstration.
