
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def detect_ml_task(df, target_column=None):
    """Suggest a suitable machine learning task."""

    if target_column is None:
        return "Clustering"

    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist.")

    target = df[target_column].dropna()

    if target.empty:
        raise ValueError("Target column contains no valid values.")

    if (
        pd.api.types.is_object_dtype(target)
        or pd.api.types.is_string_dtype(target)
        or isinstance(target.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(target)
    ):
        return "Classification"

    if pd.api.types.is_numeric_dtype(target):
        return "Regression"

    return "Classification"


def _build_preprocessor(X):
    """Create preprocessing steps for numerical and categorical features."""

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError(
            "No usable feature columns were found. "
            "Include at least one feature column besides the target."
        )

    return ColumnTransformer(transformers)


def _classification_split(X, y, test_fraction=0.2, random_state=42):
    """
    Split classification data safely.

    Uses stratified splitting when possible.
    Otherwise, keeps at least one training record for every class.
    """

    class_counts = y.value_counts()
    number_of_classes = len(class_counts)
    number_of_rows = len(y)

    if number_of_classes < 2:
        raise ValueError(
            "Classification requires at least two different classes. "
            "Choose a categorical target with at least two distinct values."
        )

    desired_test_count = max(
        1,
        int(np.ceil(number_of_rows * test_fraction))
    )

    maximum_test_count = number_of_rows - number_of_classes

    if maximum_test_count < 1:
        raise ValueError(
            "There are not enough records to create both training and "
            "testing sets while keeping every class in training. "
            "Use a dataset with more records per class or choose another target."
        )

    test_count = min(
        desired_test_count,
        maximum_test_count
    )

    train_count = number_of_rows - test_count

    # Use stratified splitting whenever it is valid.
    if (
        class_counts.min() >= 2
        and test_count >= number_of_classes
        and train_count >= number_of_classes
    ):
        return train_test_split(
            X,
            y,
            test_size=test_count,
            random_state=random_state,
            stratify=y,
        )

    # Fallback: keep at least one record of every class in training.
    rng = np.random.RandomState(random_state)

    y_values = y.to_numpy()

    training_indices = []
    remaining_indices = []

    for class_value in class_counts.index:

        class_indices = np.flatnonzero(
            y_values == class_value
        )

        rng.shuffle(class_indices)

        training_indices.append(
            int(class_indices[0])
        )

        remaining_indices.extend(
            int(index) for index in class_indices[1:]
        )

    rng.shuffle(remaining_indices)

    test_indices = remaining_indices[:test_count]

    training_indices.extend(
        remaining_indices[test_count:]
    )

    if not test_indices:
        raise ValueError(
            "A separate test set could not be created. "
            "Add more records or choose a different target column."
        )

    return (
        X.iloc[training_indices],
        X.iloc[test_indices],
        y.iloc[training_indices],
        y.iloc[test_indices],
    )


def train_classification_models(df, target_column):
    """Train and compare classification models."""

    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    data = df.dropna(
        subset=[target_column]
    ).copy()

    if len(data) < 3:
        raise ValueError(
            "At least three records with a target value are required "
            "for classification."
        )

    X = data.drop(columns=[target_column])

    y = data[target_column]

    if y.nunique() < 2:
        raise ValueError(
            "Classification requires at least two different classes."
        )

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns are available. The dataset needs at least "
            "one input column in addition to the target column."
        )

    X_train, X_test, y_train, y_test = _classification_split(
        X,
        y
    )

    preprocessor = _build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
    }

    results = {}

    used_fallback = (
        y.value_counts().min() < 2
        or len(X_test) < y.nunique()
    )

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(X_test)

        results[name] = {
            "model": pipeline,

            "accuracy": accuracy_score(
                y_test,
                predictions
            ),

            "report": classification_report(
                y_test,
                predictions,
                zero_division=0
            ),

            "train_records": len(X_train),

            "test_records": len(X_test),

            "classes_in_training": list(
                pd.unique(y_train)
            ),

            "classes_in_testing": list(
                pd.unique(y_test)
            ),

            "split_note": (
                "A safe non-stratified split was used because the class "
                "counts were too small for stratification. Classes with "
                "only one record were kept in training and are not "
                "represented in the test set."
                if used_fallback else ""
            ),
        }

    return results


def train_regression_models(df, target_column):
    """Train and compare regression models."""

    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    data = df.dropna(
        subset=[target_column]
    ).copy()

    X = data.drop(
        columns=[target_column]
    )

    y = pd.to_numeric(
        data[target_column],
        errors="coerce"
    )

    valid_rows = y.notna()

    X = X.loc[valid_rows]

    y = y.loc[valid_rows]

    if len(y) < 5:
        raise ValueError(
            "At least 5 valid records are required."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Target must contain at least two values."
        )

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns are available. Include at least one "
            "input column in addition to the target column."
        )

    preprocessor = _build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),
    }

    results = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(X_test)

        mse = mean_squared_error(
            y_test,
            predictions
        )

        results[name] = {
            "model": pipeline,

            "mae": mean_absolute_error(
                y_test,
                predictions
            ),

            "mse": mse,

            "rmse": np.sqrt(mse),

            "r2": r2_score(
                y_test,
                predictions
            ),
        }

    return results


def perform_clustering(df, n_clusters=3):
    """Perform K-Means clustering and evaluate cluster quality."""

    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError(
            "Number of clusters must be at least 2."
        )

    data = df.copy()

    numerical_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    X = data[numerical_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.dropna(
        axis=1,
        how="all"
    )

    if X.shape[1] < 2:
        raise ValueError(
            "At least two usable numerical columns are required."
        )

    if len(X) < n_clusters:
        raise ValueError(
            "Number of records must be at least the number of clusters."
        )

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(X)

    X_scaled = scaler.fit_transform(X_imputed)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(
        X_scaled
    )

    
    if (
        len(set(clusters)) > 1
        and len(set(clusters)) < len(X_scaled)
    ):
        score = silhouette_score(
            X_scaled,
            clusters,
            sample_size=min(1000, len(X_scaled)),
            random_state=42
        )
    else:
        score = None


    data["Cluster"] = clusters

    cluster_profiles = data.groupby(
        "Cluster"
    )[X.columns].mean()

    return {
        "model": model,

        "data": data,

        "cluster_counts": data[
            "Cluster"
        ].value_counts().sort_index(),

        "cluster_profiles": cluster_profiles,

        "inertia": model.inertia_,

        "silhouette_score": score,

        "features": X.columns.tolist(),
    }


def compare_models(results, task):
    """Compare trained models and identify the best one."""

    if not results:
        raise ValueError(
            "No model results available."
        )

    if task == "Classification":

        metric = "accuracy"

        best_name = max(
            results,
            key=lambda name: results[name][metric]
        )

    elif task == "Regression":

        metric = "rmse"

        best_name = min(
            results,
            key=lambda name: results[name][metric]
        )

    else:
        raise ValueError(
            "Comparison currently supports Classification and Regression."
        )

    comparison = []

    for name, result in results.items():

        comparison.append({
            "Model": name,
            metric.upper(): result[metric]
        })

    comparison_df = pd.DataFrame(
        comparison
    )

    return {
        "comparison": comparison_df,

        "best_model": best_name,

        "best_score": results[best_name][metric],

        "metric_used": metric,
    }


def get_feature_importance(model_pipeline):
    """Extract feature importance from a trained ML pipeline."""

    preprocessor = model_pipeline.named_steps[
        "preprocessor"
    ]

    model = model_pipeline.named_steps[
        "model"
    ]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):

        importance_values = model.feature_importances_

    elif hasattr(model, "coef_"):

        coefficients = np.asarray(
            model.coef_
        )

        if coefficients.ndim == 2:

            importance_values = np.mean(
                np.abs(coefficients),
                axis=0
            )

        else:

            importance_values = np.abs(
                coefficients
            )

    else:
        raise ValueError(
            "This model does not support feature importance."
        )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    return importance_df


def make_predictions(model_pipeline, new_data):
    """Generate predictions for new records."""

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError(
            "New data must be a pandas DataFrame."
        )

    if new_data.empty:
        raise ValueError(
            "No records provided for prediction."
        )

    preprocessor = model_pipeline.named_steps[
        "preprocessor"
    ]

    expected_columns = list(
        preprocessor.feature_names_in_
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in new_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    prediction_data = new_data[
        expected_columns
    ].copy()

    predictions = model_pipeline.predict(
        prediction_data
    )

    result = new_data.copy()

    result["Predicted_Result"] = predictions

    if hasattr(model_pipeline, "predict_proba"):

        probabilities = model_pipeline.predict_proba(
            prediction_data
        )

        classes = model_pipeline.named_steps[
            "model"
        ].classes_

        for index, class_name in enumerate(classes):

            result[
                f"Probability_{class_name}"
            ] = probabilities[:, index]

    return result
