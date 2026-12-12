import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def detect_ml_warnings(df: pd.DataFrame, target_col: str, feature_cols: list[str]) -> list[str]:
    """
    Returns a list of human-readable warning strings for potential ML issues:
      - ID-like features (unique ratio >= 0.95, object/string/integer dtype).
      - Target leakage: numeric features with |r| >= 0.95 against a numeric target.
    """
    warnings: list[str] = []
    total_rows = len(df)

    # --- ID-like feature warnings ---
    for col in feature_cols:
        if total_rows == 0:
            continue
        dtype = df[col].dtype
        # Skip datetime columns so converted date columns are not falsely flagged as IDs
        if pd.api.types.is_datetime64_any_dtype(dtype):
            continue
        unique_ratio = df[col].nunique(dropna=True) / total_rows
        is_obj_or_int = (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_integer_dtype(dtype)
        )
        if unique_ratio >= 0.95 and is_obj_or_int:
            warnings.append(
                f"Feature '{col}' looks like an ID column "
                f"({unique_ratio:.0%} unique values). Consider removing it."
            )

    # --- Target leakage warnings (numeric target only) ---
    if target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
        target_series = df[target_col].dropna()
        for col in feature_cols:
            if col == target_col:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                valid = df[[col, target_col]].dropna()
                if len(valid) >= 2:
                    r = valid[col].corr(valid[target_col])
                    if abs(r) >= 0.95:
                        warnings.append(
                            f"Feature '{col}' is highly correlated with target '{target_col}' "
                            f"(r={r:.2f}). Potential target leakage — review before training."
                        )

    return warnings


def detect_task_type(series: pd.Series) -> str:
    """
    Suggests 'Classification' for categorical/boolean targets or numeric targets
    with few unique values (<= 10), and 'Regression' for continuous numeric targets.
    """
    clean = series.dropna()
    if pd.api.types.is_bool_dtype(clean) or not pd.api.types.is_numeric_dtype(clean):
        return "Classification"
    if clean.nunique() <= 10:
        return "Classification"
    return "Regression"


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    task_type: str,
    model_name: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Trains a scikit-learn pipeline and returns metrics, evaluation data,
    and top feature importances.
    """
    work_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if len(work_df) < 10:
        raise ValueError("Not enough non-null rows (need at least 10) to train a model.")

    X = work_df[feature_cols].copy()
    y = work_df[target_col].copy()

    # Convert datetime feature columns to numeric timestamps so sklearn can process them
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].apply(
                lambda v: pd.to_datetime(v).timestamp() if pd.notna(v) else np.nan
            ).astype(float)

    num_features = X.select_dtypes(include=["number"]).columns.tolist()
    cat_features = [c for c in X.columns if c not in num_features]

    transformers = []
    if num_features:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_features,
        ))
    if cat_features:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_features,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    # Select model
    if task_type == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid_mask = y.notna()
        X, y = X[valid_mask], y[valid_mask]

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=random_state),
        }
    else:
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification requires at least 2 distinct target classes.")

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state),
        }

    if model_name not in models:
        raise ValueError(f"Unsupported model: {model_name}")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", models[model_name]),
    ])

    stratify_y = y if (task_type == "Classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Extract feature importances / coefficients
    raw_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [name.split("__", 1)[-1] for name in raw_names]
    fitted_model = pipeline.named_steps["model"]

    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        coef = np.abs(fitted_model.coef_)
        importances = coef.mean(axis=0) if coef.ndim > 1 else coef
    else:
        importances = np.zeros(len(clean_names))

    importance_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )

    result = {
        "task_type": task_type,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "importance_df": importance_df,
        "pipeline": pipeline,
        "feature_cols": feature_cols,
    }

    if task_type == "Regression":
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        result["metrics"] = {
            "R² Score": round(float(r2_score(y_test, y_pred)), 4),
            "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
            "RMSE": round(rmse, 4),
        }
        result["pred_df"] = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
    else:
        labels = sorted(y.unique().tolist())
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        result["metrics"] = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "F1 Score (Weighted)": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        }
        result["confusion_matrix"] = cm
        result["labels"] = labels

    return result


def compare_models(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    task_type: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Trains all 3 models for the chosen task on the exact same train/test split
    and returns a comparison DataFrame with metrics and training time (ms).
    """
    import time

    # Prepare data once (same split for all models)
    work_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if len(work_df) < 10:
        raise ValueError("Not enough non-null rows (need at least 10) to train models.")

    X = work_df[feature_cols].copy()
    y = work_df[target_col].copy()

    # Convert datetime feature columns to numeric timestamps
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].apply(
                lambda v: pd.to_datetime(v).timestamp() if pd.notna(v) else np.nan
            ).astype(float)

    num_features = X.select_dtypes(include=["number"]).columns.tolist()
    cat_features = [c for c in X.columns if c not in num_features]

    transformers = []
    if num_features:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_features,
        ))
    if cat_features:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_features,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    # Select models
    if task_type == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid_mask = y.notna()
        X, y = X[valid_mask], y[valid_mask]

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=random_state),
        }
    else:
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification requires at least 2 distinct target classes.")

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state),
        }

    stratify_y = y if (task_type == "Classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )

    rows = []
    for model_name, model in models.items():
        try:
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model),
            ])

            start = time.time()
            pipeline.fit(X_train, y_train)
            train_ms = (time.time() - start) * 1000

            y_pred = pipeline.predict(X_test)

            if task_type == "Regression":
                rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
                metrics = {
                    "Model": model_name,
                    "R² Score": round(float(r2_score(y_test, y_pred)), 4),
                    "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
                    "RMSE": round(rmse, 4),
                    "Train Time (ms)": round(train_ms, 2),
                }
            else:
                metrics = {
                    "Model": model_name,
                    "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                    "F1 Score (Weighted)": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
                    "Train Time (ms)": round(train_ms, 2),
                }

            rows.append(metrics)
        except Exception:
            # If a model fails, append a row with NaN metrics so column structure is preserved
            error_metrics = {"Model": model_name}
            if task_type == "Regression":
                error_metrics.update({
                    "R² Score": None,
                    "MAE": None,
                    "RMSE": None,
                    "Train Time (ms)": None,
                })
            else:
                error_metrics.update({
                    "Accuracy": None,
                    "F1 Score (Weighted)": None,
                    "Train Time (ms)": None,
                })
            rows.append(error_metrics)

    return pd.DataFrame(rows)