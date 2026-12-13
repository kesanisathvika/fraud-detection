"""Leakage-safe Logistic Regression versus XGBoost fraud-model comparison."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from .data_prep import prepare_data
except ImportError:  # pragma: no cover - direct script execution
    from data_prep import prepare_data


RANDOM_STATE = 42


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """The identical fitted preprocessing steps used by both models."""
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            # Scaling does not harm XGBoost and is necessary for stable logistic coefficients.
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def _without_train_duplicates(X_train: pd.DataFrame, X_other: pd.DataFrame, schema: dict):
    duplicated = X_train.columns[X_train.T.duplicated()].tolist()
    numeric = [column for column in schema["numeric"] if column not in duplicated]
    categorical = [column for column in schema["categorical"] if column not in duplicated]
    return X_train.drop(columns=duplicated), X_other.drop(columns=duplicated), numeric, categorical, duplicated


def _threshold_from_validation(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose a validation-only threshold that prioritises useful fraud recall.

    Thresholds achieving at least 50% fraud recall are preferred, provided they
    retain practical specificity and do not flag most claims.  Within that set,
    F1 is maximised.  If no such threshold exists, the best practical F1 is
    selected instead.  The hold-out test set is never used here.
    """
    candidates = np.arange(.10, .91, .01)
    scored = []
    for threshold in candidates:
        predicted = probabilities >= threshold
        tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if tn + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        positive_rate = float(predicted.mean())
        scored.append({"f1": float(f1_score(y_true, predicted, zero_division=0)),
                       "recall": recall, "specificity": specificity,
                       "flagged_rate": positive_rate, "threshold": float(threshold)})
    practical = [item for item in scored if item["specificity"] >= .50 and item["flagged_rate"] <= .50]
    recall_first = [item for item in practical if item["recall"] >= .50]
    choices = recall_first or practical or scored
    return max(choices, key=lambda item: (item["f1"], item["specificity"], item["recall"], -item["flagged_rate"]))["threshold"]


def _validation_threshold_summary(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    """Record the validation-only evidence used to select a model threshold."""
    predictions = probabilities >= threshold
    evaluation = _evaluation(y_true, predictions, probabilities, threshold)
    return {"selected_threshold": float(threshold), "validation_f1": evaluation["f1_score"],
            "validation_recall": evaluation["recall"], "validation_specificity": evaluation["specificity"],
            "validation_flagged_rate": evaluation["flagged_rate"]}


def _evaluation(y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Calculate one model's held-out metrics from its own outputs only."""
    if len(y_true) != len(predictions) or len(y_true) != len(probabilities):
        raise ValueError("Predictions and probabilities must align with the held-out labels.")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    recall = float(recall_score(y_true, predictions, zero_division=0))
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": recall,
        "sensitivity_recall": recall,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "threshold": float(threshold),
        "flagged_rate": float(predictions.mean()),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    }


def _curve_data(y_true: pd.Series, probabilities: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    return {"roc": pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}),
            "pr": pd.DataFrame({"recall": recall, "precision": precision})}


def _feature_importance(model: Pipeline, limit: int = 15) -> pd.DataFrame:
    transformer, classifier = model.named_steps["preprocess"], model.named_steps["model"]
    names = transformer.get_feature_names_out()
    labels = [name.replace("numeric__", "").replace("categorical__", "").replace("onehot__", "") for name in names]
    return (pd.DataFrame({"Feature": labels, "Importance": classifier.feature_importances_})
            .sort_values("Importance", ascending=False).head(limit).reset_index(drop=True))


@dataclass
class ComparisonResult:
    xgb_bundle: dict
    metrics: pd.DataFrame
    details: dict
    curves: dict
    feature_importance: pd.DataFrame
    removed_columns: list[str]


def run_comparison(data: pd.DataFrame, search_iterations: int = 30, tuning_row_limit: int = 4000) -> ComparisonResult:
    """Fit both models on the same split and evaluate once on identical test claims."""
    X, y, schema = prepare_data(data, training=True)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_test, numeric, categorical, removed = _without_train_duplicates(X_train_raw, X_test_raw, schema)
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=.20, random_state=RANDOM_STATE, stratify=y_train
    )
    if len(X_fit) > tuning_row_limit:
        X_tune, _, y_tune, _ = train_test_split(X_fit, y_fit, train_size=tuning_row_limit, random_state=RANDOM_STATE, stratify=y_fit)
    else:
        X_tune, y_tune = X_fit, y_fit
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())

    # Both estimators receive precisely the same imputation, scaling and encoding pipeline.
    logistic_pipeline = Pipeline([("preprocess", _preprocessor(numeric, categorical)), ("model", LogisticRegression(
        max_iter=3000, random_state=RANDOM_STATE,
    ))])
    logistic_search = GridSearchCV(logistic_pipeline, {
        "model__C": [.01, .1, 1.0, 10.0, 100.0], "model__class_weight": [None, "balanced"],
        "model__solver": ["liblinear", "lbfgs"], "model__penalty": ["l2"],
    }, scoring="accuracy", cv=cv, n_jobs=1, refit=True)
    logistic_search.fit(X_tune, y_tune)
    logistic_validation = clone(logistic_search.best_estimator_).fit(X_fit, y_fit)
    logistic_validation_probability = logistic_validation.predict_proba(X_validation)[:, 1]
    logistic_threshold = _threshold_from_validation(y_validation, logistic_validation_probability)
    logistic_threshold_comparison = _validation_threshold_summary(
        y_validation, logistic_validation_probability, logistic_threshold
    )
    final_logistic = clone(logistic_search.best_estimator_).fit(X_train, y_train)

    xgb_pipeline = Pipeline([("preprocess", _preprocessor(numeric, categorical)), ("model", XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
    ))])
    # PR-AUC is the tuning objective because it evaluates fraud-class ranking
    # directly and does not reward a model for mostly predicting genuine claims.
    xgb_search = RandomizedSearchCV(xgb_pipeline, {
        "model__n_estimators": [100, 200, 350], "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [.01, .03, .05, .08], "model__subsample": [.7, .85, 1.0],
        "model__colsample_bytree": [.7, .85, 1.0], "model__min_child_weight": [1, 3, 5, 10],
        "model__gamma": [0.0, .1, .5, 1.0], "model__reg_alpha": [0.0, .01, .1, .5],
        "model__reg_lambda": [.5, 1.0, 2.0, 5.0],
        "model__scale_pos_weight": [1.0, round(imbalance_ratio / 2, 3), round(imbalance_ratio, 3)],
    }, n_iter=search_iterations, scoring="average_precision", cv=cv, refit=True, random_state=RANDOM_STATE, n_jobs=1)
    xgb_search.fit(X_tune, y_tune)
    xgb_validation = clone(xgb_search.best_estimator_).fit(X_fit, y_fit)
    xgb_validation_probability = xgb_validation.predict_proba(X_validation)[:, 1]
    xgb_threshold = _threshold_from_validation(y_validation, xgb_validation_probability)
    xgb_threshold_comparison = _validation_threshold_summary(
        y_validation, xgb_validation_probability, xgb_threshold
    )
    final_xgb = clone(xgb_search.best_estimator_).fit(X_train, y_train)

    # Keep the outputs separate all the way through evaluation.  In particular,
    # never derive XGBoost metrics from the Logistic Regression arrays (or vice versa).
    logistic_probabilities = final_logistic.predict_proba(X_test)[:, 1]
    xgb_probabilities = final_xgb.predict_proba(X_test)[:, 1]
    logistic_predictions = logistic_probabilities >= logistic_threshold
    xgb_predictions = xgb_probabilities >= xgb_threshold
    logistic_result = _evaluation(y_test, logistic_predictions, logistic_probabilities, logistic_threshold)
    xgb_result = _evaluation(y_test, xgb_predictions, xgb_probabilities, xgb_threshold)
    prediction_diagnostics = {
        "same_test_split": True,
        "test_rows": int(len(y_test)),
        "logistic_threshold": float(logistic_threshold),
        "xgb_threshold": float(xgb_threshold),
        "binary_predictions_identical": bool(np.array_equal(logistic_predictions, xgb_predictions)),
        "different_prediction_count": int(np.count_nonzero(logistic_predictions != xgb_predictions)),
        "probabilities_identical": bool(np.array_equal(logistic_probabilities, xgb_probabilities)),
        "different_probability_count": int(np.count_nonzero(logistic_probabilities != xgb_probabilities)),
        "probability_mean_absolute_difference": float(np.mean(np.abs(logistic_probabilities - xgb_probabilities))),
        "logistic_confusion_matrix": logistic_result["confusion_matrix"],
        "xgb_confusion_matrix": xgb_result["confusion_matrix"],
    }
    heldout = data.loc[X_test_raw.index]
    value_column = schema["claim_value_column"]
    values = pd.to_numeric(heldout[value_column], errors="coerce") if value_column else pd.Series(0.0, index=heldout.index)
    xgb_result["financial_impact_aud"] = {
        "test_claim_value": round(float(values.sum()), 2),
        "confirmed_fraud_value": round(float(values.loc[y_test == 1].sum()), 2),
        "potential_fraud_value_prioritised": round(float(values.loc[(y_test == 1) & xgb_predictions].sum()), 2),
        "note": ("Potential value, not guaranteed savings; investigation and recovery costs are excluded."
                 if value_column else "No recognizable claim-value field was found; financial values are unavailable."),
    }
    xgb_result["data"] = {"dataset": schema["dataset"], "rows": int(len(X)), "train_rows": int(len(X_train)),
                          "test_rows": int(len(X_test)), "fraud_rate": round(float(y.mean()), 4)}
    metric_names = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "pr_auc", "flagged_rate"]
    comparison = pd.DataFrame([
        {"Algorithm": "Logistic Regression", **{name: logistic_result[name] for name in metric_names}},
        {"Algorithm": "XGBoost", **{name: xgb_result[name] for name in metric_names}},
    ])
    differences = {name: (xgb_result[name] - logistic_result[name]) * 100 for name in metric_names}
    return ComparisonResult(
        xgb_bundle={"pipeline": final_xgb, "threshold": xgb_threshold, "features": list(X_train.columns), "dataset": schema["dataset"]},
        metrics=comparison,
        details={"Logistic Regression": logistic_result, "XGBoost": xgb_result,
                 "metric_differences_percentage_points": differences,
                 "logistic_cv_accuracy": float(logistic_search.best_score_), "xgb_cv_pr_auc": float(xgb_search.best_score_),
                 "tuning_rows": int(len(X_tune)), "fraud_rate": float(y.mean()),
                 "class_ratio_negative_to_positive": imbalance_ratio,
                 "logistic_parameters": logistic_search.best_params_, "xgb_parameters": xgb_search.best_params_,
                 "prediction_diagnostics": prediction_diagnostics,
                 "threshold_selection": {"objective": "validation_recall_first_f1", "Logistic Regression": logistic_threshold_comparison,
                                         "XGBoost": xgb_threshold_comparison}},
        curves={"Logistic Regression": _curve_data(y_test, logistic_probabilities), "XGBoost": _curve_data(y_test, xgb_probabilities)},
        feature_importance=_feature_importance(final_xgb), removed_columns=removed,
    )
