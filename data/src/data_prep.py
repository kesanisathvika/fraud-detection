"""Adaptive validation and feature preparation for insurance-fraud datasets."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def _normalise(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _target_candidates(columns: pd.Index) -> list[str]:
    preferred = {"fraudreported", "isfraud", "fraudflag", "fraudlabel", "fraudstatus", "fraud", "target", "label"}
    return sorted(
        [column for column in columns if _normalise(column) in preferred or "fraud" in _normalise(column)],
        key=lambda column: (0 if _normalise(column) in {"fraudreported", "isfraud"} else 1, str(column)),
    )


def _binary_target(series: pd.Series) -> pd.Series | None:
    """Map common binary fraud encodings to 0/1, or return None."""
    values = series.astype("string").str.strip().str.lower()
    mapping = {"y": 1, "yes": 1, "true": 1, "1": 1, "fraud": 1, "fraudulent": 1, "positive": 1,
               "n": 0, "no": 0, "false": 0, "0": 0, "genuine": 0, "legitimate": 0, "negative": 0}
    mapped = values.map(mapping)
    if series.notna().any() and mapped[series.notna()].isna().any():
        return None
    return mapped.astype("Int64")


def find_fraud_target(data: pd.DataFrame) -> tuple[str, pd.Series]:
    """Find and validate a recognizable, binary fraud target in an uploaded file."""
    candidates = _target_candidates(data.columns)
    if not candidates:
        raise ValueError("No suitable fraud target was found. Include a recognizable binary column such as 'fraud reported', 'is_fraud', or 'fraud_flag' with Y/N, Yes/No, True/False, or 1/0 values.")
    invalid = []
    for column in candidates:
        mapped = _binary_target(data[column])
        if mapped is not None and mapped.dropna().nunique() == 2:
            return column, mapped
        invalid.append(f"{column!r} is not a binary supported fraud label")
    raise ValueError("A fraud-like column was found, but it is not usable: " + "; ".join(invalid) + ".")


def _is_identifier(column: str) -> bool:
    name = _normalise(column)
    return name in {"claimnumber", "claimid", "id", "recordid", "policyid", "customerid"} or name.endswith("identifier")


def _claim_value_column(data: pd.DataFrame, features: list[str]) -> str | None:
    normalised = {_normalise(column): column for column in features}
    for candidate in ("totalclaim", "claimamount", "claimvalue", "amountclaimed", "lossamount", "claimcost"):
        if candidate in normalised:
            return normalised[candidate]
    return next((column for column in features if "claim" in _normalise(column) and is_numeric_dtype(data[column])), None)


def prepare_data(data: pd.DataFrame, training: bool) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    """Validate data and infer features, data types, dates, identifiers and target."""
    if data.empty:
        raise ValueError("The uploaded CSV has no rows.")
    cleaned = data.copy().replace(r"^\s*(\*|)$", pd.NA, regex=True)
    columns_by_name = {_normalise(column): column for column in cleaned.columns}
    age_column = columns_by_name.get("ageofdriver")
    income_column = columns_by_name.get("annualincome")
    zip_column = columns_by_name.get("zipcode")
    if age_column:
        cleaned.loc[pd.to_numeric(cleaned[age_column], errors="coerce") > 100, age_column] = pd.NA
    if income_column:
        cleaned.loc[pd.to_numeric(cleaned[income_column], errors="coerce") <= 0, income_column] = pd.NA
    if zip_column:
        cleaned.loc[pd.to_numeric(cleaned[zip_column], errors="coerce") == 0, zip_column] = pd.NA
    target_column, labels = find_fraud_target(cleaned)
    y = labels if training else None
    if training:
        valid = labels.notna()
        cleaned, y = cleaned.loc[valid].copy(), labels.loc[valid].astype(int)
        if len(cleaned) < 20:
            raise ValueError("At least 20 labelled claims are required for a fair train/test split.")

    excluded = {
        target_column,
        *[column for column in cleaned.columns if _is_identifier(str(column))],
        *[column for column in cleaned.columns if _normalise(column) in {"fraudprobability", "investigate"}],
    }
    dates = [column for column in cleaned.columns if "date" in _normalise(column)]
    engineered = pd.DataFrame(index=cleaned.index)
    for column in dates:
        parsed = pd.to_datetime(
            cleaned[column], errors="coerce",
            format="%m/%d/%Y" if _normalise(column) == "claimdate" else None,
            dayfirst=False,
        )
        for suffix, values in {"year": parsed.dt.year, "month": parsed.dt.month, "day": parsed.dt.day, "day_of_week": parsed.dt.dayofweek}.items():
            engineered[f"{column}__{suffix}"] = values
        excluded.add(column)
    raw_features = [column for column in cleaned.columns if column not in excluded]
    if not raw_features:
        raise ValueError("No usable features remain after removing the fraud target and identifier fields.")
    features = pd.concat([cleaned[raw_features], engineered], axis=1)
    # Claim-time, scale-stable transformations. They use only existing claim fields.
    if income_column and income_column in features:
        income = pd.to_numeric(features[income_column], errors="coerce")
        features[f"{income_column}__log1p"] = np.log1p(income.clip(lower=0))
        claim_value_column = _claim_value_column(features, list(features.columns))
        if claim_value_column:
            claim_value = pd.to_numeric(features[claim_value_column], errors="coerce")
            features["claim_value_to_income"] = claim_value.div(income).replace([np.inf, -np.inf], np.nan)
    numeric, categorical = [], []
    for column in features.columns:
        series = features[column]
        if _normalise(column) == "zipcode":
            categorical.append(column)
        elif is_numeric_dtype(series) or is_bool_dtype(series):
            numeric.append(column)
        else:
            converted = pd.to_numeric(series, errors="coerce")
            populated = series.notna().sum()
            if populated and converted.notna().sum() / populated >= .9:
                features[column] = converted
                numeric.append(column)
            else:
                categorical.append(column)
    return features, y, {"features": list(features.columns), "numeric": numeric, "categorical": categorical,
                          "claim_value_column": _claim_value_column(features, list(features.columns)),
                          "target_column": target_column, "date_columns": dates,
                          "excluded_identifiers": sorted(set(cleaned.columns) - set(raw_features) - set(dates) - {target_column}),
                          "dataset": "uploaded_insurance_claims"}
