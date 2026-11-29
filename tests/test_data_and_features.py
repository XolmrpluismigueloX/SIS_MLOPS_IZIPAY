"""Pruebas unitarias de ingesta, validación, preprocesamiento, split temporal y features."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from izipay_mlops.data.ingestion import ingest_data
from izipay_mlops.data.preprocessing import TabularPreprocessor, preprocess_dataframe
from izipay_mlops.data.validation import validate_dataset
from izipay_mlops.exceptions import DataValidationError
from izipay_mlops.features.feature_engineering import FeatureEngineer
from izipay_mlops.settings import SettingsBundle
from izipay_mlops.training.split import temporal_train_val_test_split


def test_ingest_and_validate_synthetic_dataset(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    df, raw_path = ingest_data(tmp_settings)
    assert raw_path.exists()
    assert len(df) == 2_500
    assert {"TransactionID", "TransactionDT", "isFraud", "TransactionAmt"}.issubset(df.columns)

    report, report_path = validate_dataset(df, tmp_settings, raise_on_error=True)
    assert report_path.exists()
    assert report["passed"] is True
    assert 0.01 <= report["fraud_rate"] <= 0.10


def test_validation_rejects_invalid_target(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    df = pd.read_parquet(synthetic_parquet)
    df.loc[0, "isFraud"] = 99
    with pytest.raises(DataValidationError):
        validate_dataset(df, tmp_settings, raise_on_error=True)


def test_temporal_split_strict_ordering_and_no_leakage(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    df = pd.read_parquet(synthetic_parquet)
    # Desordenar intencionalmente para verificar que el preprocesamiento y split ordenan por TransactionDT
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    clean = preprocess_dataframe(shuffled, tmp_settings)
    split = temporal_train_val_test_split(clean, time_column="TransactionDT")

    assert len(split.train) + len(split.val) + len(split.test) == len(clean)
    assert split.train["TransactionDT"].max() <= split.val["TransactionDT"].min()
    assert split.val["TransactionDT"].max() <= split.test["TransactionDT"].min()


def test_feature_engineering_and_preprocessor_no_leakage(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    df = preprocess_dataframe(pd.read_parquet(synthetic_parquet), tmp_settings)
    split = temporal_train_val_test_split(df, time_column="TransactionDT")

    fe = FeatureEngineer(high_ticket_threshold=200.0)
    tr_fe = fe.fit_transform(split.train)
    te_fe = fe.transform(split.test)

    assert "is_high_ticket_200" in tr_fe.columns
    assert "amt_to_card1_mean_ratio" in tr_fe.columns
    assert "amt_x_hora_sin" in tr_fe.columns

    prep = TabularPreprocessor(excluded_columns=["TransactionID", "isFraud", "TransactionDT"])
    X_train = prep.fit_transform(tr_fe)
    X_test = prep.transform(te_fe)

    assert list(X_train.columns) == list(X_test.columns)
    assert "TransactionID" not in X_train.columns
    assert "isFraud" not in X_train.columns
    assert "TransactionDT" not in X_train.columns
    assert int(X_train.isna().sum().sum()) == 0
    assert int(X_test.isna().sum().sum()) == 0
