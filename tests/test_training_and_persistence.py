"""Pruebas unitarias de entrenamiento XGBoost, serialización dual y registro champion/challenger."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from izipay_mlops.data.preprocessing import TabularPreprocessor, preprocess_dataframe
from izipay_mlops.features.feature_engineering import FeatureEngineer
from izipay_mlops.inference.predictor import (
    BAND_FAST_TRACK,
    BAND_MITIGACION_2FA,
    BAND_RECHAZO_SOC,
    classify_decision_band,
)
from izipay_mlops.persistence.joblib_manager import load_model_bundle, save_model_bundle
from izipay_mlops.persistence.model_registry import ModelRegistry
from izipay_mlops.settings import SettingsBundle
from izipay_mlops.training.split import temporal_train_val_test_split
from izipay_mlops.training.trainer import ModelFactory, compute_scale_pos_weight


def test_scale_pos_weight_and_bands() -> None:
    y = np.array([0] * 96 + [1] * 4)
    assert compute_scale_pos_weight(y) == 24.0

    band_low, otp_low = classify_decision_band(0.12)
    assert (band_low, otp_low) == (BAND_FAST_TRACK, False)

    band_mid, otp_mid = classify_decision_band(0.55, transaction_amt=250.0)
    assert (band_mid, otp_mid) == (BAND_MITIGACION_2FA, True)

    band_high, otp_high = classify_decision_band(0.85)
    assert (band_high, otp_high) == (BAND_RECHAZO_SOC, False)


def test_xgboost_dual_serialization_and_reload(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    df = preprocess_dataframe(pd.read_parquet(synthetic_parquet), tmp_settings)
    split = temporal_train_val_test_split(df, time_column="TransactionDT")

    fe = FeatureEngineer()
    tr_fe = fe.fit_transform(split.train)
    va_fe = fe.transform(split.val)
    te_fe = fe.transform(split.test)

    prep = TabularPreprocessor()
    X_train = prep.fit_transform(tr_fe)
    X_val = prep.transform(va_fe)
    X_test = prep.transform(te_fe)

    strategy = ModelFactory.create(
        "xgboost_classifier",
        params={"n_estimators": 60, "max_depth": 4, "learning_rate": 0.08, "random_state": 42},
    )
    strategy.fit(
        X_train,
        split.train["isFraud"],
        X_val=X_val,
        y_val=split.val["isFraud"],
        early_stopping_rounds=15,
    )

    models_dir = tmp_settings.resolve_path("models")
    artifacts = save_model_bundle(
        strategy=strategy,
        feature_engineer=fe,
        preprocessor=prep,
        version="v_test_001",
        models_dir=models_dir,
        thresholds={"fast_track_threshold": 0.35, "soc_reject_threshold": 0.72},
        metrics={"auc_roc": 0.91, "pr_auc": 0.62},
    )

    assert artifacts["ubj"].exists()
    assert artifacts["joblib"].exists()
    assert artifacts["metadata"].exists()

    loaded = load_model_bundle(models_dir / "v_test_001")
    probs_orig = strategy.predict_proba(X_test)
    probs_loaded = loaded.estimator.predict_proba(X_test)[:, 1]
    assert np.allclose(probs_orig, probs_loaded, atol=1e-6)


def test_registry_champion_challenger_governance(tmp_path: Path) -> None:
    registry = ModelRegistry(registry_path=tmp_path / "registry.json", min_auc_roc=0.85)

    # 1. Modelo por debajo del umbral de gobernanza (0.85) NO se promueve
    e1 = registry.register_model("v1", tmp_path / "v1", metrics={"auc_roc": 0.80, "pr_auc": 0.40})
    assert e1["status"] == "challenger"
    assert registry.get_champion() is None

    # 2. Modelo >= 0.85 se promueve a champion
    e2 = registry.register_model("v2", tmp_path / "v2", metrics={"auc_roc": 0.89, "pr_auc": 0.55})
    assert e2["status"] == "champion"
    assert registry.get_champion()["version"] == "v2"

    # 3. Modelo con menor AUC-ROC queda como challenger
    e3 = registry.register_model("v3", tmp_path / "v3", metrics={"auc_roc": 0.87, "pr_auc": 0.52})
    assert e3["status"] == "challenger"
    assert registry.get_champion()["version"] == "v2"

    # 4. Modelo superior reemplaza al champion
    e4 = registry.register_model("v4", tmp_path / "v4", metrics={"auc_roc": 0.92, "pr_auc": 0.65})
    assert e4["status"] == "champion"
    assert registry.get_champion()["version"] == "v4"
