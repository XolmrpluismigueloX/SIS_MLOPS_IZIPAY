"""Fixtures compartidos para pruebas unitarias y E2E de izipay-mlops."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from izipay_mlops.data.synthetic import generate_synthetic_silver_dataset
from izipay_mlops.settings import SettingsBundle, load_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> SettingsBundle:
    """Crea un workspace aislado temporal con `config.yaml` y `hyperparameters.yaml`."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "config" / "config.yaml", cfg_dir / "config.yaml")
    shutil.copy2(PROJECT_ROOT / "config" / "hyperparameters.yaml", cfg_dir / "hyperparameters.yaml")

    settings = load_settings(root_dir=tmp_path)
    # Acelerar entrenamiento en tests manteniendo calidad alta
    settings.hyperparameters["xgboost_classifier"]["base_params"]["n_estimators"] = 120
    settings.config.training.early_stopping_rounds = 20
    settings.config.training.shap_max_samples = 150
    return settings


@pytest.fixture()
def synthetic_parquet(tmp_settings: SettingsBundle) -> Path:
    """Genera un Parquet sintético Silver de 2,500 filas en el workspace temporal."""
    dest = tmp_settings.resolve_path(tmp_settings.config.data.local_path)
    generate_synthetic_silver_dataset(
        output_path=dest,
        n_rows=2_500,
        fraud_rate=0.035,
        random_state=42,
    )
    return dest
