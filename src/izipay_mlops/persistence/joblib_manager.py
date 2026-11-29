"""Serialización dual: formato nativo UBJSON (`.ubj`) + bundle Joblib (`.joblib`)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from xgboost import XGBClassifier

from izipay_mlops.data.preprocessing import TabularPreprocessor
from izipay_mlops.exceptions import ModelPersistenceError
from izipay_mlops.features.feature_engineering import FeatureEngineer
from izipay_mlops.logging_config import get_logger
from izipay_mlops.training.trainer import ModelStrategy, XGBoostClassifierStrategy

logger = get_logger("persistence.joblib_manager")


@dataclass
class ModelArtifactBundle:
    """Contenedor portable de todos los artefactos necesarios para inferencia reproducible."""

    version: str
    algorithm: str
    feature_engineer: FeatureEngineer
    preprocessor: TabularPreprocessor
    feature_names: list[str]
    thresholds: dict[str, float]
    metrics: dict[str, Any] = field(default_factory=dict)
    trained_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    estimator: Any = None


def save_model_bundle(
    strategy: ModelStrategy,
    feature_engineer: FeatureEngineer,
    preprocessor: TabularPreprocessor,
    version: str,
    models_dir: Path,
    thresholds: dict[str, float],
    metrics: dict[str, Any] | None = None,
    hyperparameters: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Persiste el modelo en formato nativo UBJSON (`.ubj`), bundle Joblib (`.joblib`) y `metadata.json`."""
    version_dir = models_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    ubj_path = version_dir / "xgb_model.ubj"
    bundle_path = version_dir / "model_bundle.joblib"
    metadata_path = version_dir / "metadata.json"

    try:
        strategy.save_native(ubj_path)

        trained_at = datetime.now(UTC).isoformat()
        bundle_payload = {
            "version": version,
            "algorithm": strategy.name,
            "feature_engineer": feature_engineer,
            "preprocessor": preprocessor,
            "feature_names": list(preprocessor.feature_names),
            "thresholds": dict(thresholds),
            "metrics": dict(metrics or {}),
            "trained_at_utc": trained_at,
            "hyperparameters": dict(hyperparameters or {}),
            "ubj_filename": ubj_path.name,
        }
        joblib.dump(bundle_payload, bundle_path, compress=3)

        metadata = {
            "version": version,
            "algorithm": strategy.name,
            "trained_at_utc": trained_at,
            "feature_count": len(preprocessor.feature_names),
            "feature_names": list(preprocessor.feature_names),
            "thresholds": dict(thresholds),
            "metrics": dict(metrics or {}),
            "artifacts": {
                "ubj": str(ubj_path),
                "joblib": str(bundle_path),
            },
        }
        with metadata_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)

        logger.info(
            "Artefactos guardados para versión `%s`: %s, %s",
            version,
            ubj_path,
            bundle_path,
        )
        return {"ubj": ubj_path, "joblib": bundle_path, "metadata": metadata_path}
    except Exception as exc:
        raise ModelPersistenceError(f"Error guardando artefactos del modelo `{version}`: {exc}") from exc


def load_model_bundle(version_dir: Path) -> ModelArtifactBundle:
    """Carga el bundle Joblib y el modelo nativo UBJSON desde `version_dir`."""
    bundle_path = version_dir / "model_bundle.joblib"
    ubj_path = version_dir / "xgb_model.ubj"

    if not bundle_path.exists():
        raise ModelPersistenceError(f"Bundle Joblib no encontrado: {bundle_path}")
    if not ubj_path.exists():
        raise ModelPersistenceError(f"Modelo nativo UBJSON no encontrado: {ubj_path}")

    try:
        raw = joblib.load(bundle_path)
        estimator = XGBClassifier()
        estimator.load_model(str(ubj_path))

        # Reconstruir estrategia de respaldo si hiciera falta
        _ = XGBoostClassifierStrategy

        return ModelArtifactBundle(
            version=str(raw["version"]),
            algorithm=str(raw.get("algorithm", "xgboost_classifier")),
            feature_engineer=raw["feature_engineer"],
            preprocessor=raw["preprocessor"],
            feature_names=list(raw["feature_names"]),
            thresholds=dict(raw["thresholds"]),
            metrics=dict(raw.get("metrics", {})),
            trained_at_utc=str(raw.get("trained_at_utc", "")),
            hyperparameters=dict(raw.get("hyperparameters", {})),
            estimator=estimator,
        )
    except Exception as exc:
        raise ModelPersistenceError(f"Error cargando modelo desde {version_dir}: {exc}") from exc
