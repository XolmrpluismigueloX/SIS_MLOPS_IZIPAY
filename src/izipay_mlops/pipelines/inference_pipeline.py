"""Pipeline de inferencia batch sobre archivos Parquet."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from izipay_mlops.inference.predictor import FraudPredictor
from izipay_mlops.logging_config import get_logger
from izipay_mlops.persistence.joblib_manager import load_model_bundle
from izipay_mlops.persistence.model_registry import ModelRegistry
from izipay_mlops.settings import SettingsBundle

logger = get_logger("pipelines.inference_pipeline")


def run_batch_inference(
    input_path: Path,
    settings: SettingsBundle,
    output_path: Path | None = None,
    include_shap: bool = True,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Ejecuta scoring batch sobre un Parquet usando el modelo champion (o último disponible)."""
    if not input_path.exists():
        raise FileNotFoundError(f"Archivo de entrada para scoring no encontrado: {input_path}")

    gov_cfg = settings.config.governance
    registry = ModelRegistry(
        registry_path=settings.resolve_path(gov_cfg.registry_path),
        min_auc_roc=gov_cfg.min_auc_roc,
    )
    champ = registry.get_champion() or registry.get_latest_model()
    if champ is None:
        models_dir = settings.resolve_path(gov_cfg.models_dir)
        latest_ptr = models_dir / "latest_version.txt"
        if not latest_ptr.exists():
            raise FileNotFoundError("No existe modelo entrenado ni registrado para inferencia.")
        version_dir = models_dir / latest_ptr.read_text(encoding="utf-8").strip()
    else:
        version_dir = Path(champ["version_dir"])

    bundle = load_model_bundle(version_dir)
    predictor = FraudPredictor(
        bundle=bundle,
        top_shap_reasons=settings.config.business_rules.top_shap_reasons,
    )

    df = pd.read_parquet(input_path)
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows).copy()

    predictions = predictor.predict_dataframe(df, include_shap=include_shap)

    if output_path is None:
        pred_dir = settings.resolve_path(settings.config.inference.predictions_dir)
        pred_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output_path = pred_dir / f"predictions_{ts}.json"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(predictions, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Scoring batch completado: %d transacciones evaluadas con modelo `%s` -> %s",
        len(predictions),
        bundle.version,
        output_path,
    )
    return predictions, output_path
