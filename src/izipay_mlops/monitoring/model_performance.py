"""Evaluación de degradación de modelo y regla de alerta crítica de gobernanza."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from izipay_mlops.logging_config import get_logger
from izipay_mlops.monitoring.data_drift import compute_drift_report
from izipay_mlops.persistence.joblib_manager import ModelArtifactBundle
from izipay_mlops.settings import SettingsBundle

logger = get_logger("monitoring.model_performance")


def evaluate_monitoring_status(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    bundle: ModelArtifactBundle,
    settings: SettingsBundle,
    run_id: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Evalúa drift (PSI + KS), degradación de AUC-ROC y bandera `alerta_critica`.

    Regla contractual con n8n WF-1B:
    `alerta_critica = (psi > 0.25) or (auc_roc < 0.85) or (tasa_fraude > 0.05)`
    """
    mon_cfg = settings.config.monitoring
    schema = settings.config.schema_cfg

    drift = compute_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        key_features=mon_cfg.key_features,
        bins=mon_cfg.psi_bins,
        psi_threshold=mon_cfg.psi_threshold,
        ks_pvalue_threshold=mon_cfg.ks_pvalue_threshold,
    )

    # Preparar features para evaluar AUC sobre current_df si existe etiqueta real
    df_fe = bundle.feature_engineer.transform(current_df)
    X_cur = bundle.preprocessor.transform(df_fe)
    probs = np.asarray(bundle.estimator.predict_proba(X_cur)[:, 1], dtype=np.float64)

    target_col = schema.target_column
    if target_col in current_df.columns and current_df[target_col].nunique() >= 2:
        y_cur = current_df[target_col].astype(int).to_numpy()
        auc_roc = float(roc_auc_score(y_cur, probs))
        tasa_fraude = float(y_cur.mean())
    else:
        # Si no hay etiquetas en producción, usar AUC de referencia del champion y tasa predicha SOC
        auc_roc = float(bundle.metrics.get("auc_roc", 0.0))
        soc_th = float(bundle.thresholds.get("soc_reject_threshold", 0.72))
        tasa_fraude = float(np.mean(probs >= soc_th))

    psi_val = float(drift["primary_psi"])
    alerta_critica = bool(
        (psi_val > mon_cfg.psi_threshold)
        or (auc_roc < mon_cfg.min_auc_roc)
        or (tasa_fraude > mon_cfg.max_fraud_rate)
    )

    now_iso = datetime.now(UTC).isoformat()
    effective_run_id = run_id or f"mon_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"

    n8n_payload = {
        "timestamp_utc": now_iso,
        "dag_id": settings.config.project.dag_id,
        "run_id": effective_run_id,
        "psi": round(psi_val, 6),
        "auc_roc": round(auc_roc, 6),
        "tasa_fraude": round(tasa_fraude, 6),
        "alerta_critica": alerta_critica,
    }

    full_report: dict[str, Any] = {
        "timestamp_utc": now_iso,
        "run_id": effective_run_id,
        "model_version": bundle.version,
        "n8n_payload": n8n_payload,
        "drift": drift,
        "thresholds": {
            "psi_threshold": mon_cfg.psi_threshold,
            "min_auc_roc": mon_cfg.min_auc_roc,
            "max_fraud_rate": mon_cfg.max_fraud_rate,
        },
        "current_rows": int(len(current_df)),
        "reference_rows": int(len(reference_df)),
    }

    out_dir = settings.resolve_path(mon_cfg.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"monitoring_{effective_run_id}.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2, ensure_ascii=False)

    latest_path = out_dir / "latest_monitoring.json"
    with latest_path.open("w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Monitoreo completado: PSI=%.4f, AUC-ROC=%.4f, tasa_fraude=%.4f, alerta_critica=%s -> %s",
        psi_val,
        auc_roc,
        tasa_fraude,
        alerta_critica,
        report_path,
    )
    return full_report, report_path
