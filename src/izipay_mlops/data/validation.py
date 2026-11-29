"""Validación de calidad y esquema del dataset Silver de Izipay."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from izipay_mlops.exceptions import DataValidationError
from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle

logger = get_logger("data.validation")


def validate_dataset(
    df: pd.DataFrame,
    settings: SettingsBundle,
    raise_on_error: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Ejecuta reglas de calidad sobre el dataset y persiste el reporte JSON."""
    schema = settings.config.schema_cfg
    val_cfg = settings.config.validation

    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("El dataset está vacío (0 filas).")

    # 1. Columnas obligatorias
    missing_required = [col for col in schema.required_columns if col not in df.columns]
    if missing_required:
        errors.append(f"Faltan columnas obligatorias: {missing_required}")

    # 2. Nulos en target y columna temporal
    target_col = schema.target_column
    time_col = schema.time_column
    id_col = schema.id_column
    amt_col = schema.amount_column

    target_nulls = int(df[target_col].isna().sum()) if target_col in df.columns else -1
    if target_nulls > 0:
        errors.append(f"La columna objetivo `{target_col}` contiene {target_nulls} nulos.")

    time_nulls = int(df[time_col].isna().sum()) if time_col in df.columns else -1
    if time_nulls > 0:
        errors.append(f"La columna temporal `{time_col}` contiene {time_nulls} nulos.")

    # 3. Rango válido de isFraud ({0, 1})
    invalid_target_values: list[Any] = []
    fraud_rate = 0.0
    if target_col in df.columns and target_nulls == 0:
        unique_targets = set(df[target_col].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}):
            invalid_target_values = sorted(unique_targets - {0, 1})
            errors.append(f"Valores inválidos en `{target_col}`: {invalid_target_values}")
        else:
            fraud_rate = float(df[target_col].astype(float).mean())
            if fraud_rate < val_cfg.expected_fraud_rate_min or fraud_rate > val_cfg.expected_fraud_rate_max:
                warnings.append(
                    f"Tasa de fraude ({fraud_rate:.4f}) fuera del rango esperado "
                    f"[{val_cfg.expected_fraud_rate_min}, {val_cfg.expected_fraud_rate_max}]."
                )

    # 4. Duplicados por TransactionID
    duplicate_ids = 0
    if id_col in df.columns:
        duplicate_ids = int(df[id_col].duplicated().sum())
        if duplicate_ids > 0:
            warnings.append(f"Se detectaron {duplicate_ids} duplicados en `{id_col}`.")

    # 5. Monotonía y cobertura temporal
    is_time_monotonic = False
    time_min: float | None = None
    time_max: float | None = None
    if time_col in df.columns and time_nulls == 0 and len(df) > 0:
        is_time_monotonic = bool(df[time_col].is_monotonic_increasing)
        time_min = float(df[time_col].min())
        time_max = float(df[time_col].max())
        if not is_time_monotonic:
            warnings.append(
                f"`{time_col}` no está ordenado de forma monótona creciente; "
                "se ordenará durante el preprocesamiento."
            )

    # 6. Montos negativos
    negative_amounts = 0
    if amt_col in df.columns:
        negative_amounts = int((df[amt_col] < 0).sum())
        if negative_amounts > 0:
            warnings.append(f"Se detectaron {negative_amounts} montos negativos en `{amt_col}`.")

    # 7. Resumen de nulos por columna
    missing_ratios = {col: round(float(df[col].isna().mean()), 6) for col in df.columns}
    high_missing_cols = [
        col for col, ratio in missing_ratios.items() if ratio > val_cfg.max_missing_ratio_warning
    ]
    if high_missing_cols:
        warnings.append(
            f"Columnas con >{val_cfg.max_missing_ratio_warning:.0%} nulos: {high_missing_cols}"
        )

    passed = len(errors) == 0
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "passed": passed,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "fraud_rate": round(fraud_rate, 6),
        "fraud_count": int(df[target_col].sum()) if target_col in df.columns and target_nulls == 0 else 0,
        "duplicate_transaction_ids": duplicate_ids,
        "negative_amounts": negative_amounts,
        "time_coverage": {
            "column": time_col,
            "min": time_min,
            "max": time_max,
            "span_seconds": round(time_max - time_min, 2) if time_min is not None and time_max is not None else None,
            "is_monotonic_increasing": is_time_monotonic,
        },
        "missing_required_columns": missing_required,
        "high_missing_columns": high_missing_cols,
        "missing_ratios": missing_ratios,
        "errors": errors,
        "warnings": warnings,
    }

    report_dir = settings.resolve_path(val_cfg.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Validación completada (passed=%s, errores=%d, warnings=%d) -> %s",
        passed,
        len(errors),
        len(warnings),
        report_path,
    )

    if not passed and raise_on_error:
        raise DataValidationError(f"Validación fallida: {'; '.join(errors)}")

    return report, report_path
