"""Partición estrictamente temporal ordenada por `TransactionDT` (sin fuga futura)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from izipay_mlops.exceptions import ModelTrainingError
from izipay_mlops.logging_config import get_logger

logger = get_logger("training.split")


@dataclass
class TemporalSplit:
    """Contenedor inmutable de los tres conjuntos temporales (Train -> Val -> Test)."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_train_val_test_split(
    df: pd.DataFrame,
    time_column: str = "TransactionDT",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> TemporalSplit:
    """Divide el dataset de forma estrictamente temporal sin mezcla aleatoria.

    Ordena por `time_column` ascendente y asigna:
    - Primer `train_ratio` (70%) -> Train
    - Siguiente `val_ratio` (15%) -> Validación
    - Último `test_ratio` (15%) -> Test holdout
    """
    if time_column not in df.columns:
        raise ModelTrainingError(f"Columna temporal `{time_column}` no encontrada para el split.")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ModelTrainingError(
            f"Las proporciones de split deben sumar 1.0 (actual: {total_ratio:.4f})."
        )

    n = len(df)
    if n < 30:
        raise ModelTrainingError(f"Dataset insuficiente para split temporal ({n} filas).")

    ordered = df.sort_values(by=time_column, ascending=True).reset_index(drop=True)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    # Verificar estrictamente la no superposición temporal
    if train_df[time_column].max() > val_df[time_column].min():
        raise ModelTrainingError("Fuga temporal detectada entre Train y Validación.")
    if val_df[time_column].max() > test_df[time_column].min():
        raise ModelTrainingError("Fuga temporal detectada entre Validación y Test.")

    logger.info(
        "Split temporal (%s): Train=%d (%.1f%%), Val=%d (%.1f%%), Test=%d (%.1f%%)",
        time_column,
        len(train_df),
        100.0 * len(train_df) / n,
        len(val_df),
        100.0 * len(val_df) / n,
        len(test_df),
        100.0 * len(test_df) / n,
    )
    return TemporalSplit(train=train_df, val=val_df, test=test_df)
