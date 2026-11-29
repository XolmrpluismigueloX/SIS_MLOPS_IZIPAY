"""Preprocesamiento defensivo y transformador tabular sin fuga de datos."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle

logger = get_logger("data.preprocessing")


def preprocess_dataframe(df: pd.DataFrame, settings: SettingsBundle) -> pd.DataFrame:
    """Limpieza defensiva a nivel de dataset completo sin usar estadísticas globales de imputación.

    - Elimina duplicados por `TransactionID` manteniendo el primero.
    - Ordena estrictamente por `TransactionDT` ascendente.
    - Asegura tipos consistentes en columnas numéricas/categóricas presentes.
    - Recorta montos negativos a 0 y reconstruye `log_TransactionAmt` si faltara.
    """
    schema = settings.config.schema_cfg
    clean = df.copy()

    if schema.id_column in clean.columns:
        before = len(clean)
        clean = clean.drop_duplicates(subset=[schema.id_column], keep="first")
        removed = before - len(clean)
        if removed > 0:
            logger.info("Duplicados eliminados por %s: %d", schema.id_column, removed)

    if schema.time_column in clean.columns:
        clean = clean.sort_values(by=schema.time_column, ascending=True).reset_index(drop=True)

    if schema.target_column in clean.columns:
        clean = clean.dropna(subset=[schema.target_column]).copy()
        clean[schema.target_column] = clean[schema.target_column].astype(np.int8)

    if schema.amount_column in clean.columns:
        clean[schema.amount_column] = pd.to_numeric(
            clean[schema.amount_column], errors="coerce"
        ).clip(lower=0.0)
        if schema.log_amount_column not in clean.columns:
            clean[schema.log_amount_column] = np.log1p(clean[schema.amount_column].fillna(0.0))

    # Tipado seguro para categóricas declaradas
    for col in schema.categorical_columns:
        if col in clean.columns:
            clean[col] = clean[col].astype("string")

    # Tipado seguro para numéricas declaradas que existan en el DataFrame
    for col in schema.numeric_columns:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    # Cualquier otra columna de tipo object que no esté excluida se estandariza como string
    excluded = set(schema.excluded_columns)
    for col in clean.columns:
        if col in excluded or col in schema.categorical_columns:
            continue
        if clean[col].dtype == "object":
            clean[col] = clean[col].astype("string")

    logger.info(
        "Preprocesamiento defensivo completado: %d filas, %d columnas",
        len(clean),
        len(clean.columns),
    )
    return clean


@dataclass
class TabularPreprocessor:
    """Imputador y codificador determinístico ajustado ÚNICAMENTE sobre Train.

    Serializado dentro de `model_bundle.joblib` para garantizar exactamente las mismas
    transformaciones en evaluación, inferencia batch y API FastAPI en tiempo real.
    """

    excluded_columns: list[str] = field(
        default_factory=lambda: ["TransactionID", "isFraud", "TransactionDT"]
    )
    numeric_medians: dict[str, float] = field(default_factory=dict)
    categorical_modes: dict[str, str] = field(default_factory=dict)
    categorical_categories: dict[str, list[str]] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    raw_numeric_columns: list[str] = field(default_factory=list)
    raw_categorical_columns: list[str] = field(default_factory=list)
    is_fitted: bool = False

    def fit(self, df_train: pd.DataFrame) -> TabularPreprocessor:
        """Ajusta medianas numéricas y categorías OHE únicamente sobre el split de entrenamiento."""
        excluded = set(self.excluded_columns)
        candidate_cols = [c for c in df_train.columns if c not in excluded]

        self.raw_numeric_columns = []
        self.raw_categorical_columns = []
        self.numeric_medians = {}
        self.categorical_modes = {}
        self.categorical_categories = {}

        for col in candidate_cols:
            series = df_train[col]
            if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                self.raw_numeric_columns.append(col)
                median_val = float(pd.to_numeric(series, errors="coerce").median())
                self.numeric_medians[col] = 0.0 if np.isnan(median_val) else median_val
            else:
                self.raw_categorical_columns.append(col)
                str_series = series.astype("string").fillna("__MISSING__")
                mode_series = str_series.mode()
                self.categorical_modes[col] = (
                    str(mode_series.iloc[0]) if not mode_series.empty else "__MISSING__"
                )
                cats = sorted(str_series.unique().tolist())
                self.categorical_categories[col] = cats

        # Construir lista final ordenada de features
        final_features: list[str] = list(self.raw_numeric_columns)
        for col in self.raw_categorical_columns:
            for cat in self.categorical_categories[col]:
                ohe_name = f"ohe_{col}_{cat}"
                if ohe_name not in final_features:
                    final_features.append(ohe_name)

        self.feature_names = final_features
        self.is_fitted = True
        logger.info(
            "TabularPreprocessor ajustado sobre Train: %d numéricas, %d categóricas -> %d features finales",
            len(self.raw_numeric_columns),
            len(self.raw_categorical_columns),
            len(self.feature_names),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforma cualquier DataFrame (Val/Test/Inferencia) al espacio exacto de features."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor debe ajustarse con `.fit()` antes de `.transform()`.")

        columns_data: dict[str, Any] = {}
        n_rows = len(df)

        for col in self.raw_numeric_columns:
            median_val = self.numeric_medians[col]
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").fillna(median_val)
                columns_data[col] = vals.astype(np.float32).to_numpy()
            else:
                columns_data[col] = np.full(n_rows, median_val, dtype=np.float32)

        for col in self.raw_categorical_columns:
            mode_val = self.categorical_modes[col]
            if col in df.columns:
                str_vals = df[col].astype("string").fillna(mode_val).to_numpy()
            else:
                str_vals = np.full(n_rows, mode_val, dtype=object)

            for cat in self.categorical_categories[col]:
                ohe_name = f"ohe_{col}_{cat}"
                if ohe_name not in columns_data:
                    columns_data[ohe_name] = (str_vals == cat).astype(np.float32)

        transformed = pd.DataFrame(columns_data, index=df.index)
        # Garantizar orden exacto y ausencia de columnas prohibidas
        return transformed[self.feature_names]

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_train).transform(df_train)
