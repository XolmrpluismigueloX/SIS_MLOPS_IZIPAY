"""Ingeniería de características determinística y sin fuga ajustada solo en Train."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from izipay_mlops.exceptions import FeatureEngineeringError
from izipay_mlops.logging_config import get_logger

logger = get_logger("features.feature_engineering")


@dataclass
class FeatureEngineer:
    """Genera variables derivadas de negocio sin fuga de datos.

    Todas las estadísticas agregadas (p. ej. promedio de monto por `card1` y promedio global)
    se estiman exclusivamente sobre Train en `.fit()` y se aplican en `.transform()` tanto
    para entrenamiento como para inferencia unitaria vía FastAPI.
    """

    high_ticket_threshold: float = 200.0
    enable_card1_ratio: bool = True
    enable_amount_hour_interaction: bool = True
    enable_c_sum_features: bool = True

    global_amt_mean: float = 100.0
    card1_amt_means: dict[float, float] = field(default_factory=dict)
    log_amt_mean: float = 4.0
    log_amt_std: float = 1.0
    is_fitted: bool = False

    def fit(self, df_train: pd.DataFrame) -> FeatureEngineer:
        """Ajusta estadísticas necesarias exclusivamente sobre el split de Train."""
        if "TransactionAmt" not in df_train.columns:
            raise FeatureEngineeringError("La columna `TransactionAmt` es requerida para FeatureEngineer.")

        amt = pd.to_numeric(df_train["TransactionAmt"], errors="coerce").clip(lower=0.0)
        mean_val = float(amt.mean())
        self.global_amt_mean = mean_val if not np.isnan(mean_val) and mean_val > 0 else 100.0

        log_amt = np.log1p(amt.fillna(self.global_amt_mean))
        self.log_amt_mean = float(log_amt.mean())
        std_val = float(log_amt.std())
        self.log_amt_std = std_val if std_val > 1e-8 else 1.0

        self.card1_amt_means = {}
        if self.enable_card1_ratio and "card1" in df_train.columns:
            tmp = pd.DataFrame(
                {
                    "card1": pd.to_numeric(df_train["card1"], errors="coerce"),
                    "amt": amt,
                }
            ).dropna(subset=["card1", "amt"])
            if not tmp.empty:
                grouped = tmp.groupby("card1")["amt"].mean()
                self.card1_amt_means = {
                    float(k): float(v) for k, v in grouped.items() if v > 0 and not np.isnan(v)
                }

        self.is_fitted = True
        logger.info(
            "FeatureEngineer ajustado sobre Train (global_amt_mean=%.2f, card1_keys=%d)",
            self.global_amt_mean,
            len(self.card1_amt_means),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica las transformaciones determinísticas preservando compatibilidad unitaria."""
        if not self.is_fitted:
            raise FeatureEngineeringError("FeatureEngineer debe ajustarse con `.fit()` antes de `.transform()`.")

        out = df.copy()
        if "TransactionAmt" in out.columns:
            amt = pd.to_numeric(out["TransactionAmt"], errors="coerce").clip(lower=0.0)
        else:
            amt = pd.Series(self.global_amt_mean, index=out.index, dtype=np.float64)

        # Garantizar log_TransactionAmt y amt_scaled incluso en inferencia unitaria mínima
        if "log_TransactionAmt" not in out.columns:
            out["log_TransactionAmt"] = np.log1p(amt.fillna(self.global_amt_mean))
        else:
            out["log_TransactionAmt"] = pd.to_numeric(
                out["log_TransactionAmt"], errors="coerce"
            ).fillna(np.log1p(amt.fillna(self.global_amt_mean)))

        if "amt_scaled" not in out.columns:
            out["amt_scaled"] = (out["log_TransactionAmt"] - self.log_amt_mean) / self.log_amt_std

        # Regla de negocio Izipay: ticket alto (> $200)
        out["is_high_ticket_200"] = (amt.fillna(0.0) > self.high_ticket_threshold).astype(np.float32)

        # Ratio del monto respecto al promedio histórico de la tarjeta card1 (calculado en Train)
        if self.enable_card1_ratio:
            if "card1" in out.columns and self.card1_amt_means:
                card1_vals = pd.to_numeric(out["card1"], errors="coerce")
                card1_means = card1_vals.map(self.card1_amt_means).fillna(self.global_amt_mean)
            else:
                card1_means = pd.Series(self.global_amt_mean, index=out.index, dtype=np.float64)
            out["amt_to_card1_mean_ratio"] = (
                amt.fillna(self.global_amt_mean) / np.maximum(card1_means, 1e-3)
            ).clip(upper=50.0).astype(np.float32)

        # Interacción monto - estacionalidad horaria
        if self.enable_amount_hour_interaction:
            if "hora_sin" in out.columns:
                hora_sin = pd.to_numeric(out["hora_sin"], errors="coerce").fillna(0.0)
                out["amt_x_hora_sin"] = (out["log_TransactionAmt"] * hora_sin).astype(np.float32)
            if "hora_cos" in out.columns:
                hora_cos = pd.to_numeric(out["hora_cos"], errors="coerce").fillna(0.0)
                out["amt_x_hora_cos"] = (out["log_TransactionAmt"] * hora_cos).astype(np.float32)

        # Agregados determinísticos de conteos C* y deltas D*
        if self.enable_c_sum_features:
            c_cols = [c for c in out.columns if c.startswith("C") and c[1:].isdigit()]
            if c_cols:
                c_frame = out[c_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                out["c_counts_sum"] = c_frame.sum(axis=1).astype(np.float32)
                out["c_counts_max"] = c_frame.max(axis=1).astype(np.float32)

            d_cols = [c for c in out.columns if c.startswith("D") and c[1:].isdigit()]
            if d_cols:
                d_frame = out[d_cols].apply(pd.to_numeric, errors="coerce")
                out["d_deltas_min"] = d_frame.min(axis=1).fillna(0.0).astype(np.float32)

        return out

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_train).transform(df_train)
