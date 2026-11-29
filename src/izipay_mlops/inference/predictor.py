"""Predictor batch y en tiempo real con bandas de negocio Izipay y Top-5 motivos SHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from izipay_mlops.exceptions import InferenceError
from izipay_mlops.logging_config import get_logger
from izipay_mlops.persistence.joblib_manager import ModelArtifactBundle
from izipay_mlops.training.explainability import ShapExplainerService

logger = get_logger("inference.predictor")

BAND_FAST_TRACK = "FAST_TRACK"
BAND_MITIGACION_2FA = "MITIGACION_2FA_OTP"
BAND_RECHAZO_SOC = "RECHAZO_PREVENTIVO_SOC"


def classify_decision_band(
    fraud_probability: float,
    fast_track_threshold: float = 0.35,
    soc_reject_threshold: float = 0.72,
    transaction_amt: float | None = None,
    high_ticket_2fa_amount: float = 200.0,
) -> tuple[str, bool]:
    """Traduce probabilidad de fraude a banda operativa Izipay y bandera `requires_2fa_otp`.

    Reglas de negocio:
    - prob < 0.35 -> FAST_TRACK (aprobación automática sin fricción)
    - 0.35 <= prob < 0.72 -> MITIGACION_2FA_OTP (desafío adaptativo 2FA/OTP,
      especialmente obligatorio en tickets > $200)
    - prob >= 0.72 -> RECHAZO_PREVENTIVO_SOC (bloqueo preventivo + alerta SOC)
    """
    if fraud_probability < fast_track_threshold:
        return BAND_FAST_TRACK, False
    if fraud_probability < soc_reject_threshold:
        # En la banda intermedia se activa 2FA/OTP (reforzado en tickets > $200)
        _ = transaction_amt, high_ticket_2fa_amount
        return BAND_MITIGACION_2FA, True
    return BAND_RECHAZO_SOC, False


class FraudPredictor:
    """Servicio de inferencia que combina FeatureEngineer, TabularPreprocessor, XGBoost y SHAP."""

    def __init__(self, bundle: ModelArtifactBundle, top_shap_reasons: int = 5) -> None:
        self.bundle = bundle
        self.top_shap_reasons = int(top_shap_reasons)
        self._shap_service = ShapExplainerService(
            estimator=bundle.estimator,
            feature_names=bundle.feature_names,
        )

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            df_fe = self.bundle.feature_engineer.transform(df)
            X = self.bundle.preprocessor.transform(df_fe)
            return X
        except Exception as exc:
            raise InferenceError(f"Error transformando características para inferencia: {exc}") from exc

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        include_shap: bool = True,
    ) -> list[dict[str, Any]]:
        """Ejecuta scoring batch/unitario devolviendo probabilidad, banda, 2FA y Top-5 SHAP."""
        if df.empty:
            return []

        X = self._prepare_features(df)
        try:
            probs = np.asarray(self.bundle.estimator.predict_proba(X)[:, 1], dtype=np.float64)
        except Exception as exc:
            raise InferenceError(f"Error en predict_proba del estimador XGBoost: {exc}") from exc

        shap_reasons_list: list[list[dict[str, Any]]]
        if include_shap:
            shap_reasons_list = self._shap_service.explain_transactions(X, top_k=self.top_shap_reasons)
        else:
            shap_reasons_list = [[] for _ in range(len(df))]

        fast_th = float(self.bundle.thresholds.get("fast_track_threshold", 0.35))
        soc_th = float(self.bundle.thresholds.get("soc_reject_threshold", 0.72))
        high_ticket = float(self.bundle.thresholds.get("high_ticket_2fa_amount", 200.0))

        tx_ids = df["TransactionID"].tolist() if "TransactionID" in df.columns else [None] * len(df)
        amounts = (
            pd.to_numeric(df["TransactionAmt"], errors="coerce").tolist()
            if "TransactionAmt" in df.columns
            else [None] * len(df)
        )

        results: list[dict[str, Any]] = []
        for idx, prob in enumerate(probs):
            prob_f = float(np.clip(prob, 0.0, 1.0))
            amt_val = float(amounts[idx]) if amounts[idx] is not None and not pd.isna(amounts[idx]) else None
            band, requires_2fa = classify_decision_band(
                fraud_probability=prob_f,
                fast_track_threshold=fast_th,
                soc_reject_threshold=soc_th,
                transaction_amt=amt_val,
                high_ticket_2fa_amount=high_ticket,
            )
            results.append(
                {
                    "transaction_id": int(tx_ids[idx]) if tx_ids[idx] is not None and not pd.isna(tx_ids[idx]) else None,
                    "fraud_probability": round(prob_f, 6),
                    "decision_band": band,
                    "requires_2fa_otp": requires_2fa,
                    "high_ticket_2fa_rule": bool(amt_val is not None and amt_val > high_ticket and requires_2fa),
                    "model_version": self.bundle.version,
                    "top_shap_reasons": shap_reasons_list[idx],
                }
            )
        return results

    def predict_record(self, record: dict[str, Any], include_shap: bool = True) -> dict[str, Any]:
        """Scoring unitario de una transacción individual (usado por FastAPI `/predict`)."""
        df = pd.DataFrame([record])
        return self.predict_dataframe(df, include_shap=include_shap)[0]
