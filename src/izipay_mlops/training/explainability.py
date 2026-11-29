"""Explicabilidad con SHAP (TreeExplainer) para auditoría regulatoria y motivos SOC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from izipay_mlops.logging_config import get_logger

logger = get_logger("training.explainability")


class ShapExplainerService:
    """Servicio encapsulado de explicabilidad SHAP (`TreeExplainer`) para XGBoost."""

    def __init__(self, estimator: Any, feature_names: list[str]) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(estimator)

    def _extract_positive_shap(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._explainer.shap_values(X)
        if isinstance(raw, list):
            arr = np.asarray(raw[-1], dtype=np.float64)
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, -1]
        return arr

    def explain_transactions(
        self,
        X: pd.DataFrame,
        top_k: int = 5,
    ) -> list[list[dict[str, Any]]]:
        """Retorna los Top-K motivos SHAP por transacción (para SOC y API /predict)."""
        shap_vals = self._extract_positive_shap(X)
        results: list[list[dict[str, Any]]] = []
        values_matrix = X.to_numpy()

        for row_idx in range(shap_vals.shape[0]):
            row_shap = shap_vals[row_idx]
            order = np.argsort(np.abs(row_shap))[::-1][:top_k]
            reasons: list[dict[str, Any]] = []
            for feat_idx in order:
                s_val = float(row_shap[feat_idx])
                f_val = float(values_matrix[row_idx, feat_idx])
                reasons.append(
                    {
                        "feature": self.feature_names[int(feat_idx)],
                        "feature_value": round(f_val, 5),
                        "shap_value": round(s_val, 5),
                        "direction": "increases_fraud_risk" if s_val >= 0 else "decreases_fraud_risk",
                    }
                )
            results.append(reasons)
        return results

    def generate_global_summary(
        self,
        X: pd.DataFrame,
        output_dir: Path,
        max_samples: int = 1000,
        random_state: int = 42,
    ) -> tuple[dict[str, float], Path]:
        """Calcula importancia global media |SHAP| y guarda el summary plot PNG."""
        output_dir.mkdir(parents=True, exist_ok=True)
        X_sample = X.sample(n=min(len(X), max_samples), random_state=random_state)
        shap_vals = self._extract_positive_shap(X_sample)

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        global_importance = {
            name: round(float(val), 6)
            for name, val in sorted(
                zip(self.feature_names, mean_abs, strict=False),
                key=lambda item: item[1],
                reverse=True,
            )
        }

        plot_path = output_dir / "shap_summary.png"
        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            shap_vals,
            X_sample,
            feature_names=self.feature_names,
            max_display=20,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(plot_path, dpi=130, bbox_inches="tight")
        plt.close("all")

        logger.info("Gráfico SHAP summary guardado en %s", plot_path)
        return global_importance, plot_path
